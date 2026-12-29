"""Official PersonViT Occluded-Duke data with matched weak-mask augmentation."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


IMAGE_SIZE = (256, 128)
PATCH_SIZE = 16
PATCH_GRID = (16, 8)
IGNORE = 255
FLIPPED_LABELS = np.arange(256, dtype=np.uint8)
FLIPPED_LABELS[[2, 3, 5, 6, 7, 8]] = [3, 2, 6, 5, 8, 7]


class OfficialBatchSampler(Sampler):
    """Shard intact official 16×4 batches into contiguous groups of eight IDs."""

    def __init__(self, upstream_sampler, seed, rank, world):
        if world != 2 or not 0 <= rank < world:
            raise ValueError("Use two ranks for the 64-image official sampler")
        self.upstream = upstream_sampler
        self.seed = seed
        self.rank = rank
        self.epoch = None
        self.set_epoch(0)

    def set_epoch(self, epoch):
        if self.epoch == epoch:
            return
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        try:
            random.seed(self.seed + epoch)
            np.random.seed((self.seed + epoch) % (2**32))
            indices = list(self.upstream)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)

        if not indices or len(indices) % 64:
            raise ValueError("Official sampler must return nonempty, complete global batches")
        self.batches = []
        for offset in range(0, len(indices), 64):
            start = offset + 32 * self.rank
            local_indices = indices[start:start + 32]
            self.batches.append([(index, epoch, draw) for draw, index in enumerate(local_indices, start)])
        self.epoch = epoch

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


class EraseRecorder:
    """Expose the single-image tensor operations used by timm's CPU eraser."""

    def __init__(self, image):
        self.image = image
        self.dtype = image.dtype
        self.rectangle = None

    def size(self):
        return self.image.size()

    def __setitem__(self, key, value):
        self.image[key] = value
        self.rectangle = key[1:]


def _empty_targets():
    return torch.full(PATCH_GRID, IGNORE, dtype=torch.long), torch.zeros(PATCH_GRID, dtype=torch.float32)


def _nearest(image, size):
    if image.shape == size:
        return image
    height, width = image.shape
    out_h, out_w = size
    rows = ((2 * np.arange(out_h) + 1) * height) // (2 * out_h)
    columns = ((2 * np.arange(out_w) + 1) * width) // (2 * out_w)
    return image[np.ix_(rows, columns)]


def _part_targets(path, flip, padding, top, left, erased):
    with np.load(path, allow_pickle=False) as mask:
        if mask["reason"].item() != "official_bpbreid":
            return _empty_targets()
        labels, confidence = mask["label"], mask["confidence"]
    if labels.ndim != 2 or not labels.size or labels.shape != confidence.shape:
        raise ValueError(f"Expected aligned H×W weak-mask arrays in {path}")

    labels = _nearest(labels, IMAGE_SIZE)
    confidence = _nearest(confidence, IMAGE_SIZE)
    valid = (labels >= 0) & (labels <= 8) & np.isfinite(confidence)
    labels = np.where(valid, labels, IGNORE).astype(np.uint8)
    confidence = np.where(valid, confidence, 0).astype(np.float32).clip(0, 1)
    if flip:
        labels = FLIPPED_LABELS[labels[:, ::-1]]
        confidence = confidence[:, ::-1]

    height, width = IMAGE_SIZE
    crop = np.s_[top:top + height, left:left + width]
    labels = _nearest(np.pad(labels, padding, constant_values=IGNORE)[crop], PATCH_GRID).astype(np.int64)
    confidence = _nearest(np.pad(confidence, padding, constant_values=0)[crop], PATCH_GRID)
    if erased is not None:
        # Each token sees its full image patch, so a partial erasure invalidates it.
        rows, columns = erased
        patch_rows = slice(rows.start // PATCH_SIZE, (rows.stop + PATCH_SIZE - 1) // PATCH_SIZE)
        patch_columns = slice(columns.start // PATCH_SIZE, (columns.stop + PATCH_SIZE - 1) // PATCH_SIZE)
        labels[patch_rows, patch_columns] = IGNORE
        confidence[patch_rows, patch_columns] = 0
    return torch.from_numpy(labels), torch.from_numpy(confidence)


class TrainImages(Dataset):
    def __init__(self, samples, cfg, rank, mask_directory):
        from timm.data.random_erasing import RandomErasing

        self.samples = samples
        self.seed = cfg.SOLVER.SEED
        self.rank = rank
        self.flip_probability = cfg.INPUT.PROB
        self.padding = cfg.INPUT.PADDING
        self.mean = cfg.INPUT.PIXEL_MEAN
        self.std = cfg.INPUT.PIXEL_STD
        self.eraser = RandomErasing(probability=cfg.INPUT.RE_PROB, mode="pixel", max_count=1, device="cpu")
        self.masks = None
        if mask_directory is not None:
            available = {path.name for path in mask_directory.glob("*.jpg.npz")}
            self.masks = [mask_directory / (Path(image).name + ".npz") for image, *_ in samples]
            missing = [path for path in self.masks if path.name not in available]
            if missing:
                raise FileNotFoundError(f"Missing {len(missing)} BPBreID train masks, first: {missing[0]}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, key):
        index, epoch, draw = key
        path, pid, _, _ = self.samples[index]
        seed = random.Random(f"{self.seed}:{epoch}:{self.rank}:{draw}:{index}").getrandbits(63)
        with Image.open(path) as source:
            image = TF.resize(source.convert("RGB"), IMAGE_SIZE, interpolation=InterpolationMode.BICUBIC)

        python_state = random.getstate()
        try:
            random.seed(seed)
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                flip = bool(torch.rand(()) < self.flip_probability)
                if flip:
                    image = TF.hflip(image)
                image = TF.pad(image, self.padding)
                top = int(torch.randint(2 * self.padding + 1, ()))
                left = int(torch.randint(2 * self.padding + 1, ()))
                image = TF.crop(image, top, left, *IMAGE_SIZE)
                image = TF.normalize(TF.to_tensor(image), self.mean, self.std)
                recorder = EraseRecorder(image)
                self.eraser(recorder)
        finally:
            random.setstate(python_state)

        if self.masks is None:
            labels, confidence = _empty_targets()
        else:
            labels, confidence = _part_targets(
                self.masks[index], flip, self.padding, top, left, recorder.rectangle
            )
        return image, pid, labels, confidence


class EvalImages(Dataset):
    def __init__(self, samples, cfg):
        self.samples = samples
        self.size = cfg.INPUT.SIZE_TEST
        self.mean = cfg.INPUT.PIXEL_MEAN
        self.std = cfg.INPUT.PIXEL_STD

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, pid, camera, _ = self.samples[index]
        with Image.open(path) as source:
            image = TF.resize(source.convert("RGB"), self.size, interpolation=InterpolationMode.BILINEAR)
        return TF.normalize(TF.to_tensor(image), self.mean, self.std), pid, camera
