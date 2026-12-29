"""Paired T01 synthetic occlusion edges and count-matched interior controls."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2b, sha256
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.utils.data import Dataset


MODES = ('hard', 'random_edge', 'interior')
PATCH = (64, 48)
HALO = 2
CANVAS = (PATCH[0] + 2 * HALO, PATCH[1] + 2 * HALO)
ALPHA_UNITS = 16
SERRATIONS = 16
EXPOSURE_PROBABILITY = .5
INACTIVE = -1
HARD, FEATHER = 0, 1
AUDIT_FIELDS = (
    'epoch', 'rank', 'draw', 'index', 'pid', 'donor_index', 'seed',
    'target_top', 'target_left', 'source_top', 'source_left', 'edge_mask_id', 'edge_changed_pixels',
    'applied_mask_id', 'changed_vs_hard', 'changed_vs_bottom', 'alpha_units',
    'edge_l1_micro', 'applied_l1_micro',
)
PAIRED_FIELDS = AUDIT_FIELDS[:13] + ('alpha_units', 'edge_l1_micro')


@dataclass(frozen=True)
class PatchPlan:
    seed: int
    donor_index: int = INACTIVE
    top: int = INACTIVE
    left: int = INACTIVE
    source_top: int = INACTIVE
    source_left: int = INACTIVE
    edge_mask_id: int = INACTIVE

    @property
    def active(self):
        return self.edge_mask_id != INACTIVE


def plan_patch(image_shape, count, index, seed, epoch, rank, draw, *, always=False):
    """Fix exposure, donor, source crop, target center and edge for every paired arm."""
    height, width = image_shape
    canvas_h, canvas_w = CANVAS
    if (height < canvas_h or width < canvas_w or count < 2 or not 0 <= index < count
            or epoch < 0 or rank < 0 or draw < 0):
        raise ValueError('Expected a valid paired draw, two source images and room for the patch halo')
    key = f'T01:{seed}:{epoch}:{rank}:{draw}:{index}'.encode('ascii')
    pair_seed = int.from_bytes(blake2b(key, digest_size=8).digest(), 'big') & (2**63 - 1)
    rng = Random(pair_seed)
    exposed = rng.random() < EXPOSURE_PROBABILITY
    if not exposed and not always:
        return PatchPlan(pair_seed)
    donor = rng.randrange(count - 1)
    donor += donor >= index
    top, left = rng.randrange(height - canvas_h + 1), rng.randrange(width - canvas_w + 1)
    source_top, source_left = rng.randrange(height - canvas_h + 1), rng.randrange(width - canvas_w + 1)
    kind = rng.randrange(3)
    edge_id = kind if kind <= FEATHER else 2 + rng.randrange(SERRATIONS)
    return PatchPlan(pair_seed, donor, top, left, source_top, source_left, edge_id)


@lru_cache(maxsize=1)
def _mask_bank():
    h, w = CANVAS
    height, width = PATCH
    hard = torch.zeros(CANVAS, dtype=torch.uint8)
    hard[HALO:HALO + height, HALO:HALO + width] = ALPHA_UNITS

    def axis(length):
        values = torch.zeros(length + 2 * HALO, dtype=torch.uint8)
        values[HALO:HALO + length] = 4
        values[HALO - 1:HALO + 1] = torch.tensor([1, 3], dtype=torch.uint8)
        values[HALO + length - 1:HALO + length + 1] = torch.tensor([3, 1], dtype=torch.uint8)
        return values

    masks = [hard, axis(height)[:, None] * axis(width)[None, :]]
    for pattern in range(SERRATIONS):
        edge = hard.clone()
        top = [(HALO - 1, x, HALO, x + 1) for x in range(HALO + 3 + pattern % 4, HALO + width - 3, 6)]
        left = [(y, HALO - 1, y + 1, HALO) for y in range(HALO + 3 + pattern // 4, HALO + height - 3, 6)]
        for y_add, x_add, y_cut, x_cut in top + left:
            edge[y_add, x_add] = edge[h - 1 - y_add, w - 1 - x_add] = ALPHA_UNITS
            edge[y_cut, x_cut] = edge[h - 1 - y_cut, w - 1 - x_cut] = 0
        masks.append(edge)

    bank = torch.stack(masks)
    alpha = bank.to(torch.int64)
    area = alpha.sum((1, 2))
    moment_y = (alpha * torch.arange(h)[None, :, None]).sum((1, 2))
    moment_x = (alpha * torch.arange(w)[None, None, :]).sum((1, 2))
    if (not torch.all(area == height * width * ALPHA_UNITS)
            or not torch.all(2 * moment_y == (h - 1) * area)
            or not torch.all(2 * moment_x == (w - 1) * area)):
        raise AssertionError('T01 mask mass or center changed')
    return bank


def _interior_coordinates():
    eligible = torch.zeros(CANVAS, dtype=torch.bool)
    height, width = PATCH
    margin = HALO + 2
    eligible[margin:HALO + height - 2, margin:HALO + width - 2] = True
    return eligible.nonzero()


def render_patch(image, donor, plan, mode):
    """Return augmented image and audit values for one fixed texture canvas."""
    if mode not in MODES:
        raise ValueError(f'Unknown T01 arm {mode!r}')
    if not plan.active:
        return image, (INACTIVE, 0, 0, 0, 0, 0, 0)
    if (image.ndim != 3 or image.shape[0] != 3 or donor.shape != (3, *CANVAS)
            or image.dtype != torch.float32 or donor.dtype != torch.float32 or donor.device != image.device
            or not 0 <= plan.top <= image.shape[1] - CANVAS[0] or not 0 <= plan.left <= image.shape[2] - CANVAS[1]
            or not 0 <= plan.edge_mask_id < len(_mask_bank())):
        raise ValueError('Expected aligned FP32 tensors and a valid T01 patch plan')
    y = slice(plan.top, plan.top + CANVAS[0])
    x = slice(plan.left, plan.left + CANVAS[1])
    bottom = image[:, y, x]
    bank = _mask_bank()
    hard_mask = bank[HARD].to(image.device)
    alpha = bank[plan.edge_mask_id].to(image.device)
    hard = torch.where(hard_mask.bool(), donor, bottom)
    # Preserve exact pixel values at alpha=0 and alpha=1, including pre-existing erasure noise.
    blend = bottom + (donor - bottom) * (alpha.to(image.dtype) / ALPHA_UNITS)
    edge = torch.where(alpha == 0, bottom, torch.where(alpha == ALPHA_UNITS, donor, blend))
    edge_delta = edge - hard
    edge_changed = (edge != hard).any(dim=0)
    count = int(edge_changed.sum())
    edge_l1 = float(edge_delta.abs().sum(dtype=torch.float64))

    applied_mask = HARD
    patch = hard
    if mode == 'random_edge':
        applied_mask, patch = plan.edge_mask_id, edge
    elif mode == 'interior' and count:
        positions = _interior_coordinates()
        if count > len(positions):
            raise AssertionError('T01 interior contains too few pixels to match the realized edge perturbation')
        rng = torch.Generator().manual_seed(plan.seed ^ 0x137AB19)
        coords = positions[torch.randperm(len(positions), generator=rng)[:count]].to(image.device)
        yy, xx = coords.unbind(1)
        patch = hard.clone()
        previous = hard[:, yy, xx]
        transplanted = edge_delta[:, edge_changed]
        updates = previous + transplanted
        # Each recorded contrast changes a real pixel even if adding a tiny residual rounds away.
        precision_lost = (updates == previous).all(dim=0)
        if precision_lost.any():
            row, col = (transplanted[:, precision_lost] != 0).nonzero(as_tuple=True)
            columns = precision_lost.nonzero(as_tuple=True)[0]
            direction = torch.where(transplanted[row, columns[col]] > 0, torch.inf, -torch.inf)
            updates[row, columns[col]] = torch.nextafter(previous[row, columns[col]], direction)
        patch[:, yy, xx] = updates

    changed_vs_hard = int((patch != hard).any(dim=0).sum())
    if changed_vs_hard != (0 if mode == 'hard' else count):
        raise AssertionError('T01 realized non-edge perturbation count differs from the edge control')
    changed_vs_bottom = int((patch != bottom).any(dim=0).sum())
    amplitude = float((patch - hard).abs().sum(dtype=torch.float64))
    result = image.clone()
    result[:, y, x] = patch
    stats = (applied_mask, count, changed_vs_hard, changed_vs_bottom, ALPHA_UNITS * PATCH[0] * PATCH[1],
             round(edge_l1 * 1e6), round(amplitude * 1e6))
    return result, stats


class T01TrainImages(Dataset):
    """Apply paired textures after the official crop, normalization and random erasing."""

    def __init__(self, base, mode, *, with_audit=True):
        if mode not in MODES:
            raise ValueError(f'Unknown T01 arm {mode!r}')
        self.base, self.mode, self.with_audit = base, mode, with_audit
        self.samples = base.samples

    def __len__(self):
        return len(self.base)

    def __getitem__(self, key):
        from PIL import Image
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms import functional as TF

        index, epoch, draw = key
        image, pid, labels, confidence = self.base[key]
        plan = plan_patch(image.shape[-2:], len(self.samples), index, self.base.seed, epoch, self.base.rank, draw)
        donor = None
        if plan.active:
            source = self.samples[plan.donor_index][0]
            with Image.open(source) as raw:
                resized = TF.resize(raw.convert('RGB'), image.shape[-2:], interpolation=InterpolationMode.BICUBIC)
                crop = TF.crop(resized, plan.source_top, plan.source_left, *CANVAS)
                donor = TF.normalize(TF.to_tensor(crop), self.base.mean, self.base.std)
        output, stats = render_patch(image, donor, plan, self.mode)
        if not self.with_audit:
            return output, pid, labels, confidence
        applied, edge_count, changed, changed_bottom, alpha_area, edge_l1, actual_l1 = stats
        record = (epoch, self.base.rank, draw, index, pid, plan.donor_index, plan.seed, plan.top, plan.left,
                  plan.source_top, plan.source_left, plan.edge_mask_id, edge_count,
                  applied, changed, changed_bottom, alpha_area, edge_l1, actual_l1)
        return output, pid, labels, confidence, torch.tensor(record, dtype=torch.int64)


def _write_npz(path, **values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode='wb', dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            np.savez_compressed(stream, **values)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_mask_bank(path, samples):
    """Save all possible alpha masks and the ordered fit texture/source roster."""
    names = [Path(sample[0]).name for sample in samples]
    if len(set(names)) != len(names):
        raise ValueError('T01 texture source names must be unique')
    _write_npz(path, alpha=_mask_bank().numpy(), alpha_denominator=ALPHA_UNITS, samples=np.asarray(names),
               patch_shape=np.asarray(PATCH), halo=HALO,
               mask_names=np.asarray(['hard', 'feather'] + [f'serrated_{i:02d}' for i in range(SERRATIONS)]))


def save_epoch_manifest(path, audit_batches, epoch, rank):
    """Save records consumed by one rank, including counterfactual change counts."""
    records = np.concatenate([np.asarray(batch, dtype=np.int64) for batch in audit_batches])
    fields = {name: i for i, name in enumerate(AUDIT_FIELDS)}
    if (records.ndim != 2 or records.shape[1] != len(fields) or not len(records)
            or not np.all(records[:, fields['epoch']] == epoch) or not np.all(records[:, fields['rank']] == rank)):
        raise ValueError('Expected nonempty T01 records from a single epoch and rank')
    draws = records[:, fields['draw']]
    if len(np.unique(draws)) != len(draws):
        raise ValueError('A paired draw was recorded more than once')
    records = records[np.argsort(draws, kind='stable')]
    paired = records[:, [fields[name] for name in PAIRED_FIELDS]].astype('<i8', copy=False)
    digest = sha256(paired.tobytes(order='C')).hexdigest()
    _write_npz(path, fields=np.asarray(AUDIT_FIELDS), records=records, pair_sha256=digest)
    return dict(rows=len(records), active=int((records[:, fields['edge_mask_id']] != INACTIVE).sum()),
                edge_pixels=int(records[:, fields['edge_changed_pixels']].sum()),
                changed_vs_hard=int(records[:, fields['changed_vs_hard']].sum()),
                changed_vs_bottom=int(records[:, fields['changed_vs_bottom']].sum()),
                effective_alpha_area=float(records[:, fields['alpha_units']].sum() / ALPHA_UNITS),
                pair_sha256=digest)


def paired_edge_flip_rate(hard_first, changed_first):
    """Measure top-1 gallery-image changes on one aligned synthetic query cohort."""
    initial, changed = np.asarray(hard_first), np.asarray(changed_first)
    if (initial.ndim != 1 or not len(initial) or initial.shape != changed.shape
            or initial.dtype.kind not in 'iu' or changed.dtype.kind not in 'iu'
            or (initial < 0).any() or (changed < 0).any()):
        raise ValueError('Expected valid aligned gallery indices for one synthetic query cohort')
    flips = int((initial != changed).sum())
    return dict(queries=len(initial), flips=flips, flip_rate=flips / len(initial))
