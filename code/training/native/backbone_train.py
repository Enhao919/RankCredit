"""Image augmentations for the PersonViT training recipes."""

from hashlib import sha256
from pathlib import Path


AUGMENTATIONS = ('original', 'erasing', 'random_patch', 'half_uniform', 'pooled', 'camera')


def digest(path):
    checksum = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            checksum.update(block)
    return checksum.hexdigest()


class MatchedPatchImages:
    def __init__(self, base, mode):
        self.base = base
        self.mode = mode

    def __len__(self):
        return len(self.base)

    def __getitem__(self, key):
        from PIL import Image
        import torch
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms import functional as TF
        from research_t01 import CANVAS, plan_patch, render_patch

        index, epoch, draw = key
        samples = self.base.samples
        image, pid, labels, confidence = self.base[key]
        camera = samples[index][2]
        plan = plan_patch(image.shape[-2:], len(samples), index, self.base.seed, epoch, self.base.rank, draw)
        donor, band = None, -1
        if plan.active:
            band = int(plan.top >= image.shape[-2] // 2 - CANVAS[0] // 2)
            if self.mode == 'erasing':
                generator = torch.Generator().manual_seed(plan.seed)
                donor = torch.randn((3, *CANVAS), generator=generator, dtype=image.dtype)
            else:
                with Image.open(samples[plan.donor_index][0]) as raw:
                    resized = TF.resize(raw.convert('RGB'), image.shape[-2:], interpolation=InterpolationMode.BICUBIC)
                    patch = TF.crop(resized, plan.source_top, plan.source_left, *CANVAS)
                    donor = TF.normalize(TF.to_tensor(patch), self.base.mean, self.base.std)
        output, patch_stats = render_patch(image, donor, plan, 'hard')
        audit = torch.tensor((camera, band, patch_stats[3], plan.top, plan.top, plan.donor_index,
                              plan.source_top, plan.source_left, plan.left), dtype=torch.int64)
        return output, pid, labels, confidence, audit


def augmentation(base, mode, prior):
    from research_o04_full702 import CameraPriorImages, CameraPriorStudy

    if mode == 'original':
        return base, None
    if mode in ('erasing', 'random_patch'):
        return MatchedPatchImages(base, mode), CameraPriorStudy()
    if mode == 'half_uniform':
        probabilities = [0.5] * 8
    elif mode == 'pooled':
        probabilities = [prior['pooled_upper_probability']] * 8
    else:
        probabilities = prior['camera_upper_probability']
    return CameraPriorImages(base, probabilities), CameraPriorStudy()
