from argparse import ArgumentParser, Namespace
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import json

import numpy as np
import torch

TRAINING = Path(__file__).resolve().parents[1]
REPO = TRAINING.parents[1]
SOURCE_COMMIT = '7dc5b37d09eb99fcf580e424e40509e7bc7d59a6'
SOURCE = TRAINING / 'upstream/transreid_pytorch/model/backbones/vit_pytorch.py'
CHECKPOINT = REPO / 'weights/checkpoint0260.pth'
CHECKPOINT_SHA256 = '6aea7dfd0f930a42e400ce7b1ee0fe57f2f2bec9acdc38c61675827a7f193d16'
IMAGE_SIZE = (256, 128)


def load_backbone(checkpoint=CHECKPOINT):
    """Initialize the official ViT-B/16 CLS backbone from the LUPerson teacher."""
    digest = sha256()
    with Path(checkpoint).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b''):
            digest.update(block)
    if digest.hexdigest() != CHECKPOINT_SHA256:
        raise ValueError('Checkpoint SHA-256 differs from the official release')

    specification = spec_from_file_location('personvit_upstream_backbone', SOURCE)
    upstream = module_from_spec(specification)
    specification.loader.exec_module(upstream)
    model = upstream.vit_base_patch16_224_TransReID(
        img_size=IMAGE_SIZE,
        stride_size=(16, 16),
        camera=0,
        view=0,
        num_classes=0,
    )

    # Upstream stores training metadata alongside the teacher tensor dictionary.
    allowed = [
        Namespace,
        np.dtype,
        (np.core.multiarray.scalar, 'numpy.core.multiarray.scalar'),
        type(np.dtype(np.float32)),
        type(np.dtype(np.float64)),
    ]
    with torch.serialization.safe_globals(allowed):
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    teacher = {
        name.removeprefix('module.').removeprefix('backbone.'): tensor
        for name, tensor in payload['teacher'].items()
        if name.removeprefix('module.').startswith('backbone.')
    }
    model.load_state_dict(teacher, strict=True)
    return model


def main():
    from PIL import Image
    from torchvision.transforms import Compose, Normalize, Resize, ToTensor

    parser = ArgumentParser(description='Verify official PersonViT backbone on Occluded-Duke')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--data', type=Path, default=REPO / 'data/Occluded_Duke')
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)

    query_images = sorted(
        p for p in (args.data / 'query').iterdir()
        if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}
    )[:2]
    if len(query_images) != 2:
        raise ValueError('At least two Occluded-Duke query images are required')
    preprocess = Compose([Resize(IMAGE_SIZE), ToTensor(), Normalize((0.5,) * 3, (0.5,) * 3)])
    samples = []
    for path in query_images:
        with Image.open(path) as image:
            samples.append(preprocess(image.convert('RGB')))
    inputs = torch.stack(samples).to(device)

    model = load_backbone(args.checkpoint).to(device).eval()
    outputs = []

    def capture_tokens(_module, _inputs, output):
        outputs.append(output)

    with model.norm.register_forward_hook(capture_tokens), torch.inference_mode():
        cls = model(inputs)
    tokens, = outputs
    patches = tokens[:, 1:]
    if tuple(cls.shape) != (2, 768) or tuple(patches.shape) != (2, 128, 768):
        raise RuntimeError('Unexpected CLS or patch feature shapes')
    if not torch.equal(cls, tokens[:, 0]) or not torch.isfinite(tokens).all().item():
        raise RuntimeError('Token outputs are non-finite or CLS disagrees with upstream forward')

    report = {
        'source_commit': SOURCE_COMMIT,
        'checkpoint_sha256': CHECKPOINT_SHA256,
        'checkpoint_branch': 'teacher.backbone',
        'load_mode': 'strict',
        'tensors_loaded': len(model.state_dict()),
        'parameter_count': sum(p.numel() for p in model.parameters()),
        'device': str(device),
        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'torch': str(torch.__version__),
        'dataset': 'Occluded-Duke',
        'sample_count': len(query_images),
        'input_shape': list(inputs.shape),
        'cls_shape': list(cls.shape),
        'patch_shape': list(patches.shape),
        'patch_grid': [16, 8],
        'position_embedding_shape': list(model.pos_embed.shape),
        'finite_tokens': True,
        'cls_matches_forward': True,
    }
    text = json.dumps(report, indent=2) + '\n'
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding='utf-8')
    print(text, end='')


if __name__ == '__main__':
    main()
