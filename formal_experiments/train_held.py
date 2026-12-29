"""Train the O04 encoder for identity-disjoint sensitivity studies."""
from argparse import ArgumentParser
from datetime import timedelta
import os
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import torch
from torch import distributed as dist, nn
from torch.utils.data import DataLoader

from run import HERE, ROOT, p4, reused
from p4_training_api import _occluded_location
from loss import make_loss
from official_ablation_train import atomic_json, collect_rng, restore, save_checkpoint, status
from research_data import make_fit_loader, read_splits
from research_o04_full702 import CameraPriorImages, CameraPriorStudy
from research_train import _train_epoch
from solver import make_optimizer
from solver.scheduler_factory import create_scheduler
from train_p4 import model_update_receipt
from verify_backbone import CHECKPOINT_SHA256
from yacs.config import CfgNode


def train(args, rank, device):
    expected = reused.read(args.protocol)
    if expected['split']['manifest_sha256'] != reused.sha(args.scope):
        raise ValueError('The identity partition does not match the training protocol')
    if CHECKPOINT_SHA256 != reused.sha(args.pretrained):
        raise ValueError('The initialization is not the pinned PersonViT/LUPerson checkpoint')
    if 'config_file' in expected:
        config_file = args.protocol.parent / expected['config_file']
        conf = CfgNode.load_cfg(config_file.read_text(encoding='utf-8'))
    else:
        conf = CfgNode.load_cfg(expected['config'])
    dataset_root = _occluded_location(args.data_root, 'bounding_box_train').resolve()
    conf.DATASETS.ROOT_DIR = str(dataset_root.parent)
    conf.OUTPUT_DIR = str(args.out)
    conf.MODEL.PRETRAIN_PATH = str(args.pretrained)
    conf.MODEL.DEVICE_ID = '0,1'
    conf.freeze()
    seed = expected['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed+rank)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    dataset, rows, _, classes, scope = read_splits(conf, args.scope, dataset_root=dataset_root)
    if scope != expected['split'] or classes != 510:
        raise ValueError('Recovered training roster does not match the published 510-identity holdout protocol')
    loader, sampler = make_fit_loader(conf, rank, 2, dataset, rows)
    images = CameraPriorImages(loader.dataset, expected['prior']['camera_upper_probability'])
    loader = DataLoader(images, batch_sampler=sampler, num_workers=loader.num_workers,
                        pin_memory=loader.pin_memory)
    steps = len(loader)
    if steps < 1 or sampler.local_batch != 392:
        raise ValueError('Expected consecutive BF16 updates and 392 examples per GPU')
    model = nn.SyncBatchNorm.convert_sync_batchnorm(p4.build_encoder(conf, classes)).to(device)
    if not all(value.requires_grad for value in model.official.base.parameters()):
        raise ValueError('The identity-disjoint encoder must remain fully trainable')
    network = nn.parallel.DistributedDataParallel(model, device_ids=[rank], gradient_as_bucket_view=True)
    loss, center = make_loss(conf, classes)
    optimizer, _ = make_optimizer(conf, network, center)
    scheduler = create_scheduler(conf, optimizer)
    scaler = torch.amp.GradScaler('cuda', enabled=False)
    variant = 'stage3_o04_fresh_fit510'
    recipe = dict(dataset='occluded_duke', variant=variant, config=conf.dump(), split=scope,
                  protocol_sha256=reused.sha(args.protocol), precision='bf16', seed=seed,
                  global_identity_batch=expected['global_identity_batch'], init_sha256=CHECKPOINT_SHA256,
                  prior=expected['prior'], official_evaluation=False)
    checkpoints, epochs = args.out/'checkpoints', args.out/'epochs'
    if rank == 0:
        checkpoints.mkdir(parents=True, exist_ok=True)
        epochs.mkdir(exist_ok=True)
        recipe_path = args.out/'recipe.json'
        if recipe_path.exists() and reused.read(recipe_path) != recipe:
            raise ValueError('A different training recipe already occupies this output directory')
        atomic_json(recipe_path, recipe)
    dist.barrier()
    available = sorted(checkpoints.glob('epoch*.pt'))
    start = restore(available[-1], model, optimizer, scheduler, scaler, recipe, variant, rank) if available else 1
    proof_path = args.out/f'first_update_rank{rank}.json'
    if start > 1 and not proof_path.is_file():
        raise ValueError('Training continuation needs its original live-update receipt')
    audit = model_update_receipt(network, optimizer, args.out, rank) if start == 1 else None
    options = SimpleNamespace(smoke_steps=0, target_steps=None, precision='bf16', out=args.out, variant=variant)
    for epoch in range(start, args.through_epoch+1):
        result = _train_epoch(epoch, network, None, loader, sampler, loss, optimizer, scaler, None,
                              options, device, rank, study=CameraPriorStudy())
        if (result['optimizer_steps'] != steps or not proof_path.is_file()
                or any(not all(row['weight_probe_changed'].values()) or row['augmentation_audit']['changed_vertical'] <= 0
                       for row in result['per_rank'])):
            raise ValueError('The matched O04 updates or augmentation audit failed')
        if audit is not None:
            audit.remove()
            audit = None
        scheduler.step(epoch)
        if rank == 0:
            atomic_json(epochs/f'{epoch:03d}.json', result)
        if epoch % 15 == 0:
            rng = collect_rng()
            if rank == 0:
                path = checkpoints/f'epoch{epoch:03d}.pt'
                save_checkpoint(path, dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                                           scaler=scaler.state_dict(), scheduler=scheduler.state_dict(),
                                           rng=rng, recipe=recipe, variant=variant))
                status(args.out, epoch=epoch, checkpoint=path.name, state='fit_complete' if epoch == 120 else 'training')
            dist.barrier()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT/'data')
    parser.add_argument('--pretrained', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--scope', type=Path, required=True,
                        help='Identity and image partition JSON stored outside the repository')
    parser.add_argument('--protocol', type=Path, default=HERE/'configs/held_protocol.json')
    parser.add_argument('--through-epoch', type=int, choices=range(15, 121, 15), default=120)
    args = parser.parse_args()
    if os.environ.get('WORLD_SIZE') != '2' or not torch.cuda.is_available():
        parser.error('Launch with torchrun --nproc-per-node=2 and two BF16-capable CUDA devices')
    rank = int(os.environ['LOCAL_RANK'])
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('Identity-disjoint training requires BF16 support')
    dist.init_process_group('nccl', device_id=device, timeout=timedelta(minutes=30))
    try:
        train(args, rank, device)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
