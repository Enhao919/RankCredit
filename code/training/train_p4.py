"""Fine-tune the PersonViT encoder with the RankCredit training recipe."""

from argparse import ArgumentParser
from datetime import timedelta
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import torch
from torch import distributed as dist, nn
from torch.utils.data import DataLoader

from p4_training_api import CONFIG, TRAINING_DATASETS, OfficialBatchSampler, TrainImages, build_encoder, make_config, train_roster
from backbone_train import AUGMENTATIONS, augmentation, digest
from datasets.sampler import RandomIdentitySampler
from loss import make_loss
from official_ablation_train import atomic_json, collect_rng, restore, save_checkpoint, status
from research_o04_full702 import CameraPriorStudy
from research_train import _train_epoch
from solider_ablation_data import SOLIDERBatchSampler
from solver import make_optimizer
from solver.scheduler_factory import create_scheduler
from verify_backbone import CHECKPOINT_SHA256


EPOCHS = 120


class MultiCameraAudit:
    def __init__(self, cameras):
        self.cameras = cameras

    def record_epoch(self, out, batches, epoch, rank):
        result = CameraPriorStudy.record_epoch(out, batches, epoch, rank)
        rows = torch.cat(batches)
        result['by_camera_upper_lower'] = [
            [int(((rows[:, 0] == camera) & (rows[:, 1] == half)).sum()) for half in range(2)]
            for camera in range(self.cameras)]
        return result


def model_update_receipt(network, optimizer, out, rank):
    path = out / f'first_update_rank{rank}.json'
    if path.exists():
        return None
    backbone = network.module.official.base
    parameters = {'patch_embed': backbone.patch_embed.proj.weight}
    parameters.update({f'block_{index:02}': block.attn.qkv.weight
                       for index, block in enumerate(backbone.blocks, 1)})
    before = {name: value.detach().reshape(-1)[:64].clone() for name, value in parameters.items()}

    def record(_optimizer, _args, _kwargs):
        if path.exists():
            return
        grads, changed = {}, {}
        for name, parameter in parameters.items():
            if parameter.grad is None:
                raise RuntimeError(f'No backbone gradient for {name}')
            grads[name] = float(parameter.grad.detach().float().norm())
            changed[name] = bool(torch.any(parameter.detach().reshape(-1)[:64] != before[name]))
        if not all(math.isfinite(value) and value > 0 for value in grads.values()) or not all(changed.values()):
            raise RuntimeError('The accepted optimizer step did not update every audited transformer group')
        atomic_json(path, dict(rank=rank, gradient_l2=grads, parameter_changed=changed))

    return optimizer.register_step_post_hook(record)


def train(args, rank, device):
    main_recipe = args.dataset == 'occluded_duke'
    cfg = make_config(args.dataset, args.data_root, args.pretrained, args.out, args.seed,
                      batch=args.batch, workers=args.workers, loss=args.loss)
    samples = train_roster(cfg, args.dataset)
    classes = len({row[1] for row in samples})
    cameras = max(row[2] for row in samples) + 1
    prior = json.loads((CONFIG / 'o04_camera_prior.json').read_text(encoding='utf-8')) if main_recipe else {
        'pooled_upper_probability': .5, 'camera_upper_probability': [.5] * cameras}
    precision = 'fp16' if main_recipe else 'bf16'
    if precision == 'bf16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError(f'{args.dataset} training requires BF16 support')
    batch = cfg.SOLVER.IMS_PER_BATCH
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed + rank)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

    upstream_sampler = RandomIdentitySampler(samples, batch, cfg.DATALOADER.NUM_INSTANCE)
    if main_recipe and batch == 64:
        sampler = OfficialBatchSampler(upstream_sampler, args.seed, rank, 2)
    else:
        sampler = SOLIDERBatchSampler(upstream_sampler, args.seed, rank, 2, batch)
    dataset, study = augmentation(TrainImages(samples, cfg, rank, None), args.augmentation, prior)
    if study is not None and not main_recipe:
        study = MultiCameraAudit(cameras)
    workers = cfg.DATALOADER.NUM_WORKERS
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=workers,
                        pin_memory=True, persistent_workers=bool(workers and not main_recipe))
    model = nn.SyncBatchNorm.convert_sync_batchnorm(build_encoder(cfg, classes)).to(device)
    if len(model.official.base.blocks) != 12 or not all(p.requires_grad for p in model.official.base.parameters()):
        raise RuntimeError('The full ViT-B/16 encoder must be trainable')
    network = nn.parallel.DistributedDataParallel(model, device_ids=[rank], gradient_as_bucket_view=True)
    criterion, center = make_loss(cfg, classes)
    optimizer, _ = make_optimizer(cfg, network, center)
    scheduler = create_scheduler(cfg, optimizer)
    scaler = torch.amp.GradScaler('cuda', enabled=precision == 'fp16')
    variant = f'{args.dataset}_{args.augmentation}_{args.loss}_seed{args.seed}'
    out = args.out
    checkpoint_dir = out / 'checkpoints'
    epoch_dir = out / 'epochs'
    roster = [[Path(path).name, pid, camera, view] for path, pid, camera, view in samples]
    roster_hash = sha256(json.dumps(roster, separators=(',', ':')).encode()).hexdigest()
    recipe = dict(dataset=args.dataset, config=cfg.dump(), source_images=len(samples), source_identities=classes,
                  training_roster_sha256=roster_hash, pretrained_sha256=CHECKPOINT_SHA256, prior=prior,
                  seed=args.seed, augmentation=args.augmentation, loss=args.loss, global_batch=batch,
                  precision=precision, epochs=EPOCHS, official_test_used=False)
    if rank == 0:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        epoch_dir.mkdir(exist_ok=True)
        recipe_file = out / 'recipe.json'
        if recipe_file.exists() and json.loads(recipe_file.read_text(encoding='utf-8')) != recipe:
            raise ValueError('Refusing to mix different training recipes under one output')
        atomic_json(recipe_file, recipe)
    dist.barrier()
    checkpoints = sorted(checkpoint_dir.glob('epoch*.pt'))
    last = checkpoints[-1] if checkpoints else checkpoint_dir / 'last.pt'
    if args.smoke_steps and last.exists():
        raise ValueError('A smoke run must use a separate output directory')
    start = restore(last, model, optimizer, scheduler, scaler, recipe, variant, rank)
    audit = model_update_receipt(network, optimizer, out, rank)
    options = SimpleNamespace(smoke_steps=args.smoke_steps, target_steps=1 if args.loss != 'triplet' else None,
                              precision=precision, out=out, variant=variant)
    for epoch in range(start, 2 if args.smoke_steps else EPOCHS + 1):
        journal = _train_epoch(epoch, network, None, loader, sampler, criterion, optimizer, scaler, None,
                               options, device, rank, study=study)
        if journal['optimizer_steps'] <= 0 or not math.isfinite(journal['loss']):
            raise RuntimeError('Expected finite losses and accepted optimizer steps')
        if not main_recipe and journal['skipped_steps']:
            raise RuntimeError('An optimizer update was skipped during BF16 training')
        if audit:
            audit.remove()
            audit = None
        scheduler.step(epoch)
        if rank == 0:
            atomic_json(epoch_dir / f'{epoch:03}.json', journal)
            status(out, epoch=epoch, phase='smoke_complete' if args.smoke_steps else 'training', last=journal)
        if not args.smoke_steps and epoch % (15 if main_recipe else 5) == 0:
            rng = collect_rng()
            if rank == 0:
                name = f'epoch{epoch:03}.pt' if main_recipe or epoch == EPOCHS else 'last.pt'
                save_checkpoint(checkpoint_dir / name, dict(epoch=epoch, variant=variant, recipe=recipe,
                                model=model.state_dict(), optimizer=optimizer.state_dict(),
                                scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), rng=rng))
            dist.barrier()
    if rank == 0 and not args.smoke_steps:
        final = checkpoint_dir / 'epoch120.pt'
        rows = [json.loads((epoch_dir / f'{epoch:03}.json').read_text(encoding='utf-8'))
                for epoch in range(1, EPOCHS + 1)]
        atomic_json(out / 'complete.json',
                    dict(checkpoint=str(final), checkpoint_sha256=digest(final), completed_epochs=EPOCHS,
                         scheduled_updates=sum(row['steps'] for row in rows),
                         optimizer_updates=sum(row['optimizer_steps'] for row in rows),
                         train_identities=classes, official_test_used=False, variant=variant))
        status(out, phase='train_complete', epoch=EPOCHS, checkpoint=str(final))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=TRAINING_DATASETS, default='occluded_duke')
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--pretrained', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--augmentation', choices=AUGMENTATIONS, default='camera')
    parser.add_argument('--loss', choices=('joint', 'id', 'triplet'), default='joint')
    parser.add_argument('--batch', type=int)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--smoke-steps', type=int, default=0)
    args = parser.parse_args()
    if args.batch is not None and (args.batch < 16 or args.batch % 8):
        parser.error('Global batch must be a multiple of eight and at least sixteen')
    if args.smoke_steps < 0 or (args.workers is not None and args.workers < 0):
        parser.error('Workers and smoke steps must be nonnegative')
    if os.environ.get('WORLD_SIZE') != '2' or not torch.cuda.is_available():
        parser.error('Use torchrun with two visible CUDA GPUs and two ranks')
    rank = int(os.environ['LOCAL_RANK'])
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    args.out = args.out.expanduser().resolve()
    torch.set_num_threads(2 if args.dataset == 'occluded_duke' else 4)
    dist.init_process_group('nccl', device_id=device, timeout=timedelta(minutes=30))
    try:
        train(args, rank, device)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
