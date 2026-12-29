"""Distributed classification and metric losses and checkpoint handling."""

import json
import random

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather
from torch.nn import functional as F


def atomic_json(path, value):
    temporary = path.with_suffix('.json.part')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def status(path, **record):
    atomic_json(path / 'status.json', record)
    print(json.dumps(record, allow_nan=False), flush=True)


def save_checkpoint(path, value):
    temporary = path.with_suffix('.pt.part')
    torch.save(value, temporary)
    temporary.replace(path)


def restore(path, model, optimizer, scheduler, scaler, recipe, variant, rank):
    if not path.is_file():
        return 1
    packet = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    if packet['variant'] != variant or packet['recipe'] != recipe:
        raise ValueError('Checkpoint belongs to a different ablation recipe')
    model.load_state_dict(packet['model'], strict=True)
    optimizer.load_state_dict(packet['optimizer'])
    scheduler.load_state_dict(packet['scheduler'])
    scaler.load_state_dict(packet['scaler'])
    torch.set_rng_state(packet['rng'][rank]['torch'])
    torch.cuda.set_rng_state(packet['rng'][rank]['cuda'])
    random.setstate(packet['rng'][rank]['python'])
    numpy_rng = packet['rng'][rank]['numpy']
    np.random.set_state((numpy_rng[0], numpy_rng[1].numpy().astype(np.uint32), *numpy_rng[2:]))
    return packet['epoch'] + 1


def collect_rng():
    numpy_rng = np.random.get_state()
    state = {
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state(),
        'python': random.getstate(),
        'numpy': (numpy_rng[0], torch.from_numpy(numpy_rng[1].astype(np.int64)), *numpy_rng[2:]),
    }
    gathered = [None, None]
    dist.all_gather_object(gathered, state)
    return gathered


def official_losses(batch, network, use_parts, loss_function, device):
    images, targets, labels, confidence = (value.to(device, non_blocking=True) for value in batch)
    outputs = network(images)
    scores, features = outputs['logits'], outputs['global']
    joined = torch.cat((scores, features), dim=-1)
    combined = torch.cat(all_gather(joined), dim=0)
    global_targets = [torch.empty_like(targets), torch.empty_like(targets)]
    dist.all_gather(global_targets, targets)
    global_scores, global_features = combined.split((scores.shape[1], features.shape[1]), dim=-1)
    identity_losses = loss_function(global_scores, global_features, torch.cat(global_targets), None)
    part_loss = torch.zeros((), device=device)
    if use_parts:
        label_loss = F.cross_entropy(outputs['parsing'].float(), labels, ignore_index=255, reduction='none')
        weights = confidence.float() * (labels != 255)
        mass = weights.sum().detach()
        dist.all_reduce(mass)
        part_loss = 2 * (label_loss * weights).sum() / mass.clamp_min(1e-6)
    loss = identity_losses + .5 * part_loss
    accuracy = scores.argmax(1).eq(targets).float().mean()
    return loss, accuracy, part_loss
