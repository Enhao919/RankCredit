"""Calibrate each late candidate using its own camera-balanced reference set."""

import torch
from torch.nn import functional as F

from qup_tail_density import _raw_ceiling


MAX_DELTA = .30
WIDTH = 24


@torch.inference_mode()
def prepare(gallery, table, gallery_cameras):
    if table.shape != (len(gallery), WIDTH):
        raise ValueError('Each endpoint needs its actual twenty-four nearest gallery references')
    unit = F.normalize(gallery, dim=-1)
    owners = []
    for start in range(0, len(gallery), 1024):
        stop = min(start + 1024, len(gallery))
        indices = table[start:stop]
        local = (unit[start:stop, None] * unit[indices]).sum(-1).clamp(-1., 1.)
        local_camera = gallery_cameras[indices]
        same_group = local_camera[..., None].eq(local_camera[:, None, :])
        frequency = same_group.sum(-1).float()
        strongest = (local - local[:, -1:]).clamp_min(0.) + .02
        different_owner = local_camera.ne(gallery_cameras[start:stop, None])
        weights = strongest / frequency * (.65 + .35 * different_owner)
        independent = (~same_group).any(dim=(1, 2))
        owners.append((weights, independent))
    return table, torch.cat([part[0] for part in owners]), torch.cat([part[1] for part in owners])


@torch.inference_mode()
def apply_tail(graph, context):
    # ECN motivates querying a gallery neighborhood for distance evidence.
    # Here each endpoint's independently supported estimate is a signed
    # correction to its own direct score, with no revision to the original head.
    # https://openaccess.thecvf.com/content_cvpr_2018/html/Sarfraz_A_Pose-Sensitive_Embedding_CVPR_2018_paper.html
    table, weights, independent = context
    full, direct = graph['full_global'], graph['global_scores']
    c50, refs = graph['candidate_indices'], graph['reference_indices']
    masked = c50[..., None].eq(refs[:, None])
    native = graph['reference_weights'].masked_fill(masked, 0.)
    limit = _raw_ceiling(direct, native)
    in_head = torch.zeros_like(full, dtype=torch.bool).scatter_(1, c50, True)
    result = torch.zeros_like(full)
    for start in range(0, full.shape[1], 768):
        stop = min(start + 768, full.shape[1])
        local = full[:, table[start:stop]]
        direct_chunk = full[:, start:stop]
        difference = local - direct_chunk[..., None]
        trusted = weights[start:stop][None] * local.gt(0.)
        budget = trusted.sum(-1).clamp_min(1.e-8)
        direction = (trusted * difference).sum(-1) / budget
        spread = (trusted * (difference - direction[..., None]).abs()).sum(-1) / budget
        consistency = direction.abs() / (direction.abs() + spread + .025)
        available = (trusted.gt(0.).sum(-1) >= 6) & independent[start:stop]
        evidence = (direction.abs() - .50 * spread).clamp_min(0.) * direction.sign()
        delta = (.68 * consistency * evidence * available).clamp(-MAX_DELTA, MAX_DELTA)
        delta = torch.minimum(delta.clamp_min(0.), (limit - direct_chunk).clamp_min(0.)) + delta.clamp_max(0.)
        delta = torch.maximum(delta, -.45 * direct_chunk)
        eligible = ~in_head[:, start:stop] & direct_chunk.gt(0.)
        result[:, start:stop] = delta * eligible * (direct_chunk + delta).ne(direct_chunk)
    return result, {'q32_candidates_supported': int(result.gt(0).sum()),
                    'q32_candidates_discounted': int(result.lt(0).sum()),
                    'q32_supported_queries': int(result.ne(0).any(1).sum())}
