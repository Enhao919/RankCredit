"""Fuse rank evidence from independent R8 retrievals for whole-gallery QUP."""

import torch


MAX_DELTA = .22
WIDTH = 96


@torch.inference_mode()
def prepare(gallery, table, gallery_cameras):
    if table.shape != (len(gallery), min(WIDTH, len(gallery) - 1)):
        raise ValueError('Q26 needs the sorted full-gallery neighbor list of each reference')
    return {'gallery': gallery, 'neighbors': table, 'cameras': gallery_cameras}


@torch.inference_mode()
def apply_tail(graph, context):
    # ECN aggregates rank-neighborhood distance. Here actual R8 reference ranks
    # yield a query-specific bonus on outsiders with two nonredundant proposals.
    # https://openaccess.thecvf.com/content_cvpr_2018/papers/Sarfraz_A_Pose-Sensitive_Embedding_CVPR_2018_paper.pdf
    direct = graph['global_scores']
    full = graph['full_global']
    candidates, refs = graph['candidate_indices'], graph['reference_indices']
    unit = context['gallery']
    camera = context['cameras'][refs]
    table = context['neighbors'][refs]
    width = table.shape[-1]
    n = len(unit)
    prefix = torch.arange(1, width + 1, device=full.device, dtype=full.dtype)
    signal = (1. / (1. + prefix / 14.) - 1. / (1. + (width + 1.) / 14.)).clamp_min(0.)
    reference_quality = direct[:, :8] / direct[:, :1].clamp_min(1.e-8)
    edge = signal[None, None] * reference_quality[..., None]
    per_reference = full.new_zeros((len(full), 8, n)).scatter_(2, table, edge)
    appearance = torch.bmm(unit[refs], unit[refs].transpose(1, 2))
    pair_i, pair_j = torch.triu_indices(8, 8, offset=1, device=full.device)
    independent = camera[:, pair_i].ne(camera[:, pair_j]) | appearance[:, pair_i, pair_j].lt(.90)
    agreement = torch.zeros_like(full)
    for start in range(0, len(pair_i), 4):
        section = slice(start, start + 4)
        left, right = per_reference[:, pair_i[section]], per_reference[:, pair_j[section]]
        combined = torch.minimum(left, right) * independent[:, section, None]
        agreement = torch.maximum(agreement, combined.amax(1))
    outside = torch.ones_like(full, dtype=torch.bool).scatter_(1, candidates, False) & full.gt(0.)
    near = torch.exp(-(direct[:, -1:] - full).clamp_min(0.) / .16)
    desired = .30 * (agreement - .06).clamp_min(0.) * near
    # Remain below an upper candidate when B5.2 uses its minimum multiplier.
    self_edge = candidates[..., None].eq(refs[:, None])
    nonself = graph['reference_weights'].masked_fill(self_edge, 0.)
    lower_head = (direct + .4 * nonself.mean(-1)).amax(1, keepdim=True)
    headroom = (lower_head - .202 - full).clamp_min(0.)
    delta = torch.minimum(desired.clamp_max(MAX_DELTA), headroom) * outside
    delta *= (full + delta).ne(full)
    return delta, {'q26_queries_with_independent_rank_support': int(delta.gt(0).any(1).sum()),
                   'q26_candidates_with_independent_rank_support': int(delta.gt(0).sum())}
