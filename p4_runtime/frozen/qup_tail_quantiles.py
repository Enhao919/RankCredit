"""Transfer whole-gallery QUP context order on the original score scale."""

import torch

from qup_tail_condition import prepare
from qup_tail_density import _raw_ceiling


MAX_DELTA = .30


@torch.inference_mode()
def apply_tail(graph, context):
    # Graph re-ranking can change the scale seen by the fixed B13 scorer.
    # Rank supported outsiders by their query-neighborhood consensus, then
    # assign the native A4 tail quantiles to that order before applying caps.
    # https://openaccess.thecvf.com/content_cvpr_2017/html/Zhong_Re-Ranking_Person_Re-Identification_CVPR_2017_paper.html
    table, weight, cross_camera = context
    full, direct = graph['full_global'], graph['global_scores']
    candidates, refs = graph['candidate_indices'], graph['reference_indices']
    n = full.shape[1]
    normal = torch.zeros_like(full)
    for start in range(0, n, 768):
        stop = min(start + 768, n)
        values = full[:, table[start:stop]]
        visible = values.gt(0.)
        strong = weight[start:stop][None] * visible
        confidence = strong.sum(-1)
        mean = (strong * values).sum(-1) / confidence.clamp_min(1.e-8)
        median_residual = (values - mean[..., None]).abs().masked_fill(~visible, 0.)
        dispersion = (median_residual * strong).sum(-1) / confidence.clamp_min(1.e-8)
        residual = mean - full[:, start:stop]
        blend = (.65 * (residual.abs() / (residual.abs() + dispersion + .02))).clamp(0., .65)
        trusted = cross_camera[start:stop] & visible.sum(-1).ge(7)
        normal[:, start:stop] = full[:, start:stop] + residual * blend * trusted
    original_head = torch.zeros_like(full, dtype=torch.bool).scatter_(1, candidates, True)
    outsider = full.gt(0.) & ~original_head
    original_order = full.masked_fill(~outsider, -torch.inf).argsort(dim=1, descending=True, stable=True)
    original_rank = original_order.argsort(1)
    # The contextual comparison operates in the part of the gallery where
    # there is query evidence. Deep gallery positions retain original affinities.
    eligible = outsider & original_rank.lt(768)
    tail_values = full.masked_fill(~eligible, -torch.inf).sort(dim=1, descending=True, stable=True).values
    new_order = normal.masked_fill(~eligible, -torch.inf).argsort(dim=1, descending=True, stable=True)
    new_rank = new_order.argsort(1)
    mapped = tail_values.gather(1, new_rank)
    delta = torch.where(eligible, mapped - full, 0.).clamp(-MAX_DELTA, MAX_DELTA)
    native = graph['reference_weights'].masked_fill(candidates[..., None].eq(refs[:, None]), 0.)
    ceiling = (_raw_ceiling(direct, native) - full).clamp_min(0.)
    delta = torch.minimum(delta.clamp_min(0.), ceiling) + delta.clamp_max(0.)
    delta = torch.maximum(delta, -.60 * full).masked_fill(~eligible, 0.)
    delta *= (full + delta).ne(full)
    return delta, {'q38_promoted_by_context_order': int(delta.gt(0.).sum()),
                   'q38_demoted_by_context_order': int(delta.lt(0.).sum()),
                   'q38_queries_reordered': int(delta.ne(0.).any(1).sum())}
