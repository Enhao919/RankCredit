"""Use frozen mirror-view evidence to verify actual clean QUP references."""

import torch

from qup import REFERENCES, _inputs


def _relative(value):
    peers = value[:, REFERENCES:]
    low, center, high = peers.quantile(value.new_tensor([.25, .50, .75]), dim=1).unbind(0)
    return (value - center[:, None]) / (high - low).clamp_min(.035)[:, None]


@torch.inference_mode()
def apply_votes(graph, context):
    # Auxiliary views are encoded by the same frozen backbone but are used
    # only to measure whether a clean reference edge survives image mirroring.
    # A4 scores, candidate slots and the clean reference representations remain.
    direct, candidates, refs, _, native, affinity, valid = _inputs(graph, context)
    mirror = context['gallery_mirror']
    query = context['query_mirror']
    features = mirror[candidates]
    reflected = (3. - 2. * torch.bmm(features, features[:, :REFERENCES].transpose(1, 2)).clamp(-1., 1.)).reciprocal()
    query_peer = torch.bmm(features, query[..., None]).squeeze(-1)
    query_advantage = _relative(query_peer)[:, :REFERENCES].clamp(0., 1.5) / 1.5
    signed = (_relative(reflected) - _relative(affinity)).clamp(-1.6, 1.6)
    clean_supported = _relative(affinity).gt(-.2)
    reference_reliability = (direct[:, :REFERENCES] / direct[:, :1]).clamp(0., 1.)
    strength = query_advantage[:, None] * reference_reliability[:, None] * clean_supported * valid
    candidate_weight = .14 * (signed / 1.6) * strength
    supported = strength.gt(0)
    total = (native * supported).sum(dim=(1, 2), keepdim=True).clamp_min(1.e-8)
    shift = (native * candidate_weight).sum(dim=(1, 2), keepdim=True) / total
    centered = (candidate_weight - shift * supported).clamp(-.14, .14)
    revised = native * (1. + centered)
    return revised, {'q39_votes_confirmed': int((valid & centered.gt(0.)).sum()),
                     'q39_votes_not_confirmed': int((valid & centered.lt(0.)).sum()),
                     'q39_auxiliary_queries_supported': int(strength.flatten(1).gt(0.).any(1).sum())}
