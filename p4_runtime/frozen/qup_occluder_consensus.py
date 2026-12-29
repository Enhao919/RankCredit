"""Q41: verify clean QUP votes by complementary query-occlusion preferences."""

import torch
from torch.nn import functional as F

from qup import CANDIDATES, REFERENCES, _inputs


MAX_BOOST = .16
MAX_DISCOUNT = .21
_QUERY_BATCH = 64
_COUNTS = (
    'queries_without_paired_views', 'queries_with_informative_views',
    'references_visible_in_both_views', 'edges_with_comparable_peers',
    'edges_with_repeated_support', 'edges_with_repeated_conflict',
    'edges_with_opposed_view_preferences', 'neutral_nonself_edges',
    'edges_strengthened', 'edges_discounted',
)


def _views(context, gallery, count):
    upper, lower = context.get('query_upper'), context.get('query_lower')
    if upper is None or lower is None:
        return None
    shape = (count, gallery.shape[1])
    for data in (upper, lower):
        if (data.shape != shape or not data.is_floating_point() or data.device != gallery.device
                or not bool(torch.isfinite(data).all())):
            raise ValueError('Q41 requires paired finite query-only perturbations in the frozen CLS space')
    return torch.stack((upper.float(), lower.float()), dim=1)


def _paired_preferences(relative, cosine):
    """Return independent direction agreement for each ordered candidate pair."""
    difference = relative.unsqueeze(-1) - relative.unsqueeze(-2)
    absolute = cosine.unsqueeze(-1) - cosine.unsqueeze(-2)
    supportive = ((difference - .12) / .80).clamp(0., 1.) * absolute.gt(.003)
    opposed = (((-difference) - .12) / .80).clamp(0., 1.) * absolute.lt(-.003)
    agree = supportive.amin(1)
    conflict = opposed.amin(1)
    mixed = (supportive.gt(0.).any(1) & opposed.gt(0.).any(1))
    return agree, conflict, mixed


def _score_block(direct, candidates, affinity, native, features, views):
    descriptors = features[candidates]
    norms = views.norm(dim=-1)
    unit = F.normalize(views, dim=-1)
    cosine = torch.bmm(unit, descriptors.transpose(1, 2)).clamp(-1., 1.)
    ordered = cosine[:, :, REFERENCES:].sort(dim=-1).values
    mid = ordered[:, :, 20:22].mean(-1)
    spread = ordered[:, :, 31] - ordered[:, :, 10]
    nonredundant = .5 * (unit[:, 0] - unit[:, 1]).square().sum(-1) > .00015
    has_pair = norms.gt(1.e-6).all(1)
    informative = has_pair & nonredundant & spread.gt(.006).all(1)
    relative = (cosine - mid[..., None]) / spread.clamp_min(.025)[..., None]
    # If either perturbation cannot distinguish the reference from ordinary
    # alternatives, the experiment does not supply a contradiction for it.
    reference_above_background = relative[:, :, :REFERENCES].amin(1)
    reference_confidence = ((reference_above_background + .10) / 1.05).clamp(0., 1.)
    reference_confidence *= informative[:, None]
    agree, conflict, mixed = _paired_preferences(relative, cosine)

    span = (direct[:, :1] - direct[:, -1:]).clamp_min(.025)
    match_scale = .010 + .16 * span
    difference = (direct[..., None] - direct[:, None, :]).abs()
    positions = torch.arange(CANDIDATES, device=direct.device)
    peers = difference.le(1.8 * match_scale[..., None]) & positions[:, None].ne(positions)
    match = (-difference / match_scale[..., None]).exp() * peers
    # An R8 edge can be confirmed or challenged only on comparisons where
    # that reference actually supplies preferential support to the candidate.
    distribution = affinity[:, REFERENCES:].sort(dim=1).values
    reference_scale = (distribution[:, 31] - distribution[:, 10]).clamp_min(.025)
    reference_preference = (affinity[:, :, None, :] - affinity[:, None, :, :]) / reference_scale[:, None, None]
    preference = ((reference_preference - .14) / .82).clamp(0., 1.)
    valid = native.gt(0.)
    observed = valid[:, :, None] & valid[:, None, :]
    comparisons = match[..., None] * preference * observed * reference_confidence[:, None, None]
    weight = comparisons.sum(2)
    confirmed = (comparisons * agree[..., None]).sum(2) / (1.30 + weight)
    contradicted = (comparisons * conflict[..., None]).sum(2) / (1.30 + weight)
    # Oppositely directed opinions on different peers can cancel. Comparisons
    # with one ambiguous or contrary view contribute no support in either direction.
    positive = (confirmed - .72 * contradicted - .025).clamp(0., 1.)
    negative = (contradicted - .72 * confirmed - .025).clamp(0., 1.)
    shift = MAX_BOOST * positive - MAX_DISCOUNT * negative
    revised = native * (1. + shift)
    changed = revised.ne(native)
    counts = torch.stack(((~has_pair).sum(), informative.sum(), reference_confidence.gt(0.).sum(),
                          weight.gt(0.).sum(), confirmed.gt(.025).sum(), contradicted.gt(.025).sum(),
                          (comparisons.gt(0.) & mixed[..., None]).any(2).sum(),
                          (valid & ~changed).sum(), (revised > native).sum(), (revised < native).sum()))
    return revised, counts


@torch.inference_mode()
def apply_votes(graph, context):
    """Return B×50×8 native-shaped nonself weights without replacing any features."""
    direct, candidates, _, _, native, affinity, _ = _inputs(graph, context)
    gallery = context['gallery']
    views = _views(context, gallery, len(direct))
    if views is None:
        values = [len(direct), 0, 0, 0, 0, 0, 0, int(native.gt(0.).sum()), 0, 0]
        return native, dict(zip((f'q41_{name}' for name in _COUNTS), values, strict=True))

    output = torch.empty_like(native)
    total = torch.zeros(len(_COUNTS), dtype=torch.long, device=direct.device)
    for start in range(0, len(direct), _QUERY_BATCH):
        block = slice(start, min(start + _QUERY_BATCH, len(direct)))
        output[block], counts = _score_block(direct[block], candidates[block], affinity[block], native[block],
                                             gallery, views[block])
        total += counts
    return output, dict(zip((f'q41_{name}' for name in _COUNTS), total.tolist(), strict=True))
