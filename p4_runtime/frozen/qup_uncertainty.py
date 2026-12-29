"""Bounded, label-free adjustments to the native C50/R8 evidence.

Q08 takes inspiration from Uncertainty Guided Query Expansion (UGQE), using
exact reference deletion to calculate sensitivity of the current head leader.
Q09 uses query-dependent support like Query Based Adaptive Re-Ranking for
Person Re-Identification, with a continuous effective R8 instead of a new list.
Q10 uses the evidence competition motivation of Context-aided unicity matching
for person re-identification, with soft conflicts along individual vote edges.
Q12 uses camera metadata as in CA-Jaccard to distinguish separate observations,
with corroborated votes inside the existing reference allocation.
"""

import torch

from qup import REFERENCES, _inputs


METHODS = ('q08', 'q09', 'q10', 'q12')
EPSILON = 1.e-8
COMPETITION_TILE = 96


def _native_span(direct):
    return (direct.amax(1) - direct.amin(1)).clamp_min(.025)


def _q08(direct, native):
    # Retain the native R8 denominator during the intervention. Renormalizing
    # the surviving seven would also perturb their evidence in each scenario.
    scores = direct + native.sum(-1) / REFERENCES
    leader = scores.argmax(1, keepdim=True)
    rows = torch.arange(scores.size(1), device=scores.device)
    is_leader = rows[None].eq(leader)
    trailing = scores.masked_fill(is_leader, -torch.inf).amax(1)
    margin = scores.gather(1, leader).squeeze(1) - trailing

    intervened = scores[..., None] - native / REFERENCES
    after = intervened.gather(1, leader[..., None].expand(-1, -1, REFERENCES)).squeeze(1)
    rival = intervened.masked_fill(is_leader[..., None], -torch.inf).amax(1)
    worst_margin = (after - rival).amin(1)
    flips = intervened.argmax(1).ne(leader)
    span = _native_span(direct)
    fragile = ((.08 * span - worst_margin) / (.12 * span)).clamp(0., 1.)
    lost = ((margin - worst_margin).clamp_min(0.) / (.15 * span)).clamp_max(1.)
    risk = .65 * flips.float().mean(1) + .35 * fragile * lost
    revised = native * (1. - .28 * risk[:, None, None])
    return revised, dict(q08_queries_with_leader_flip=int(flips.any(1).sum()),
                         q08_flipping_interventions=int(flips.sum()),
                         q08_risk_sum=float(risk.sum()))


def _effective_slots(votes):
    by_reference = votes.sum(1)
    return by_reference.sum(1).square() / by_reference.square().sum(1).clamp_min(EPSILON)


def _q09(direct, native, affinity):
    # Neither band contains the references, so their comparative support
    # contains no self edges. The bands come from the fixed A4 order.
    high = affinity[:, REFERENCES:20].mean(1)
    background = affinity[:, -18:].mean(1)
    direct_reliability = direct[:, :REFERENCES] / direct[:, :REFERENCES].amax(1, keepdim=True)
    contrast = (high - background).clamp_min(0.) * direct_reliability
    best = contrast.amax(1, keepdim=True)
    relative = contrast / best.clamp_min(EPSILON)
    weak = ((.58 - relative) / .58).clamp(0., 1.)
    identifiable = ((best - .018) / .052).clamp(0., 1.)
    discount = .36 * identifiable * weak

    # Give up at most 25% of the query's native support, even when a few
    # strongly discriminative references supply little absolute vote mass.
    mass = native.sum(dim=(1, 2), keepdim=True)
    loss = (native * discount[:, None]).sum(dim=(1, 2), keepdim=True)
    discount = discount[:, None] * (.25 * mass / loss.clamp_min(EPSILON)).clamp_max(1.)
    revised = native * (1. - discount)
    return revised, dict(q09_discriminative_queries=int(identifiable.gt(0.).sum()),
                         q09_discounted_reference_slots=int(discount.gt(0.).sum()),
                         q09_effective_slots_before_sum=float(_effective_slots(native).sum()),
                         q09_effective_slots_after_sum=float(_effective_slots(revised).sum()))


def _q10(direct, candidates, native, affinity, gallery):
    # A reference can continue voting for any number of visually compatible
    # candidates. Charge a conflict only when a plausible, dissimilar rival
    # also receives strong evidence from the same reference.
    floor = direct.amin(1, keepdim=True)
    plausibility = ((direct - floor) / _native_span(direct)[:, None]).clamp(0., 1.)
    background = affinity[:, -18:].mean(1, keepdim=True)
    excess = (affinity - background - .025).clamp_min(0.)
    relative = excess / excess.amax(1, keepdim=True).clamp_min(EPSILON)
    strength = ((relative - .62) / .38).clamp(0., 1.) * (excess / .14).clamp_max(1.)
    evidence = strength * plausibility[..., None]
    discount = torch.zeros_like(native)
    for lo in range(0, len(direct), COMPETITION_TILE):
        hi = lo + COMPETITION_TILE
        cls = gallery[candidates[lo:hi]]
        cosine = cls @ cls.transpose(1, 2)
        conflict = ((.58 - cosine) / .38).clamp(0., 1.)
        current = evidence[lo:hi]
        rival = (conflict[..., None] * current[:, None]).amax(2)
        disputed = torch.minimum(current, rival)
        discount[lo:hi] = .28 * disputed * (1. - .60 * current)
    revised = native * (1. - discount)
    return revised, dict(q10_disputed_edges=int(discount.gt(0.).sum()),
                         q10_disputed_reference_slots=int(discount.gt(0.).any(1).sum()),
                         q10_discount_sum=float(discount.sum()))


def _q12(candidates, refs, native, affinity, nonself, gallery, cameras):
    if cameras is None:
        raise ValueError('Q12 needs gallery camera metadata aligned to the frozen gallery roster')
    ref_cameras = cameras[refs]
    target_cameras = cameras[candidates]
    distinct_references = ref_cameras[:, :, None].ne(ref_cameras[:, None, :])
    available = nonself & target_cameras[..., None].ne(ref_cameras[:, None])

    ref_cls = gallery[refs]
    cosine = ref_cls @ ref_cls.transpose(1, 2)
    similar = ((cosine - .40) / .40).clamp(0., 1.)
    compatible = similar * distinct_references * cosine.lt(.999)

    # Use a conservative midpoint of the observed nonself affinity distribution.
    # Missing self edges cannot enter either the baseline or the actual pair.
    background = affinity.masked_fill(~nonself, torch.inf).sort(dim=-1).values
    middle = (nonself.sum(-1, keepdim=True) // 2).clamp_max(REFERENCES - 1)
    median = background.gather(-1, middle)
    strength = ((affinity - median - .02) / .20).clamp(0., 1.) * available
    pair = torch.minimum(strength[..., None], strength[..., None, :])
    corroboration = (pair * compatible[:, None]).amax(-1)

    # Center against the actual native vote mass of this query. This frees
    # uncorroborated mass for verified pairs without changing the total.
    mass = native.sum(dim=(1, 2), keepdim=True, dtype=torch.float64)
    average = (native * corroboration).sum(dim=(1, 2), keepdim=True, dtype=torch.float64)
    average = (average / mass.clamp_min(EPSILON)).to(native.dtype)
    revised = native * (1. + .22 * (corroboration - average))
    return revised, dict(q12_cross_camera_corroborated_edges=int(corroboration.gt(0.).sum()),
                         q12_corroborated_candidates=int(corroboration.gt(0.).any(-1).sum()),
                         q12_corroboration_sum=float(corroboration.sum()))


@torch.inference_mode()
def apply_votes(method, graph, context):
    """Return revised native-shaped votes and diagnostics for one QUP method."""
    direct, candidates, refs, _, native, affinity, nonself = _inputs(graph, context)
    if method == 'q08':
        return _q08(direct, native)
    if method == 'q09':
        return _q09(direct, native, affinity)
    if method == 'q10':
        return _q10(direct, candidates, native, affinity, context['gallery'])
    if method == 'q12':
        return _q12(candidates, refs, native, affinity, nonself, context['gallery'],
                    context.get('gallery_cameras'))
    raise ValueError(f'Unknown uncertainty or reference-competition QUP method: {method}')
