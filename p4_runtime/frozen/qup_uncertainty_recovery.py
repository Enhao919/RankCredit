"""Density-adaptive competition between the native QUP vote edges.

The identity-level unicity assumption motivates competition between evidence
for conflicting hypotheses. In Q10R each endpoint has its own neighborhood
scale, and each reference allocates only the support already in its native
column. See Cao et al., Context-aided unicity matching for person
re-identification (doi:10.1016/j.jvcir.2024.104077), and Zelnik-Manor and
Perona, Self-Tuning Spectral Clustering, for local distance scaling.
"""

import torch

from qup import REFERENCES, _inputs


QUERY_TILE = 96
EPSILON = 32 * torch.finfo(torch.float32).eps
COMPETITION_STRENGTH = .40


def _query_credibility(direct):
    background = direct.median(1, keepdim=True).values
    strong = direct[:, :REFERENCES].mean(1, keepdim=True)
    return ((direct - background) / (strong - background).clamp_min(EPSILON)).clamp(0., 1.)


def _reference_strength(affinity, nonself):
    # Exclude self edges from the reference's background and upper scale.
    # Including its peak lets two unusual edges compete even when the rest of
    # its real votes are flat. A completely flat reference has no claim.
    ordered = affinity.masked_fill(~nonself, torch.inf).sort(1).values
    supported = (nonself.sum(1, keepdim=True) - 1).clamp_min(0)
    median = ordered.gather(1, supported // 2)
    upper = ordered.gather(1, 4 * supported // 5)
    peak = ordered.gather(1, supported)
    spread = ((peak - median) + 2. * (upper - median)) / 3.
    excess = (affinity - median).clamp_min(0.)
    meaningful = spread.gt(EPSILON * peak.clamp_min(EPSILON))
    relative = excess / spread.clamp_min(EPSILON * peak.clamp_min(EPSILON))
    return relative.clamp_max(1.) * (nonself & meaningful)


def _mutual_conflict(candidate_cls):
    squared_distance = (2. - 2. * (candidate_cls @ candidate_cls.transpose(1, 2))).clamp(0., 4.)
    diagonal = torch.eye(candidate_cls.size(1), dtype=torch.bool, device=candidate_cls.device)
    ordered = squared_distance.masked_fill(diagonal, torch.inf).sort(-1).values
    local = ordered[..., REFERENCES - 1, None]
    wider = ordered[..., 34, None]
    scale = wider - local
    separation = ((squared_distance - local) / scale.clamp_min(EPSILON)).clamp(0., 1.)
    separation = separation * scale.gt(EPSILON)
    # A pair competes only when it is separated under both neighborhoods.
    return torch.minimum(separation, separation.transpose(1, 2)).masked_fill(diagonal, 0.)


@torch.inference_mode()
def apply_votes(graph, context):
    """Return native-shaped nonself weights and actual competition activity."""
    direct, candidates, _, _, native, affinity, nonself = _inputs(graph, context)
    strength = _reference_strength(affinity, nonself) * _query_credibility(direct)[..., None]
    revised = torch.empty_like(native)
    for lo in range(0, len(direct), QUERY_TILE):
        hi = lo + QUERY_TILE
        conflict = _mutual_conflict(context['gallery'][candidates[lo:hi]])
        evidence = strength[lo:hi]
        competition = (conflict[..., None] * evidence[:, None]).amax(2)
        share = competition / (competition + evidence).clamp_min(EPSILON)
        overlap = torch.minimum(evidence, competition)
        discount = COMPETITION_STRENGTH * share * overlap
        revised[lo:hi] = native[lo:hi] * (1. - discount)

    # Taking the strongest incompatible claim prevents several near copies
    # of one rival from stacking their penalties on a reference.
    changed = revised.lt(native)
    return revised, dict(q10r_disputed_edges=int(changed.sum()),
                         q10r_disputed_reference_slots=int(changed.any(1).sum()),
                         q10r_queries_with_competition=int(changed.any(dim=(1, 2)).sum()),
                         q10r_retracted_vote_mass=float((native - revised).sum(dtype=torch.float64)))
