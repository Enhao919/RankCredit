"""Q40 transfers calibrated B5.2 support from a Q21 shadow slate."""

import torch

import b13
import b52
from qup import prepare as prepare_graph
from qup_slate import apply_slate


MAX_DELTA = .65
HEAD_MARGIN = .002
_SCORE_FIELDS = ('full_global', 'global_scores', 'candidate_indices', 'reference_indices', 'reference_weights')


def prepare(gallery, table, gallery_cameras):
    """Prepare the same observable gallery context used by Q21 admissions."""
    return prepare_graph(gallery, table, gallery_cameras)


def _raw_ceiling(direct, primary_head):
    """Largest outsider raw score proven below the native head after B13."""
    upper = primary_head.amax(1, keepdim=True) - HEAD_MARGIN
    tail_cap = b13.B13_SETTINGS['tail_cap']
    low, high = upper - tail_cap, upper
    floor = direct[:, -1:]
    scale = 2. * (direct[:, :1] - floor).clamp_min(.025)
    # B13's path support is at most one. Its floor attenuation depends on
    # the proposed raw score, so solve the resulting monotone bound.
    for _ in range(14):
        middle = .5 * (low + high)
        attenuation = (-(floor - middle).clamp_min(0.) / scale).exp()
        safe = (middle + tail_cap * attenuation).le(upper)
        low, high = torch.where(safe, middle, low), torch.where(safe, high, middle)
    return low


@torch.inference_mode()
def apply_tail(graph, context, *, vote_context, vote_model, query_cameras, primary_head):
    """Score genuine Q21 entrants with frozen B5.2 and return only outsider deltas."""
    full, direct, original = (graph[key] for key in ('full_global', 'global_scores', 'candidate_indices'))
    cameras = torch.as_tensor(query_cameras, dtype=torch.long, device=full.device)
    if (primary_head.shape != direct.shape or primary_head.dtype != full.dtype or primary_head.device != full.device
            or not bool(primary_head.isfinite().all()) or cameras.shape != (len(full),) or vote_model.training):
        raise ValueError('Q40 needs the actual frozen B5.2 primary head and aligned query cameras')
    if (vote_context['gallery'].shape != context['gallery'].shape
            or vote_context['gallery'].device != full.device
            or not torch.equal(vote_context['cameras'], context['gallery_cameras'])):
        raise ValueError('Q40 admissions and B5.2 require the same ordered gallery and cameras')

    shadow, admission = apply_slate(graph, context)
    result = torch.zeros_like(full)
    stats = {**admission, 'q40_shadow_queries_scored': 0, 'q40_outsiders_changed': 0,
             'q40_queries_with_changes': 0, 'q40_outsiders_capped': 0, 'q40_crossed_raw_c50_floor': 0,
             'q40_calibrated_vote_mass': 0., 'q40_outsider_delta_mass': 0.}
    if shadow is graph:
        return result, stats

    proposed = shadow['candidate_indices']
    outside = ~proposed[..., None].eq(original[:, None, :]).any(-1)
    rows = outside.any(1).nonzero(as_tuple=True)[0]
    scoring = {key: shadow[key][rows] for key in _SCORE_FIELDS}
    shadow_head, _ = b52.score_b5(scoring, vote_context, vote_model, cameras[rows])
    indices, eligible = proposed[rows], outside[rows]
    raw = scoring['global_scores']

    # Raw affinity is already present at the endpoint. Transfer only the
    # learned vote contribution, with the native C50 and R8 left intact.
    extra = (shadow_head - raw).clamp_min(0.).masked_fill(~eligible | raw.le(0.), 0.)
    ceiling = _raw_ceiling(direct[rows], primary_head[rows])
    room = (ceiling - raw).clamp(0., MAX_DELTA)
    granted = extra.minimum(room)
    granted = granted.masked_fill((raw + granted).eq(raw), 0.)
    result[rows[:, None], indices] = granted

    active = granted.gt(0.)
    original_floor = direct[rows, -1:]
    stats.update(q40_shadow_queries_scored=len(rows), q40_outsiders_changed=int(active.sum()),
                 q40_queries_with_changes=int(active.any(1).sum()), q40_outsiders_capped=int(extra.gt(room).sum()),
                 q40_crossed_raw_c50_floor=int((active & raw.le(original_floor) & (raw + granted).gt(original_floor)).sum()),
                 q40_calibrated_vote_mass=float(extra.sum(dtype=torch.float64)),
                 q40_outsider_delta_mass=float(granted.sum(dtype=torch.float64)))
    return result, stats
