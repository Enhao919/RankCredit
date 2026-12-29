"""Q25: density-adjusted two-view QUP evidence for full-gallery outsiders."""

import torch
from torch.nn import functional as F


MAX_DELTA = .28
MAX_OUTSIDERS = 32
_DENSITY_NEIGHBORS = 8
_QUERY_BATCH = 32
# Bound from the frozen B5.2 multiplier; B13's tail residual is at most .20
# times its original distance attenuation. B13.6 preserves its input's leader.
_B52_MIN_VOTE_MULTIPLIER = .40
_B13_TAIL_MAX = .20
_HEAD_MARGIN = .002


@torch.inference_mode()
def prepare(gallery, table, gallery_cameras):
    """Estimate endpoint crowding from gallery-only local cosine neighborhoods."""
    size = len(gallery)
    if (gallery.ndim != 2 or size < 50 or gallery.dtype != torch.float32
            or not bool(torch.isfinite(gallery).all() & gallery.norm(dim=1).gt(0.).all())):
        raise ValueError('Q25 requires finite float32 gallery CLS rows in roster order')
    table = torch.as_tensor(table, device=gallery.device)
    cameras = torch.as_tensor(gallery_cameras, device=gallery.device)
    if (table.ndim != 2 or table.shape[0] != size or table.shape[1] < _DENSITY_NEIGHBORS
            or table.dtype != torch.long or cameras.shape != (size,)
            or cameras.dtype not in (torch.int32, torch.int64)):
        raise ValueError('Q25 requires eight exact nonself neighbors and camera metadata')
    local = table[:, :_DENSITY_NEIGHBORS]
    positions = torch.arange(size, device=gallery.device)
    ordered = local.sort(dim=1).values
    if bool((local.lt(0) | local.ge(size) | local.eq(positions[:, None])).any()
            | ordered[:, 1:].eq(ordered[:, :-1]).any()):
        raise ValueError('Q25 gallery neighborhoods must contain unique valid nonself indices')
    unit = F.normalize(gallery, dim=1)
    density = []
    for start in range(0, size, 1024):
        stop = min(start + 1024, size)
        cosine = (unit[start:stop, None] * unit[local[start:stop]]).sum(-1)
        density.append(cosine.sort(dim=1).values[:, 1:7].mean(1))
    return dict(gallery=unit, density=torch.cat(density), cameras=cameras,
                gallery_center=unit.mean(0), pairs=torch.triu_indices(8, 8, offset=1, device=unit.device))


def _raw_ceiling(direct, native_votes):
    """Keep every boosted outsider below the original C50 leader after frozen B13."""
    head = (direct + _B52_MIN_VOTE_MULTIPLIER * native_votes.sum(-1) / 8).amax(1, keepdim=True)
    # Other head entries may share this raw upper bound. A small score gap
    # avoids dependence on gallery-index tie order for the preserved leader.
    upper = head - _HEAD_MARGIN
    lower = upper - _B13_TAIL_MAX
    floor = direct[:, -1:]
    scale = 2. * (direct[:, :1] - floor).clamp_min(.025)
    for _ in range(14):
        mid = .5 * (lower + upper)
        worst_tail = _B13_TAIL_MAX * (-(floor - mid).clamp_min(0.) / scale).exp()
        safe = mid + worst_tail <= head - _HEAD_MARGIN
        lower, upper = torch.where(safe, mid, lower), torch.where(safe, upper, mid)
    return lower


def _evidence(full, direct, refs, eligible, context):
    gallery = context['gallery']
    dictionary = gallery[refs]
    span = (direct[:, :1] - direct[:, -1:]).clamp_min(.025)
    anchor = .55 + .45 * ((direct[:, :8] - direct[:, -1:]) / span).clamp(0., 1.)
    cosine = (dictionary.flatten(0, 1) @ gallery.T).reshape(len(full), 8, -1).clamp(-1., 1.)
    query_cosine = ((3. - full.clamp_min(.2).reciprocal()) * .5).clamp(-1., 1.)
    valid = full.gt(0.)
    mean_query = (query_cosine * valid).sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)
    ref_query = query_cosine.gather(1, refs)
    ref_population = (dictionary @ context['gallery_center']).unsqueeze(-1)
    # Expected affinity from generic gallery appearance and the component
    # explained by the current query's A4 scores.
    expected = ref_population + .65 * ref_query[..., None] * (query_cosine - mean_query)[:, None]
    ref_density = context['density'][refs]
    endpoint_density = context['density']
    local = .5 * (ref_density[..., None] + endpoint_density)
    background = .72 * local + .28 * expected
    excess = ((cosine - background - .025) / .23).clamp(0., 1.)
    plausible = cosine >= torch.maximum(local - .07, cosine.new_full((), .43))
    ref_camera = context['cameras'][refs]
    cross_camera = ref_camera[..., None].ne(context['cameras'])
    evidence = excess * plausible * anchor[..., None] * torch.where(cross_camera, 1., .80)

    left, right = context['pairs']
    camera_pair = ref_camera[:, left].ne(ref_camera[:, right])
    ref_cosine = (dictionary[:, left] * dictionary[:, right]).sum(-1)
    ordinary_overlap = .5 * (ref_density[:, left] + ref_density[:, right])
    compatible = ref_cosine.ge((ordinary_overlap - .18).clamp_min(.35))
    nonduplicate = ref_cosine.lt(.965)
    independent = compatible & nonduplicate & camera_pair
    joint = torch.minimum(evidence[:, left], evidence[:, right]) * independent[..., None]
    consensus = joint.amax(1) * eligible
    return consensus


def _score_block(full, direct, c50, refs, votes, context):
    count = full.shape[1]
    outside = torch.ones_like(full, dtype=torch.bool).scatter_(1, c50, False)
    eligible = outside & full.gt(0.)
    consensus = _evidence(full, direct, refs, eligible, context)
    native = votes.masked_fill(c50[..., None].eq(refs[:, None]), 0.)
    ceiling = _raw_ceiling(direct, native)
    reserve = (ceiling - full).clamp_min(0.)
    span = (direct[:, :1] - direct[:, -1:]).clamp_min(.025)
    distance = (direct[:, -1:] - full).clamp_min(0.)
    locality = (1. + (distance / (.20 + .55 * span)).square()).reciprocal()
    strength = ((consensus - .23) / .62).clamp(0., 1.)
    proposed = MAX_DELTA * strength * locality
    delta = torch.minimum(proposed, reserve).masked_fill(~eligible, 0.)
    delta *= (full + delta).ne(full)
    # Evaluate all gallery rows before restricting the number of amendments.
    # Quantized ties resolve by the native physical gallery order.
    indices = torch.arange(count, device=full.device)
    priority = (delta * (1 << 21)).round().long() * (count + 1) + count - indices
    selected = priority.topk(min(MAX_OUTSIDERS, count), dim=-1).indices
    delta = torch.zeros_like(delta).scatter_(1, selected, delta.gather(1, selected))
    active = delta.gt(0.)
    origin = direct[:, -1:]
    promoted = active & full.le(origin) & (full + delta).gt(origin)
    return delta, torch.stack((active.any(1).sum(), active.sum(), promoted.sum(),
                               (active & proposed.gt(reserve)).sum(), delta.sum(dtype=torch.float64)))


@torch.inference_mode()
def apply_tail(graph, context):
    """Return only bounded nonnegative outsider deltas, leaving the input intact."""
    full, direct, c50, refs, votes = (graph[key] for key in
                                    ('full_global', 'global_scores', 'candidate_indices',
                                     'reference_indices', 'reference_weights'))
    count = len(full)
    if (not count or full.shape != (count, len(context['gallery'])) or full.dtype != torch.float32
            or full.device != context['gallery'].device or c50.shape != (count, 50)
            or direct.shape != c50.shape or refs.shape != (count, 8) or votes.shape != (count, 50, 8)
            or not torch.equal(refs, c50[:, :8]) or not torch.equal(direct, full.gather(1, c50))):
        raise ValueError('Q25 needs the unmodified post-A4 graph with its native C50/R8 votes')
    output = torch.empty_like(full)
    totals = torch.zeros(5, dtype=torch.float64, device=full.device)
    for start in range(0, count, _QUERY_BATCH):
        stop = min(start + _QUERY_BATCH, count)
        rows = slice(start, stop)
        block, quantities = _score_block(full[rows], direct[rows], c50[rows], refs[rows], votes[rows], context)
        output[rows] = block
        totals += quantities
    queries, entries, promoted, clipped, mass = totals.tolist()
    return output, dict(q25_queries_with_tail_evidence=int(queries), q25_outsiders_changed=int(entries),
                        q25_crossed_original_c50_direct_floor=int(promoted), q25_head_cap_active=int(clipped),
                        q25_outsider_delta_mass=mass)
