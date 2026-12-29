"""Q37: complete verified same-camera appearance groups from trusted QUP seeds."""

import torch
from torch.nn import functional as F

from qup_tail_density import _raw_ceiling


NEIGHBOR_DEPTH = 24
MAX_DELTA = .36
_GALLERY_BATCH = 512
_QUERY_BATCH = 48
_SAME_CAMERA_DEPTH = 4
_SEED_COUNT = 16
_MAX_OUTSIDERS = 12
_COUNTS = (
    'certified_cross_camera_seeds', 'seeds_with_verified_group_members',
    'outsiders_reached', 'outsiders_blocked_by_incumbent', 'outsiders_changed',
    'crossed_original_c50_direct_floor', 'active_queries', 'delta_mass',
)


def _gallery_links(descriptors, table, camera):
    """Keep reciprocal same-camera neighbors with a short distance at both ends."""
    count = len(table)
    same_camera = camera[table].eq(camera[:, None])
    camera_rank = same_camera.long().cumsum(1)
    distances = []
    for lo in range(0, count, _GALLERY_BATCH):
        hi = min(lo + _GALLERY_BATCH, count)
        local = descriptors[table[lo:hi]]
        distances.append(.5 * (descriptors[lo:hi, None] - local).square().sum(-1))
    distance = torch.cat(distances)
    # Lower ranks estimate local background without using the closest
    # crops themselves to set the neighborhood scale.
    radius = distance[:, 14:23].median(1).values.clamp_min(1.e-5)
    opposite_radius = radius[table]
    relative = distance / torch.minimum(radius[:, None], opposite_radius)
    close = same_camera & camera_rank.le(_SAME_CAMERA_DEPTH) & distance.le(.070) & relative.lt(.57)
    quality = (.62 + .38 * (1. - relative / .57).clamp(0., 1.)) * close
    mirrored = []
    for lo in range(0, count, _GALLERY_BATCH):
        hi = min(lo + _GALLERY_BATCH, count)
        neighbor = table[lo:hi]
        source = torch.arange(lo, hi, device=table.device)
        where = table[neighbor].eq(source[:, None, None])
        reverse = (quality[neighbor] * where).amax(-1)
        mirrored.append(torch.minimum(quality[lo:hi], reverse))
    return torch.cat(mirrored)


@torch.inference_mode()
def prepare(gallery, table, gallery_cameras):
    """Build the frozen gallery appearance groups without IDs or timestamps."""
    count = len(gallery)
    if (gallery.ndim != 2 or count < 50 or gallery.dtype != torch.float32
            or not bool(torch.isfinite(gallery).all() & gallery.norm(dim=1).gt(0.).all())):
        raise ValueError('Q37 requires finite float32 gallery CLS vectors in roster order')
    table = torch.as_tensor(table, device=gallery.device)
    camera = torch.as_tensor(gallery_cameras, device=gallery.device)
    if (table.ndim != 2 or table.shape[0] != count or table.shape[1] < NEIGHBOR_DEPTH
            or table.dtype != torch.long or camera.shape != (count,)
            or camera.dtype not in (torch.int32, torch.int64)):
        raise ValueError('Q37 requires the exact 24 nearest neighbors and gallery-camera metadata')
    neighbors = table[:, :NEIGHBOR_DEPTH].contiguous()
    rows = torch.arange(count, device=gallery.device)
    ordered = neighbors.sort(1).values
    if bool((neighbors.lt(0) | neighbors.ge(count) | neighbors.eq(rows[:, None])).any()
            | ordered[:, 1:].eq(ordered[:, :-1]).any()):
        raise ValueError('Q37 gallery neighborhoods must contain unique valid nonself indices')
    quality = _gallery_links(F.normalize(gallery, dim=1), neighbors, camera)
    return dict(neighbors=neighbors, quality=quality, cameras=camera,
                pairs=torch.triu_indices(8, 8, offset=1, device=gallery.device))


def _source_support(direct, candidates, refs, votes, context):
    """Certify relative voting strength from two independent, off-camera anchors."""
    nonself = candidates[..., None].ne(refs[:, None])
    native = votes.masked_fill(~nonself, 0.)
    relative = native / direct[:, None, :8].clamp_min(1.e-7)
    # Every reference has one physical self that is excluded from the
    # other 49 native affinities defining its candidate background.
    ordered = relative.masked_fill(~nonself, torch.inf).sort(dim=1).values
    high, peak = ordered[:, 33], ordered[:, 42]
    contrast = ((relative - high[:, None]) / (peak - high).clamp_min(.008)[:, None]).clamp(0., 1.)
    cam = context['cameras']
    ref_camera = cam[refs]
    cross = cam[candidates, None].ne(ref_camera[:, None])
    source = contrast * nonself * cross
    left, right = context['pairs']
    independent = ref_camera[:, left].ne(ref_camera[:, right])
    pairs = torch.minimum(source[:, :, left], source[:, :, right]) * independent[:, None]
    strength = pairs.amax(-1)

    # The transfer source must already be useful under native QUP. Equal
    # head scores follow the original physical gallery-index ordering.
    seed_score = direct + native.mean(-1)
    by_index = candidates.argsort(dim=1, stable=True)
    high_qup = seed_score.gather(1, by_index).argsort(dim=1, descending=True, stable=True)
    picked = by_index.gather(1, high_qup[:, :_SEED_COUNT])
    certified = torch.zeros_like(direct, dtype=torch.bool).scatter_(1, picked, True) & strength.gt(.22)
    return native, torch.where(certified, strength, 0.)


def _apply_block(full, direct, c50, refs, votes, context):
    native, seed_support = _source_support(direct, c50, refs, votes, context)
    endpoints = context['neighbors'][c50]
    group_quality = context['quality'][c50]
    destination = endpoints.flatten(1)
    outside = torch.ones_like(full, dtype=torch.bool).scatter_(1, c50, False) & full.gt(0.)
    # Copy at most one source's real native vote budget. Each
    # exterior item may receive only the strongest verified source; multiple
    # nearly identical sources cannot accumulate their copies.
    raw_delta = full.gather(1, destination).reshape_as(group_quality)
    proximity_loss = (direct[..., None] - raw_delta).clamp_min(0.)
    span = (direct[:, :1] - direct[:, -1:]).clamp_min(.025)
    locality = (1. + (proximity_loss / (.19 + .55 * span[..., None])).square()).reciprocal()
    confidence = (.40 + .60 * seed_support).masked_fill(seed_support.eq(0.), 0.)
    transferable = 1.12 * native.mean(-1) * confidence
    signal = (transferable[..., None] * group_quality * locality).clamp_max(MAX_DELTA)
    proposals = torch.zeros_like(full).scatter_reduce_(
        1, destination, signal.flatten(1), reduce='amax').masked_fill(~outside, 0.)
    reserve = (_raw_ceiling(direct, native) - full).clamp_min(0.)
    delta = proposals.minimum(reserve)
    delta *= (full + delta).ne(full)
    indices = torch.arange(full.shape[1], device=full.device)
    priority = (delta * (1 << 22)).round().long() * (full.shape[1] + 1) + full.shape[1] - indices
    chosen = priority.topk(min(_MAX_OUTSIDERS, full.shape[1]), dim=1).indices
    delta = torch.zeros_like(delta).scatter_(1, chosen, delta.gather(1, chosen))
    moved = delta.gt(0.)
    reached = proposals.gt(0.)
    counts = torch.stack((seed_support.gt(0.).sum(),
                          (seed_support.gt(0.) & group_quality.gt(0.).any(-1)).sum(),
                          reached.sum(), (reached & reserve.eq(0.)).sum(), moved.sum(),
                          (moved & full.le(direct[:, -1:]) & (full + delta).gt(direct[:, -1:])).sum(),
                          moved.any(1).sum(), delta.sum(dtype=torch.float64)))
    return delta, counts


@torch.inference_mode()
def apply_tail(graph, context):
    """Return a nonnegative tail-only delta with the original C50/R8 frozen."""
    full, direct, c50, refs, votes = (graph[key] for key in (
        'full_global','global_scores','candidate_indices','reference_indices','reference_weights'))
    count = len(full)
    if (not count or full.shape != (count, len(context['cameras'])) or full.dtype != torch.float32
            or full.device != context['neighbors'].device or c50.shape != (count, 50)
            or direct.shape != c50.shape or refs.shape != (count, 8) or votes.shape != (count, 50, 8)
            or not torch.equal(refs, c50[:, :8]) or not torch.equal(direct, full.gather(1, c50))):
        raise ValueError('Q37 requires unchanged A4 affinities and native C50/R8 votes')
    output = torch.empty_like(full)
    total = torch.zeros(len(_COUNTS), dtype=torch.float64, device=full.device)
    for start in range(0, count, _QUERY_BATCH):
        block = slice(start, min(start + _QUERY_BATCH, count))
        output[block], counts = _apply_block(full[block], direct[block], c50[block], refs[block], votes[block], context)
        total += counts
    return output, {f'q37_{key}': float(value) if key=='delta_mass' else int(value)
                    for key,value in zip(_COUNTS, total.tolist(), strict=True)}
