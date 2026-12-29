"""Q23 adds reciprocal co-witness evidence to the gallery outside the native C50."""

import torch
from torch.nn import functional as F


NEIGHBOR_DEPTH = 24
ENDPOINTS_PER_REFERENCE = 96
MAX_DELTA = .042
_PREPARE_BATCH = 192
_QUERY_BATCH = 48
_WITNESS_PRECISION = 1024


def _reciprocal_edges(gallery, neighbors):
    """Use rank and appearance at both sides of a gallery neighborhood edge."""
    count, depth = neighbors.shape
    rank_weight = 1. - torch.arange(depth, device=gallery.device) / depth
    edges = []
    for start in range(0, count, _PREPARE_BATCH):
        stop = min(start + _PREPARE_BATCH, count)
        local = neighbors[start:stop]
        source = torch.arange(start, stop, device=gallery.device)
        reverse = (neighbors[local].eq(source[:, None, None]) * rank_weight).amax(-1)
        cosine = (gallery[start:stop, None] * gallery[local]).sum(-1)
        appearance = ((cosine - .22) / .68).clamp(0., 1.)
        edges.append((rank_weight * reverse).sqrt() * appearance)
    return torch.cat(edges)


def _endpoint_atlas(neighbors, edges):
    """Compress many reciprocal shared witnesses into one gallery-pair record."""
    count, depth = neighbors.shape
    indices = torch.arange(count, device=neighbors.device)
    support_width = min(ENDPOINTS_PER_REFERENCE, count)
    incoming = torch.bincount(neighbors[:, :min(8, depth)].flatten(), minlength=count).float()
    hub_weight = ((depth * .40 + 1.) / (depth * .40 + 1. + incoming)).sqrt()
    mutual_degree = edges.sum(1)
    tables = []
    for start in range(0, count, _PREPARE_BATCH):
        stop = min(start + _PREPARE_BATCH, count)
        nearby = neighbors[start:stop]
        destination = neighbors[nearby].flatten(1)
        bridges = nearby[..., None].expand(-1, -1, depth).flatten(1)
        pair_weight = (edges[start:stop, :, None] * edges[nearby]).sqrt()
        witness = (pair_weight * hub_weight[nearby, None]).flatten(1)
        witness = witness.masked_fill(destination.eq(indices[start:stop, None]), 0.)
        # Exact fixed-point sums keep overlapping paths independent of atomic
        # addition order across CPU and CUDA.
        units = (witness * _WITNESS_PRECISION).round().long()
        units = units.masked_fill(units.lt(.10 * _WITNESS_PRECISION), 0)
        shape = (stop - start, count)
        total = units.new_zeros(shape).scatter_add_(1, destination, units)
        strongest = units.new_zeros(shape).scatter_reduce_(1, destination, units, reduce='amax')
        winner = units.eq(strongest.gather(1, destination)) & units.gt(0)
        marker = units.new_full(shape, count).scatter_reduce_(
            1, destination, bridges.masked_fill(~winner, count), reduce='amin')
        background = 1.15 + .09 * (mutual_degree[start:stop, None] * mutual_degree).sqrt()
        remainder = (total - strongest) / _WITNESS_PRECISION
        quality_without_best = .74 * -torch.expm1(-remainder / background)
        peak = strongest / _WITNESS_PRECISION
        quality = (.26 * peak + quality_without_best) * remainder.ge(.20) * peak.ge(.16)
        # Unique integer keys preserve gallery-index tie order before truncation.
        priority = (quality * (1 << 20)).round().long() * (count + 1) + count - indices
        selected_indices = priority.topk(support_width, dim=1).indices
        selected = quality.gather(1, selected_indices)
        ids = selected_indices.masked_fill(selected.eq(0.), count)
        ids, order = ids.sort(dim=1, stable=True)
        tables.append((ids, selected.gather(1, order),
                       quality_without_best.gather(1, selected_indices).gather(1, order),
                       marker.gather(1, selected_indices).gather(1, order)))
    return tuple(torch.cat([block[column] for block in tables]) for column in range(4))


@torch.inference_mode()
def prepare(gallery, table, gallery_cameras):
    """Build a frozen gallery atlas from the exact 24 nearest nonself neighbors."""
    count = len(gallery)
    if (gallery.ndim != 2 or count < 50 or gallery.dtype != torch.float32
            or not bool(torch.isfinite(gallery).all() & gallery.norm(dim=1).gt(0.).all())):
        raise ValueError('Q23 needs finite float32 gallery CLS vectors in roster order')
    neighbors = torch.as_tensor(table, device=gallery.device)
    camera = torch.as_tensor(gallery_cameras, device=gallery.device)
    if (neighbors.ndim != 2 or neighbors.shape[0] != count or neighbors.shape[1] < NEIGHBOR_DEPTH
            or neighbors.dtype != torch.long or camera.shape != (count,)
            or camera.dtype not in (torch.int32, torch.int64)):
        raise ValueError('Q23 needs the full 24-neighbor table and aligned gallery cameras')
    neighbors = neighbors[:, :NEIGHBOR_DEPTH].contiguous()
    rows = torch.arange(count, device=gallery.device)
    ordered = neighbors.sort(dim=1).values
    if bool((neighbors.lt(0) | neighbors.ge(count) | neighbors.eq(rows[:, None])).any()
            | ordered[:, 1:].eq(ordered[:, :-1]).any()):
        raise ValueError('Q23 gallery neighborhoods must contain unique valid nonself indices')
    edges = _reciprocal_edges(F.normalize(gallery, dim=1), neighbors)
    endpoint, quality, without_best, witness = _endpoint_atlas(neighbors, edges)
    return dict(endpoint=endpoint, quality=quality, without_best=without_best, witness=witness, cameras=camera,
                reference_pairs=torch.triu_indices(8, 8, offset=1, device=gallery.device))


def _camera_consensus(quality, without_best, witness, ref_cameras, reference_pairs):
    left, right = reference_pairs
    first = quality[:, left]
    second = quality[:, right]
    different_camera = ref_cameras[:, left].ne(ref_cameras[:, right])[..., None]
    same_witness = witness[:, left].eq(witness[:, right])
    paired = torch.minimum(first, second)
    after_deletion = torch.maximum(
        torch.minimum(without_best[:, left], second),
        torch.minimum(first, without_best[:, right]))
    redundant = same_witness & different_camera & paired.gt(0.)
    independent = torch.where(same_witness, after_deletion, paired) * different_camera
    return independent.amax(1), redundant.any(1)


def _score_block(full, direct, candidates, refs, context):
    count = full.shape[1]
    endpoint = context['endpoint'][refs]
    endpoint_bank = endpoint.flatten(1)
    lookup = torch.searchsorted(endpoint, endpoint_bank[:, None, :].expand(-1, 8, -1).contiguous())
    lookup = lookup.clamp_max(endpoint.shape[-1] - 1)
    observed = endpoint.gather(2, lookup).eq(endpoint_bank[:, None]) & endpoint_bank[:, None].lt(count)
    quality = context['quality'][refs].gather(2, lookup) * observed
    without_best = context['without_best'][refs].gather(2, lookup) * observed
    witness = context['witness'][refs].gather(2, lookup)
    span = (direct[:, :1] - direct[:, -1:]).clamp_min(.025)
    anchor = .55 + .45 * ((direct[:, :8] - direct[:, -1:]) / span).clamp(0., 1.)
    quality *= anchor[..., None]
    without_best *= anchor[..., None]
    consensus, overlap = _camera_consensus(
        quality, without_best, witness, context['cameras'][refs], context['reference_pairs'])
    destinations = endpoint_bank.clamp_max(count - 1)
    candidate_mask = torch.zeros_like(full, dtype=torch.bool).scatter_(1, candidates, True)
    eligible = endpoint_bank.lt(count) & ~candidate_mask.gather(1, destinations)
    raw = full.gather(1, destinations)
    eligible &= raw.gt(0.)
    distance = (direct[:, -1:] - raw).clamp_min(0.)
    # Smooth locality controls how much a gallery relay can help an outsider
    # with weak direct evidence. There is no rank cutoff below C50.
    locality = (1. + (distance / (.11 + .42 * span)).square()).reciprocal()
    strength = ((consensus - .10) / .62).clamp(0., 1.)
    cap = (.24 * span).clamp(.016, MAX_DELTA)
    safe = (direct[:, :1] - .0001 - raw).clamp_min(0.)
    improvement = torch.minimum(cap * strength * locality, safe) * eligible
    # Quantities smaller than one representable score increment are inactive.
    improvement *= (raw + improvement).ne(raw)
    delta = torch.zeros_like(full).scatter_reduce_(1, destinations, improvement, reduce='amax')
    shared = torch.zeros_like(candidate_mask, dtype=torch.uint8).scatter_reduce_(
        1, destinations, (overlap & eligible).to(torch.uint8), reduce='amax')
    active = delta.gt(0.)
    return delta, (active.any(1).sum(), active.sum(), shared.sum(), delta.sum(dtype=torch.float64))


@torch.inference_mode()
def apply_tail(graph, context):
    """Return an outsider-only QUP delta; all original graph tensors stay intact."""
    full = graph['full_global']
    direct = graph['global_scores']
    candidates = graph['candidate_indices']
    refs = graph['reference_indices']
    count = len(full)
    if (not count or full.shape != (count, len(context['cameras'])) or full.dtype != torch.float32
            or full.device != context['endpoint'].device or candidates.shape != (count, 50)
            or direct.shape != candidates.shape or refs.shape != (count, 8)
            or not torch.equal(refs, candidates[:, :8])
            or not torch.equal(direct, full.gather(1, candidates))):
        raise ValueError('Q23 requires the original post-A4 full scores and native C50/R8')
    output = torch.empty_like(full)
    totals = torch.zeros(4, dtype=torch.float64, device=full.device)
    for start in range(0, count, _QUERY_BATCH):
        stop = min(start + _QUERY_BATCH, count)
        rows = slice(start, stop)
        output[rows], measures = _score_block(full[rows], direct[rows], candidates[rows], refs[rows], context)
        totals += torch.stack(measures)
    queries, entries, overlap, mass = totals.tolist()
    return output, dict(q23_queries_with_tail_evidence=int(queries), q23_outsiders_changed=int(entries),
                        q23_outsiders_with_shared_witness_removed=int(overlap), q23_outsider_delta_mass=mass)
