"""Q28 contrasts normalized neighborhood distributions outside C50."""

import torch
from torch.nn import functional as F

from qup_tail_density import _raw_ceiling


NEIGHBOR_DEPTH = 32
ANCHORS = 32
MAX_DELTA = .042
RANK_BUCKET = 64
_PREPARE_BATCH = 384
_QUERY_BATCH = 48
_GALLERY_BATCH = 1536
_MASS_PRECISION = 1 << 21


@torch.inference_mode()
def prepare(gallery, table, gallery_cameras):
    """Encode one normalized sparse neighbor distribution per physical gallery row."""
    count = len(gallery)
    if (gallery.ndim != 2 or count < 50 or gallery.dtype != torch.float32
            or not bool(torch.isfinite(gallery).all() & gallery.norm(dim=1).gt(0.).all())):
        raise ValueError('Q28 requires finite float32 gallery features in roster order')
    neighbors = torch.as_tensor(table, device=gallery.device)
    cameras = torch.as_tensor(gallery_cameras, device=gallery.device)
    if (neighbors.ndim != 2 or neighbors.shape[0] != count or neighbors.shape[1] < NEIGHBOR_DEPTH
            or neighbors.dtype != torch.long or cameras.shape != (count,)
            or cameras.dtype not in (torch.int32, torch.int64)):
        raise ValueError('Q28 needs the exact width-32 gallery neighborhoods and camera metadata')
    neighbors = neighbors[:, :NEIGHBOR_DEPTH]
    sorted_neighbors, order = neighbors.sort(dim=1, stable=True)
    sources = torch.arange(count, device=gallery.device)
    if bool((neighbors.lt(0) | neighbors.ge(count) | neighbors.eq(sources[:, None])).any()
            | sorted_neighbors.diff(dim=1).eq(0).any()):
        raise ValueError('Q28 requires unique valid nonself neighborhood indices')
    unit = F.normalize(gallery, dim=1)
    rank = torch.arange(1, NEIGHBOR_DEPTH + 1, device=unit.device, dtype=unit.dtype).rsqrt()
    frequency = torch.bincount(neighbors.flatten(), minlength=count).to(unit.dtype)
    distinctiveness = (1. + frequency / NEIGHBOR_DEPTH).rsqrt()
    probability = []
    for start in range(0, count, _PREPARE_BATCH):
        stop = min(start + _PREPARE_BATCH, count)
        members = neighbors[start:stop]
        cosine = (unit[start:stop, None] * unit[members]).sum(dim=2).clamp(-1., 1.)
        relative = ((cosine - cosine.amax(dim=1, keepdim=True)) / .16).exp()
        weights = relative * rank * distinctiveness[members]
        normalized = weights / weights.sum(dim=1, keepdim=True)
        probability.append(normalized.gather(1, order[start:stop]))
    distribution = torch.cat(probability)
    return dict(neighbors=sorted_neighbors, probability=distribution, root_probability=distribution.sqrt(), cameras=cameras)


def _query_neighborhood(direct, candidates, context):
    anchors = candidates[:, :ANCHORS]
    span = (direct[:, :1] - direct[:, -1:]).clamp_min(.025)
    strength = ((direct[:, :ANCHORS] - direct[:, :1]) / (.45 * span)).exp()
    anchor_camera = context['cameras'][anchors]
    same_camera = anchor_camera[:, :, None].eq(anchor_camera[:, None]).sum(dim=2)
    strength *= same_camera.to(direct.dtype).rsqrt()
    strength /= strength.sum(dim=1, keepdim=True)
    neighbors = context['neighbors'][anchors].flatten(1)
    probability = (strength[..., None] * context['probability'][anchors]).flatten(1)
    units = (probability * _MASS_PRECISION).round().long()
    # Integer accumulation is insensitive to CUDA's order of overlapping writes.
    pooled = units.new_zeros((len(anchors), len(context['cameras']))).scatter_add_(1, neighbors, units)
    distribution = pooled.to(direct.dtype) / pooled.sum(dim=1, keepdim=True).clamp_min(1)
    return distribution.sqrt()


def _overlap(root_query, context):
    """Bhattacharyya affinity on shared gallery neighbors, equal to 1 - Hellinger^2."""
    block_scores = []
    for start in range(0, root_query.shape[1], _GALLERY_BATCH):
        stop = min(start + _GALLERY_BATCH, root_query.shape[1])
        observed = root_query[:, context['neighbors'][start:stop]]
        block_scores.append((observed * context['root_probability'][start:stop]).sum(dim=2))
    return torch.cat(block_scores, dim=1).clamp(0., 1.)


def _rank_center(full, outside, overlap):
    order = full.masked_fill(~outside, -torch.inf).argsort(dim=1, descending=True, stable=True)
    pad = (-full.shape[1]) % RANK_BUCKET
    ranked = F.pad(overlap.gather(1, order), (0, pad)).reshape(len(full), -1, RANK_BUCKET)
    valid = F.pad(outside.gather(1, order), (0, pad)).reshape(ranked.shape)
    count = valid.sum(dim=2, keepdim=True)
    average = ranked.masked_fill(~valid, 0.).sum(dim=2, keepdim=True) / count.clamp_min(1)
    centered = ranked - average
    deviation = (centered.square().masked_fill(~valid, 0.).sum(dim=2, keepdim=True) / count.clamp_min(1)).sqrt()
    reliability = ((.60 * average + .40 * deviation) / .12).clamp(0., 1.)
    evidence = (centered / (.065 + .60 * deviation)).tanh() * reliability
    # An empty or minor remainder does not provide a reliable peer baseline.
    evidence = evidence.masked_fill(~valid | count.lt(6), 0.)
    return torch.zeros_like(full).scatter_(1, order, evidence.flatten(1)[:, :full.shape[1]])


def _block(full, direct, candidates, refs, votes, context):
    outside = torch.ones_like(full, dtype=torch.bool).scatter_(1, candidates, False) & full.gt(0.)
    overlap = _overlap(_query_neighborhood(direct, candidates, context), context)
    context_signal = _rank_center(full, outside, overlap)
    span = (direct[:, :1] - direct[:, -1:]).clamp_min(.025)
    distance = (direct[:, -1:] - full).clamp_min(0.)
    locality = (1. + (distance / (.10 + .55 * span)).square()).reciprocal()
    proposed = MAX_DELTA * context_signal * locality
    # The unchanged C50 supplies a lower bound on the B5.2 leader. Capping raw
    # outsider boosts below the worst B13 endpoint bound also protects it when
    # B13.6 keeps the winner of that upstream ordering.
    nonself = candidates[..., None].ne(refs[:, None])
    ceiling = _raw_ceiling(direct, votes.masked_fill(~nonself, 0.))
    boost = torch.minimum(proposed.clamp_min(0.), (ceiling - full).clamp_min(0.))
    penalty = torch.maximum(.70 * proposed.clamp_max(0.), -.20 * full)
    delta = (boost + penalty).masked_fill(~outside, 0.)
    delta = delta.masked_fill((full + delta).eq(full), 0.)
    expanded = delta.gt(0.)
    reduced = delta.lt(0.)
    stats = torch.stack(((expanded | reduced).any(dim=1).sum(), expanded.sum(), reduced.sum(),
                         (expanded & boost.lt(proposed)).sum(), delta.sum(dtype=torch.float64)))
    return delta, stats


@torch.inference_mode()
def apply_tail(graph, context):
    """Return signed score amendments for outside-gallery rows only."""
    # Zhong et al. compare neighbor encodings with Jaccard distance (CVPR 2017).
    # https://openaccess.thecvf.com/content_cvpr_2017/html/Zhong_Re-Ranking_Person_Re-Identification_CVPR_2017_paper.html
    # A mixture of wider A4 anchors is compared with each outsider's complete
    # width-32 context. Subtracting the near-rank peer baseline can suppress
    # weak contextual matches as well as boost unusually good ones.
    full, direct, candidates, refs, votes = (graph[key] for key in
                                            ('full_global', 'global_scores', 'candidate_indices',
                                             'reference_indices', 'reference_weights'))
    count = len(full)
    if (not count or full.shape != (count, len(context['cameras'])) or full.dtype != torch.float32
            or full.device != context['neighbors'].device or candidates.shape != (count, 50)
            or refs.shape != (count, 8) or direct.shape != candidates.shape or votes.shape != (count, 50, 8)
            or not torch.equal(candidates[:, :8], refs) or not torch.equal(direct, full.gather(1, candidates))):
        raise ValueError('Q28 requires the native post-A4 full gallery scores and C50/R8')
    output = torch.empty_like(full)
    totals = torch.zeros(5, dtype=torch.float64, device=full.device)
    for start in range(0, count, _QUERY_BATCH):
        selection = slice(start, min(start + _QUERY_BATCH, count))
        output[selection], measured = _block(full[selection], direct[selection], candidates[selection],
                                             refs[selection], votes[selection], context)
        totals += measured
    queries, boosted, discounted, clipped, mass = totals.tolist()
    return output, dict(q28_queries_changed=int(queries), q28_outsiders_boosted=int(boosted),
                        q28_outsiders_discounted=int(discounted), q28_positive_clipped=int(clipped),
                        q28_signed_delta_mass=mass)
