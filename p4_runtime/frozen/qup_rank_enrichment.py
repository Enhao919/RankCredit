"""Q43: gallery-rank enrichment and native QUP vote transport in ranks 11–50."""

import torch

from qup import CANDIDATES, REFERENCES, _inputs


WIDTH = 128
PROTECTED = 10
LAST = 50
_CONTROL_COUNT = 64
_DONORS = 3
_GALLERY_BATCH = 256
_QUERY_BATCH = 32


@torch.inference_mode()
def prepare(gallery, table, gallery_cameras):
    """Pin exact sparse gallery ranks and their reciprocal links."""
    count = len(gallery)
    depth = min(WIDTH, count - 1)
    neighbors = torch.as_tensor(table, device=gallery.device)
    camera = torch.as_tensor(gallery_cameras, device=gallery.device)
    if (gallery.ndim != 2 or gallery.dtype != torch.float32 or count < CANDIDATES
            or neighbors.shape != (count, depth) or neighbors.dtype != torch.long
            or camera.shape != (count,) or camera.dtype not in (torch.int32, torch.int64)):
        raise ValueError('Q43 needs exact width-128 gallery ranks, frozen CLS and camera metadata')
    row = torch.arange(count, device=gallery.device)
    ordered = neighbors.sort(dim=1).values
    if bool((neighbors.lt(0) | neighbors.ge(count) | neighbors.eq(row[:, None])).any()
            | ordered.diff(dim=1).eq(0).any()):
        raise ValueError('Q43 gallery ranks must be valid distinct nonself indices')
    cameras, camera_index = camera.unique(sorted=True, return_inverse=True)
    key = (row[:, None] * count + neighbors).flatten().sort().values
    mirrored = []
    for start in range(0, count, _GALLERY_BATCH):
        stop = min(start + _GALLERY_BATCH, count)
        reverse = neighbors[start:stop] * count + row[start:stop, None]
        place = torch.searchsorted(key, reverse).clamp_max(len(key) - 1)
        mirrored.append(key[place].eq(reverse))
    frequency = torch.bincount(neighbors.flatten(), minlength=count).float()
    idf = (1. + frequency / depth).rsqrt()
    rank = torch.arange(1, depth + 1, device=gallery.device, dtype=torch.float32)
    return dict(gallery=gallery, gallery_cameras=camera, camera_index=camera_index, camera_count=len(cameras),
                ranks=neighbors, mutual=torch.cat(mirrored), prominence=(1. + rank / 18.).reciprocal(),
                hub_weight=idf)


def _camera_query_ranks(full, refs, context):
    """Use the entire A4 ranking as a separate witness list for each camera."""
    supported = full.gt(0.).scatter(1, refs, False)
    order = full.masked_fill(~supported, -torch.inf).argsort(dim=1, descending=True, stable=True)
    cam_id = context['camera_index']
    ordered_cameras = cam_id[order]
    ordered_valid = supported.gather(1, order)
    ordered_rank = torch.zeros_like(order)
    population = []
    for camera in range(context['camera_count']):
        members = ordered_valid & ordered_cameras.eq(camera)
        ordered_rank = torch.where(members, members.long().cumsum(1), ordered_rank)
        population.append(members.sum(1))
    rank = torch.zeros_like(order).scatter_(1, order, ordered_rank)
    population = torch.stack(population, dim=1)
    quota = (population * .10).ceil().clamp(3, 32).long().minimum(population)
    probability = quota / population.clamp_min(1)
    return rank, quota, probability, order


def _enrichment(indices, query_rank, quota, probability, context):
    """Estimate camera-conditional rank enrichment, independently of R8 routes."""
    rows, width = indices.shape
    neighbors = context['ranks'][indices]
    camera = context['camera_index']
    member_camera = camera[neighbors]
    member_rank = query_rank.gather(1, neighbors.flatten(1)).reshape_as(neighbors)
    chance = probability.gather(1, member_camera.flatten(1)).reshape_as(member_rank)
    limit = quota.gather(1, member_camera.flatten(1)).reshape_as(member_rank)
    early = member_rank.gt(0) & member_rank.le(limit)
    off_camera = member_camera.ne(camera[indices, None])
    observed = member_rank.gt(0) & off_camera
    mutual = context['mutual'][indices]
    weight = context['prominence'] * context['hub_weight'][neighbors]
    weight = weight * observed * torch.where(mutual, 1., .24)
    tests = []
    for cam in range(context['camera_count']):
        panel = member_camera.eq(cam)
        local_weight = weight * panel
        variance = (local_weight.square() * chance * (1. - chance)).sum(-1)
        effect = (local_weight * (early.to(weight.dtype) - chance)).sum(-1)
        z_score = effect / (variance + .06).sqrt()
        physical = (early & mutual & observed & panel).sum(-1)
        enough = (observed & panel).sum(-1).ge(4)
        tests.append((z_score - .85).clamp(0., 6.) * enough * physical.ge(1))
    if len(tests) < 2:
        return weight.new_zeros((rows, width))
    # Use the weaker of the best two distinct camera tests. A highly active
    # camera or repeated common gallery endpoint cannot carry the route alone.
    return torch.stack(tests, dim=-1).topk(2, dim=-1).values[..., 1]


def _relative_context(full, direct, candidates, refs, context):
    query_rank, quota, null, order = _camera_query_ranks(full, refs, context)
    native = torch.zeros_like(full, dtype=torch.bool).scatter_(1, candidates, True)
    controls = order.masked_fill(native.gather(1, order), full.shape[1])
    control_order = controls.eq(full.shape[1]).to(torch.int8).argsort(dim=1, stable=True)
    extras = order.gather(1, control_order[:, :min(_CONTROL_COUNT, full.shape[1] - CANDIDATES)])
    selected = torch.cat((candidates, extras), dim=1)
    evidence = _enrichment(selected, query_rank, quota, null, context)
    clean = full.gather(1, selected)
    span = (direct[:, :1] - direct[:, -1:]).clamp_min(.025)
    tolerance = .014 + .18 * span
    distance = (direct[..., None] - clean[:, None]).abs()
    matched = (distance.le(2. * tolerance[..., None]) & clean[:, None].gt(0.)
               & selected[:, None].ne(candidates[..., None]))
    cam = context['camera_index']
    camera_match = cam[candidates, None].eq(cam[selected][:, None])
    weights = (-distance / tolerance[..., None]).exp() * matched * torch.where(camera_match, 1., .5)
    past = (weights * evidence[:, None]).sum(-1) / weights.sum(-1).clamp_min(1.e-6)
    score = (evidence[:, :CANDIDATES] - past) * matched.sum(-1).ge(3)
    return evidence[:, :CANDIDATES], score


def _proposal(full, direct, candidates, native, affinity, baseline, evidence, support):
    order = baseline.argsort(dim=1, descending=True, stable=True)
    inverse = torch.empty_like(order).scatter_(
        1, order, torch.arange(full.shape[1], device=full.device).expand_as(order))
    rank = inverse.gather(1, candidates)
    previous = baseline.gather(1, candidates)
    within = rank.ge(PROTECTED) & rank.lt(LAST)
    position_gap = rank[..., None] - rank[:, None]
    score_gap = previous[:, None] - previous[..., None]
    contextual_gap = support[..., None] - support[:, None]
    direct_gap = (direct[..., None] - direct[:, None]).abs()
    span = (direct[:, :1] - direct[:, -1:]).clamp_min(.025)
    valid = (within[..., None] & within[:, None] & position_gap.gt(0) & position_gap.le(15)
             & score_gap.le(.095) & contextual_gap.gt(.45) & evidence[..., None].gt(.35)
             & direct_gap.le(.018 + .22 * span[..., None]))
    preference = ((affinity[:, :, None, :] - affinity[:, None, :, :] + .045) / .080).clamp(.15, 1.)
    pair_valid = native[..., None, :].gt(0.) & native[:, None].gt(0.)
    capacity = .31 * native[:, None] * preference * pair_valid
    head = baseline.gather(1, order[:, PROTECTED-1:PROTECTED])
    bottom = baseline.gather(1, order[:, LAST:LAST+1])
    donor_room = (.84 * (previous - bottom).clamp_min(0.))[:, None]
    capacity *= (donor_room / capacity.mean(-1).clamp_min(1.e-7)).clamp_max(1.)[..., None]
    available = capacity.mean(-1)
    reachable = (1.55 * available + .012) >= score_gap
    quality = (contextual_gap / 2.).clamp(0., 1.) * (1. - score_gap / .12).clamp(0., 1.)
    quality = quality.masked_fill(~valid | ~reachable | available.le(.003), 0.)
    high, donors = quality.sort(dim=-1, descending=True, stable=True)
    high, donors = high[..., :_DONORS], donors[..., :_DONORS]
    total_rank = high.sum(-1)
    recipient = total_rank.argmax(1)
    row = torch.arange(len(full), device=full.device)
    selected_donors = donors[row, recipient]
    amounts = capacity[row[:, None], recipient[:, None], selected_donors]
    amounts = amounts * high[row, recipient].gt(0.)[..., None]
    head_room = (.88 * (head[:, 0] - previous[row, recipient] - .001).clamp_min(0.))
    incoming = amounts.sum(1).mean(-1)
    amounts *= (head_room / incoming.clamp_min(1.e-7)).clamp_max(1.)[:, None, None]
    return order, rank, recipient, selected_donors, amounts


def _trial(graph, native, rows, recipient, donors, amounts):
    count = len(graph['full_global'])
    trial = {key: value[rows] if torch.is_tensor(value) and value.ndim and len(value) == count else value
             for key, value in graph.items()}
    votes = native[rows].clone()
    row = torch.arange(len(rows), device=rows.device)
    before = votes[row[:, None], donors]
    after = (before - amounts).clamp_min(0.)
    votes[row[:, None], donors] = after
    votes[row, recipient] += (before - after).sum(1)
    prior = native[rows].sum(dim=1, dtype=torch.float64)
    if not bool(torch.allclose(votes.sum(dim=1, dtype=torch.float64), prior, atol=4.e-7, rtol=5.e-8)):
        raise RuntimeError('Q43 changed the available vote budget of a reference')
    trial['reference_weights'] = votes
    trial['base_scores'] = trial['global_scores'] + votes.mean(-1)
    return trial


@torch.inference_mode()
def apply_votes(graph, context, *, baseline_scores, scorer, protect_full_bands=True):
    """Route the actual votes only if frozen scoring confirms a protected rank gain."""
    direct, c50, refs, _, native, affinity, _ = _inputs(graph, context)
    full = graph['full_global']
    baseline = torch.as_tensor(baseline_scores, device=full.device)
    if baseline.shape != full.shape or baseline.dtype != full.dtype or not bool(baseline.isfinite().all()):
        raise ValueError('Q43 needs the complete frozen B5.2/B13.6 scores in gallery order')
    summary = dict(q43_queries_with_two_camera_context=0, q43_proposed_queries=0, q43_trials_scored=0,
                   q43_first_rejected=0, q43_prefix_rejected=0, q43_suffix_rejected=0, q43_no_rise_rejected=0,
                   q43_exchanges=0, q43_donors_accepted=0, q43_rank_positions_gained=0,
                   q43_native_mass_transferred=0.)
    output = native.clone()
    if full.shape[1] <= LAST:
        return output, summary
    for start in range(0, len(full), _QUERY_BATCH):
        block = slice(start, min(start + _QUERY_BATCH, len(full)))
        evidence, support = _relative_context(full[block], direct[block], c50[block], refs[block], context)
        order, rank, recipient, donors, amounts = _proposal(
            full[block], direct[block], c50[block], native[block], affinity[block], baseline[block], evidence, support)
        local = amounts.sum(dim=(1, 2)).gt(.016).nonzero(as_tuple=True)[0]
        summary['q43_queries_with_two_camera_context'] += int(evidence.gt(0.).any(1).sum())
        summary['q43_proposed_queries'] += len(local)
        if not len(local):
            continue
        rows = local + start
        selected = recipient[local]
        used_donors = donors[local]
        mass = amounts[local]
        trial = _trial(graph, native, rows, selected, used_donors, mass)
        scores = torch.as_tensor(scorer(trial, rows), device=full.device)
        if scores.shape != (len(rows), full.shape[1]) or scores.dtype != full.dtype or not bool(scores.isfinite().all()):
            raise ValueError('Q43 frozen scorer callback must return finite full-gallery float32 scores')
        after = scores.argsort(dim=1, descending=True, stable=True)
        before = order[local]
        same_head = before[:, :PROTECTED].eq(after[:, :PROTECTED]).all(1)
        same_tail = before[:, LAST:].eq(after[:, LAST:]).all(1)
        same_first = before[:, 0].eq(after[:, 0])
        target = c50[rows].gather(1, selected[:, None])
        old_rank = rank[local].gather(1, selected[:, None])[:, 0]
        new_rank = after.eq(target).to(torch.int8).argmax(1)
        gain = old_rank - new_rank
        protected = same_head & same_tail if protect_full_bands else same_first
        safe = protected & gain.gt(0)
        output[rows[safe]] = trial['reference_weights'][safe]
        summary['q43_trials_scored'] += len(rows)
        summary['q43_first_rejected'] += int((~same_first).sum())
        summary['q43_prefix_rejected'] += int((~same_head).sum())
        summary['q43_suffix_rejected'] += int((~same_tail).sum())
        summary['q43_no_rise_rejected'] += int(gain.le(0).sum())
        summary['q43_exchanges'] += int(safe.sum())
        summary['q43_donors_accepted'] += int(mass[safe].sum(-1).gt(0.).sum())
        summary['q43_rank_positions_gained'] += int(gain[safe].sum())
        summary['q43_native_mass_transferred'] += float(mass[safe].sum(dtype=torch.float64))
    return output, summary
