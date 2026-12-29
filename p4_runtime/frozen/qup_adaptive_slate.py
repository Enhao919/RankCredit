"""Q30 admits candidates that add independently witnessed stripe coverage."""

import torch
from torch.nn import functional as F

from qup_slate import C50, MAX_REPLACEMENTS, OUTSIDE_POOL, PRESERVE, R8


STRIPES = 6
QUERY_BATCH = 48
EDITED_KEYS = ('candidate_indices', 'global_scores', 'reference_weights', 'base_scores')


def _regional_agreement(query_parts, gallery_parts, checked, anchors):
    query_candidate, query_anchor, candidate_anchor = [], [], []
    for strip in range(STRIPES):
        available = gallery_parts[:, strip]
        candidate = F.normalize(available[checked].float(), dim=-1)
        anchor = F.normalize(available[anchors].float(), dim=-1)
        query = F.normalize(query_parts[:, strip].float(), dim=-1).unsqueeze(2)
        query_candidate.append(torch.bmm(candidate, query).squeeze(2))
        query_anchor.append(torch.bmm(anchor, query).squeeze(2))
        candidate_anchor.append(torch.bmm(candidate, anchor.transpose(1, 2)))
    observed = torch.minimum(torch.stack(query_candidate, dim=-1)[:, :, None],
                             torch.stack(query_anchor, dim=-1)[:, None])
    return observed, torch.stack(candidate_anchor, dim=-1)


def _witnesses(affinity, checked, anchors, direct, qvis, context):
    gallery_visibility = context['gallery_visibility']
    anchor_vis = gallery_visibility[anchors][:, None]
    target_vis = gallery_visibility[checked][:, :, None]
    joint = torch.minimum(anchor_vis, target_vis)
    common = torch.minimum(qvis[:, None, None], joint)
    missing = (.70 - qvis).clamp_min(0.) / .70
    complement = joint * (missing[:, None, None] > 0.)
    seen_reliable = common.sum(dim=-1).ge(.65)
    regional = context.get('gallery_parts') is not None and context.get('query_parts') is not None
    if regional:
        agreement, bridge = _regional_agreement(context['query_parts'], context['gallery_parts'], checked, anchors)
        measured = (common * agreement).sum(dim=-1) / common.sum(dim=-1).clamp_min(1.e-12)
        seen_reliable &= measured.ge(.40)
        complement *= ((bridge - .30) / .45).clamp(0., 1.)

    radius = context['radius']
    camera = context['gallery_cameras']
    floor = (torch.maximum(radius[anchors][:, None], radius[checked][..., None]) - .075).clamp_min(.43)
    excess = ((affinity - floor) / .14).clamp(0., 1.)
    scale = (direct[:, :1] - direct[:, -1:]).clamp_min(.025)
    trust = .60 + .40 * ((direct[:, :PRESERVE] - direct[:, -1:]) / scale).clamp(0., 1.)
    anchor_camera = camera[anchors]
    visible = seen_reliable & anchor_camera[:, None].ne(camera[checked][..., None])
    strength = excess * trust[:, None] * visible
    hidden_count = missing.sum(dim=1, keepdim=True).clamp_min(1.e-12)
    uncovered = missing[:, None, None]
    supported = complement * strength[..., None]
    first_rank = strength[..., :R8] + .20 * (supported[:, :, :R8] * uncovered).sum(dim=-1) / hidden_count[:, :, None]
    first = first_rank.argmax(dim=2, keepdim=True)
    first_profile = supported.gather(2, first[..., None].expand(-1, -1, -1, STRIPES))
    first_strength = strength.gather(2, first)
    first_camera = anchor_camera.gather(1, first.squeeze(2))[..., None]
    second_extra = ((supported - first_profile).clamp_min(0.) * uncovered).sum(dim=-1) / hidden_count[:, :, None]
    second_rank = strength + .45 * second_extra
    second_allowed = anchor_camera[:, None].ne(first_camera) & strength.gt(0.)
    second = second_rank.masked_fill(~second_allowed, -1.).argmax(dim=2, keepdim=True)
    second_strength = strength.gather(2, second) * second_allowed.gather(2, second)
    second_profile = supported.gather(2, second[..., None].expand(-1, -1, -1, STRIPES))
    consensus = (first_strength * second_strength).squeeze(2).sqrt()
    certified = consensus.ge(.22)
    coverage = torch.maximum(first_profile, second_profile).squeeze(2) * certified[..., None]
    return consensus, coverage, missing


def _allocate(new_bid, old_bid, new_cover, old_cover, eligible, missing, outside_camera, span, uncertainty):
    batch, pool = new_bid.shape
    limit = min(MAX_REPLACEMENTS, pool)
    displace = old_bid.argsort(dim=1, stable=True)[:, :limit]
    coverage = .45 * old_cover.amax(dim=1, keepdim=True)
    available = eligible.clone()
    hidden = missing.sum(dim=1, keepdim=True).clamp_min(1.e-12)
    seen_camera = torch.zeros_like(eligible)
    chosen, approvals, gain_total = [], [], torch.zeros_like(hidden)
    for step in range(limit):
        marginal = ((new_cover - coverage).clamp_min(0.) * missing[:, None]).sum(dim=2) / hidden
        marginal *= torch.where(seen_camera, .68, 1.)
        # Every additional slot must contribute to the current set of covered
        # regions. Uncertainty changes the value of the evidence, not its source.
        bid = new_bid + (.18 + .20 * uncertainty) * span * marginal
        ready = available & marginal.ge(.065)
        index = bid.masked_fill(~ready, -torch.inf).argmax(dim=1, keepdim=True)
        approval = ready.gather(1, index) & bid.gather(1, index).gt(old_bid.gather(1, displace[:, step:step + 1]) + .006)
        chosen.append(index)
        approvals.append(approval)
        available.scatter_(1, index, False)
        chosen_coverage = new_cover.gather(1, index[..., None].expand(-1, -1, STRIPES))
        coverage = torch.where(approval[..., None], torch.maximum(coverage, chosen_coverage), coverage)
        gain_total += (marginal.gather(1, index) * approval)
        seen_camera |= outside_camera.eq(outside_camera.gather(1, index)) & approval
    return torch.cat(chosen, dim=1), displace, torch.cat(approvals, dim=1), gain_total.sum()


def _empty(count=0):
    return dict(q30_queries_with_trusted_partial_support=count, q30_queries_swapped=0,
                q30_eligible_outside=0, q30_candidates_added=0, q30_added_marginal_coverage=0.)


def _block(graph, context):
    from qup import _inputs

    direct, candidates, references, weights, native, _, _ = _inputs(graph, context)
    full = graph['full_global']
    qvis = context['query_visibility']
    trusted = qvis.sum(dim=1, keepdim=True).ge(1.) & qvis.amax(dim=1, keepdim=True).ge(.55)
    trusted &= ((.70 - qvis).clamp_min(0.).sum(dim=1, keepdim=True) >= .70)
    stats = _empty(int(trusted.sum()))
    pool = min(OUTSIDE_POOL, full.shape[1] - C50)
    if pool < 1 or not bool(trusted.any()):
        return graph, stats
    gallery, camera = context['gallery'], context['gallery_cameras']
    outside_scores = full.scatter(1, candidates, -torch.inf)
    outside = outside_scores.argsort(dim=1, descending=True, stable=True)[:, :pool]
    checked = torch.cat((candidates[:, PRESERVE:], outside), dim=1)
    anchors = candidates[:, :PRESERVE]
    cosine = torch.bmm(gallery[checked], gallery[anchors].transpose(1, 2)).clamp(-1., 1.)
    affinity = (1. + (2. - 2. * cosine).clamp_min(0.)).reciprocal()
    consensus, coverage, missing = _witnesses(affinity, checked, anchors, direct, qvis, context)
    tail_width = C50 - PRESERVE
    span = (direct[:, :1] - direct[:, -1:]).clamp_min(.025)
    separation = ((direct[:, :1] - direct[:, 4:5]) / span).clamp(0., 1.)
    uncertainty = (.60 * missing.mean(dim=1, keepdim=True) + .40 * (1. - separation)).clamp(0., 1.)
    new_direct = outside_scores.gather(1, outside)
    new_votes = full.gather(1, references)[:, None] * affinity[:, tail_width:, :R8]
    margin = ((.12 + .10 * uncertainty) * span).clamp(.005, .023)
    eligible = trusted & new_direct.gt(0.) & new_direct.ge(direct[:, -1:] - margin) & consensus[:, tail_width:].ge(.22)
    old_bid = direct[:, PRESERVE:] + native[:, PRESERVE:].mean(dim=2) + .18 * span * consensus[:, :tail_width]
    new_bid = new_direct + new_votes.mean(dim=2) + .18 * span * consensus[:, tail_width:]
    promote, displace, accepted, gain = _allocate(new_bid, old_bid, coverage[:, tail_width:], coverage[:, :tail_width],
                                                  eligible, missing, camera[outside], span, uncertainty)
    changed = accepted.any(dim=1)
    stats.update(q30_queries_swapped=int(changed.sum()), q30_candidates_added=int(accepted.sum()),
                 q30_eligible_outside=int(eligible.sum()), q30_added_marginal_coverage=float(gain))
    if not bool(changed.any()):
        return graph, stats
    remove = torch.zeros_like(candidates, dtype=torch.bool).scatter_(1, PRESERVE + displace, accepted)
    invalid = C50 + pool
    original = torch.arange(C50, device=full.device).expand_as(candidates).masked_fill(remove, invalid)
    added = (C50 + promote).masked_fill(~accepted, invalid)
    position = torch.cat((original, added), dim=1).argsort(dim=1, stable=True)[:, :C50]
    ids = torch.cat((candidates, outside.gather(1, promote)), dim=1).gather(1, position)
    added_votes = new_votes.gather(1, promote[..., None].expand(-1, -1, R8))
    valid_votes = torch.cat((weights, added_votes), dim=1).gather(1, position[..., None].expand(-1, -1, R8))
    valid_votes = valid_votes.masked_fill(ids[..., None].eq(references[:, None]), 0.)
    updated_direct = full.gather(1, ids)
    if (not torch.equal(ids[:, :PRESERVE], candidates[:, :PRESERVE])
            or bool(ids.sort(dim=1).values.diff(dim=1).eq(0).any()) or bool(updated_direct.diff(dim=1).gt(0.).any())):
        raise ValueError('Q30 must preserve the protected A4 prefix and keep unique, ordered physical gallery indices')
    return {**graph, 'candidate_indices': ids, 'global_scores': updated_direct,
            'reference_weights': torch.where(changed[:, None, None], valid_votes, weights),
            'base_scores': torch.where(changed[:, None], updated_direct + valid_votes.mean(dim=2), graph['base_scores'])}, stats


@torch.inference_mode()
def apply_slate(graph, context):
    """Use trusted stripe availability when present, otherwise reproduce native QUP."""
    # Somers et al. compare mutually visible body parts.
    # https://arxiv.org/abs/2211.03679
    # Here the aligned inputs are horizontal strips. Gallery witnesses first
    # agree in observed regions, then compete to cover missing regions via a
    # bounded QUP slate replacement. Missing areas alone never certify a match.
    qvis, gvis = (context.get(key) for key in ('query_visibility', 'gallery_visibility'))
    if qvis is None or gvis is None:
        return graph, {**_empty(), 'q30_mask_inputs_available': 0}
    full = graph['full_global']
    if (qvis.shape != (len(full), STRIPES) or gvis.shape != (full.shape[1], STRIPES)
            or qvis.device != full.device or gvis.device != full.device
            or not all(bool((torch.isfinite(value) & value.ge(0.) & value.le(1.)).all()) for value in (qvis, gvis))):
        raise ValueError('Q30 needs real, roster-aligned six-stripe availability in [0,1]')
    radius, camera = (context.get(key) for key in ('radius', 'gallery_cameras'))
    if (radius is None or camera is None or radius.shape != (full.shape[1],) or camera.shape != radius.shape
            or radius.device != full.device or camera.device != full.device):
        raise ValueError('Q30 needs the same gallery neighborhood radii and camera order as the original graph')
    qparts, gparts = (context.get(key) for key in ('query_parts', 'gallery_parts'))
    regional = qparts is not None and gparts is not None
    if regional and (qparts.ndim != 3 or gparts.ndim != 3 or qparts.shape[:2] != qvis.shape
                     or gparts.shape[:2] != gvis.shape or qparts.shape[2] != gparts.shape[2]
                     or qparts.device != full.device or gparts.device != full.device):
        raise ValueError('Q30 optional strip embeddings must follow the same six-region rosters')
    qvis, gvis = qvis.to(full.dtype), gvis.to(full.dtype)
    stats = _empty()
    updated = {key: [] for key in EDITED_KEYS}
    for start in range(0, len(full), QUERY_BATCH):
        stop = min(start + QUERY_BATCH, len(full))
        block = {key: graph[key][start:stop] for key in (*EDITED_KEYS, 'full_global', 'reference_indices')}
        local = {**context, 'query_visibility': qvis[start:stop], 'gallery_visibility': gvis}
        if regional:
            local['query_parts'] = qparts[start:stop]
        result, evidence = _block(block, local)
        for key in EDITED_KEYS:
            updated[key].append(result[key])
        for key in evidence:
            stats[key] += evidence[key]
    stats.update(q30_mask_inputs_available=len(full), q30_uses_region_embeddings=int(regional))
    if not stats['q30_candidates_added']:
        return graph, stats
    return {**graph, **{key: torch.cat(values) for key, values in updated.items()}}, stats
