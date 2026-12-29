"""QUP vote mechanisms and decision rules for the frozen gallery graph."""
from math import log1p

import torch
from torch.nn import functional as F

from vote_norm import legal_reference_mask


METHODS = {
    'G1': 'Matched-reference pairwise competition',
    'G2': 'Local-background residual identity affinity',
    'G3': 'Inverse evidence density weighting',
    'G4': 'Independent-witness protection of the direct leader',
    'G5': 'Reference-deletion stability control',
    'G6': 'Locally scaled neighborhood propagation',
    'G7': 'Reciprocal visual witnesses without temporal evidence',
    'G8': 'Joint leader decision and tail risk interpolation',
}


def _query_mask(value, tensor):
    mask = torch.as_tensor(value, dtype=torch.bool, device=tensor.device)
    if mask.ndim == 0:
        return mask.expand(len(tensor))
    if mask.shape != (len(tensor),):
        raise ValueError('Metadata validity must have one flag per query')
    return mask


def _gather_neighbors(neighbors, rows):
    return neighbors[rows.clamp(0, len(neighbors) - 1)]


def _mean(values, mask, dimension=-1):
    return values.masked_fill(~mask, 0.).sum(dimension, keepdim=True) / mask.sum(dimension, keepdim=True).clamp_min(1)


def _equal_reference_mean(votes, legal):
    """Rank candidates by their pairwise contrasts on common observations."""
    common = legal[:, :, None, :] & legal[:, None, :, :]
    comparable = common.any(-1)
    contrast = _mean(votes[:, :, None, :] - votes[:, None, :, :], common).squeeze(-1)
    native = _mean(votes, legal)
    pairwise = _mean(contrast, comparable)
    target = (native.mean(1, keepdim=True) + pairwise).clamp_min(0.)
    return torch.where(native.gt(0.), votes * target / native.clamp_min(1.e-12), votes)


def _background_ratio(gallery, candidates, refs, query, gallery_parts, query_parts,
                      gallery_visibility, query_visibility):
    """Measure residual endpoint and query affinity beyond a local background."""
    candidate_features, reference_features = gallery[candidates], gallery[refs]
    tail = candidate_features[:, refs.shape[1]:]
    background = F.normalize(tail.mean(1, keepdim=True), dim=-1)

    def residual(values):
        return F.normalize(values - (values * background).sum(-1, keepdim=True) * background, dim=-1)

    candidate_residual, reference_residual = residual(candidate_features), residual(reference_features)
    old = torch.bmm(candidate_features, reference_features.transpose(1, 2)).clamp(-1., 1.)
    adjusted = torch.bmm(candidate_residual, reference_residual.transpose(1, 2)).clamp(-1., 1.)
    ratio = (3. - 2. * old) / (3. - 2. * adjusted)
    if query is not None:
        raw_q = (candidate_features * query[:, None]).sum(-1).clamp(-1., 1.)
        residual_q = (candidate_residual * residual(query[:, None])).sum(-1).clamp(-1., 1.)
        ratio *= ((3. - 2. * raw_q) / (3. - 2. * residual_q)).sqrt()[..., None]
    if gallery_parts is not None and query_parts is not None:
        ratio *= _visible_query_similarity(
            candidates, gallery_parts, query_parts, gallery_visibility, query_visibility)[..., None]
    return ratio


def _visible_query_similarity(candidates, gallery_parts, query_parts, gallery_visibility, query_visibility):
    local = F.normalize(gallery_parts[candidates], dim=-1)
    observed = F.normalize(query_parts, dim=-1)
    cosine = (local * observed[:, None]).sum(-1).clamp(-1., 1.)
    if gallery_visibility is None or query_visibility is None:
        evidence = cosine.mean(-1)
    else:
        joint = gallery_visibility[candidates].clamp(0., 1.) * query_visibility[:, None].clamp(0., 1.)
        evidence = (cosine * joint).sum(-1) / joint.sum(-1).clamp_min(1.)
    centered = evidence - evidence.median(1, keepdim=True).values
    return (1. + centered.clamp(-1., 1.)).clamp_min(0.)


def _duplicate_density(votes, legal, gallery, refs):
    """Divide evidence ownership across groups of similarly behaving references."""
    unit = gallery[refs]
    visual = (unit @ unit.transpose(1, 2)).clamp(-1., 1.)
    eye = torch.eye(refs.shape[1], device=refs.device, dtype=torch.bool)
    off_diagonal = visual.masked_fill(eye, -torch.inf)
    ambient = off_diagonal.median(-1, keepdim=True).values
    similarity = ((visual - ambient) / (1. - ambient).clamp_min(1.e-6)).clamp(0., 1.)
    profiles = votes - _mean(votes, legal, dimension=1)
    profiles = F.normalize(profiles.masked_fill(~legal, 0.).transpose(1, 2), dim=-1)
    behavior = (profiles @ profiles.transpose(1, 2)).clamp_min(0.)
    redundancy = (similarity * behavior).masked_fill(eye, 0.)
    ownership = 1. / (1. + redundancy.sum(-1))
    evidence = ownership[:, None] * legal
    return votes * evidence / _mean(evidence, legal).clamp_min(1.e-12)


def _propagation_stability(votes, legal, direct):
    """Shrink a competitive vote margin when one reference can change its sign."""
    common = legal & legal[:, :1]
    differences = (votes - votes[:, :1]).masked_fill(~common, 0.)
    total = differences.sum(-1, keepdim=True)
    count = common.sum(-1, keepdim=True)
    average = total / count.clamp_min(1)
    larger = average.gt(0.)
    deleted = (total - differences) / (count - 1).clamp_min(1)
    agreement = _mean(deleted.gt(0.).eq(larger).to(votes.dtype), common)
    deviation = _mean((differences - average).square(), common).sqrt()
    noise = (direct[:, :1] - direct[:, -1:]).abs().unsqueeze(-1) / direct.shape[1]
    certainty = average.abs() / (average.abs() + deviation + noise).clamp_min(1.e-8)
    trust = (agreement * certainty).masked_fill(count.lt(2), 0.)
    ambient = _mean(votes, legal, dimension=1)
    return torch.lerp(ambient.expand_as(votes), votes, trust)


def _local_bandwidth(gallery, neighbors, candidates, refs, direct):
    """Estimate propagation radius from graph endpoints and the query's score spread."""
    candidate_features, reference_features = gallery[candidates], gallery[refs]
    edge_distance = (1. - candidate_features @ reference_features.transpose(1, 2)).clamp_min(0.)
    endpoint = _gather_neighbors(neighbors, candidates)[..., -1]
    anchor = _gather_neighbors(neighbors, refs)[..., -1]
    candidate_radius = (1. - (candidate_features * gallery[endpoint]).sum(-1)).clamp_min(0.)
    reference_radius = (1. - (reference_features * gallery[anchor]).sum(-1)).clamp_min(0.)
    query_spread = direct.sub(direct[:, :1]).abs().median(1, keepdim=True).values
    breadth = (1. + log1p(len(gallery) / candidates.shape[1])) ** .5
    radius = (candidate_radius[..., None] + reference_radius[:, None]) / 2.
    excess = (edge_distance - radius).clamp_min(0.)
    scale = (radius + query_spread[..., None]).clamp_min(1.e-6) * breadth
    return torch.exp(-(excess / scale).square())


def _visual_witness_ratio(neighbors, candidates, refs, query_parts, gallery_parts,
                          query_visibility, gallery_visibility):
    """Score image pairs by mutual and shared gallery-neighborhood evidence."""
    nc, nr = _gather_neighbors(neighbors, candidates), _gather_neighbors(neighbors, refs)
    forward = nc[:, :, :, None].eq(refs[:, None, None]).any(2)
    reverse = nr[:, None, :, :].eq(candidates[..., None, None]).any(-1)
    shared = nc[:, :, None, :, None].eq(nr[:, None, :, None, :]).any(-1).sum(-1)
    common = shared / (neighbors.shape[1] * 2 - shared).clamp_min(1)
    ratio = 1. + (common + (forward & reverse).to(common.dtype)) * .5
    if gallery_parts is not None and query_parts is not None:
        ratio *= _visible_query_similarity(
            candidates, gallery_parts, query_parts, gallery_visibility, query_visibility)[..., None]
    return ratio


def _independent_witness(raw, neighbors, anchor, options):
    """Measure each option using only gallery neighbors outside the rival's roster."""
    option_neighbors = _gather_neighbors(neighbors, options)
    anchor_neighbors = _gather_neighbors(neighbors, anchor)
    shared = option_neighbors[..., None].eq(anchor_neighbors[:, None, None]).any(-1)
    option_valid = ~shared & option_neighbors.ne(anchor[:, None, None])
    option_valid &= option_neighbors.ge(0) & option_neighbors.lt(raw.shape[1])
    anchor_valid = ~anchor_neighbors[:, None, :, None].eq(option_neighbors[:, :, None]).any(-1)
    anchor_valid &= anchor_neighbors[:, None].ne(options[..., None])
    anchor_valid &= (anchor_neighbors.ge(0) & anchor_neighbors.lt(raw.shape[1]))[:, None]
    option_support = raw.gather(1, option_neighbors.flatten(1).clamp(0, raw.shape[1] - 1)).reshape_as(option_neighbors)
    anchor_support = raw.gather(1, anchor_neighbors.clamp(0, raw.shape[1] - 1))[:, None].expand_as(option_support)
    option_support = option_support.masked_fill(~option_valid, -torch.inf).topk(2, dim=-1).values
    anchor_support = anchor_support.masked_fill(~anchor_valid, -torch.inf).topk(2, dim=-1).values
    comparable = (option_valid.sum(-1) >= 2) & (anchor_valid.sum(-1) >= 2)
    strength = (option_support[..., 1] - anchor_support[..., 1]).masked_fill(~comparable, 0.)
    return comparable & (option_support > anchor_support).all(-1), strength


@torch.inference_mode()
def innovate(graph, method, *, gallery, neighbors, direct=None, has_time=False, has_camera=False,
             query=None, gallery_parts=None, query_parts=None, gallery_visibility=None, query_visibility=None):
    """Apply a vote policy after Q49 candidate admission and before downstream scoring."""
    method = method.upper()
    if method not in METHODS:
        raise ValueError(f'Unknown QUP innovation {method}')
    weights = graph['reference_weights']
    candidates, refs = graph['candidate_indices'], graph['reference_indices']
    legal = legal_reference_mask(graph)
    if 'stage6_legal_vote_count' in graph and method not in ('G4', 'G8'):
        raise ValueError('Apply the selected vote policy before effective-count normalization')
    votes = weights.masked_fill(~legal, 0.)
    direct_scores = graph['global_scores']
    time_available = _query_mask(has_time, weights)
    camera_available = _query_mask(has_camera, weights)
    state = {'method': method, 'activity': {}}
    if method in ('G4', 'G8'):
        raw = direct['full_global'] if isinstance(direct, dict) else direct
        if raw is None:
            raise ValueError(f'{method} requires the pre-A4 direct affinities')
        state.update(raw=raw, neighbors=neighbors, guard=~(time_available | camera_available))
        state['activity']['queries_without_metadata_evidence'] = int(state['guard'].sum())

    candidates = candidates.clamp(0, len(gallery) - 1)
    refs = refs.clamp(0, len(gallery) - 1)
    if method == 'G1':
        transformed = _equal_reference_mean(votes, legal)
    elif method == 'G2':
        transformed = votes * _background_ratio(gallery, candidates, refs, query, gallery_parts, query_parts,
                                                gallery_visibility, query_visibility)
    elif method == 'G3':
        transformed = _duplicate_density(votes, legal, gallery, refs)
    elif method == 'G5':
        transformed = _propagation_stability(votes, legal, direct_scores)
    elif method == 'G6':
        transformed = votes * _local_bandwidth(gallery, neighbors, candidates, refs, direct_scores)
    elif method == 'G7':
        ratio = _visual_witness_ratio(neighbors, candidates, refs, query_parts, gallery_parts,
                                      query_visibility, gallery_visibility)
        revised = votes * ratio / _mean(ratio, legal).clamp_min(1.e-12)
        transformed = torch.where(time_available[:, None, None], votes, revised)
    else:
        transformed = votes

    if method in ('G1', 'G2', 'G3', 'G5', 'G6', 'G7'):
        revised = transformed * (refs.shape[1] / legal.sum(-1, keepdim=True).clamp_min(1))
        revised = revised.masked_fill(~legal, 0.)
        if method == 'G7':
            revised = torch.where(time_available[:, None, None], weights, revised)
    else:
        revised = weights
    if not bool(torch.isfinite(revised).all() & revised.ge(0.).all()):
        raise ValueError(f'{method} produced invalid reference weights')
    changes = revised.ne(weights) & legal
    state['activity'].update(activated_queries=int(changes.any(dim=(1, 2)).sum()),
                             nonself_votes_changed=int(changes.sum()))
    if method in ('G4', 'G8'):
        return graph, state
    base = direct_scores + revised.masked_fill(~legal, 0.).sum(-1) / refs.shape[1]
    return {**graph, 'reference_weights': revised, 'base_scores': base}, state


@torch.inference_mode()
def protect(scores, historical_graph, state):
    """Apply the QUP leader policy to the real full-slate competition."""
    method = state['method']
    if method not in ('G4', 'G8'):
        return scores, {}
    raw, neighbors = state['raw'], state['neighbors']
    guard = state['guard']
    if not bool(guard.any()):
        return scores, {'leaders_restored': 0, 'independent_corrections': 0, 'tail_scores_changed': 0}
    full = historical_graph['full_global']
    candidates = historical_graph['candidate_indices']
    combined = full.scatter(1, candidates, scores)
    detected = combined.argmax(1)
    anchor = raw.argmax(1)
    width = min(neighbors.shape[1], raw.shape[1])
    head_values, head_ids = raw.topk(width, dim=1)
    typical_gap = (head_values[:, :-1] - head_values[:, 1:]).median(1).values
    raw_gap = head_values[:, 0] - head_values[:, 1]
    options = detected[:, None] if method == 'G4' else head_ids[:, 1:]
    witnessed, strength = _independent_witness(raw, neighbors, anchor, options)
    near = raw.gather(1, options) >= (head_values[:, :1] - (raw_gap + typical_gap)[:, None])
    rescues = witnessed & near & options.ne(anchor[:, None])
    rescues &= raw_gap.le(typical_gap * 2.)[:, None] | strength.gt(raw_gap[:, None])
    accepted = rescues.any(1) & guard
    preferred_index = combined.gather(1, options).masked_fill(~rescues, -torch.inf).argmax(1)
    proposal = options.gather(1, preferred_index[:, None]).squeeze(1)
    chosen = torch.where(accepted, proposal, anchor)
    chosen = torch.where(guard, chosen, detected)

    tail_changes = 0
    if method == 'G8':
        # Preserve ordering evidence away from the decision boundary while reducing
        # uncorroborated candidate advantages lower down the slate.
        original = raw.gather(1, candidates)
        original = original - original.amax(1, keepdim=True)
        offset = scores - scores.amax(1, keepdim=True)
        median_scale = offset.abs().median(1, keepdim=True).values.clamp_min(1.e-6)
        original = original * median_scale / original.abs().median(1, keepdim=True).values.clamp_min(1.e-6)
        candidate_witnessed, _ = _independent_witness(raw, neighbors, anchor, candidates)
        blend = (guard[:, None] & ~candidate_witnessed).to(scores.dtype) * .5
        revised = scores + blend * (original - offset)
        tail_changes = int(revised.ne(scores).sum())
        scores = revised
        combined = full.scatter(1, candidates, scores)

    revised_leader = combined.argmax(1)
    moved = guard & revised_leader.ne(chosen)
    if bool(moved.any()):
        # Only adjust the endpoint chosen by the decision rule. For anchors that
        # A4 removed from C50 the adjustment belongs to the real full-gallery row.
        maximum = combined.amax(1)
        proposed = torch.nextafter(maximum, torch.full_like(maximum, torch.inf))
        in_head = candidates.eq(chosen[:, None])
        scores = torch.where(moved[:, None] & in_head, proposed[:, None], scores)
        in_tail = moved & ~in_head.any(1)
        if bool(in_tail.any()):
            adjusted_full = full.clone()
            rows = in_tail.nonzero(as_tuple=True)[0]
            adjusted_full[rows, chosen[rows]] = proposed[rows]
            historical_graph['full_global'] = adjusted_full
    return scores, dict(leaders_restored=int((guard & chosen.eq(anchor) & detected.ne(anchor)).sum()),
                       independent_corrections=int((accepted & chosen.ne(anchor)).sum()),
                       tail_scores_changed=tail_changes)
