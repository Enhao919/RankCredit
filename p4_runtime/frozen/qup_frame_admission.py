"""Admit visually nearby gallery rows with strong ordered-camera evidence."""

import torch

from qup_frame_votes import apply_votes as score_frame_votes


C50 = 50
PROTECTED_CANDIDATES = 30
OUTSIDE_POOL = 14
MAX_REPLACEMENTS = 1
MIN_DIRECT_LOG_RATIO = 3.


def _direct_likelihood(candidates, context):
    prior = context['frame_prior']
    cameras, frames = context['gallery_cameras'], context['gallery_frames']
    query_camera, query_frame = context['query_cameras'][:, None], context['query_frames'][:, None]
    return prior.likelihood(query_camera, query_frame, cameras[candidates], frames[candidates])


@torch.inference_mode()
def apply_slate(graph, context):
    """Return a new candidate slate and its raw QUP votes for the normal scorer."""
    from qup import _inputs

    direct, candidates, references, weights, _, _, _ = _inputs(graph, context)
    full, gallery = graph['full_global'], context['gallery']
    pool_size = min(OUTSIDE_POOL, len(gallery) - C50)
    stats = {'q49_outside_considered': 0, 'q49_direct_supported': 0, 'q49_replaceable_tail': 0,
             'q49_eligible_outside': 0, 'q49_queries_swapped': 0, 'q49_candidates_added': 0,
             'q49_added_a4_rank_sum': 0, 'q49_bid_advantage_sum': 0.}
    if not pool_size:
        return graph, stats

    # The first 14 rows outside native C50 cover the A4 ranks with reliable
    # held-out enrichment from signed frame evidence.
    outside_scores = full.scatter(1, candidates, -torch.inf)
    outside = outside_scores.argsort(dim=1, descending=True, stable=True)[:, :pool_size]
    outsider_direct = outside_scores.gather(1, outside)
    angle = torch.bmm(gallery[outside], gallery[references].transpose(1, 2))
    reference_affinity = (1. + (2. - 2. * angle).clamp_min(0.)).reciprocal()
    outsider_votes = full.gather(1, references)[:, None] * reference_affinity

    old_tail = candidates[:, PROTECTED_CANDIDATES:]
    comparison = {'candidate_indices': torch.cat((old_tail, outside), dim=1),
                  'reference_indices': references,
                  'reference_weights': torch.cat((weights[:, PROTECTED_CANDIDATES:], outsider_votes), dim=1)}
    adjusted, _ = score_frame_votes(comparison, context)
    bids = torch.cat((direct[:, PROTECTED_CANDIDATES:], outsider_direct), dim=1) + adjusted.mean(2)
    old_bid, outsider_bid = bids.split((old_tail.shape[1], pool_size), dim=1)
    incumbent_likelihood, outsider_likelihood = _direct_likelihood(
        comparison['candidate_indices'], context).split((old_tail.shape[1], pool_size), dim=1)
    other_camera = context['gallery_cameras'][comparison['candidate_indices']].ne(context['query_cameras'][:, None])
    incumbent_other_camera, outsider_other_camera = other_camera.split((old_tail.shape[1], pool_size), dim=1)
    strong_direct = outsider_likelihood.ge(MIN_DIRECT_LOG_RATIO)
    replaceable = incumbent_other_camera & incumbent_likelihood.le(0.)
    usable = outsider_other_camera & outsider_direct.gt(0.)
    eligible = usable & strong_direct

    limit = min(MAX_REPLACEMENTS, pool_size)
    promoted = outsider_bid.masked_fill(~eligible, -torch.inf).argsort(dim=1, descending=True, stable=True)[:, :limit]
    weakest = old_bid.masked_fill(~replaceable, torch.inf).argsort(dim=1, stable=True)[:, :limit]
    displaced = weakest + PROTECTED_CANDIDATES
    margin = outsider_bid.gather(1, promoted) - old_bid.gather(1, weakest)
    accepted = eligible.gather(1, promoted) & replaceable.gather(1, weakest) & margin.gt(0.)
    changed = accepted.any(1)
    stats.update(q49_outside_considered=int(usable.sum()), q49_direct_supported=int((usable & strong_direct).sum()),
                 q49_replaceable_tail=int(replaceable.sum()), q49_eligible_outside=int(eligible.sum()),
                 q49_queries_swapped=int(changed.sum()), q49_candidates_added=int(accepted.sum()),
                 q49_added_a4_rank_sum=int((C50 + 1 + promoted).masked_fill(~accepted, 0).sum()),
                 q49_bid_advantage_sum=float(margin.masked_fill(~accepted, 0.).sum(dtype=torch.float64)))
    if not bool(changed.any()):
        return graph, stats

    # Keep the retained rows in their A4 order. Append admitted rows in the
    # same order regardless of the temporal bid used for membership.
    remove = torch.zeros_like(candidates, dtype=torch.bool).scatter_(1, displaced, accepted)
    add = torch.zeros_like(outside, dtype=torch.bool).scatter_(1, promoted, accepted)
    keep = torch.cat((~remove, add), dim=1)
    slots = torch.arange(keep.shape[1], device=full.device)[None, :].expand_as(keep)
    selected = slots.masked_fill(~keep, keep.shape[1]).sort(dim=1, stable=True).values[:, :C50]
    updated = torch.cat((candidates, outside), dim=1).gather(1, selected)
    updated_direct = full.gather(1, updated)
    updated_votes = torch.cat((weights, outsider_votes), dim=1).gather(
        1, selected[..., None].expand(-1, -1, references.shape[1]))
    new_base = torch.cat((graph['base_scores'], outsider_direct + outsider_votes.mean(2)), dim=1).gather(1, selected)
    if (not torch.equal(updated[:, :PROTECTED_CANDIDATES], candidates[:, :PROTECTED_CANDIDATES])
            or bool(updated_direct.diff(dim=1).gt(0.).any())
            or bool(updated.sort(dim=1).values.diff(dim=1).eq(0).any())):
        raise ValueError('Q49 candidate admission must retain the protected A4 prefix and legal candidate order')
    return {**graph, 'candidate_indices': updated, 'global_scores': updated_direct,
            'reference_weights': updated_votes, 'base_scores': new_base}, stats
