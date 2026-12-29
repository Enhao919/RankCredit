"""Q21 admits late gallery candidates supported by independent camera witnesses."""

import torch


C50 = 50
R8 = 8
PRESERVE = 30
OUTSIDE_POOL = 96
MAX_REPLACEMENTS = 3


def _support(affinity, anchor_indices, target_indices, direct, radius, cameras):
    """Check both endpoints' neighborhood specificity and find disjoint cameras."""
    anchor_radius = radius[anchor_indices][:, None]
    target_radius = radius[target_indices][..., None]
    reference_floor = (torch.maximum(anchor_radius, target_radius) - .070).clamp_min(.43)
    excess = ((affinity - reference_floor) / .13).clamp(0., 1.)
    span = (direct[:, :1] - direct[:, -1:]).clamp_min(.025)
    confidence = .60 + .40 * ((direct[:, :PRESERVE] - direct[:, -1:]) / span).clamp(0., 1.)
    anchor_camera = cameras[anchor_indices]
    target_camera = cameras[target_indices]
    strength = excess * confidence[:, None]
    strength = strength.masked_fill(anchor_camera[:, None].eq(target_camera[..., None]), 0.)
    strength = strength.masked_fill(anchor_indices[:, None].eq(target_indices[..., None]), 0.)
    independent = anchor_camera[:, :R8, None].ne(anchor_camera[:, None])
    pairs = strength[..., :R8, None] * strength[:, :, None]
    return pairs.masked_fill(~independent[:, None], 0.).amax(dim=(2, 3)).sqrt()


@torch.inference_mode()
def apply_slate(graph, context):
    """Swap at most three tail slots and keep the exact A4 affinities and R8."""
    # CA-Jaccard uses camera-informed neighborhoods for ranking context.
    # https://openaccess.thecvf.com/content/CVPR2024/papers/Chen_CA-Jaccard_Camera-aware_Jaccard_Distance_for_Person_Re-identification_CVPR_2024_paper.pdf
    # Here a previously excluded endpoint requires evidence from two gallery
    # cameras, distinct from its own camera. At least one source is in R8 and
    # the second may also be in the remainder of the protected slate. The
    # evidence chooses membership; the new slot uses ordinary QUP affinities.
    from qup import _inputs

    direct, candidates, references, weights, native, _, _ = _inputs(graph, context)
    full = graph['full_global']
    gallery = context['gallery']
    radius, cameras = context.get('radius'), context.get('gallery_cameras')
    if (radius is None or cameras is None or radius.shape != (len(gallery),) or cameras.shape != radius.shape
            or radius.device != full.device or cameras.device != full.device):
        raise ValueError('Q21 needs the frozen per-image neighborhood radii and gallery camera order')
    pool_size = min(OUTSIDE_POOL, len(gallery) - C50)
    if pool_size == 0:
        return graph, {'q21_queries_swapped': 0, 'q21_candidates_added': 0, 'q21_eligible_outside': 0}

    # The candidate pool is sought against the whole unchanged A4 ranking.
    # Small score drops preserve the normalization domain of the frozen heads.
    outside_scores = full.scatter(1, candidates, -torch.inf)
    outside = outside_scores.argsort(dim=1, descending=True, stable=True)[:, :pool_size]
    checked = torch.cat((candidates[:, PRESERVE:], outside), dim=1)
    anchors = candidates[:, :PRESERVE]
    pair_cosine = torch.bmm(gallery[checked], gallery[anchors].transpose(1, 2)).clamp(-1., 1.)
    affinity = (1. + (2. - 2. * pair_cosine).clamp_min(0.)).reciprocal()
    support = _support(affinity, anchors, checked, direct, radius, cameras)
    boundary = direct[:, -1:]
    span = (direct[:, :1] - boundary).clamp_min(.025)
    old_width = C50 - PRESERVE
    new_direct = outside_scores.gather(1, outside)
    new_support = support[:, old_width:]
    new_votes = full.gather(1, references)[:, None] * affinity[:, old_width:, :R8]
    old_bid = direct[:, PRESERVE:] + native[:, PRESERVE:].mean(dim=-1) + .22 * span * support[:, :old_width]
    new_bid = new_direct + new_votes.mean(dim=-1) + .22 * span * new_support
    eligible = new_direct.gt(0.) & new_direct.ge(boundary - (.16 * span).clamp(.005, .022)) & new_support.ge(.24)

    limit = min(MAX_REPLACEMENTS, pool_size)
    promoted = new_bid.masked_fill(~eligible, -torch.inf).argsort(dim=1, descending=True, stable=True)[:, :limit]
    displace = old_bid.argsort(dim=1, stable=True)[:, :limit]
    replacement_advantage = new_bid.gather(1, promoted) - old_bid.gather(1, displace)
    accept = eligible.gather(1, promoted) & replacement_advantage.gt(.008)
    changed = accept.any(dim=1)
    stats = {'q21_eligible_outside': int(eligible.sum()), 'q21_queries_swapped': int(changed.sum()),
             'q21_candidates_added': int(accept.sum()),
             'q21_eligible_witness_strength_sum': float(new_support.masked_fill(~eligible, 0.).sum())}
    if not bool(changed.any()):
        return graph, stats

    remove = torch.zeros_like(candidates, dtype=torch.bool).scatter_(1, PRESERVE + displace, accept)
    invalid = C50 + pool_size
    old_priority = torch.arange(C50, device=full.device).expand_as(candidates).masked_fill(remove, invalid)
    add_priority = (C50 + promoted).masked_fill(~accept, invalid)
    selected = torch.cat((old_priority, add_priority), dim=1).argsort(dim=1, stable=True)[:, :C50]
    selected_ids = torch.cat((candidates, outside.gather(1, promoted)), dim=1).gather(1, selected)
    gather_votes = promoted[..., None].expand(-1, -1, R8)
    combined_votes = torch.cat((weights, new_votes.gather(1, gather_votes)), dim=1)
    actual_votes = combined_votes.gather(1, selected[..., None].expand(-1, -1, R8))
    actual_votes = actual_votes.masked_fill(selected_ids[..., None].eq(references[:, None]), 0.)
    new_scores = full.gather(1, selected_ids)
    if (not torch.equal(selected_ids[:, :PRESERVE], candidates[:, :PRESERVE])
            or bool(selected_ids.sort(dim=1).values.diff(dim=1).eq(0).any())
            or bool(new_scores.diff(dim=1).gt(0.).any())):
        raise ValueError('Q21 candidate slots must remain unique, ordered, and preserve the protected prefix')
    return {**graph, 'candidate_indices': selected_ids, 'global_scores': new_scores,
            'reference_weights': torch.where(changed[:, None, None], actual_votes, weights),
            'base_scores': torch.where(changed[:, None], new_scores + actual_votes.mean(dim=2), graph['base_scores'])}, stats


@torch.inference_mode()
def paired_recall(original, updated, query_pids, gallery_pids, query_cameras, gallery_cameras):
    """Measure outside positives recovered and in-slate positives displaced after retrieval."""
    if original.shape != updated.shape or original.ndim != 2 or original.shape[1] != C50:
        raise ValueError('Q21 paired recall requires both C50 candidate sets in query order')
    qp, gp, qc, gc = (torch.as_tensor(values, device=original.device) for values in
                      (query_pids, gallery_pids, query_cameras, gallery_cameras))
    if len(qp) != len(original) or qp.shape != qc.shape or gp.shape != gc.shape:
        raise ValueError('Q21 recall metadata must follow query and gallery order')
    legal_positive = qp[:, None].eq(gp) & qp[:, None].ge(0) & qc[:, None].ne(gc)
    orig_positive, new_positive = legal_positive.gather(1, original), legal_positive.gather(1, updated)
    membership = original[..., None].eq(updated[:, None])
    removed = orig_positive & ~membership.any(dim=2)
    added = new_positive & ~membership.any(dim=1)
    old_hit, new_hit = orig_positive.any(dim=1), new_positive.any(dim=1)
    return dict(q21_legal_positives=int(legal_positive.sum()), q21_outside_original=int(legal_positive.sum() - orig_positive.sum()),
                q21_positives_original=int(orig_positive.sum()), q21_positives_updated=int(new_positive.sum()),
                q21_positives_added=int(added.sum()), q21_positives_removed=int(removed.sum()),
                q21_all_missed_before=int((~old_hit).sum()), q21_all_missed_after=int((~new_hit).sum()),
                q21_queries_recovered=int((~old_hit & new_hit).sum()), q21_queries_lost=int((old_hit & ~new_hit).sum()))
