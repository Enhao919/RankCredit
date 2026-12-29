"""Reserve QUP votes using robust monotone partial-body correspondence."""

import torch
from torch.nn import functional as F

import q_evidence
from q_guard import availability, project
from vote_norm import legal_reference_mask


def _three_part_path(similarity):
    """Find the best three distinct, increasing strip pairs in every panel."""
    strip_count = similarity.shape[-1]
    path = similarity
    for _ in range(2):
        prefix = path.cummax(-1).values.cummax(-2).values
        previous = F.pad(prefix[..., :-1, :-1], (1, 0, 1, 0), value=-torch.inf)
        path = similarity + previous
    return path.reshape(*path.shape[:-2], strip_count**2).amax(-1) / 3.


def robust_advantage(query, gallery, raw_affinities):
    """Test the rival's path affinity after one omission on either side."""
    similarity = torch.einsum('bsd,bktd->bkst', F.normalize(query, dim=-1),
                              F.normalize(gallery, dim=-1)).clamp(-1., 1.)
    strips = torch.arange(similarity.shape[-2], device=similarity.device)
    drop = strips[:, None].eq(strips[None, :])
    possibilities = similarity[:, :, None].masked_fill(drop[None, None, :, :, None], -torch.inf)
    worst_advantage = torch.full_like(raw_affinities[:, 1:], torch.inf)
    for dropped_gallery_strip in drop:
        score = _three_part_path(possibilities.masked_fill(dropped_gallery_strip, -torch.inf))
        stride_advantage = (score[:, 1:] - score[:, :1]).amin(-1)
        worst_advantage = torch.minimum(worst_advantage, stride_advantage)
    distance = raw_affinities.clamp_min(1.e-8).reciprocal() / 2.
    visual_deficit = distance[:, 1:] - distance[:, :1]
    return worst_advantage - visual_deficit


@torch.inference_mode()
def apply(graph, method, *, gallery, neighbors, raw=None, direct=None, has_time=False,
          has_camera=False, query_parts=None, gallery_parts=None, **kwargs):
    if method != 'Q26':
        raise ValueError(f'Invalid strip-path QUP method {method}')
    candidates = graph['candidate_indices']
    missing = ~(availability(has_time, len(candidates), candidates.device)
                | availability(has_camera, len(candidates), candidates.device))
    if not bool(missing.any()):
        return graph, {'strip_path_certificates': 0, 'strip_path_promotions': 0}
    if (query_parts is None or gallery_parts is None or
            query_parts.shape != (len(candidates), 6, 768) or
            gallery_parts.shape != (len(gallery), 6, 768)):
        raise ValueError('Q26 requires six frozen ordered strips per original image')

    raw = direct if raw is None else raw
    if isinstance(raw, dict):
        raw = raw['full_global']
    if raw is None or raw.shape != graph['full_global'].shape:
        raise ValueError('Q26 requires raw CLS affinities on the original gallery roster')

    # Q09 provides a candidate-specific, locally coherent reference panel.
    scored, activity = q_evidence.apply(graph, 'Q09', gallery=gallery, neighbors=neighbors,
                                       has_time=has_time, has_camera=has_camera)
    shortlist = raw.argsort(dim=1, descending=True, stable=True)[:, :8]
    anchor, rivals = shortlist[:, 0], shortlist[:, 1:]
    affinities = raw.gather(1, shortlist)
    local_gaps = affinities[:, :-1] - affinities[:, 1:]
    visual_ambiguity = local_gaps[:, :1] + local_gaps.median(1, keepdim=True).values
    close = (affinities[:, :1] - affinities[:, 1:]).le(visual_ambiguity)
    advantage = robust_advantage(query_parts, gallery_parts[shortlist], affinities)
    legal = legal_reference_mask(scored)
    live_candidate = legal.any(-1)
    has_votes = (candidates[:, None].eq(rivals[..., None]) & live_candidate[:, None]).any(-1)
    accepted = has_votes & close & advantage.gt(0.) & missing[:, None]
    best = advantage.masked_fill(~accepted, -torch.inf).argmax(1, keepdim=True)
    promoted = accepted.any(1)
    leader = torch.where(promoted, rivals.gather(1, best).squeeze(1), anchor)
    backed_by_votes = (candidates.eq(leader[:, None]) & live_candidate).any(1)
    revised, proof = project(scored, leader, missing & backed_by_votes, scored['reference_weights'], legal)
    base_scores = torch.where(missing[:, None], revised['base_scores'], scored['base_scores'])
    activity.update(proof)
    activity.update(strip_path_certificates=int(accepted.sum()), strip_path_promotions=int(promoted.sum()))
    return {**scored, 'reference_weights': revised['reference_weights'], 'base_scores': base_scores}, activity
