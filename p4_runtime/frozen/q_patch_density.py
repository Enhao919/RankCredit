"""Local strip likelihood correction over native QUP background panels."""

import torch
from torch.nn import functional as F

import q_evidence
from q_guard import availability, project
from q_strip_path import _three_part_path
from vote_norm import legal_reference_mask


def masked_median(values, mask):
    mask = mask.expand_as(values)
    count = mask.sum(-1, keepdim=True)
    ordered = values.masked_fill(~mask, torch.inf).sort(-1).values
    low = ordered.gather(-1, ((count - 1) // 2).clamp_min(0)).squeeze(-1)
    high = ordered.gather(-1, (count // 2).clamp_max(ordered.shape[-1] - 1)).squeeze(-1)
    return ((low + high) / 2.).masked_fill(count.squeeze(-1).eq(0), 0.)


def comparison_panels(query, parts, candidates, slate, neighbors, live):
    probes = parts[slate]
    paired = torch.einsum('bsd,bktd->bkst', query, probes)

    # Collect the query's shared background from C50 outside the leader slate.
    background_panel = live & ~candidates[..., None].eq(slate[:, None]).any(-1)
    alternative = parts[candidates]
    typical_query = torch.einsum('bsd,bctd->bsct', query, alternative).amax(-1)
    query_bias = masked_median(typical_query, background_panel[:, None])
    del alternative

    # The existing gallery R8 graph supplies the matching propensity of each
    # stripe. Remove every leader-slate image before estimating this background.
    local = neighbors[slate]
    independent = ~local[..., None].eq(slate[:, None, None]).any(-1)
    anchors = parts[local]
    typical_gallery = torch.einsum('bkpd,bkrtd->bkprt', probes, anchors).amax(-1)
    gallery_bias = masked_median(typical_gallery, independent[:, :, None])
    background = (query_bias[:, None, :, None] + gallery_bias[:, :, None, :]) / 2.
    panel_exists = background_panel.any(-1, keepdim=True) & independent.any(-1)
    return paired - background, panel_exists


def robust_margin(similarity):
    strips = torch.arange(similarity.shape[-2], device=similarity.device)
    drop = strips[:, None].eq(strips[None, :])
    table = similarity[:, :, None].masked_fill(drop[None, None, :, :, None], -torch.inf)
    margin = torch.full_like(similarity[:, 1:, 0, 0], torch.inf)
    for omitted_gallery_strip in drop:
        score = _three_part_path(table.masked_fill(omitted_gallery_strip, -torch.inf))
        margin = torch.minimum(margin, (score[:, 1:] - score[:, :1]).amin(-1))
    return margin


@torch.inference_mode()
def apply(graph, method, *, gallery, neighbors, raw=None, direct=None, has_time=False,
          has_camera=False, query_parts=None, gallery_parts=None, **kwargs):
    if method != 'Q41':
        raise ValueError(f'Invalid local density QUP method {method}')
    candidates = graph['candidate_indices']
    missing = ~(availability(has_time, len(candidates), candidates.device)
                | availability(has_camera, len(candidates), candidates.device))
    if not bool(missing.any()):
        return graph, {'density_path_promotions': 0, 'independent_patch_panels': 0}
    if (query_parts is None or gallery_parts is None or
            query_parts.shape != (len(candidates), 6, 768) or
            gallery_parts.shape != (len(gallery), 6, 768)):
        raise ValueError('Q41 requires six frozen ordered strips on the original roster')
    raw = direct if raw is None else raw
    if isinstance(raw, dict):
        raw = raw['full_global']
    if raw is None or raw.shape != graph['full_global'].shape:
        raise ValueError('Q41 requires original CLS affinities')

    scored, activity = q_evidence.apply(graph, 'Q09', gallery=gallery, neighbors=neighbors,
                                       has_time=has_time, has_camera=has_camera)
    legal = legal_reference_mask(scored)
    live = legal.any(-1)
    shortlist = raw.argsort(dim=1, descending=True, stable=True)[:, :8]
    anchor, rivals = shortlist[:, 0], shortlist[:, 1:]
    affinity = raw.gather(1, shortlist)
    distance = affinity.clamp_min(1.e-8).reciprocal() / 2.
    deficit = distance[:, 1:] - distance[:, :1]
    raw_gaps = affinity[:, :-1] - affinity[:, 1:]
    close = (affinity[:, :1] - affinity[:, 1:]).le(raw_gaps[:, :1] + raw_gaps.median(1, keepdim=True).values)

    # Chunk only the indexed patch gather. Increasing the main retrieval batch
    # leaves every shortlist, panel and rank calculation identical.
    gallery_parts = F.normalize(gallery_parts, dim=-1)
    query_parts = F.normalize(query_parts, dim=-1)
    observed = [comparison_panels(q, gallery_parts, c, s, neighbors, ok)
                for q, c, s, ok in zip(query_parts.split(128), candidates.split(128),
                                      shortlist.split(128), live.split(128))]
    feasible = torch.cat([panel for _, panel in observed])
    correction = robust_margin(torch.cat([value for value, _ in observed])) - deficit
    in_panel = (live[:, None] & candidates[:, None].eq(rivals[..., None])).any(-1)
    certified = (missing[:, None] & in_panel & close & feasible[:, :1] & feasible[:, 1:] & correction.gt(0.))
    selection = correction.masked_fill(~certified, -torch.inf).argmax(1, keepdim=True)
    moved = certified.any(1)
    winner = torch.where(moved, rivals.gather(1, selection).squeeze(1), anchor)
    supports = (candidates.eq(winner[:, None]) & live).any(1)
    revised, proof = project(scored, winner, missing & supports, scored['reference_weights'], legal)
    base_scores = torch.where(missing[:, None], revised['base_scores'], scored['base_scores'])
    activity.update(proof)
    activity.update(density_path_promotions=int(moved.sum()),
                    independent_patch_panels=int((feasible & missing[:, None]).sum()))
    return {**scored, 'reference_weights': revised['reference_weights'], 'base_scores': base_scores}, activity
