"""Visible-region transfer, neighborhood scale agreement and asymmetric matching."""

import torch
from torch.nn import functional as F

from qup import REFERENCES, _inputs


def _complement(context, candidates, refs, native):
    # Somers et al. compare mutually visible parts. Here shared evidence licenses
    # a reference edge and newly observed stripes contribute a conditional check.
    # https://arxiv.org/abs/2211.03679
    gallery_parts = context['gallery_parts']
    gallery_vis = context['gallery_visibility'].gt(0)
    query_parts = context['query_parts']
    query_vis = context['query_visibility'].gt(0)
    ref_parts = gallery_parts[refs]
    ref_vis = gallery_vis[refs]
    candidate_vis = gallery_vis[candidates]
    agrees = (query_parts[:, None] * ref_parts).sum(-1)
    same = query_vis[:, None] & ref_vis
    anchor = (agrees * same).sum(-1) / same.sum(-1).clamp_min(1)
    certified = (same.sum(-1).ge(1) & anchor.ge(.72))[:, None]
    complement = ~query_vis[:, None, None] & ref_vis[:, None] & candidate_vis[:, :, None]
    local = torch.einsum('bcpd,brpd->bcrp', gallery_parts[candidates], ref_parts)
    observed = complement & native[..., None].gt(0.)
    background = local[:, REFERENCES:].masked_fill(~observed[:, REFERENCES:], 0.)
    count = observed[:, REFERENCES:].sum(1, keepdim=True)
    mean = background.sum(1, keepdim=True) / count.clamp_min(1.)
    evidence = ((local - mean - .02) / .17).clamp(0., 1.) * observed * count.ge(2)
    supported = evidence.amax(-1) * certified
    return native * (1. + .10 * supported), {'q05_extra_visible_supported_edges': int(supported.gt(0).sum()),
                                             'q05_shared_region_reference_checks': int(certified.sum())}


def _scales(context, candidates, refs, affinity, native):
    # The k-reciprocal test validates a narrow neighbor relation. Require
    # agreement with both narrow and broad within-slate ordering before boosting.
    # https://openaccess.thecvf.com/content_cvpr_2017/html/Zhong_Re-Ranking_Person_Re-Identification_CVPR_2017_paper.html
    descriptors = context['gallery'][candidates]
    similarities = torch.bmm(descriptors, descriptors[:, :REFERENCES].transpose(1, 2))
    ranks = similarities.argsort(dim=1, descending=True, stable=True).argsort(dim=1)
    from_ref = (1. - ranks.float() / 24.).clamp(0., 1.)
    to_ref_rank = affinity.argsort(dim=-1, descending=True, stable=True).argsort(dim=-1)
    to_ref = (1. - to_ref_rank.float() / 6.).clamp(0., 1.)
    table = context['neighbors']
    narrow_fwd = table[refs][:, None].eq(candidates[..., None, None]).any(-1)
    narrow_rev = table[candidates][:, :, None].eq(refs[:, None, :, None]).any(-1)
    stable = narrow_fwd & narrow_rev & ranks.le(10) & to_ref_rank.le(3)
    broad_only = ranks.le(24) & ~narrow_fwd & ~narrow_rev & to_ref_rank.ge(4)
    quality = from_ref * to_ref
    revised = native * (1. + .08 * stable * quality - .035 * broad_only * from_ref)
    return revised, {'q17_consistent_edges': int((stable & native.gt(0.)).sum()),
                     'q17_broad_only_edges': int((broad_only & native.gt(0.)).sum())}


def _directions(context, candidates, refs, affinity, native):
    # Neighborhood radii differ at the two endpoints. A link can be routine
    # for the dense endpoint but distinctive for the sparse one.
    radius = context['radius']
    near_ref, near_candidate = radius[refs][:, None], radius[candidates][..., None]
    from_ref = ((affinity - near_ref) / .10).tanh()
    from_candidate = ((affinity - near_candidate) / .10).tanh()
    independent = (from_ref * from_candidate).clamp_min(0.) * (from_ref.gt(0.) & from_candidate.gt(0.))
    contradictory = (from_ref - from_candidate).abs() * (from_ref * from_candidate).lt(0.)
    weight = 1. + .08 * independent - .075 * contradictory
    return native * weight, {'q18_direction_disagreement': int((contradictory.gt(0.) & native.gt(0.)).sum()),
                            'q18_both_directions_supported': int((independent.gt(0.) & native.gt(0.)).sum())}


@torch.inference_mode()
def apply_votes(method, graph, context):
    _, candidates, refs, _, native, affinity, _ = _inputs(graph, context)
    if method == 'q05':
        return _complement(context, candidates, refs, native)
    if method == 'q17':
        return _scales(context, candidates, refs, affinity, native)
    if method == 'q18':
        return _directions(context, candidates, refs, affinity, native)
    raise ValueError(f'Unknown spatial QUP: {method}')
