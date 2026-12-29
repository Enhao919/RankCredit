"""Q07 discounts QUP edges only after corroborated regional disagreement."""

import torch
from torch.nn import functional as F


STRIP_COUNT = 6
MAX_DISCOUNT = .40


def _parts(values, support, center, scale):
    if (values.ndim != 3 or values.shape[1:] != center.shape or not values.is_floating_point()
            or values.device != center.device or not bool(torch.isfinite(values).all())):
        raise ValueError('Q07 requires aligned finite six-strip descriptors')
    original = values.float()
    residual = original - center
    energy = residual.norm(dim=-1) / scale
    reliable = ((energy - .35) / .55).clamp(0., 1.)
    reliable = reliable.masked_fill(original.norm(dim=-1).lt(1.e-8), 0.)
    if support is not None:
        if (support.shape != reliable.shape or support.device != reliable.device
                or not bool((torch.isfinite(support) & support.ge(0.) & support.le(1.)).all())):
            raise ValueError('Q07 weak foreground support must align with descriptors and lie in [0,1]')
        reliable = torch.minimum(reliable, support.float())
    return F.normalize(residual, dim=-1), reliable


@torch.inference_mode()
def prepare(gallery_parts, gallery_visibility=None):
    """Pin the descriptor space and optionally use aligned, weak foreground support."""
    if (gallery_parts.ndim != 3 or gallery_parts.shape[1] != STRIP_COUNT
            or not len(gallery_parts) or not gallery_parts.is_floating_point()
            or not bool(torch.isfinite(gallery_parts).all())):
        raise ValueError('Q07 requires real six-strip gallery descriptors')
    values = gallery_parts.float()
    usable = values.norm(dim=-1).gt(1.e-8)
    center = (values * usable[..., None]).sum(dim=0) / usable.sum(dim=0).clamp_min(1)[..., None]
    energy = (values - center).norm(dim=-1).masked_fill(~usable, 0.)
    scale = energy.median(dim=0).values.clamp_min(1.e-6)
    parts, reliable = _parts(values, gallery_visibility, center, scale)
    return dict(parts=parts, reliability=reliable, center=center, energy_scale=scale,
                weak_gallery_support=gallery_visibility is not None)


def _regional_relations(query, gallery, candidates, references):
    query_to_candidate, query_to_reference, candidate_to_reference = [], [], []
    for strip in range(STRIP_COUNT):
        gallery_strip = gallery[:, strip]
        query_strip = query[:, strip, :, None]
        candidate_strip, reference_strip = gallery_strip[candidates], gallery_strip[references]
        query_to_candidate.append(torch.bmm(candidate_strip, query_strip).squeeze(2))
        query_to_reference.append(torch.bmm(reference_strip, query_strip).squeeze(2))
        candidate_to_reference.append(torch.bmm(candidate_strip, reference_strip.transpose(1, 2)))
    qc = torch.stack(query_to_candidate, dim=-1)[:, :, None]
    qr = torch.stack(query_to_reference, dim=-1)[:, None]
    cr = torch.stack(candidate_to_reference, dim=-1)
    return qc, qr, cr


def _separated_agreement(regions):
    # Adjacent strips can be affected by the same local obstruction. Require
    # two spatially separated witnesses for the same orientation of conflict.
    pairs = [torch.minimum(regions[..., i:i + 1], regions[..., i + 2:]).amax(dim=-1)
             for i in range(STRIP_COUNT - 2)]
    return torch.stack(pairs, dim=-1).amax(dim=-1)


def _conflict(left, right, anchor, reliability, measured_support):
    positive, negative = (.48, .20) if measured_support else (.56, .12)
    anchor_strength = ((anchor - positive) / .30).clamp(0., 1.)
    disagreement = ((negative - torch.maximum(left, right)) / .30).clamp(0., 1.)
    observed = ((reliability - .50) / .35).clamp(0., 1.)
    return _separated_agreement(anchor_strength * disagreement * observed)


@torch.inference_mode()
def apply_votes(graph, context):
    """Return amended C50/R8 votes with low-observability edges intact."""
    # Somers et al., WACV 2023, restrict similarity to mutually visible parts.
    # https://arxiv.org/abs/2211.03679
    # These O04 inputs are pooled horizontal strips, not semantic body parts.
    # Unlike A4.3/B5.4, the QUP discount is exclusively negative and requires
    # two nonadjacent reliable strips with the same agreeing pair and outlier.
    conflict = context['conflict']
    query_support = context.get('query_visibility')
    query, reliability = _parts(context['query_parts'], query_support,
                                conflict['center'], conflict['energy_scale'])
    native = graph['reference_weights']
    if len(query) != len(native) or native.device != query.device:
        raise ValueError('Q07 query strips must correspond to the current retrieval batch')
    candidates, references = (graph[key] for key in ('candidate_indices', 'reference_indices'))
    gallery_support = conflict['reliability']
    cr_support = torch.minimum(gallery_support[candidates][:, :, None], gallery_support[references][:, None])
    common = torch.minimum(cr_support, reliability[:, None, None])
    qc, qr, cr = _regional_relations(query, conflict['parts'], candidates, references)
    measured_support = conflict['weak_gallery_support'] and query_support is not None
    qc_anchor = _conflict(qr, cr, qc, common, measured_support)
    qr_anchor = _conflict(qc, cr, qr, common, measured_support)
    cr_anchor = _conflict(qc, qr, cr, common, measured_support)
    corroboration = torch.maximum(torch.maximum(qc_anchor, qr_anchor), cr_anchor)
    nonself = candidates[..., None].ne(references[:, None, :]) & native.gt(0.)
    corroboration = corroboration.masked_fill(~nonself, 0.)
    revised = native * (1. - MAX_DISCOUNT * corroboration)
    observable = _separated_agreement(common) > .50
    observed, low, contradicted, on_query = torch.stack((
        (observable & nonself).sum(), (~observable & nonself).sum(), corroboration.gt(0.).sum(),
        corroboration.gt(0.).any(dim=(1, 2)).sum(),
    )).tolist()
    return revised, {
        'q07_edges_with_regional_evidence': observed,
        'q07_edges_without_regional_evidence': low,
        'q07_corroborated_conflicting_edges': contradicted,
        'q07_queries_with_conflict': on_query,
        'q07_query_rows_with_weak_foreground': int(query_support.gt(0.).any(dim=1).sum()) if measured_support else 0,
    }
