"""Q36: signed foreground-strip evidence for direct-score-matched gallery tails."""

import torch
from torch.nn import functional as F

from qup_tail_density import _raw_ceiling


MAX_DELTA = .18
MAX_DISCOUNT = .075
STRIPS = 6
_TAIL_BANDS = (64, 192, 512, 1280)
_QUERY_BATCH = 12
_MAX_AMENDMENTS = 32
_COUNTS = (
    'eligible_outsiders', 'trusted_references', 'trusted_query_strips', 'comparable_strip_cells',
    'positive_evidence_endpoints', 'complementary_positive_endpoints', 'observed_negative_endpoints',
    'blocked_by_incumbent_bound', 'boosted_outsiders', 'discounted_outsiders', 'boosted_complementary_outsiders',
    'active_queries', 'signed_delta_mass', 'absolute_delta_mass',
)


def _regional_inputs(parts, visibility, count, device):
    if (parts.ndim != 3 or parts.shape[:2] != (count, STRIPS) or parts.device != device
            or visibility.shape != (count, STRIPS) or visibility.device != device
            or not parts.is_floating_point() or not bool(torch.isfinite(parts).all())
            or not bool((torch.isfinite(visibility) & visibility.ge(0.) & visibility.le(1.)).all())):
        raise ValueError('Q36 needs aligned six-strip descriptors and real weak foreground support')
    normal = F.normalize(parts.float(), dim=-1)
    support = visibility.float().masked_fill(normal.norm(dim=-1).eq(0.), 0.)
    return normal, support


@torch.inference_mode()
def prepare(gallery, table, gallery_cameras, *, gallery_parts, gallery_visibility):
    count = len(gallery)
    cameras = torch.as_tensor(gallery_cameras, device=gallery.device)
    if gallery.ndim != 2 or count < 50 or cameras.shape != (count,) or len(table) != count:
        raise ValueError('Q36 gallery, cameras and neighborhood table must share the frozen crop order')
    parts, support = _regional_inputs(gallery_parts, gallery_visibility, count, gallery.device)
    center = (parts * support[..., None]).sum(0) / support.sum(0).clamp_min(1.)[..., None]
    centered = parts - center
    support = support.masked_fill(centered.norm(dim=-1).lt(1.e-6), 0.)
    return dict(parts=F.normalize(centered, dim=-1), gallery_support=support, cameras=cameras,
                center=center, pairs=torch.triu_indices(8, 8, offset=1, device=gallery.device))


def _observations(query, references, gallery, endpoints):
    """First source is the query, followed by the two-view gallery witnesses."""
    similarities = []
    for strip in range(STRIPS):
        source = torch.cat((query[:, None, strip], references[:, :, strip]), dim=1)
        endpoints_at_strip = gallery[:, strip][endpoints]
        similarities.append(source @ endpoints_at_strip.transpose(1, 2))
    return torch.stack(similarities, dim=-1)


def _quantiles(values, measured):
    """Estimate the regional alternative distribution within a matched score band."""
    samples = measured.sum(2, keepdim=True)
    ordered = values.masked_fill(~measured, torch.inf).sort(dim=2).values
    quantiles = values.new_tensor([.20, .50, .78])[None, None, :, None]
    index = ((samples - 1).clamp_min(0) * quantiles).floor().long()
    boundaries = ordered.gather(2, index).masked_fill(samples.eq(0), 0.)
    low, center, high = boundaries.unbind(2)
    usable = samples.squeeze(2).ge(6) & (high - low).gt(.012)
    return low, center, high, usable


def _source_trust(query, query_support, references, ref_support, background, background_support, direct):
    measured = (background_support.gt(0.) & query_support[:, None].gt(0.))[:, None]
    _, middle, upper, usable = _quantiles(background[:, :1], measured)
    query_reference = (query[:, None] * references).sum(-1)
    common = torch.minimum(query_support[:, None], ref_support)
    relative = ((query_reference - middle) / (upper - middle).clamp_min(.035) - .35).clamp(0., 1.)
    anchor_strip = relative * common * usable
    span = (direct[:, :1] - direct[:, -1:]).clamp_min(.025)
    native_trust = .68 + .32 * ((direct[:, :8] - direct[:, -1:]) / span).clamp(0., 1.)
    return anchor_strip, anchor_strip.amax(-1) * native_trust


def _separated(evidence):
    evidence_pairs = [torch.minimum(evidence[..., i:i+1], evidence[..., i+2:]).amax(-1)
                      for i in range(STRIPS - 2)]
    return torch.stack(evidence_pairs, dim=-1).amax(-1)


def _band_evidence(similarity, observed, query_vis, anchor_strip, trust, cross_camera, pairs):
    measured = observed.gt(0.)
    low, middle, high, usable = _quantiles(similarity, measured)
    up = ((similarity - high[:, :, None]) / (high - middle).clamp_min(.035)[:, :, None]).clamp(0., 1.)
    down = ((low[:, :, None] - similarity) / (middle - low).clamp_min(.035)[:, :, None]).clamp(0., 1.)
    measurable = measured & usable[:, :, None]
    strength = observed * measurable
    up *= strength
    down *= strength
    query_up, gallery_up = up[:, :1], up[:, 1:]
    query_down, gallery_down = down[:, :1], down[:, 1:]
    shared = measurable[:, :1] & measurable[:, 1:]
    trusted = trust[..., None, None]
    same_region = anchor_strip[:, :, None, :]
    visible_positive = torch.minimum(query_up, gallery_up) * shared
    visible_transfer = gallery_up * (.40 + .60 * query_up) * shared * query_down.lt(.25)
    complement = gallery_up * ~query_vis[:, None, None].gt(0.) * .83
    positive = torch.maximum(visible_transfer, complement) * trusted
    # A poor part match is a contradiction only when the query, reference,
    # and outsider all show that region and the source agrees with the query.
    negative = torch.minimum(query_down, gallery_down) * shared * same_region * trusted
    left, right = pairs
    independent = cross_camera[..., None, None]
    pos_two_views = (torch.minimum(positive[:, left], positive[:, right]) * independent).amax(dim=(1, 3))
    neg_two_views = (torch.minimum(negative[:, left], negative[:, right]) * independent).amax(dim=(1, 3))
    complementary_two_views = (
        torch.minimum(complement[:, left] * trusted[:, left], complement[:, right] * trusted[:, right])
        * independent).amax(dim=(1, 3))
    # The visible query can act as a second viewpoint if the same direction
    # is observed in two separated strips with a trusted reference.
    paired_visible = _separated(visible_positive * same_region * trusted).amax(1)
    paired_conflict = _separated(negative).amax(1)
    return (torch.maximum(pos_two_views, paired_visible),
            torch.maximum(neg_two_views, paired_conflict),
            complementary_two_views, usable.sum())


def _score_block(full, direct, c50, refs, votes, query, query_support, context):
    count = full.shape[1]
    available = torch.ones_like(full, dtype=torch.bool).scatter_(1, c50, False) & full.gt(0.)
    width = min(count - 50, _TAIL_BANDS[-1])
    endpoint = full.masked_fill(~available, -torch.inf).argsort(dim=1, descending=True, stable=True)[:, :width]
    eligible = available.gather(1, endpoint)
    gallery, foreground = context['parts'], context['gallery_support']
    reference = gallery[refs]
    ref_support = foreground[refs]
    background_ids = torch.cat((c50[:, 8:], endpoint[:, :min(width, 64)]), dim=1)
    background_support = foreground[background_ids]
    background_valid = torch.cat((torch.ones_like(c50[:, 8:], dtype=torch.bool),
                                  eligible[:, :min(width, 64)]), dim=1)
    background_support = background_support * background_valid[..., None]
    background = _observations(query, reference[:, :0], gallery, background_ids)
    anchor, trust = _source_trust(query, query_support, reference, ref_support, background, background_support, direct)
    left, right = context['pairs']
    ref_camera = context['cameras'][refs]
    cross_camera = ref_camera[:, left].ne(ref_camera[:, right])
    visibility = torch.cat((query_support[:, None], ref_support), dim=1)
    relation = _observations(query, reference, gallery, endpoint)
    candidate_visibility = foreground[endpoint]
    shared = torch.minimum(visibility[:, :, None], candidate_visibility[:, None]) * eligible[:, None, :, None]
    positive, negative, complement = (full.new_zeros(endpoint.shape) for _ in range(3))
    comparable = torch.zeros((), dtype=torch.long, device=full.device)
    ends = [edge for edge in _TAIL_BANDS if edge + 6 <= width] + [width]
    for start, stop in zip([0] + ends[:-1], ends):
        if start == stop:
            continue
        block = slice(start, stop)
        pos, neg, extra, cells = _band_evidence(
            relation[:, :, block], shared[:, :, block], query_support, anchor, trust, cross_camera, context['pairs'])
        positive[:, block], negative[:, block], complement[:, block] = pos, neg, extra
        comparable += cells

    before = full.gather(1, endpoint)
    native = votes.masked_fill(c50[..., None].eq(refs[:, None]), 0.)
    ceiling = _raw_ceiling(direct, native)
    headroom = (ceiling - before).clamp_min(0.)
    distance = (direct[:, -1:] - before).clamp_min(0.)
    locality = (1. + (distance / .15).square()).reciprocal()
    candidate_support = candidate_visibility.amax(-1)
    boost = MAX_DELTA * (positive - .70 * negative).clamp(0., 1.) * locality * candidate_support
    discount = MAX_DISCOUNT * (negative - .75 * positive).clamp(0., 1.) * locality * candidate_support
    # The same incumbent bound guards both signs. An outsider that could
    # already be the leading result is ineligible even for a discount.
    safe = before.lt(ceiling) & eligible
    change = (torch.minimum(boost, headroom) - torch.minimum(discount, (before - .001).clamp_min(0.))) * safe
    change *= (before + change).ne(before)
    score = (change.abs() * (1 << 22)).round().long() * (count + 1) + count - endpoint
    chosen = score.topk(min(_MAX_AMENDMENTS, width), dim=1).indices
    output = torch.zeros_like(full).scatter_(1, endpoint.gather(1, chosen), change.gather(1, chosen))
    boost_chosen = change.gather(1, chosen).gt(0.)
    counts = torch.stack((eligible.sum(), trust.gt(0.).sum(), anchor.gt(0.).sum(), comparable,
                           positive.gt(0.).sum(), complement.gt(0.).sum(), negative.gt(0.).sum(),
                           ((positive.gt(0.) | negative.gt(0.)) & ~safe & eligible).sum(),
                           output.gt(0.).sum(), output.lt(0.).sum(),
                           (boost_chosen & complement.gather(1, chosen).gt(0.)).sum(),
                           output.ne(0.).any(1).sum(), output.sum(dtype=torch.float64),
                           output.abs().sum(dtype=torch.float64)))
    return output, counts


@torch.inference_mode()
def apply_tail(graph, context):
    """Return signed amendments only for scored outsiders with observed evidence."""
    full, direct, c50, refs, votes = (graph[key] for key in (
        'full_global', 'global_scores', 'candidate_indices', 'reference_indices', 'reference_weights'))
    count = len(full)
    if (not count or full.shape != (count, len(context['parts'])) or full.dtype != torch.float32
            or c50.shape != (count, 50) or direct.shape != c50.shape or refs.shape != (count, 8)
            or votes.shape != (count, 50, 8) or not torch.equal(refs, c50[:, :8])
            or not torch.equal(direct, full.gather(1, c50))):
        raise ValueError('Q36 requires unchanged A4 scores and native C50/R8 inputs')
    parts, support = _regional_inputs(context['query_parts'], context['query_visibility'], count, full.device)
    if parts.shape[1:] != context['center'].shape:
        raise ValueError('Q36 query and gallery must use the same fixed six-strip encoder')
    centered = parts - context['center']
    support = support.masked_fill(centered.norm(dim=-1).lt(1.e-6), 0.)
    query = F.normalize(centered, dim=-1)
    output = torch.empty_like(full)
    totals = torch.zeros(len(_COUNTS), dtype=torch.float64, device=full.device)
    for start in range(0, count, _QUERY_BATCH):
        stop = min(start + _QUERY_BATCH, count)
        b = slice(start, stop)
        output[b], stats = _score_block(full[b], direct[b], c50[b], refs[b], votes[b], query[b], support[b], context)
        totals += stats
    return output, {f'q36_{key}': value if key.endswith('_mass') else int(value)
                    for key, value in zip(_COUNTS, totals.tolist(), strict=True)}
