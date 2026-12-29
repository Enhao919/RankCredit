"""Q25R: condition broad two-view QUP evidence on observed background alternatives."""

import torch

from qup_tail_density import MAX_DELTA, MAX_OUTSIDERS, _raw_ceiling, prepare as _prepare_gallery


_QUERY_BATCH = 28
_BAND_ENDS = (80, 256, 768, 2048)
_MEASURES = (
    'eligible_outsiders', 'comparable_reference_bands', 'informative_reference_bands',
    'raw_upper_tail_edges', 'residual_upper_tail_edges', 'both_upper_tail_edges',
    'cross_camera_reference_pairs', 'independent_reference_pairs', 'compatible_reference_pairs',
    'consensus_outsiders', 'consensus_with_headroom', 'consensus_blocked_by_head',
    'queries_with_tail_evidence', 'outsiders_changed', 'crossed_original_c50_direct_floor',
    'outsider_delta_mass',
)


@torch.inference_mode()
def prepare(gallery, table, gallery_cameras):
    context = _prepare_gallery(gallery, table, gallery_cameras)
    center = context['gallery_center']
    # For any one reference, centering subtracts a constant from its cosine
    # profile. It preserves quantile contrasts while avoiding a large shared
    # offset that can hide small distinctions in clustered embeddings.
    return {**context, 'centered_gallery': (context['gallery'] - center).T.contiguous(),
            'density_center': context['density'].median()}


def _empirical(values, valid, quantiles):
    """Use actual alternatives, excluding C50 and masked gallery rows."""
    size = valid.sum(1, keepdim=True)
    ordered = values.masked_fill(~valid[:, None], torch.inf).sort(dim=-1).values
    percent = values.new_tensor(quantiles)
    indices = ((size - 1).clamp_min(0) * percent).floor().long()
    result = ordered.gather(2, indices[:, None].expand(-1, values.shape[1], -1))
    return result.masked_fill(size[:, None].eq(0), 0.)


def _calibrate(raw, residual, valid):
    usable = valid.sum(1).ge(8)[:, None]
    raw_middle, raw_upper = _empirical(raw, valid, (.50, .76)).unbind(-1)
    residual_middle, residual_upper = _empirical(residual, valid, (.50, .88)).unbind(-1)
    raw_scale = (raw_upper - raw_middle).clamp_min(0.)
    residual_scale = (residual_upper - residual_middle).clamp_min(0.)
    meaningful = usable & raw_scale.gt(4.e-5) & residual_scale.gt(4.e-5)
    raw_excess = (raw - raw_upper[..., None]) / raw_scale[..., None].clamp_min(4.e-5)
    residual_excess = (residual - residual_upper[..., None]) / residual_scale[..., None].clamp_min(4.e-5)
    witnessed = valid[:, None] & meaningful[..., None]
    raw_pass = raw_excess.gt(0.) & witnessed
    residual_pass = residual_excess.gt(0.) & witnessed
    # Both tests must favor the same gallery entry for a given reference.
    support = torch.minimum(raw_excess, 1.35 * residual_excess).clamp(0., 1.) * witnessed
    usable_count = usable.sum() * raw.shape[1]
    return support, torch.stack((usable_count, meaningful.sum(), raw_pass.sum(),
                                  residual_pass.sum(), (raw_pass & residual_pass).sum()))


def _reference_checks(dictionary, head_comparisons, ref_cameras, ref_density, pairs, center):
    left, right = pairs
    left_views, right_views = dictionary[:, left], dictionary[:, right]
    separation = .5 * (left_views - right_views).square().sum(-1)
    cross = ref_cameras[:, left].ne(ref_cameras[:, right])
    local_radius = (1. - .5 * (ref_density[:, left] + ref_density[:, right])).clamp_min(2.e-6)
    independent = cross & separation.gt(.15 * local_radius)
    # Compatibility uses R8's observed C50 alternatives. It remains
    # meaningful when every frozen embedding pair has a high cosine.
    median = head_comparisons.median(dim=2).values
    spread = (head_comparisons - median[..., None]).abs().median(dim=2).values.clamp_min(4.e-5)
    comparison = .5 * (median[:, left] + median[:, right])
    scale = spread[:, left] + spread[:, right]
    shifted = .5 * ((left_views * (right_views - center)).sum(-1)
                    + (right_views * (left_views - center)).sum(-1))
    compatibility = ((shifted - comparison) / scale + .65).clamp(0., 1.)
    compatible = independent & compatibility.gt(0.)
    return compatibility * independent, torch.stack((cross.sum(), independent.sum(), compatible.sum()))


def _score_block(full, direct, candidates, refs, votes, context):
    rows, count = full.shape
    outside = torch.ones_like(full, dtype=torch.bool).scatter_(1, candidates, False) & full.gt(0.)
    # Match alternatives by their original direct-score ranks, with the closest
    # tail compared separately from distant parts of the full gallery.
    ordered = full.masked_fill(~outside, -torch.inf).argsort(dim=1, descending=True, stable=True)[:, :count - 50]
    eligible = outside.gather(1, ordered)
    unit = context['gallery']
    dictionary = unit[refs]
    cosine = (dictionary.flatten(0, 1) @ context['centered_gallery']).reshape(rows, 8, count)
    comparison_ids = candidates[:, None, 8:].expand(-1, 8, -1)
    pair_weight, pair_counts = _reference_checks(
        dictionary, cosine.gather(2, comparison_ids), context['cameras'][refs],
        context['density'][refs], context['pairs'], context['gallery_center'])
    similarity = cosine.gather(2, ordered[:, None].expand(-1, 8, -1))
    gallery_direct = full.gather(1, ordered)
    query_proxy = ((3. - gallery_direct.clamp_min(.2).reciprocal()) * .5).clamp(-1., 1.)
    ref_proxy = ((3. - direct[:, :8].clamp_min(.2).reciprocal()) * .5).clamp(-1., 1.)
    query_proxy = query_proxy - (query_proxy * eligible).sum(1, keepdim=True) / eligible.sum(1, keepdim=True).clamp_min(1.)
    density = context['density'][ordered] - context['density_center']
    # Conditional residual removes broad local crowding and similarity that
    # the original query already predicts. The empirical band sets its origin.
    residual = similarity - .32 * density[:, None] - .64 * ref_proxy[..., None] * query_proxy[:, None]
    span = (direct[:, :1] - direct[:, -1:]).clamp_min(.025)
    anchor = .60 + .40 * ((direct[:, :8] - direct[:, -1:]) / span).clamp(0., 1.)
    left, right = context['pairs']
    ends = [edge for edge in _BAND_ENDS if edge + 8 <= ordered.shape[1]] + [ordered.shape[1]]
    consensus = torch.zeros_like(gallery_direct)
    band_counts = full.new_zeros(5, dtype=torch.float64)
    for start, stop in zip([0] + ends[:-1], ends):
        if start == stop:
            continue
        selected = slice(start, stop)
        evidence, counts = _calibrate(similarity[:, :, selected], residual[:, :, selected], eligible[:, selected])
        band_counts += counts
        evidence *= anchor[..., None]
        joint = torch.minimum(evidence[:, left], evidence[:, right]) * pair_weight[..., None]
        consensus[:, selected] = joint.amax(1)

    native = votes.masked_fill(candidates[..., None].eq(refs[:, None]), 0.)
    headroom = (_raw_ceiling(direct, native) - gallery_direct).clamp_min(0.)
    distance = (direct[:, -1:] - gallery_direct).clamp_min(0.)
    locality = (1. + (distance / (.16 + .60 * span)).square()).reciprocal()
    proposed = (MAX_DELTA * consensus * locality).clamp_max(MAX_DELTA)
    delta = torch.minimum(proposed, headroom) * eligible
    delta *= (gallery_direct + delta).ne(gallery_direct)
    # Apply the fixed budget after testing all outsiders; ties follow the
    # original physical gallery ordering, independent of the rank-band layout.
    priority = (delta * (1 << 21)).round().long() * (count + 1) + count - ordered
    keep = priority.topk(min(MAX_OUTSIDERS, ordered.shape[1]), dim=1).indices
    output = torch.zeros_like(full).scatter_(1, ordered.gather(1, keep), delta.gather(1, keep))
    active = output.gt(0.)
    support = consensus.gt(0.) & eligible
    crosses = active & full.le(direct[:, -1:]) & (full + output).gt(direct[:, -1:])
    counts = torch.cat((eligible.sum().reshape(1), band_counts, pair_counts, torch.stack((
        support.sum(), (support & headroom.gt(0.)).sum(), (support & headroom.eq(0.)).sum(),
        active.any(1).sum(), active.sum(), crosses.sum(), output.sum(dtype=torch.float64)))))
    return output, counts


@torch.inference_mode()
def apply_tail(graph, context):
    """Return a bounded delta only for outsiders, with diagnostic gate counts."""
    full, direct, candidates, refs, votes = (graph[key] for key in (
        'full_global', 'global_scores', 'candidate_indices', 'reference_indices', 'reference_weights'))
    count = len(full)
    if (not count or full.shape != (count, len(context['gallery'])) or full.dtype != torch.float32
            or full.device != context['gallery'].device or candidates.shape != (count, 50)
            or direct.shape != candidates.shape or refs.shape != (count, 8) or votes.shape != (count, 50, 8)
            or not torch.equal(refs, candidates[:, :8]) or not torch.equal(direct, full.gather(1, candidates))):
        raise ValueError('Q25R requires original post-A4 C50/R8 and its native votes')
    output = torch.empty_like(full)
    totals = torch.zeros(len(_MEASURES), dtype=torch.float64, device=full.device)
    for start in range(0, count, _QUERY_BATCH):
        stop = min(start + _QUERY_BATCH, count)
        block = slice(start, stop)
        output[block], quantities = _score_block(
            full[block], direct[block], candidates[block], refs[block], votes[block], context)
        totals += quantities
    values = totals.tolist()
    return output, {f'q25r_{key}': value if key == 'outsider_delta_mass' else int(value)
                    for key, value in zip(_MEASURES, values, strict=True)}
