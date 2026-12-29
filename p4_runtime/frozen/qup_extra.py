"""QUP methods that reuse the original C50 candidates and eight reference slots."""

import torch


REFERENCE_COUNT = 8


def _balance_votes(native, nonself, evidence, strength):
    active = native.masked_fill(~nonself, 0.)
    total = active.sum(dim=(1, 2), keepdim=True)
    center = (active * evidence).sum(dim=(1, 2), keepdim=True) / total.clamp_min(1.e-12)
    revised = native * (1. + strength[:, None, None] * (evidence - center))
    return torch.where(nonself, revised, native)


def _a4_evidence(direct):
    span = (direct[:, :1] - direct[:, -1:]).clamp_min(1.e-6)
    return ((direct - direct[:, -1:]) / span).clamp(0., 1.)


def _complementary_references(graph, context, native, nonself):
    # Gordo et al. learn which retrieved images to include in an expanded query.
    # https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/6054_ECCV_2020_paper.php
    # Here the A4 query remains fixed. Greedy marginal coverage promotes reliable
    # slots that explain extra non-reference candidates. Redundant winners and
    # weak references with no meaningful coverage increment should get no boost.
    direct = graph['global_scores']
    reference_scores = direct[:, :REFERENCE_COUNT]
    reliability = (reference_scores / reference_scores[:, :1].clamp_min(1.e-12)).clamp(0., 1.)
    affinity = native[:, REFERENCE_COUNT:] / reference_scores[:, None].clamp_min(1.e-12)
    surplus = (affinity - affinity.mean(dim=2, keepdim=True)).clamp_min(0.)
    witness_weight = .25 + .75 * _a4_evidence(direct)[:, REFERENCE_COUNT:]
    cameras = context.get('gallery_cameras')
    if cameras is not None:
        witness_cameras = cameras[graph['candidate_indices'][:, REFERENCE_COUNT:]]
        camera_count = witness_cameras[..., None].eq(witness_cameras[:, None, :]).sum(dim=2)
        witness_weight = witness_weight / camera_count.to(native.dtype).sqrt()
    support = surplus * witness_weight[..., None] * reliability[:, None]
    total_support = support.sum(dim=1)
    covered = support.new_zeros(support.shape[:2])
    selected = torch.zeros_like(reliability, dtype=torch.bool)
    novelty = torch.zeros_like(reliability)
    best_gain = torch.zeros_like(reliability[:, 0])
    for _ in range(3):
        gain = (support - covered[..., None]).clamp_min(0.).sum(dim=1)
        winner = gain.masked_fill(selected, -1.).argmax(dim=1, keepdim=True)
        marginal = gain.gather(1, winner)
        separate = marginal / total_support.gather(1, winner).clamp_min(1.e-12)
        novelty.scatter_(1, winner, separate * reliability.gather(1, winner))
        selected.scatter_(1, winner, True)
        profile = support.gather(2, winner[:, None].expand(-1, support.shape[1], -1)).squeeze(2)
        covered = torch.maximum(covered, profile)
        best_gain = torch.maximum(best_gain, marginal.squeeze(1))
    strength = .28 * (best_gain / (.04 * witness_weight.sum(dim=1))).clamp(0., 1.)
    revised = _balance_votes(native, nonself, novelty[:, None, :], strength)
    selected_count = novelty.gt(0.).sum(dim=1)
    supported, multiple, promoted = torch.stack((selected_count.gt(0).sum(), selected_count.gt(1).sum(),
                                                 selected_count.sum())).tolist()
    return revised, {
        'q02_queries_with_witness_coverage': supported,
        'q02_queries_with_complementary_references': multiple,
        'q02_selected_reference_slots': promoted,
    }


def _identity_hypotheses(graph, context, native, nonself):
    # Zhong et al. encode reciprocal neighborhoods for Jaccard re-ranking.
    # https://openaccess.thecvf.com/content_cvpr_2017/html/Zhong_Re-Ranking_Person_Re-Identification_CVPR_2017_paper.html
    # A4.2 probes competing seed groups in the query diffusion. The two soft
    # hypotheses here operate on QUP edges only. Each must have independent
    # witnesses and support from the query. Single or weak modes keep native votes.
    gallery = context['gallery']
    descriptors = gallery[graph['candidate_indices']]
    appearance = torch.bmm(descriptors, descriptors[:, :REFERENCE_COUNT].transpose(1, 2))
    query_evidence = _a4_evidence(graph['global_scores'])
    to_primary = appearance[:, :, :1]
    relative = appearance[:, REFERENCE_COUNT:] - to_primary[:, REFERENCE_COUNT:]
    witness_weight = .25 + .75 * query_evidence[:, REFERENCE_COUNT:]
    alternative = ((relative - .06) / .12).clamp(0., 1.) * witness_weight[..., None]
    independent = relative.gt(.08).sum(dim=1).ge(2) & relative.lt(-.08).sum(dim=1).ge(2)
    separated = appearance[:, 0].lt(.88)
    eligible = independent & separated & query_evidence[:, :REFERENCE_COUNT].ge(.50)
    quality = alternative.sum(dim=1) * query_evidence[:, :REFERENCE_COUNT]
    rival = quality.masked_fill(~eligible, -1.).argmax(dim=1, keepdim=True)
    to_rival = appearance.gather(2, rival[:, None].expand(-1, appearance.shape[1], -1)).squeeze(2)
    first = ((to_primary.squeeze(2) - to_rival) / .08).sigmoid()
    prior = (first * query_evidence).sum(dim=1) / query_evidence.sum(dim=1).clamp_min(1.e-12)
    viable = eligible.any(dim=1)
    balance = 2. * torch.minimum(prior, 1. - prior)
    strength = .40 * balance * viable
    reference_first = first[:, None, :REFERENCE_COUNT]
    candidate_first = first[..., None]
    evidence = (prior[:, None, None] * candidate_first * reference_first
                + (1. - prior[:, None, None]) * (1. - candidate_first) * (1. - reference_first))
    revised = _balance_votes(native, nonself, evidence, strength)
    opposing = candidate_first.gt(.70) & reference_first.lt(.30)
    opposing |= candidate_first.lt(.30) & reference_first.gt(.70)
    groups, conflicts = torch.stack((viable.sum(), (opposing & nonself & viable[:, None, None]).sum())).tolist()
    return revised, {'q04_queries_with_competing_hypotheses': groups, 'q04_cross_hypothesis_edges': conflicts}


def _relative_identity_hypotheses(graph, context, native, nonself):
    # The original absolute separation test did not activate on any development fold.
    # Estimate split quality from standardized, opposing candidate supports.
    descriptors = context['gallery'][graph['candidate_indices']]
    appearance = torch.bmm(descriptors, descriptors[:, :REFERENCE_COUNT].transpose(1, 2))
    direct = _a4_evidence(graph['global_scores'])
    tail = appearance[:, REFERENCE_COUNT:]
    differences = tail - tail[:, :, :1]
    uncertainty = differences.square().mean(dim=1, keepdim=True).sqrt().clamp_min(.025)
    standardized = differences / uncertainty
    positive = standardized.gt(.7)
    negative = standardized.lt(-.7)
    cameras = context.get('gallery_cameras')
    if cameras is not None:
        tail_cameras = cameras[graph['candidate_indices'][:, REFERENCE_COUNT:]]
        distinct = tail_cameras[:, :, None].ne(tail_cameras[:, None, :])
        positive_independent = (positive[:, :, None] & positive[:, None, :] & distinct[..., None]).any(dim=(1, 2))
        negative_independent = (negative[:, :, None] & negative[:, None, :] & distinct[..., None]).any(dim=(1, 2))
    else:
        positive_independent, negative_independent = positive.sum(1).ge(2), negative.sum(1).ge(2)
    quality = torch.minimum(positive.sum(1), negative.sum(1)) / float(tail.shape[1])
    axis_strength = (1. - appearance[:, 0]).clamp_min(0.)
    relative_strength = axis_strength / axis_strength.amax(1, keepdim=True).clamp_min(.025)
    supported = positive_independent & negative_independent & relative_strength.ge(.30) & direct[:, :REFERENCE_COUNT].ge(.45)
    rival = (quality * relative_strength * direct[:, :REFERENCE_COUNT]).masked_fill(~supported, -1.).argmax(1, keepdim=True)
    rival_appearance = appearance.gather(2, rival[:, None].expand(-1, appearance.shape[1], -1)).squeeze(2)
    spread = uncertainty.squeeze(1).gather(1, rival)
    first = ((appearance[:, :, 0] - rival_appearance) / spread).sigmoid()
    first_ref = first[:, None, :REFERENCE_COUNT]
    agreement = first[..., None] * first_ref + (1. - first[..., None]) * (1. - first_ref)
    prior = (direct * first).sum(1) / direct.sum(1).clamp_min(1.e-8)
    balanced = 4. * prior * (1. - prior)
    strength = .26 * balanced * supported.any(1)
    revised = _balance_votes(native, nonself, agreement, strength)
    return revised, {'q04_queries_with_competing_hypotheses': int(supported.any(1).sum()),
                     'q04_independent_candidate_splits': int(supported.sum())}


@torch.inference_mode()
def apply_votes(method, graph, context):
    """Redistribute mass among existing edges so B5.2 keeps each slot's identity and rank."""
    methods = {'q02': _complementary_references, 'q04': _identity_hypotheses, 'q04r': _relative_identity_hypotheses}
    native = graph['reference_weights']
    nonself = graph['candidate_indices'][..., None] != graph['reference_indices'][:, None, :]
    return methods[method.lower()](graph, context, native, nonself)
