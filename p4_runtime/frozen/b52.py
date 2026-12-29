"""B5.2 learns candidate-specific nonself QUP votes from exact point deletions."""

from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from b5 import B5_SETTINGS, FIT_ROLES, _multiplier, _native_votes, prepare_b5


SETTINGS = dict(B5_SETTINGS, version='b52_candidate_reference_intervention_v1', width=24,
                competitors=4, ap_scale=.015, rank_head_weight=.55, ap_head_weight=.45)
FEATURES = (
    'query_candidate', 'relative_query_candidate', 'query_reference', 'relative_query_reference',
    'candidate_position', 'reference_position', 'candidate_reference_cosine', 'native_vote',
    'relative_reference_vote', 'other_reference_mean', 'other_reference_peak', 'relative_other_ref_mean',
    'strong_rival_vote', 'conflicting_rival_vote', 'vote_above_rival', 'rival_support_disagreement',
    'same_query_candidate_camera', 'same_query_reference_camera', 'same_candidate_reference_camera',
    'candidate_density', 'reference_density', 'reference_reciprocal_density',
    'visible_part_evidence', 'part_visibility', 'part_information_available',
)


def _observations(graph, context, query_cameras, votes, part_scores, part_visibility):
    candidates = graph['candidate_indices']
    refs = graph['reference_indices']
    direct = graph['global_scores']
    q_cameras = torch.as_tensor(query_cameras, device=direct.device, dtype=torch.long)
    if q_cameras.shape != (len(direct),):
        raise ValueError('Candidate-conditioned features must follow the query-camera order')
    gallery = context['gallery']
    cameras = context['cameras']
    q_ref = graph['full_global'].gather(1, refs)
    q_relative = (direct - direct[:, :1]) / (direct[:, :1] - direct[:, -1:]).clamp_min(.0125)
    q_ref_relative = (q_ref - q_ref[:, :1]) / (q_ref[:, :1] - q_ref[:, -1:]).clamp_min(.0125)
    c_pos = torch.arange(50, dtype=direct.dtype, device=direct.device)[None, :] / 49
    r_pos = torch.arange(8, dtype=direct.dtype, device=direct.device)[None, :] / 7
    c_features, r_features = gallery[candidates], gallery[refs]
    pair_cosine = torch.bmm(c_features, r_features.transpose(1, 2))
    nonself = candidates[..., None] != refs[:, None]
    others = (votes.sum(dim=-1, keepdim=True) - votes).clamp_min(0.)
    n_others = nonself.sum(dim=-1, keepdim=True) - nonself.to(torch.int64)
    other_mean = others / n_others.clamp_min(1)
    peak = votes.topk(2, dim=-1)
    other_peak = torch.where(peak.indices[..., :1] == torch.arange(8, device=direct.device),
                             peak.values[..., 1:2], peak.values[..., :1])

    # A rival can receive high support from this reference while its appearance
    # and the remainder of its reference evidence conflict with this candidate.
    # The observable comparison uses the most competitive native QUP candidates.
    native_head = direct + votes.sum(dim=-1) / 8
    by_gallery = candidates.argsort(dim=1)
    ranked = native_head.gather(1, by_gallery).argsort(dim=1, descending=True, stable=True)
    rival_pos = by_gallery.gather(1, ranked[:, :SETTINGS['competitors']])
    rival_index = candidates.gather(1, rival_pos)
    rival_cosine = torch.bmm(c_features, gallery[rival_index].transpose(1, 2))
    separation = ((1. - rival_cosine) / .35).clamp(0., 1.)
    rival_score = native_head.gather(1, rival_pos)
    competitive = (-(native_head[..., None] - rival_score[:, None]).clamp_min(0.) / .045).exp()
    competitive = competitive * (candidates[..., None] != rival_index[:, None])
    feature_indices = rival_pos[..., None].expand(-1, -1, 8)
    rival_vote = votes.gather(1, feature_indices)[:, None]
    rival_other = other_mean.gather(1, feature_indices)[:, None]
    disagreement = ((other_mean[..., None, :] - rival_other).abs() / .14).clamp(0., 1.)
    strong_rival = (rival_vote * competitive[..., None]).amax(dim=2)
    softness = .40 * separation[..., None] + .60 * disagreement
    conflicting_rival = (rival_vote * competitive[..., None] * softness).amax(dim=2)
    rival_disagreement = (disagreement * competitive[..., None]).amax(dim=2)
    c_cam, r_cam = cameras[candidates], cameras[refs]

    if part_scores is None and part_visibility is None:
        part = torch.zeros_like(direct)
        visibility = torch.zeros_like(direct)
        available = torch.zeros_like(direct)
    elif (part_scores is not None and part_visibility is not None and part_scores.shape == direct.shape
          and part_visibility.shape == direct.shape):
        visibility = part_visibility.to(direct).clamp(0., 1.)
        part = part_scores.to(direct).clamp(-1., 1.) * visibility
        available = torch.ones_like(direct)
    else:
        raise ValueError('Candidate part evidence and visibility must both align with C50')

    return torch.stack(torch.broadcast_tensors(
        direct[..., None], q_relative[..., None], q_ref[:, None], q_ref_relative[:, None],
        c_pos[..., None], r_pos[:, None], pair_cosine, votes, votes - votes.mean(dim=1, keepdim=True),
        other_mean, other_peak, votes - other_mean, strong_rival, conflicting_rival, votes - conflicting_rival,
        rival_disagreement, (c_cam == q_cameras[:, None]).to(direct)[..., None],
        (r_cam == q_cameras[:, None]).to(direct)[:, None], (c_cam[..., None] == r_cam[:, None]).to(direct),
        context['density'][candidates][..., None], context['density'][refs][:, None], context['mutual'][refs][:, None],
        part[..., None], visibility[..., None], available[..., None],
    ), dim=-1)


def _keys(scores, gallery_indices, gallery_count):
    """Sort exact float32 scores, with smaller gallery indices winning ties."""
    if scores.dtype != torch.float32:
        raise ValueError('Exact candidate-edge intervention requires native float32 scores')
    bits = scores.contiguous().view(torch.int32).to(torch.int64)
    # Monotone IEEE-754 binary32 order. Positive zero and negative zero agree.
    code = torch.where(bits < 0, -bits, bits + 2**31)
    return code * (gallery_count + 1) + gallery_count - gallery_indices


def _point_deletion(full, direct, bonus, votes, c50, good, wrong):
    """Exact keep-minus-delete labels for every candidate/reference edge."""
    _, gallery_count = full.shape
    legal = good | wrong
    full = full.clone()
    candidate_scores = direct + votes.sum(dim=-1) / 8 + bonus
    full.scatter_(1, c50, candidate_scores)
    full_keys = _keys(full, torch.arange(gallery_count, device=full.device), gallery_count)
    full_keys.masked_fill_(~legal, -1)
    sorted_keys, order = (-full_keys).sort(dim=1)
    original_keys = full_keys.gather(1, c50)[..., None]
    ranks_by_index = torch.empty_like(order).scatter_(
        1, order, torch.arange(1, gallery_count + 1, device=full.device).expand_as(order))
    old_rank = ranks_by_index.gather(1, c50)[..., None]
    keep = ~torch.eye(8, dtype=torch.bool, device=full.device)
    removed = direct[..., None] + (votes[..., None, :] * keep).sum(dim=-1) / 8 + bonus[..., None]
    new_keys = _keys(removed, c50[..., None], gallery_count)
    old_before = torch.searchsorted(sorted_keys, -new_keys.flatten(1).contiguous()).reshape_as(votes)
    # Remove the original copy of the candidate before inserting its new score.
    new_rank = old_before + 1 - (original_keys > new_keys).to(torch.int64)
    valid_edges = legal.gather(1, c50)[..., None] & (votes > 0.)
    new_rank = torch.where(valid_edges, new_rank, old_rank)

    ranked_good = good.gather(1, order)
    positive_prefix = ranked_good.cumsum(dim=1, dtype=torch.float64)
    ranks = torch.arange(1, gallery_count + 1, device=full.device)
    earlier_rank = (ranks - 1).clamp_min(1)
    before = positive_prefix / ranks
    # Positives between the two positions all move up one slot. Their positive
    # prefix also drops by one if the moved candidate is itself positive.
    shifted_negative = ((positive_prefix / earlier_rank - before) * ranked_good).cumsum(dim=1)
    shifted_positive = (((positive_prefix - 1) / earlier_rank - before) * ranked_good).cumsum(dim=1)
    old_index = old_rank.squeeze(-1) - 1
    new_index = new_rank.flatten(1) - 1
    old_positive_count = positive_prefix.gather(1, old_index)[..., None]
    new_positive_count = positive_prefix.gather(1, new_index).reshape_as(votes)
    gap_negative = shifted_negative.gather(1, new_index).reshape_as(votes) - shifted_negative.gather(1, old_index)[..., None]
    gap_positive = shifted_positive.gather(1, new_index).reshape_as(votes) - shifted_positive.gather(1, old_index)[..., None]
    target_positive = good.gather(1, c50)[..., None]
    own_change = new_positive_count / new_rank - old_positive_count / old_rank
    ap_gain = -torch.where(target_positive, gap_positive + own_change, gap_negative) / positive_prefix[:, -1, None, None]

    first_two = ranks.masked_fill(~ranked_good, gallery_count + 1).topk(2, largest=False).values
    first = first_two[:, :1, None]
    second = first_two[:, 1:, None]
    was_first_match = target_positive & (old_rank == first)
    promoted_match = (~target_positive) & (old_rank < first) & (first <= new_rank)
    new_first = torch.where(was_first_match, torch.minimum(new_rank, second - 1),
                            torch.where(promoted_match, first - 1, first))
    rank_gain = new_first - first
    hit_gain = (first == 1).float() - (new_first == 1).float()

    # Monotone removals can only change a class maximum when its winner moves.
    # A tie for the original maximum permits the second score to keep it intact.
    best_good = full.masked_fill(~good, -torch.inf).topk(2, dim=1)
    best_wrong = full.masked_fill(~wrong, -torch.inf).topk(2, dim=1)
    correct_gain = torch.where(c50[..., None] == best_good.indices[:, :1, None],
                               best_good.values[:, :1, None] - torch.maximum(removed, best_good.values[:, 1:, None]), 0.)
    wrong_gain = torch.where(c50[..., None] == best_wrong.indices[:, :1, None],
                             best_wrong.values[:, :1, None] - torch.maximum(removed, best_wrong.values[:, 1:, None]), 0.)
    margin_gain = correct_gain - wrong_gain
    rank_evidence = (2. * (new_first.float().log() - first.float().log())).tanh()
    rank_target = .45 * (margin_gain / .015).tanh() + .35 * rank_evidence + .20 * hit_gain
    ap_target = (ap_gain / SETTINGS['ap_scale']).tanh().float()

    outside = torch.ones_like(legal).scatter_(1, c50, False)
    return dict(valid_edges=valid_edges, ap_gain=ap_gain.masked_fill(~valid_edges, 0.),
                rank_gain=rank_gain.masked_fill(~valid_edges, 0), hit_gain=hit_gain.masked_fill(~valid_edges, 0.),
                margin_gain=margin_gain.masked_fill(~valid_edges, 0.),
                rank_target=rank_target.masked_fill(~valid_edges, 0.), ap_target=ap_target.masked_fill(~valid_edges, 0.),
                inside_positive=target_positive.squeeze(-1), inside_negative=wrong.gather(1, c50),
                outside_positive=full.masked_fill(~(good & outside), -torch.inf).amax(dim=1),
                outside_negative=full.masked_fill(~(wrong & outside), -torch.inf).amax(dim=1))


@torch.no_grad()
def b5_examples(graph, context, query_pids, gallery_pids, query_cameras, *, fit_role, part_scores=None,
                part_visibility=None, downstream_full=None, downstream_head_bonus=None):
    """Fit-only graph observations and exact candidate-conditional labels."""
    if fit_role not in FIT_ROLES:
        raise ValueError('B5.2 uses supervised interventions only on fitting and full-training identities')
    full, direct, c50 = graph['full_global'], graph['global_scores'], graph['candidate_indices']
    bonus = torch.zeros_like(direct)
    if (downstream_full is None) != (downstream_head_bonus is None):
        raise ValueError('A B5.2 downstream intervention needs both frozen score tensors')
    if downstream_full is not None:
        if downstream_full.shape != full.shape or downstream_head_bonus.shape != direct.shape:
            raise ValueError('The downstream evidence must match the A4 candidate graph')
        full = downstream_full
        bonus = downstream_head_bonus
    qi, gi, qc = (torch.as_tensor(x, dtype=torch.long, device=full.device) for x in
                  (query_pids, gallery_pids, query_cameras))
    if qi.shape != (len(c50),) or qc.shape != qi.shape or gi.shape != (full.shape[1],):
        raise ValueError('B5.2 fitting labels do not follow the sealed query and gallery rosters')
    same = qi[:, None] == gi
    legal = (gi >= 0) & ~(same & (qc[:, None] == context['cameras']))
    good, wrong = same & legal, ~same & legal
    fitting = good.any(dim=1) & wrong.any(dim=1) & (qi >= 0)
    native = _native_votes(graph)
    features = _observations(graph, context, query_cameras, native, part_scores, part_visibility)[fitting]
    measured = _point_deletion(full[fitting], direct[fitting], bonus[fitting], native[fitting],
                               c50[fitting], good[fitting], wrong[fitting])
    tensors = dict(features=features, direct=direct[fitting], bonus=bonus[fitting], votes=native[fitting], **measured)
    return dict({key: value.detach().cpu() for key, value in tensors.items()}, fit_role=fit_role,
                measured_queries=len(c50), usable_queries=len(features), uses_frozen_downstream=downstream_full is not None)


class B52(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean', torch.zeros(len(FEATURES)))
        self.register_buffer('scale', torch.ones(len(FEATURES)))
        self.trunk = nn.Sequential(nn.Linear(len(FEATURES), SETTINGS['width']), nn.GELU())
        self.rank_head = nn.Linear(SETTINGS['width'], 1)
        self.ap_head = nn.Linear(SETTINGS['width'], 1)
        for head in (self.rank_head, self.ap_head):
            nn.init.normal_(head.weight, std=.008)
            nn.init.zeros_(head.bias)

    def forward(self, observed):
        hidden = self.trunk(((observed - self.mean) / self.scale).clamp(-6., 6.))
        return self.rank_head(hidden).squeeze(-1).tanh(), self.ap_head(hidden).squeeze(-1).tanh()


def _fuse(rank, ap, features):
    # The raw C50 position is observable even when the candidate is re-ordered.
    rank_fraction = .65 - .30 * features[..., FEATURES.index('candidate_position')].clamp(0., 1.)
    return rank_fraction * rank + (1. - rank_fraction) * ap


def fit_b5(examples_list, device, *, fit_role, batch_size=1024, steps=400, seed=1234):
    """Fit two outcome heads over the exact eligible edge population."""
    device = torch.device(device)
    if isinstance(examples_list, dict):
        examples_list = [examples_list]
    if (not examples_list or fit_role not in FIT_ROLES or any(x['fit_role'] != fit_role for x in examples_list)
            or not isinstance(batch_size, int) or batch_size < 1 or not isinstance(steps, int) or steps < 1):
        raise ValueError('B5.2 requires positive training budgets and a consistent sealed fit role')
    downstream = set(item['uses_frozen_downstream'] for item in examples_list)
    if len(downstream) != 1:
        raise ValueError('B5.2 fitting packets must share the same frozen downstream scoring')
    fields = ('features', 'direct', 'bonus', 'votes', 'valid_edges', 'rank_target', 'ap_target',
              'inside_positive', 'inside_negative', 'outside_positive', 'outside_negative')
    tensors = {name: torch.cat([item[name] for item in examples_list]).to(device) for name in fields}
    count = len(tensors['features'])
    valid = tensors['valid_edges']
    if (count < 2 or int(valid.sum()) < 2 or
            not all(torch.isfinite(tensors[key]).all() for key in ('features', 'rank_target', 'ap_target'))):
        raise ValueError('B5.2 fitting lacks finite eligible point deletions')

    torch.manual_seed(seed)
    model = B52().to(device)
    with torch.no_grad():
        observed = tensors['features'][valid]
        model.mean.copy_(observed.mean(dim=0))
        model.scale.copy_(observed.std(dim=0, unbiased=False).clamp_min(.005))
        del observed
    optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS['learning_rate'])
    generator = torch.Generator(device=device).manual_seed(seed)
    actual_batch = min(batch_size, count)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = perf_counter()
    sums = torch.zeros(4, device=device)
    for step in range(steps):
        sample = tensors
        if actual_batch < count:
            rows = torch.randperm(count, generator=generator, device=device)[:actual_batch]
            sample = {key: value[rows] for key, value in tensors.items()}
        features = sample['features']
        rank, ap = model(features)
        supervised = sample['valid_edges']
        priority = supervised * (1. + 2. * ((sample['rank_target'].abs() + sample['ap_target'].abs()) > 1.e-5))
        norm = priority.sum().clamp_min(1.)
        rank_error = (F.smooth_l1_loss(rank, sample['rank_target'], beta=.16, reduction='none') * priority).sum() / norm
        ap_error = (F.smooth_l1_loss(ap, sample['ap_target'], beta=.16, reduction='none') * priority).sum() / norm
        weight = _multiplier(_fuse(rank, ap, features))
        scores = sample['direct'] + (sample['votes'] * weight).sum(dim=-1) / 8 + sample['bonus']
        positive = scores.masked_fill(~sample['inside_positive'], -torch.inf).amax(dim=1)
        negative = scores.masked_fill(~sample['inside_negative'], -torch.inf).amax(dim=1)
        positive = torch.maximum(positive, sample['outside_positive'])
        negative = torch.maximum(negative, sample['outside_negative'])
        ranking = F.softplus(20. * (negative - positive)).mean()
        loss = SETTINGS['rank_head_weight'] * rank_error + SETTINGS['ap_head_weight'] * ap_error
        loss = loss + SETTINGS['rank_loss_weight'] * ranking
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.)
        if step == 0:
            heads = {'rank': model.rank_head, 'ap': model.ap_head}
            before = {name: head.weight.detach().clone() for name, head in heads.items()}
            head_gradient = {name: float(head.weight.grad.norm()) for name, head in heads.items()}
        optimizer.step()
        if step == 0:
            first_gradient = float(gradient)
            head_update = {name: float((head.weight.detach() - before[name]).abs().max()) for name, head in heads.items()}
            if not all(0. < value < float('inf') for value in (first_gradient, *head_gradient.values(), *head_update.values())):
                raise RuntimeError('B5.2 candidate-edge heads must both have finite gradients and live parameter updates')
        sums += torch.stack((loss.detach(), rank_error.detach(), ap_error.detach(), ranking.detach()))

    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elapsed = max(perf_counter() - start, 1.e-9)
    means = (sums / steps).cpu().tolist()
    if not all(float('-inf') < value < float('inf') for value in means):
        raise RuntimeError('B5.2 produced nonfinite training objectives')
    packet = dict(version=SETTINGS['version'], settings=dict(SETTINGS), features=list(FEATURES), fit_role=fit_role,
                  state_dict={name: value.detach().cpu() for name, value in model.state_dict().items()})
    outcomes = {key: torch.cat([item[key][item['valid_edges']] for item in examples_list])
                for key in ('hit_gain', 'rank_gain', 'margin_gain', 'ap_gain')}
    ap_gain = outcomes['ap_gain']
    wrong_support = sum(int((item['valid_edges'] & item['inside_negative'][..., None] &
                             (item['ap_gain'] < -1.e-12)).sum()) for item in examples_list)
    summary = dict(fit_role=fit_role, measured_queries=sum(item['measured_queries'] for item in examples_list),
                   usable_queries=count, reference_interventions=len(ap_gain), supervision='exact point-deletion full AP',
                   uses_frozen_downstream=downstream.pop(), batch_size=actual_batch,
                   effective_feature_shape=[actual_batch, 50, 8, len(FEATURES)], updates=steps, seconds=elapsed,
                   queries_per_second=actual_batch*steps/elapsed, seed=seed, first_gradient_norm=first_gradient,
                   first_parameter_delta_max=max(head_update.values()), head_gradient_norms=head_gradient,
                   head_parameter_delta_max=head_update, loss_mean=means[0], rank_intervention_loss_mean=means[1],
                   ap_intervention_loss_mean=means[2], ranking_loss_mean=means[3],
                   outcome_means={key: float(value.double().mean()) for key, value in outcomes.items()},
                   positive_ap_interventions=int((ap_gain > 1.e-12).sum()),
                   negative_ap_interventions=int((ap_gain < -1.e-12).sum()), harmful_negative_edges=wrong_support,
                   positive_hit_interventions=int((outcomes['hit_gain'] > 0.).sum()),
                   negative_hit_interventions=int((outcomes['hit_gain'] < 0.).sum()))
    if device.type == 'cuda':
        summary['peak_allocated_mib'] = torch.cuda.max_memory_allocated(device) / 2**20
        summary['peak_reserved_mib'] = torch.cuda.max_memory_reserved(device) / 2**20
    return packet, summary


def load_b5(packet, device):
    if (packet.get('version') != SETTINGS['version'] or packet.get('settings') != SETTINGS
            or packet.get('features') != list(FEATURES) or packet.get('fit_role') not in FIT_ROLES):
        raise ValueError('B5.2 state does not match its candidate/reference topology or fit recipe')
    model = B52().to(device)
    model.load_state_dict(packet['state_dict'], strict=True)
    return model.eval()


@torch.no_grad()
def score_b5(graph, context, model, query_cameras, *, part_scores=None, part_visibility=None):
    """Keep direct affinities and change only each candidate's nonself reference votes."""
    native = _native_votes(graph)
    features = _observations(graph, context, query_cameras, native, part_scores, part_visibility)
    rank, ap = model(features)
    weight = _multiplier(_fuse(rank, ap, features))
    active_edges = native > 0.
    votes = native * weight
    change = (votes - native).abs()
    varying = weight.masked_fill(~active_edges, -torch.inf).amax(dim=1)
    varying = varying - weight.masked_fill(~active_edges, torch.inf).amin(dim=1)
    rival = features[..., FEATURES.index('conflicting_rival_vote')]
    return graph['global_scores'] + votes.sum(dim=-1) / 8, dict(
        queries=len(native), activated_queries=int((change.amax(dim=(1, 2)) > 1.e-6).sum()),
        reference_votes_strengthened=int((active_edges & (weight > 1. + 1.e-6)).sum()),
        reference_votes_discounted=int((active_edges & (weight < 1. - 1.e-6)).sum()),
        candidate_specific_references=int((varying > 1.e-6).sum()),
        references_with_mixed_effect=int(((active_edges & (weight > 1. + 1.e-6)).any(dim=1) &
                                         (active_edges & (weight < 1. - 1.e-6)).any(dim=1)).sum()),
        amplified_rival_edges=int((active_edges & (rival > native) & (weight > 1. + 1.e-6)).sum()),
        discounted_rival_edges=int((active_edges & (rival > native) & (weight < 1. - 1.e-6)).sum()),
        original_nonself_mass=float(native.sum()), output_nonself_mass=float(votes.sum()))
