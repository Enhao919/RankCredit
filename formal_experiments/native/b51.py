"""B5.1 learns both first-hit and full-ranking reference interventions."""

from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from b5 import B5_SETTINGS, FEATURES, FIT_ROLES, _multiplier, _native_votes, _observations, prepare_b5


SETTINGS = dict(B5_SETTINGS, version='b51_dual_reference_intervention_v1', ap_scale=.015,
                rank_head_weight=.55, ap_head_weight=.45)


def _ap(hits, positive_count):
    rank = torch.arange(1, hits.size(-1) + 1, dtype=torch.float64, device=hits.device)
    running = hits.cumsum(dim=-1, dtype=torch.int32)
    return (running * hits / rank).sum(dim=-1) / positive_count[:, None]


def _outcomes(graph, context, votes, query_pids, gallery_pids, query_cameras,
              downstream_full, downstream_head_bonus):
    candidates = graph['candidate_indices']
    full = graph['full_global']
    if (downstream_full is None) != (downstream_head_bonus is None):
        raise ValueError('B5.1 requires both downstream score terms or neither')
    bonus = torch.zeros_like(graph['global_scores'])
    if downstream_full is not None:
        if downstream_full.shape != full.shape or downstream_head_bonus.shape != bonus.shape:
            raise ValueError('Frozen downstream evidence does not follow the A4 candidate graph')
        full = downstream_full
        bonus = downstream_head_bonus

    query_ids, gallery_ids, cameras = (torch.as_tensor(x, dtype=torch.long, device=full.device) for x in
                                       (query_pids, gallery_pids, query_cameras))
    if (query_ids.shape != (len(candidates),) or cameras.shape != query_ids.shape
            or gallery_ids.shape != (full.shape[1],)):
        raise ValueError('B5.1 counterfactual labels must match its fit-only query and gallery')

    same = query_ids[:, None] == gallery_ids
    legal = (gallery_ids >= 0) & ~(same & (cameras[:, None] == context['cameras']))
    good, wrong = legal & same, legal & ~same
    actual = good.any(dim=1) & wrong.any(dim=1) & (query_ids >= 0)
    positive_count = good[actual].sum(dim=1)
    good, wrong, legal = good[actual], wrong[actual], legal[actual]
    c50, full, bonus, votes = candidates[actual], full[actual], bonus[actual], votes[actual]
    direct = graph['global_scores'][actual]

    # Rank the complete gallery, using stable gallery index to break exact score ties.
    # The first arm keeps every nonself vote. Each remaining arm removes one
    # original vote without replacing it or changing the R8 normalization.
    keep = torch.cat((torch.ones((1, 8), dtype=torch.bool, device=full.device),
                      ~torch.eye(8, dtype=torch.bool, device=full.device)))
    candidate_scores = direct[:, None] + (votes[:, None] * keep[None, :, None]).sum(dim=-1) / 8
    candidate_scores = candidate_scores + bonus[:, None]
    complete = full[:, None].expand(-1, 9, -1).clone()
    complete.scatter_(2, c50[:, None].expand(-1, 9, -1), candidate_scores)
    complete.masked_fill_(~legal[:, None], -torch.inf)
    order = complete.argsort(dim=-1, descending=True, stable=True)
    hit = good[:, None].expand_as(order).gather(2, order)
    ap = _ap(hit, positive_count)
    rank = 1 + hit.to(torch.int8).argmax(dim=-1)
    del hit, order

    right = complete.masked_fill(~good[:, None], -torch.inf).amax(dim=-1)
    error = complete.masked_fill(~wrong[:, None], -torch.inf).amax(dim=-1)
    correct_gain = right[:, :1] - right[:, 1:]
    wrong_gain = error[:, :1] - error[:, 1:]
    margin_gain = correct_gain - wrong_gain
    rank_gain = rank[:, 1:] - rank[:, :1]
    hit_gain = (rank[:, :1] == 1).float() - (rank[:, 1:] == 1).float()
    ap_gain = ap[:, :1] - ap[:, 1:]
    signed_rank = (2 * (rank[:, 1:].float().log() - rank[:, :1].float().log())).tanh()
    rank_target = .50 * (margin_gain / .015).tanh() + .25 * signed_rank + .25 * hit_gain
    ap_target = (ap_gain / SETTINGS['ap_scale']).tanh().float()

    outside = torch.ones_like(full, dtype=torch.bool).scatter_(1, c50, False)
    return actual, dict(direct=direct, votes=votes, bonus=bonus, rank_target=rank_target, ap_target=ap_target,
                        ap_retained=ap[:, 0], ap_removed=ap[:, 1:], ap_gain=ap_gain,
                        correct_score_gain=correct_gain, wrong_score_gain=wrong_gain,
                        margin_gain=margin_gain, rank_gain=rank_gain, hit_gain=hit_gain,
                        inside_positive=good.gather(1, c50), inside_negative=wrong.gather(1, c50),
                        outside_positive=full.masked_fill(~(good & outside), -torch.inf).amax(dim=-1),
                        outside_negative=full.masked_fill(~(wrong & outside), -torch.inf).amax(dim=-1))


@torch.no_grad()
def b5_examples(graph, context, query_pids, gallery_pids, query_cameras, *, fit_role, part_scores=None,
                part_visibility=None, downstream_full=None, downstream_head_bonus=None):
    """Measure exact ranking changes in fitting identities only."""
    if fit_role not in FIT_ROLES:
        raise ValueError('B5.1 supervision requires fitting or full-training identities')
    votes = _native_votes(graph)
    features = _observations(graph, context, query_cameras, votes, part_scores, part_visibility)
    actual, measured = _outcomes(graph, context, votes, query_pids, gallery_pids, query_cameras,
                                 downstream_full, downstream_head_bonus)
    packet = {key: value.detach().cpu() for key, value in dict(features=features[actual], **measured).items()}
    return dict(packet, fit_role=fit_role, measured_queries=len(votes), usable_queries=len(measured['direct']),
                uses_frozen_downstream=downstream_full is not None)


class B51(nn.Module):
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

    def forward(self, observations):
        encoded = self.trunk(((observations - self.mean) / self.scale).clamp(-6., 6.))
        return self.rank_head(encoded).squeeze(-1).tanh(), self.ap_head(encoded).squeeze(-1).tanh()


def _consensus(rank, ap, observations):
    # Keep a larger rank share only for queries where deleting the reference
    # actually changes the unlabeled native leader. Neither branch reads IDs.
    rank_share = .35 + .30 * observations[..., FEATURES.index('unlabeled_first_change_on_delete')]
    return rank_share * rank + (1. - rank_share) * ap


def fit_b5(examples_list, device, *, fit_role, batch_size=1024, steps=400, seed=1234):
    """Fit distinct heads to first-hit and full-AP interventions."""
    device = torch.device(device)
    if isinstance(examples_list, dict):
        examples_list = [examples_list]
    if (not examples_list or fit_role not in FIT_ROLES or any(x['fit_role'] != fit_role for x in examples_list)
            or not isinstance(batch_size, int) or batch_size < 1 or not isinstance(steps, int) or steps < 1):
        raise ValueError('B5.1 needs an isolated fitting role and positive training budget')
    downstream = set(item['uses_frozen_downstream'] for item in examples_list)
    if len(downstream) != 1:
        raise ValueError('B5.1 cannot mix intervention scoring protocols')
    fields = ('features', 'direct', 'votes', 'bonus', 'rank_target', 'ap_target', 'inside_positive', 'inside_negative',
              'outside_positive', 'outside_negative')
    tensors = {key: torch.cat([item[key] for item in examples_list]).to(device) for key in fields}
    count = len(tensors['features'])
    if count < 2 or not all(torch.isfinite(tensors[key]).all() for key in ('features', 'rank_target', 'ap_target')):
        raise ValueError('B5.1 cannot fit without finite measured reference interventions')

    torch.manual_seed(seed)
    model = B51().to(device)
    with torch.no_grad():
        model.mean.copy_(tensors['features'].mean(dim=(0, 1)))
        model.scale.copy_(tensors['features'].std(dim=(0, 1), unbiased=False).clamp_min(.005))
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
            indices = torch.randperm(count, generator=generator, device=device)[:actual_batch]
            sample = {key: data[indices] for key, data in tensors.items()}
        predicted_rank, predicted_ap = model(sample['features'])
        rank_loss = F.smooth_l1_loss(predicted_rank, sample['rank_target'], beta=.16)
        ap_loss = F.smooth_l1_loss(predicted_ap, sample['ap_target'], beta=.16)
        weight = _multiplier(_consensus(predicted_rank, predicted_ap, sample['features']))
        score = sample['direct'] + (sample['votes'] * weight[:, None]).sum(dim=-1) / 8 + sample['bonus']
        positive = score.masked_fill(~sample['inside_positive'], -torch.inf).amax(dim=1)
        negative = score.masked_fill(~sample['inside_negative'], -torch.inf).amax(dim=1)
        positive = torch.maximum(positive, sample['outside_positive'])
        negative = torch.maximum(negative, sample['outside_negative'])
        ranking = F.softplus((negative - positive) * 20.).mean()
        loss = SETTINGS['rank_head_weight'] * rank_loss + SETTINGS['ap_head_weight'] * ap_loss
        loss = loss + SETTINGS['rank_loss_weight'] * ranking
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.)
        if step == 0:
            before = {name: head.weight.detach().clone() for name, head in
                      (('rank', model.rank_head), ('ap', model.ap_head))}
            head_gradient = {name: float(head.weight.grad.norm()) for name, head in
                             (('rank', model.rank_head), ('ap', model.ap_head))}
        optimizer.step()
        if step == 0:
            first_gradient = float(gradient.item())
            head_update = {name: float((head.weight.detach() - before[name]).abs().max()) for name, head in
                           (('rank', model.rank_head), ('ap', model.ap_head))}
            if not all(0. < value < float('inf') for value in (first_gradient, *head_gradient.values(), *head_update.values())):
                raise RuntimeError('Both B5.1 heads must have finite nonzero live gradients and parameter updates')
        sums += torch.stack((loss.detach(), rank_loss.detach(), ap_loss.detach(), ranking.detach()))

    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elapsed = max(perf_counter() - start, 1.e-9)
    means = (sums / steps).cpu().tolist()
    if not all(float('-inf') < value < float('inf') for value in means):
        raise RuntimeError('B5.1 produced nonfinite training objectives')
    packet = dict(version=SETTINGS['version'], settings=dict(SETTINGS), features=list(FEATURES), fit_role=fit_role,
                  state_dict={name: value.detach().cpu() for name, value in model.state_dict().items()})
    outcomes = {key: torch.cat([item[key].flatten() for item in examples_list])
                for key in ('correct_score_gain', 'wrong_score_gain', 'margin_gain', 'rank_gain', 'hit_gain', 'ap_gain')}
    hit, ap = outcomes['hit_gain'], outcomes['ap_gain']
    summary = dict(fit_role=fit_role, measured_queries=sum(item['measured_queries'] for item in examples_list),
                   usable_queries=count, reference_interventions=count*8, supervision='exact complete-gallery AP',
                   uses_frozen_downstream=downstream.pop(), batch_size=actual_batch,
                   effective_feature_shape=[actual_batch, 8, len(FEATURES)], updates=steps, seconds=elapsed,
                   queries_per_second=actual_batch*steps/elapsed, seed=seed, first_gradient_norm=first_gradient,
                   first_parameter_delta_max=max(head_update.values()), head_gradient_norms=head_gradient,
                   head_parameter_delta_max=head_update, loss_mean=means[0], rank_intervention_loss_mean=means[1],
                   ap_intervention_loss_mean=means[2], ranking_loss_mean=means[3],
                   outcome_means={key: float(value.double().mean()) for key, value in outcomes.items()},
                   positive_hit_interventions=int((hit > 0).sum()), negative_hit_interventions=int((hit < 0).sum()),
                   positive_ap_interventions=int((ap > 1.e-12).sum()), negative_ap_interventions=int((ap < -1.e-12).sum()),
                   hit_ap_conflicts=int(((hit * ap) < -1.e-12).sum()))
    if device.type == 'cuda':
        summary['peak_allocated_mib'] = torch.cuda.max_memory_allocated(device) / 2**20
        summary['peak_reserved_mib'] = torch.cuda.max_memory_reserved(device) / 2**20
    return packet, summary


def load_b5(packet, device):
    if (packet.get('version') != SETTINGS['version'] or packet.get('settings') != SETTINGS
            or packet.get('features') != list(FEATURES) or packet.get('fit_role') not in FIT_ROLES):
        raise ValueError('The B5.1 state must match the double-head model and its fitted feature definition')
    model = B51().to(device)
    model.load_state_dict(packet['state_dict'], strict=True)
    return model.eval()


@torch.no_grad()
def score_b5(graph, context, model, query_cameras, *, part_scores=None, part_visibility=None):
    """Merge the two observable heads and adjust bounded nonself votes only."""
    native = _native_votes(graph)
    observations = _observations(graph, context, query_cameras, native, part_scores, part_visibility)
    rank, ap = model(observations)
    weight = _multiplier(_consensus(rank, ap, observations))
    votes = native * weight[:, None]
    old_mass = native.sum()
    delta = (votes - native).sum(dim=-1).abs() / 8
    disagree = (rank * ap) < 0
    return graph['global_scores'] + votes.sum(dim=-1) / 8, dict(
        queries=len(native), activated_queries=int((delta.amax(dim=-1) > 1.e-6).sum()),
        reference_votes_strengthened=int((weight > 1 + 1.e-6).sum()),
        reference_votes_discounted=int((weight < 1 - 1.e-6).sum()), original_nonself_mass=float(old_mass),
        output_nonself_mass=float(votes.sum()), disagreeing_heads=int(disagree.sum()),
        disagreement_queries=int(disagree.any(dim=1).sum()), rank_head_abs_mean=float(rank.abs().mean()),
        ap_head_abs_mean=float(ap.abs().mean()))
