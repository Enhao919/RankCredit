"""Q19 allocates a query's fixed QUP vote mass using full-list AP supervision."""

from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F


SCHEMA = 'stage5.q19.full_gallery_ap_swap.v1'
C50 = 50
R8 = 8
FIT_ROLES = ('fit', 'full_train')
SETTINGS = dict(radius=16, guard_pool=4, temperature=.012, guard_weight=.15,
                adjustment=.12, width=24, learning_rate=.0015)
FEATURES = ('a4', 'relative_a4', 'rank', 'adjacent_gap', 'vote_mean', 'vote_peak', 'vote_std',
            'vote_entropy', 'excess_support', 'support_relative_to_slate', 'query_a4_span')


def _native(graph):
    native = graph['reference_weights']
    candidate, reference = (graph[key] for key in ('candidate_indices', 'reference_indices'))
    valid = candidate[..., None].ne(reference[:, None])
    if native.shape != (len(candidate), C50, R8) or not torch.equal(candidate[:, :R8], reference):
        raise ValueError('Q19 expects original C50/R8 slots and votes')
    return native.masked_fill(~valid, 0.), valid


def _observations(graph, votes):
    direct = graph['global_scores']
    span = (direct[:, :1] - direct[:, -1:]).clamp_min(.01)
    position = torch.arange(C50, dtype=direct.dtype, device=direct.device)[None] / (C50 - 1)
    next_gap = torch.cat((direct[:, :-1] - direct[:, 1:], torch.zeros_like(direct[:, :1])), dim=1) / span
    vote_mean = votes.mean(dim=-1)
    share = votes / votes.sum(dim=-1, keepdim=True).clamp_min(1.e-12)
    entropy = -(share * share.clamp_min(1.e-12).log()).sum(dim=-1)
    regular = votes[:, R8:].mean(dim=1, keepdim=True)
    excess = (votes - regular).clamp_min(0.).mean(dim=-1)
    return torch.stack(torch.broadcast_tensors(
        direct, (direct - direct[:, :1]) / span, position, next_gap, vote_mean, votes.amax(dim=-1),
        votes.std(dim=-1, unbiased=False), entropy, excess, vote_mean - vote_mean.mean(dim=1, keepdim=True), span,
    ), dim=-1)


class VoteAllocator(nn.Module):
    def __init__(self):
        super().__init__()
        width = SETTINGS['width']
        self.register_buffer('mean', torch.zeros(len(FEATURES)))
        self.register_buffer('scale', torch.ones(len(FEATURES)))
        self.encode = nn.Sequential(nn.Linear(len(FEATURES), width), nn.GELU())
        self.allocate = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 1))
        nn.init.normal_(self.allocate[-1].weight, std=.008)
        nn.init.zeros_(self.allocate[-1].bias)

    def forward(self, features, mass):
        elements = self.encode(((features - self.mean) / self.scale).clamp(-5., 5.))
        slate = elements.mean(dim=1, keepdim=True).expand_as(elements)
        utility = self.allocate(torch.cat((elements, slate), dim=-1)).squeeze(-1).tanh()
        average = (utility * mass).sum(dim=1, keepdim=True) / mass.sum(dim=1, keepdim=True).clamp_min(1.e-12)
        return 1. + SETTINGS['adjustment'] * (utility - average)


def _gather(table, locations):
    return table.gather(1, locations.reshape(len(table), -1)).reshape(locations.shape)


def _AP_swap_weight(positive_rank, negative_rank, positive_prefix, reciprocal_prefix, total_positive):
    """Exact absolute AP change under a single positive-negative swap of stable ranks."""
    # Revaud et al., ICCV 2019, differentiate a histogram approximation of AP.
    # https://arxiv.org/abs/1906.07589
    # Here the legal full-list AP change supplies a pair weight. Only the QUP
    # vote budget is learned. B5.2's edge-deletion targets and B13.6's endpoint
    # changes are left intact.
    low, high = torch.minimum(positive_rank, negative_rank), torch.maximum(positive_rank, negative_rank)
    between = (_gather(reciprocal_prefix, (high - 1).clamp_min(0)) - _gather(reciprocal_prefix, low)).clamp_min(0.)
    cp, cn = _gather(positive_prefix, positive_rank), _gather(positive_prefix, negative_rank)
    precision_positive = cp / (positive_rank + 1)
    promoted = (cn + 1) / (negative_rank + 1) - precision_positive + between
    demoted = precision_positive - cn / (negative_rank + 1) + between
    gain = torch.where(positive_rank > negative_rank, promoted, demoted)
    return gain.clamp_min(0.) / total_positive.clamp_min(1.)[:, None, None]


def _guard_pool(full, positive, negative, order, slot_of):
    result = []
    rank = torch.arange(full.shape[1], device=full.device).expand_as(order)
    for selected in (positive, negative):
        first = rank.masked_fill(~selected.gather(1, order), full.shape[1])
        first = first.topk(SETTINGS['guard_pool'], dim=1, largest=False).values
        endpoints = order.gather(1, first.clamp_max(full.shape[1] - 1))
        undefined = first.eq(full.shape[1])
        result.append(full.gather(1, endpoints).masked_fill(undefined, -1.e4))
        result.append(slot_of.gather(1, endpoints).masked_fill(undefined, C50))
    return result


@torch.no_grad()
def make_episode(graph, context, query_pids, gallery_pids, query_cams, gallery_cams, *,
                 fit_role, baseline_scores=None, baseline_head=None):
    """Build a training-only full-gallery AP comparison packet from a query block."""
    if fit_role not in FIT_ROLES:
        raise ValueError('Q19 supervision is restricted to fit identities')
    votes, _ = _native(graph)
    direct, c50 = graph['global_scores'], graph['candidate_indices']
    full = graph['full_global'].scatter(1, c50, direct + votes.mean(dim=-1)) if baseline_scores is None else baseline_scores
    if (full.shape != graph['full_global'].shape or full.device != votes.device
            or not bool(torch.isfinite(full).all())):
        raise ValueError('Q19 AP baseline must use the same complete gallery order')
    qp, gp, qc, gc = (torch.as_tensor(values, device=full.device) for values in
                      (query_pids, gallery_pids, query_cams, gallery_cams))
    if qp.shape != (len(full),) or gp.shape != (full.shape[1],) or qc.shape != qp.shape or gc.shape != gp.shape:
        raise ValueError('Q19 fitting labels and cameras must use the same full gallery roster')
    same = qp[:, None].eq(gp)
    legal = gp[None].ge(0) & ~(same & qc[:, None].eq(gc))
    positive, negative = legal & same, legal & ~same
    legal_size = legal.sum(dim=1)
    order = full.masked_fill(~legal, -torch.inf).argsort(dim=1, descending=True, stable=True)
    ranks = torch.arange(full.shape[1], device=votes.device)
    rank_of = torch.empty_like(order).scatter_(1, order, ranks.expand_as(order))
    slot = torch.arange(C50, device=votes.device).expand_as(c50)
    slot_of = torch.full_like(order, C50).scatter_(1, c50, slot)
    owner_rank = rank_of.gather(1, c50)[..., None]
    offset = torch.arange(-SETTINGS['radius'], SETTINGS['radius'] + 1, device=votes.device)
    other_rank = owner_rank + offset
    inside = other_rank.ge(0) & other_rank.lt(legal_size[:, None, None])
    other_rank = other_rank.clamp(0, full.shape[1] - 1)
    other_index = _gather(order, other_rank)
    other_slot = _gather(slot_of, other_index)
    owner_positive = positive.gather(1, c50)[..., None]
    rival = owner_positive.ne(_gather(positive, other_index))
    wanted = inside & rival & legal.gather(1, c50)[..., None]
    wanted &= other_slot.eq(C50) | slot[..., None].lt(other_slot)
    by_rank = positive.gather(1, order)
    positive_prefix = by_rank.cumsum(dim=1)
    reciprocal_prefix = (by_rank.to(full.dtype) / (ranks + 1)).cumsum(dim=1)
    positive_rank = torch.where(owner_positive, owner_rank, other_rank)
    negative_rank = torch.where(owner_positive, other_rank, owner_rank)
    pair_ap = _AP_swap_weight(positive_rank, negative_rank, positive_prefix, reciprocal_prefix,
                             positive_prefix[:, -1]).masked_fill(~wanted, 0.)
    polarity = torch.where(owner_positive, 1., -1.)
    margin = full.gather(1, c50)[..., None] - _gather(full, other_index)
    guard_positive, guard_pos_slot, guard_negative, guard_neg_slot = _guard_pool(full, positive, negative, order, slot_of)
    guard_first_correct = positive.gather(1, order[:, :1]).squeeze(1)
    mass = votes.mean(dim=-1)
    effect = torch.ones_like(mass)
    if baseline_head is not None:
        if baseline_head.shape != direct.shape or baseline_head.device != direct.device:
            raise ValueError('Q19 B5.2 training sensitivity must use the same candidates')
        effect = ((baseline_head - direct) / mass.clamp_min(1.e-12)).clamp(.40, 1.35)
    usable = qp.ge(0) & positive.any(dim=1) & negative.any(dim=1) & pair_ap.flatten(1).gt(0.).any(dim=1)
    tensors = dict(features=_observations(graph, votes), mass=mass, pair_ap=pair_ap, polarity=polarity,
                   margin=margin, other_slot=other_slot, guard_positive=guard_positive, guard_pos_slot=guard_pos_slot,
                   guard_negative=guard_negative, guard_neg_slot=guard_neg_slot,
                   guard_first_correct=guard_first_correct, effect=effect)
    return {**{key: value[usable].detach().cpu() for key, value in tensors.items()},
            'fit_role': fit_role, 'episode_queries': len(full), 'baseline': 'frozen_full' if baseline_scores is not None else 'native'}


def _loss(model, rows):
    mass = rows['mass']
    delta = model(rows['features'], mass).sub(1.) * mass * rows['effect']
    with_outside = F.pad(delta, (0, 1))
    compared = _gather(with_outside, rows['other_slot'])
    gap = rows['polarity'] * (rows['margin'] + delta[..., None] - compared)
    pair_weight = rows['pair_ap']
    pair_loss = (pair_weight * F.softplus(-gap / SETTINGS['temperature'])).sum(dim=(1, 2))
    pair_loss = (pair_loss / pair_weight.sum(dim=(1, 2)).clamp_min(1.e-12)).mean()
    raw_margin = rows['guard_positive'][:, 0] - rows['guard_negative'][:, 0]
    best_positive = (rows['guard_positive'] + with_outside.gather(1, rows['guard_pos_slot'])).amax(dim=1)
    best_negative = (rows['guard_negative'] + with_outside.gather(1, rows['guard_neg_slot'])).amax(dim=1)
    target = raw_margin.clamp(0., .015)
    guard = ((target - (best_positive - best_negative)).clamp_min(0.) / .015).clamp_max(4.).square()
    guard = (guard * rows['guard_first_correct']).mean()
    return pair_loss + SETTINGS['guard_weight'] * guard, pair_loss, guard


def _cpu_tree(state):
    if torch.is_tensor(state):
        return state.detach().cpu().clone()
    if isinstance(state, dict):
        return {key: _cpu_tree(value) for key, value in state.items()}
    if isinstance(state, list):
        return [_cpu_tree(value) for value in state]
    return state


def fit(episodes, device, *, fit_role, steps=240, batch_size=512, seed=1901,
        resume=None, checkpoint=None, checkpoint_every=30):
    """Fit a fixed update budget with optional optimizer and RNG checkpoints."""
    if (fit_role not in FIT_ROLES or not episodes or steps < 1 or batch_size < 1 or checkpoint_every < 1
            or any(item['fit_role'] != fit_role for item in episodes)):
        raise ValueError('Q19 episodes must use the same authorized fit role and positive budget')
    sources = set(item['baseline'] for item in episodes)
    if len(sources) != 1:
        raise ValueError('Q19 training episodes cannot mix baseline score protocols')
    data = {key: torch.cat([item[key] for item in episodes]).to(device)
            for key, value in episodes[0].items() if torch.is_tensor(value)}
    count = len(data['features'])
    if count < 2:
        raise ValueError('Q19 needs at least two fitting queries with valid AP comparisons')
    batch = min(batch_size, count)
    metadata = dict(schema=SCHEMA, settings=SETTINGS, fit_role=fit_role, seed=seed, budget=steps,
                    observations=count, batch=batch, baseline=sources.pop())
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = VoteAllocator().to(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS['learning_rate'])
    step, first = 0, {}
    totals = torch.zeros(3, device=device)
    with torch.no_grad():
        model.mean.copy_(data['features'].mean(dim=(0, 1)))
        model.scale.copy_(data['features'].std(dim=(0, 1), unbiased=False).clamp_min(.005))
    if resume is not None:
        if resume['metadata'] != metadata or not 0 < resume['step'] <= steps:
            raise ValueError('Q19 checkpoint differs from the original fit budget or input protocol')
        model.load_state_dict(resume['model'], strict=True)
        optimizer.load_state_dict(resume['optimizer'])
        generator.set_state(resume['random'])
        step, first = resume['step'], resume['first']
        totals.copy_(resume['totals'])
    start = perf_counter()
    last_good, last_saved = None, step
    try:
        for step in range(step + 1, steps + 1):
            indices = torch.randint(count, (batch,), device=device, generator=generator)
            rows = {key: value[indices] for key, value in data.items()}
            losses = _loss(model, rows)
            optimizer.zero_grad(set_to_none=True)
            losses[0].backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            if step == 1:
                before = [value.detach().clone() for value in model.parameters()]
            optimizer.step()
            if step == 1:
                change = max(float((value.detach() - old).abs().max()) for value, old in zip(model.parameters(), before))
                first['first_gradient_norm'] = float(gradient)
                first['first_parameter_delta_max'] = change
                if not (0. < first['first_gradient_norm'] < float('inf') and 0. < change < float('inf')):
                    raise ValueError('Q19 allocator had no finite nonzero optimizer update')
            totals += torch.stack(losses).detach()
            if checkpoint is not None:
                losses_to_date = totals.detach().cpu().clone()
                if not bool(torch.isfinite(losses_to_date).all()):
                    raise ValueError('Nonfinite Q19 training objective')
                last_good = dict(metadata=metadata, step=step, model=_cpu_tree(model.state_dict()),
                                 optimizer=_cpu_tree(optimizer.state_dict()), random=generator.get_state().cpu(),
                                 first=first, totals=losses_to_date)
                if step == 1 or step % checkpoint_every == 0 or step == steps:
                    checkpoint(last_good)
                    last_saved = step
    except (Exception, KeyboardInterrupt):
        if last_good is not None and last_good['step'] > last_saved and bool(torch.isfinite(last_good['totals']).all()):
            checkpoint(last_good)
        raise
    if not bool(torch.isfinite(totals).all()):
        raise ValueError('Nonfinite Q19 training objective')
    packet = dict(schema=SCHEMA, features=FEATURES, settings=SETTINGS, fit_role=fit_role,
                  state_dict=_cpu_tree(model.state_dict()))
    return packet, dict(**first, updates=step, batch_size=batch, usable_queries=count,
                        episode_queries=sum(item['episode_queries'] for item in episodes),
                        comparisons=int(data['pair_ap'].gt(0.).sum()), losses=(totals / step).tolist(),
                        training_baseline=metadata['baseline'], seconds=perf_counter() - start)


def load(packet, device):
    if (packet['schema'], packet['features'], packet['settings']) != (SCHEMA, FEATURES, SETTINGS) or packet['fit_role'] not in FIT_ROLES:
        raise ValueError('Incompatible Q19 vote allocator')
    model = VoteAllocator().to(device)
    model.load_state_dict(packet['state_dict'], strict=True)
    return model.eval()


@torch.inference_mode()
def apply_votes(graph, context):
    """Scale actual nonself reference edges without changing the A4 list."""
    votes, valid = _native(graph)
    factors = context['listwise'](_observations(graph, votes), votes.mean(dim=-1))
    original = graph['reference_weights']
    revised = torch.where(valid, original * factors[..., None], original)
    return revised, {'q19_candidates_boosted': int(factors.gt(1).sum()),
                     'q19_candidates_damped': int(factors.lt(1).sum())}
