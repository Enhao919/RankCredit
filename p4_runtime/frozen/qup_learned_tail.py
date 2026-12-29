"""Q34 learns a sparse, signed outside-gallery score amendment from fit-only AP pairs."""

from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from qup_listwise import FIT_ROLES, _AP_swap_weight, _cpu_tree, _gather
from qup_tail_condition import WIDTH, prepare as _camera_neighborhoods
from qup_tail_density import _raw_ceiling


SCHEMA = 'stage5.q34.outside_ap_pairs.v1'
MAX_DELTA = .30
POOL = 384
KEEP = 32
QUERY_BATCH = 32
SETTINGS = dict(width=24, lr=.0015, temperature=.015, pair_radius=8, minimum_action=.003,
                dense_weight=.14, action_cost=.012, pool=POOL, keep=KEEP, maximum_delta=MAX_DELTA)
FEATURES = ('raw', 'relative_to_c50', 'rank', 'score_gap', 'neighbor_direction', 'neighbor_dispersion',
            'neighbor_agreement', 'neighbor_upward_mass', 'neighbor_cross_camera_mass', 'neighbor_coverage',
            'r8_mean', 'r8_best', 'r8_camera_pair', 'r8_camera_gap', 'positive_headroom')


@torch.inference_mode()
def prepare(gallery, table, cameras):
    """Pin nearest gallery rows and the camera-balanced Q32 neighborhood weights."""
    length = len(gallery)
    if (gallery.ndim != 2 or length <= 50 or gallery.dtype != torch.float32
            or not bool(torch.isfinite(gallery).all() & gallery.norm(dim=1).gt(0.).all())):
        raise ValueError('Q34 requires finite unambiguous gallery descriptors')
    table = torch.as_tensor(table, device=gallery.device)
    cameras = torch.as_tensor(cameras, device=gallery.device)
    if (table.ndim != 2 or table.shape[0] != length or table.shape[1] < WIDTH or table.dtype != torch.long
            or cameras.shape != (length,) or cameras.dtype not in (torch.long, torch.int32)):
        raise ValueError('Q34 needs camera metadata and the exact width-24 gallery neighbors')
    table = table[:, :WIDTH].contiguous()
    rows = torch.arange(length, device=gallery.device)
    if bool((table.lt(0) | table.ge(length) | table.eq(rows[:, None])).any()
            | table.sort(dim=1).values.diff(dim=1).eq(0).any()):
        raise ValueError('Q34 cannot use invalid, repeated or self gallery neighbors')
    table, weights, independent = _camera_neighborhoods(gallery, table, cameras)
    return dict(gallery=F.normalize(gallery, dim=1), neighbors=table, weights=weights,
                independent=independent, cameras=cameras)


def _checked_graph(graph, context):
    full, direct, c50, refs, votes = (graph[key] for key in ('full_global', 'global_scores', 'candidate_indices',
                                                            'reference_indices', 'reference_weights'))
    size = len(full)
    if (not size or full.shape != (size, len(context['gallery'])) or full.dtype != torch.float32
            or full.device != context['gallery'].device or c50.shape != (size, 50) or refs.shape != (size, 8)
            or direct.shape != c50.shape or votes.shape != (size, 50, 8)
            or not torch.equal(refs, c50[:, :8]) or not torch.equal(direct, full.gather(1, c50))):
        raise ValueError('Q34 needs unchanged native A4 scores and C50/R8 index order')
    return full, direct, c50, refs, votes


def _observations(full, direct, c50, refs, votes, context):
    outside = torch.ones_like(full, dtype=torch.bool).scatter_(1, c50, False) & full.gt(0.)
    pool = min(POOL, full.shape[1] - 50)
    endpoint = full.masked_fill(~outside, -torch.inf).argsort(dim=1, descending=True, stable=True)[:, :pool]
    eligible = outside.gather(1, endpoint)
    raw = full.gather(1, endpoint)
    neighbors = context['neighbors'][endpoint]
    local = _gather(full, neighbors)
    local_weights = context['weights'][endpoint] * local.gt(0.)
    across = context['cameras'][neighbors].ne(context['cameras'][endpoint][..., None])
    amount = local_weights.sum(dim=2).clamp_min(1.e-8)
    difference = local - raw[..., None]
    direction = (local_weights * difference).sum(dim=2) / amount
    dispersion = (local_weights * (difference - direction[..., None]).abs()).sum(dim=2) / amount
    agreement = direction.abs() / (direction.abs() + dispersion + .025)
    upward = (local_weights * difference.gt(.015)).sum(dim=2) / amount
    camera_mass = (local_weights * across).sum(dim=2) / amount
    observed = local_weights.gt(0.).sum(dim=2)
    eligible &= context['independent'][endpoint] & observed.ge(6) & camera_mass.ge(.08)

    gallery, cameras = context['gallery'], context['cameras']
    cosine = (gallery[endpoint] @ gallery[refs].transpose(1, 2)).clamp(-1., 1.)
    affinity = (1. + (2. - 2. * cosine).clamp_min(0.)).reciprocal()
    reference_direct = full.gather(1, refs)
    weighted_reference = (affinity * (reference_direct / reference_direct.sum(dim=1, keepdim=True))[:, None]).sum(dim=2)
    reference_camera = cameras[refs]
    cross_reference = reference_camera[:, None].ne(cameras[endpoint][..., None])
    distinct = reference_camera[:, None, :, None].ne(reference_camera[:, None, None, :])
    pairs = distinct & cross_reference[..., None] & cross_reference[:, :, None]
    paired = torch.minimum(affinity[..., None], affinity[:, :, None]).masked_fill(~pairs, 0.).amax(dim=(2, 3))
    strongest = affinity.amax(dim=2)
    next_gap = F.pad((raw[:, :-1] - raw[:, 1:]).clamp_min(0.), (0, 1))
    span = (direct[:, :1] - direct[:, -1:]).clamp_min(.025)
    rank = torch.arange(pool, device=full.device, dtype=full.dtype)[None].log1p() / 6.
    native = votes.masked_fill(c50[..., None].eq(refs[:, None]), 0.)
    room = (_raw_ceiling(direct, native) - raw).clamp(0., MAX_DELTA)
    features = torch.stack(torch.broadcast_tensors(
        raw, ((raw - direct[:, -1:]) / span).clamp(-8., 0.), rank, next_gap, direction, dispersion, agreement,
        upward, camera_mass, observed / WIDTH, weighted_reference, strongest, paired, strongest - paired, room,
    ), dim=2).masked_fill(~eligible[..., None], 0.)
    # Riskier large actions need a substantial local directional cue. Floor
    # depth attenuation respects how far the endpoint was from the A4 slate.
    budget = (.042 + 1.05 * direction.abs() * agreement + .15 * (paired - .48).clamp_min(0.)).clamp_max(MAX_DELTA)
    budget *= (1. + ((direct[:, -1:] - raw).clamp_min(0.) / (.15 + .50 * span)).square()).reciprocal()
    return dict(endpoint=endpoint, features=features, eligible=eligible, room=room,
                budget=budget, decrease=(.30 * raw).clamp(0., MAX_DELTA))


class TailPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        width = SETTINGS['width']
        self.register_buffer('mean', torch.zeros(len(FEATURES)))
        self.register_buffer('scale', torch.ones(len(FEATURES)))
        self.encode = nn.Sequential(nn.Linear(len(FEATURES), width), nn.GELU())
        self.score = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 1))
        nn.init.normal_(self.score[-1].weight, std=.035)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, features, eligible):
        encoded = self.encode(((features - self.mean) / self.scale).clamp(-6., 6.))
        summary = (encoded * eligible[..., None]).sum(dim=1, keepdim=True) / eligible.sum(1, keepdim=True).clamp_min(1)[..., None]
        utility = self.score(torch.cat((encoded, summary.expand_as(encoded)), dim=2)).squeeze(2)
        center = (utility * eligible).sum(dim=1, keepdim=True) / eligible.sum(dim=1, keepdim=True).clamp_min(1)
        return (utility - center).tanh()


def _actions(model, rows):
    requested = model(rows['features'], rows['eligible']) * rows['budget']
    raw = torch.minimum(requested.clamp_min(0.), rows['room']) + torch.maximum(requested.clamp_max(0.), -rows['decrease'])
    raw = raw.masked_fill(~rows['eligible'], 0.)
    upward, downward = raw.clamp_min(0.), raw.clamp_max(0.)
    up_slots = upward.argsort(dim=1, descending=True, stable=True)[:, :KEEP // 2]
    down_slots = downward.argsort(dim=1, stable=True)[:, :KEEP // 2]
    selected = torch.zeros_like(raw).scatter_(1, up_slots, upward.gather(1, up_slots))
    selected += torch.zeros_like(raw).scatter_(1, down_slots, downward.gather(1, down_slots))
    return selected, raw


def _episode(graph, context, qp, gp, qc, gc, final):
    full, direct, c50, refs, votes = _checked_graph(graph, context)
    result = _observations(full, direct, c50, refs, votes, context)
    endpoint = result.pop('endpoint')
    pool = endpoint.shape[1]
    same = qp[:, None].eq(gp)
    valid = gp.ge(0) & ~(same & qc[:, None].eq(gc))
    positive = same & valid
    width = final.shape[1]
    ranks = torch.arange(width, device=full.device)
    order = final.masked_fill(~valid, -torch.inf).argsort(dim=1, descending=True, stable=True)
    rank_of = torch.empty_like(order).scatter_(1, order, ranks.expand_as(order))
    positions = torch.arange(pool, device=full.device).expand_as(endpoint)
    slot_of = torch.full_like(order, pool).scatter_(1, endpoint, positions.masked_fill(~result['eligible'], pool))
    owner_rank = rank_of.gather(1, endpoint)[..., None]
    relative = torch.arange(-SETTINGS['pair_radius'], SETTINGS['pair_radius'] + 1, device=full.device)
    other_rank = owner_rank + relative
    available = other_rank.ge(0) & other_rank.lt(valid.sum(dim=1)[:, None, None])
    other_rank = other_rank.clamp(0, width - 1)
    other_index = _gather(order, other_rank)
    other_slot = _gather(slot_of, other_index)
    owner_positive = positive.gather(1, endpoint)[..., None]
    opposing = owner_positive.ne(_gather(positive, other_index))
    training = result['eligible'] & valid.gather(1, endpoint)
    compare = available & opposing & training[..., None] & positions[..., None].lt(other_slot)
    by_rank = positive.gather(1, order)
    prefix = by_rank.cumsum(dim=1)
    reciprocal = (by_rank.to(full.dtype) / (ranks + 1)).cumsum(dim=1)
    positive_rank = torch.where(owner_positive, owner_rank, other_rank)
    negative_rank = torch.where(owner_positive, other_rank, owner_rank)
    ap = _AP_swap_weight(positive_rank, negative_rank, prefix, reciprocal, prefix[:, -1]).masked_fill(~compare, 0.)
    margin = (final.gather(1, endpoint)[..., None] - _gather(final, other_index)).float()
    usable = qp.ge(0) & ap.flatten(1).gt(0.).any(dim=1)
    result.update(pair_ap=ap, margin=margin, other_slot=other_slot.to(torch.int16),
                  polarity=torch.where(owner_positive, 1., -1.))
    return {key: value[usable].detach().cpu() for key, value in result.items()}


@torch.no_grad()
def make_episode(graph, context, query_pids, gallery_pids, query_cams, gallery_cams, *,
                 fit_role, baseline_scores, baseline_head=None):
    """Use stable full-list ranks and all legal positives for exact AP swap weights."""
    if fit_role not in FIT_ROLES:
        raise ValueError('Q34 identity supervision is limited to the authorized fit bank')
    full, direct, _, _, _ = _checked_graph(graph, context)
    if (baseline_scores is None or baseline_scores.shape != full.shape or baseline_scores.device != full.device
            or not bool(torch.isfinite(baseline_scores).all())):
        raise ValueError('Q34 needs the original full-gallery scorer output from this training episode')
    if baseline_head is not None and (baseline_head.shape != direct.shape or baseline_head.device != full.device
                                      or not bool(torch.isfinite(baseline_head).all())):
        raise ValueError('The optional frozen B52 scores must agree with this episode C50')
    qp, gp, qc, gc = (torch.as_tensor(value, device=full.device) for value in
                      (query_pids, gallery_pids, query_cams, gallery_cams))
    if qp.shape != (len(full),) or qc.shape != qp.shape or gp.shape != (full.shape[1],) or gc.shape != gp.shape:
        raise ValueError('Q34 training labels and cameras do not follow the sealed gallery episode')
    packets = []
    for start in range(0, len(full), QUERY_BATCH):
        stop = min(start + QUERY_BATCH, len(full))
        block = {key: graph[key][start:stop] for key in
                 ('full_global', 'global_scores', 'candidate_indices', 'reference_indices', 'reference_weights')}
        packets.append(_episode(block, context, qp[start:stop], gp, qc[start:stop], gc, baseline_scores[start:stop]))
    return {**{key: torch.cat([packet[key] for packet in packets]) for key in packets[0]},
            'fit_role': fit_role, 'episode_queries': len(full), 'baseline': 'frozen_full'}


def _paired_loss(delta, rows):
    other = _gather(F.pad(delta, (0, 1)), rows['other_slot'].long())
    gap = (rows['margin'] + delta[..., None] - other) * rows['polarity']
    weight = rows['pair_ap']
    loss = (weight * F.softplus(-gap / SETTINGS['temperature'])).sum(dim=(1, 2))
    return (loss / weight.sum(dim=(1, 2)).clamp_min(1.e-12)).mean()


def fit(episodes, device, *, fit_role, steps=240, batch_size=512, seed=3401,
        resume=None, checkpoint=None, checkpoint_every=15):
    """Fit AP-weighted local ordering without differentiating through B5.2 or B13.6."""
    if (fit_role not in FIT_ROLES or not episodes or min(steps, batch_size, checkpoint_every) < 1
            or any(packet['fit_role'] != fit_role or packet['baseline'] != 'frozen_full' for packet in episodes)):
        raise ValueError('Q34 requires one authorized role and a fixed positive training budget')
    cpu = {key: torch.cat([packet[key] for packet in episodes])
           for key, value in episodes[0].items() if torch.is_tensor(value)}
    count = len(cpu['features'])
    if count < 2:
        raise ValueError('Q34 lacks supervised query rows with legal AP pairs')
    metadata = dict(schema=SCHEMA, settings=SETTINGS, fit_role=fit_role, seed=seed, budget=steps,
                    observations=count, batch=batch_size, baseline='frozen_full')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = TailPolicy().to(device)
    generator = torch.Generator(device='cpu').manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS['lr'])
    totals = torch.zeros(3, device=device)
    first, step, last_good = {}, 0, None
    with torch.no_grad():
        usable = cpu['features'][cpu['eligible']]
        model.mean.copy_(usable.mean(dim=0))
        model.scale.copy_(usable.std(dim=0, unbiased=False).clamp_min(.005))
        del usable
    if resume is not None:
        if resume['metadata'] != metadata or not 0 < resume['step'] <= steps:
            raise ValueError('Q34 resume belongs to a different fit, sampler or budget')
        model.load_state_dict(resume['model'], strict=True)
        optimizer.load_state_dict(resume['optimizer'])
        generator.set_state(resume['random'])
        first, step = resume['first'], resume['step']
        totals.copy_(resume['totals'])
    start, saved = perf_counter(), step
    try:
        for step in range(step + 1, steps + 1):
            sample = torch.randint(count, (batch_size,), generator=generator)
            rows = {key: value[sample].to(device) for key, value in cpu.items()}
            sparse, dense = _actions(model, rows)
            pair_loss, exploration = _paired_loss(sparse, rows), _paired_loss(dense, rows)
            loss = pair_loss + SETTINGS['dense_weight'] * exploration + SETTINGS['action_cost'] * sparse.abs().sum(dim=1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            if step == 1:
                previous = [param.detach().clone() for param in model.parameters()]
            optimizer.step()
            if step == 1:
                move = max(float((param.detach() - old).abs().max()) for param, old in zip(model.parameters(), previous))
                first = dict(first_gradient_norm=float(gradient), first_parameter_delta_max=move)
                if not all(0. < value < float('inf') for value in first.values()):
                    raise ValueError('Q34 did not perform a finite live optimizer update')
            totals += torch.stack((loss, pair_loss, exploration)).detach()
            if checkpoint is not None:
                measured = totals.detach().cpu().clone()
                if not bool(torch.isfinite(measured).all()):
                    raise ValueError('Q34 produced a nonfinite ranking loss')
                last_good = dict(metadata=metadata, step=step, model=_cpu_tree(model.state_dict()),
                                 optimizer=_cpu_tree(optimizer.state_dict()), random=generator.get_state(),
                                 first=first, totals=measured)
                if step == 1 or step % checkpoint_every == 0 or step == steps:
                    checkpoint(last_good)
                    saved = step
    except (Exception, KeyboardInterrupt):
        if checkpoint is not None and last_good is not None and last_good['step'] > saved:
            checkpoint(last_good)
        raise
    if not bool(torch.isfinite(totals).all()):
        raise ValueError('Q34 produced a nonfinite ranking loss')
    weights = dict(schema=SCHEMA, settings=SETTINGS, features=FEATURES, fit_role=fit_role,
                   state_dict=_cpu_tree(model.state_dict()))
    return weights, dict(**first, updates=step, batch_size=batch_size, usable_queries=count,
                         episode_queries=sum(packet['episode_queries'] for packet in episodes),
                         comparisons=int(cpu['pair_ap'].gt(0.).sum()), training_baseline='frozen_full',
                         losses=(totals / step).tolist(), seconds=perf_counter() - start)


def load(weights, device):
    if (weights['schema'], weights['features'], weights['settings']) != (SCHEMA, FEATURES, SETTINGS) or weights['fit_role'] not in FIT_ROLES:
        raise ValueError('Q34 received incompatible weights')
    model = TailPolicy().to(device)
    model.load_state_dict(weights['state_dict'], strict=True)
    return model.eval()


@torch.inference_mode()
def apply_tail(graph, context):
    """Make at most 32 bounded signed changes without editing C50 or invalid rows."""
    full, direct, c50, refs, votes = _checked_graph(graph, context)
    model = context['learned_tail']
    output = torch.zeros_like(full)
    eligible = 0
    for start in range(0, len(full), QUERY_BATCH):
        stop = min(start + QUERY_BATCH, len(full))
        rows = slice(start, stop)
        observed = _observations(full[rows], direct[rows], c50[rows], refs[rows], votes[rows], context)
        proposed, _ = _actions(model, observed)
        proposed = proposed.masked_fill(proposed.abs().lt(SETTINGS['minimum_action']), 0.)
        output[rows].scatter_(1, observed['endpoint'], proposed)
        eligible += int(observed['eligible'].sum())
    raised = output.gt(0.)
    past_floor = raised & full.le(direct[:, -1:]) & (full + output).gt(direct[:, -1:])
    return output, dict(q34_eligible_outsiders=eligible, q34_boosted=int(raised.sum()),
                        q34_discounted=int(output.lt(0.).sum()), q34_queries_changed=int(output.ne(0.).any(dim=1).sum()),
                        q34_outsiders_raised_above_a4_c50_floor=int(past_floor.sum()),
                        q34_delta_mass=float(output.sum(dtype=torch.float64)))
