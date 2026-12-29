"""Q29 learns bounded QUP edge changes through the actual frozen B5.2 forward.

Training places differentiable B5.2 changes on full-gallery scores from the
unchanged B13.6 pipeline. The full-list score residuals and legal endpoints
are fixed at the native QUP fit baseline. At evaluation the original scorer
runs B5.2 and B13.6 normally on the revised nonself edge weights.
"""

from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

import b52
from qup_listwise import C50, FIT_ROLES, R8, _AP_swap_weight, _cpu_tree, _gather


SCHEMA = 'stage5.q29.frozen_b52_gradient.v1'
SETTINGS = dict(radius=16, temperature=.012, head_margin=.015, guard_weight=.85,
                change_weight=.10, adjustment=.035, width=24, learning_rate=.001)
GRAPH_KEYS = ('full_global', 'global_scores', 'candidate_indices', 'reference_indices', 'reference_weights')


def _head(graph, context, model, query_cameras):
    native = b52._native_votes(graph)
    features = b52._observations(graph, context, query_cameras, native, None, None)
    rank, ap = model(features)
    weight = b52._multiplier(b52._fuse(rank, ap, features))
    return graph['global_scores'] + (native * weight).sum(-1) / R8


def frozen_b52_head(graph, context, model, query_cameras):
    """Return the native B5.2 head while retaining gradients to input votes."""
    if not isinstance(model, b52.B52) or model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Q29 needs the exact B5.2 weights in frozen evaluation mode')
    return _head(graph, context, model, query_cameras)


class HeadGradientAllocator(nn.Module):
    def __init__(self):
        super().__init__()
        width = SETTINGS['width']
        self.register_buffer('mean', torch.zeros(len(b52.FEATURES)))
        self.register_buffer('scale', torch.ones(len(b52.FEATURES)))
        self.encode = nn.Sequential(nn.Linear(len(b52.FEATURES), width), nn.GELU())
        self.allocate = nn.Sequential(nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, 1))
        nn.init.zeros_(self.allocate[-1].weight)
        nn.init.zeros_(self.allocate[-1].bias)

    def forward(self, observed, native):
        encoded = self.encode(((observed - self.mean) / self.scale).clamp(-6., 6.))
        active = native.gt(0.)[..., None]
        candidate = (encoded * active).sum(2, keepdim=True) / active.sum(2, keepdim=True).clamp_min(1)
        utility = self.allocate(torch.cat((encoded, candidate.expand_as(encoded)), dim=-1)).squeeze(-1).tanh()
        center = (utility * native).sum((1, 2), keepdim=True) / native.sum((1, 2), keepdim=True).clamp_min(1.e-12)
        return native * (1. + SETTINGS['adjustment'] * (utility - center))


@torch.no_grad()
def make_episode(graph, query_pids, gallery_pids, query_cameras, gallery_cameras, *, fit_role, baseline_scores,
                 baseline_head):
    """Make fit-only full-gallery AP pair targets and legal head-guard endpoints."""
    if fit_role not in FIT_ROLES:
        raise ValueError('Q29 pair supervision is restricted to fitting identities')
    b52._native_votes(graph)
    direct, full, c50 = (graph[key] for key in ('global_scores', 'full_global', 'candidate_indices'))
    if (baseline_scores.shape != full.shape or baseline_head.shape != direct.shape
            or any(item.device != full.device or item.dtype != full.dtype or not bool(item.isfinite().all())
                   for item in (baseline_scores, baseline_head))):
        raise ValueError('Q29 baseline scores and B5.2 head must match the sealed full-gallery graph')
    qid, gid, qcam, gcam = (torch.as_tensor(value, dtype=torch.long, device=full.device)
                          for value in (query_pids, gallery_pids, query_cameras, gallery_cameras))
    n, gallery_count = full.shape
    if qid.shape != qcam.shape or qid.shape != (n,) or gid.shape != gcam.shape or gid.shape != (gallery_count,):
        raise ValueError('Q29 labels and cameras must align with fit query and gallery rosters')

    same = qid[:, None].eq(gid)
    legal = gid[None].ge(0) & ~(same & qcam[:, None].eq(gcam))
    positive, negative = legal & same, legal & ~same
    order = baseline_scores.masked_fill(~legal, -torch.inf).argsort(dim=1, descending=True, stable=True)
    rank_index = torch.arange(gallery_count, device=full.device).expand_as(order)
    rank_of = torch.empty_like(order).scatter_(1, order, rank_index)
    slots = torch.arange(C50, device=full.device).expand_as(c50)
    slot_of = torch.full_like(order, C50).scatter_(1, c50, slots)
    owner_rank = rank_of.gather(1, c50)[..., None]
    radius = SETTINGS['radius']
    other_rank = owner_rank + torch.arange(-radius, radius + 1, device=full.device)
    inside_order = other_rank.ge(0) & other_rank.lt(legal.sum(1)[:, None, None])
    other_rank = other_rank.clamp(0, gallery_count - 1)
    other_index = _gather(order, other_rank)
    other_slot = _gather(slot_of, other_index)
    owner_positive = positive.gather(1, c50)[..., None]
    opposite = owner_positive.ne(_gather(positive, other_index))
    use_pair = inside_order & opposite & legal.gather(1, c50)[..., None] & slots[..., None].lt(other_slot)
    by_rank = positive.gather(1, order)
    positive_prefix = by_rank.cumsum(1)
    reciprocal_prefix = (by_rank.to(full.dtype) / (rank_index + 1)).cumsum(1)
    pos_rank = torch.where(owner_positive, owner_rank, other_rank)
    neg_rank = torch.where(owner_positive, other_rank, owner_rank)
    pair_ap = _AP_swap_weight(pos_rank, neg_rank, positive_prefix, reciprocal_prefix, positive_prefix[:, -1])
    pair_ap = pair_ap.masked_fill(~use_pair, 0.)

    original_head = baseline_scores.gather(1, c50)
    outsider = slot_of.eq(C50)
    outside_pos = baseline_scores.masked_fill(~(outsider & positive), -torch.inf).amax(1)
    outside_neg = baseline_scores.masked_fill(~(outsider & negative), -torch.inf).amax(1)
    best_pos = baseline_scores.masked_fill(~positive, -torch.inf).amax(1)
    best_neg = baseline_scores.masked_fill(~negative, -torch.inf).amax(1)
    usable = qid.ge(0) & positive.any(1) & negative.any(1) & pair_ap.flatten(1).gt(0.).any(1)
    targets = dict(query_cameras=qcam, baseline_b52=baseline_head, final_head=original_head,
                   pair_ap=pair_ap, polarity=torch.where(owner_positive, 1., -1.),
                   margin=original_head[..., None] - _gather(baseline_scores, other_index), other_slot=other_slot,
                   inside_pos=owner_positive.squeeze(-1), inside_neg=negative.gather(1, c50),
                   outside_pos=outside_pos, outside_neg=outside_neg, protected=positive.gather(1, order[:, :1])[:, 0],
                   protected_margin=(best_pos - best_neg).clamp(0., SETTINGS['head_margin']))
    return dict(graph={key: graph[key][usable].detach().cpu() for key in GRAPH_KEYS},
                targets={key: value[usable].detach().cpu() for key, value in targets.items()},
                fit_role=fit_role, episode_queries=n)


def _change_votes(graph, context, model, cameras):
    with torch.no_grad():
        native = b52._native_votes(graph)
        observed = b52._observations(graph, context, cameras, native, None, None)
    return native, model(observed, native)


def training_loss(model, graph, rows, vote_context, frozen_vote):
    """Evaluate the actual B5.2 sensitivity and AP-weighted ranking objective."""
    native, revised = _change_votes(graph, vote_context, model, rows['query_cameras'])
    head = frozen_b52_head({**graph, 'reference_weights': revised}, vote_context, frozen_vote, rows['query_cameras'])
    delta = head - rows['baseline_b52']
    difference = delta[..., None] - _gather(F.pad(delta, (0, 1)), rows['other_slot'])
    gap = rows['polarity'] * (rows['margin'] + difference)
    pair_weight = rows['pair_ap']
    pair_loss = (pair_weight * F.softplus(-gap / SETTINGS['temperature'])).sum((1, 2))
    pair_loss = (pair_loss / pair_weight.sum((1, 2)).clamp_min(1.e-12)).mean()

    scored = rows['final_head'] + delta
    best_pos = torch.maximum(scored.masked_fill(~rows['inside_pos'], -torch.inf).amax(1), rows['outside_pos'])
    best_neg = torch.maximum(scored.masked_fill(~rows['inside_neg'], -torch.inf).amax(1), rows['outside_neg'])
    guard = ((rows['protected_margin'] - (best_pos - best_neg)).clamp_min(0.) / SETTINGS['head_margin']).square()
    guard = (guard * rows['protected']).sum() / rows['protected'].sum().clamp_min(1)
    relative = (revised - native) / native.clamp_min(1.e-6)
    energy = relative.square().mean()
    loss = pair_loss + SETTINGS['guard_weight'] * guard + SETTINGS['change_weight'] * energy
    return (loss, pair_loss, guard, energy), revised


def _frozen_copy(model, device):
    if not isinstance(model, b52.B52):
        raise TypeError('Expected the actual Stage 4 B5.2 ranker')
    with torch.random.fork_rng(devices=[]):
        isolated = b52.B52().to(device)
    isolated.load_state_dict(model.state_dict(), strict=True)
    return isolated.requires_grad_(False).eval()


@torch.inference_mode(False)
@torch.enable_grad()
def fit(episodes, vote_context, frozen_vote, device, *, fit_role, steps=240, batch_size=128, seed=2901,
        resume=None, checkpoint=None, checkpoint_every=15):
    """Fit a fixed schedule using only training-domain episodes and a frozen ranker."""
    if (fit_role not in FIT_ROLES or not episodes or min(steps, batch_size, checkpoint_every) < 1
            or any(item['fit_role'] != fit_role for item in episodes)):
        raise ValueError('Q29 requires a consistent registered fitting role and positive budget')
    frozen_vote = _frozen_copy(frozen_vote, device)
    vote_context = {key: value.detach().clone() if torch.is_tensor(value) and value.is_inference() else value
                    for key, value in vote_context.items()}
    graphs, targets = ({key: torch.cat([item[field][key] for item in episodes]) for key in episodes[0][field]}
                       for field in ('graph', 'targets'))
    count = len(targets['query_cameras'])
    if count < 2:
        raise ValueError('Q29 requires two eligible training queries with exact AP pair targets')
    batch = min(batch_size, count)
    metadata = dict(schema=SCHEMA, fit_role=fit_role, budget=steps, batch=batch, seed=seed,
                    observations=count, source_b52=b52.SETTINGS['version'])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = HeadGradientAllocator().to(device)
    model.mean.copy_(frozen_vote.mean)
    model.scale.copy_(frozen_vote.scale.clamp_min(.005))
    optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS['learning_rate'])
    generator = torch.Generator(device='cpu').manual_seed(seed)
    totals = torch.zeros(4, device=device)
    step, first = 0, {}
    if resume is not None:
        if resume['metadata'] != metadata or not 0 < resume['step'] <= steps:
            raise ValueError('Q29 resume would change the registered fit protocol')
        model.load_state_dict(resume['model'], strict=True)
        optimizer.load_state_dict(resume['optimizer'])
        generator.set_state(resume['random'])
        totals.copy_(resume['totals'])
        step, first = resume['step'], resume['first']

    start = perf_counter()
    for step in range(step + 1, steps + 1):
        chosen = torch.randint(count, (batch,), generator=generator)
        graph = {key: value[chosen].to(device) for key, value in graphs.items()}
        rows = {key: value[chosen].to(device) for key, value in targets.items()}
        if step == 1:
            with torch.no_grad():
                baseline = b52.score_b5(graph, vote_context, frozen_vote, rows['query_cameras'])[0]
                error = (baseline - rows['baseline_b52']).abs().amax()
                if not bool(error.le(1.e-6)):
                    raise ValueError('Q29 cached baseline does not reproduce the frozen B5.2 head')
            before = [parameter.detach().clone() for parameter in model.parameters()]
        losses, revised = training_loss(model, graph, rows, vote_context, frozen_vote)
        if step == 1:
            revised.retain_grad()
        optimizer.zero_grad(set_to_none=True)
        losses[0].backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step == 1:
            first = dict(first_gradient_norm=float(gradient), first_true_vote_gradient_norm=float(revised.grad.norm()),
                         first_parameter_delta_max=max(float((p.detach() - old).abs().amax())
                                                       for p, old in zip(model.parameters(), before)),
                         native_head_parity_max_error=float(error))
            if min(first[key] for key in ('first_gradient_norm', 'first_true_vote_gradient_norm',
                                          'first_parameter_delta_max')) <= 0.:
                raise RuntimeError('Q29 failed to update its allocator through gradients to true B5.2 vote inputs')
        totals += torch.stack(losses).detach()
        if checkpoint is not None and (step == 1 or step % checkpoint_every == 0 or step == steps):
            checkpoint(dict(metadata=metadata, step=step, first=first, totals=totals.cpu().clone(),
                            random=generator.get_state(), model=_cpu_tree(model.state_dict()),
                            optimizer=_cpu_tree(optimizer.state_dict())))
    if any(parameter.grad is not None for parameter in frozen_vote.parameters()) or not bool(totals.isfinite().all()):
        raise RuntimeError('Q29 fit changed a frozen dependency or produced nonfinite losses')
    packet = dict(schema=SCHEMA, fit_role=fit_role, settings=SETTINGS, features=tuple(b52.FEATURES),
                  state_dict=_cpu_tree(model.state_dict()))
    return packet, dict(**first, updates=step, batch_size=batch, usable_queries=count,
                        episode_queries=sum(item['episode_queries'] for item in episodes),
                        comparisons=int(targets['pair_ap'].gt(0.).sum()), losses=(totals / step).tolist(),
                        protected_queries=int(targets['protected'].sum()), seconds=perf_counter() - start)


def load(packet, device):
    if (packet['schema'] != SCHEMA or packet['fit_role'] not in FIT_ROLES or packet['settings'] != SETTINGS
            or tuple(packet['features']) != tuple(b52.FEATURES)):
        raise ValueError('Incompatible frozen-head QUP allocator')
    model = HeadGradientAllocator().to(device)
    model.load_state_dict(packet['state_dict'], strict=True)
    return model.eval()


@torch.inference_mode()
def apply_votes(graph, context):
    """Apply the trained allocator to real edges before the unchanged B5.2 scorer."""
    native, revised = _change_votes(graph, context['vote_context'], context['head_gradient'], context['query_cameras'])
    return revised, dict(q29_boosted_edges=int(revised.gt(native).sum()),
                         q29_reduced_edges=int(revised.lt(native).sum()),
                         q29_max_vote_mass_difference=float((revised.sum((1, 2)) - native.sum((1, 2))).abs().amax()))
