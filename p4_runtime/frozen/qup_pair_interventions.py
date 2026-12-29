"""Q42 learns exact ranking responses to sparse, mass-preserving vote exchanges."""

from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from qup import REFERENCES, _inputs, prepare as prepare_graph
from qup_listwise import FIT_ROLES, _cpu_tree


SCHEMA = 'stage5.q42.frozen_rank_pair_exchange.v1'
TRIALS = 2
TOP = 10
LAST = 50
PAIR_RADIUS = 6
SETTINGS = dict(maximum_transfer=.12, donor_fraction=.28, width=24, lr=.0015,
                ap_scale=.02, head_cost=.04, prefix_cost=.004)
FEATURES = ('recipient_rank', 'rank_distance', 'frozen_score_gap', 'transfer_capacity', 'gap_fraction',
            'query_direct_span', 'direct_score_delta', 'appearance_pair', 'donor_vote', 'recipient_vote',
            'independent_reference_delta', 'query_to_reference', 'reference_position', 'different_endpoint_camera',
            'reference_matches_recipient_camera', 'reference_matches_donor_camera')


def prepare(gallery, table, gallery_cameras):
    return prepare_graph(gallery, table, gallery_cameras)


def _scores(baseline_scores, full):
    scores = torch.as_tensor(baseline_scores, device=full.device)
    if scores.shape != full.shape or scores.dtype != full.dtype or not bool(scores.isfinite().all()):
        raise ValueError('Q42 requires complete finite frozen-scorer scores in gallery order')
    return scores


@torch.inference_mode()
def propose(graph, context, baseline_scores):
    """Choose at most two comparable native C50 pairs without identity labels."""
    direct, candidates, refs, _, native, _, nonself = _inputs(graph, context)
    full = graph['full_global']
    scores = _scores(baseline_scores, full)
    ordered = scores.argsort(dim=1, descending=True, stable=True)[:, :LAST]
    band = ordered[:, TOP:]
    width = band.shape[1]
    membership = band[..., None].eq(candidates[:, None])
    present = membership.any(-1)
    slot = membership.to(torch.int8).argmax(-1)
    positions = torch.arange(width, device=full.device)
    trial_offsets = torch.arange(1, PAIR_RADIUS + 1, device=full.device)
    preceding = positions[:, None] - trial_offsets
    prior_rank = preceding.clamp_min(0)
    row = torch.arange(len(full), device=full.device)
    in_band = scores.gather(1, band)
    gap = (in_band[:, prior_rank] - in_band[..., None]).clamp_min(0.)
    vote = native[row[:, None], slot]
    valid = nonself[row[:, None], slot]
    donor, recipient = vote[:, prior_rank], vote[:, :, None]
    available = (SETTINGS['donor_fraction'] * donor).clamp_max(SETTINGS['maximum_transfer'])
    # Both endpoints can change by a share of the same reference's vote.
    budget = 2. * available / REFERENCES
    pair_valid = (preceding.ge(0) & present[:, prior_rank] & present[..., None])[..., None]
    pair_valid = pair_valid & valid[:, prior_rank] & valid[:, :, None]
    pair_valid = pair_valid & available.gt(.002) & gap[..., None].le(1.5 * budget + .005)

    # Use the remaining usable references as independent evidence for whether
    # a lower endpoint could plausibly overtake an earlier endpoint.
    mass = vote.sum(dim=2, keepdim=True)
    peers = (mass - vote) / (valid.sum(dim=2, keepdim=True) - valid.long()).clamp_min(1)
    independent = peers[:, :, None] - peers[:, prior_rank]
    closeness = (1. - gap[..., None] / (budget + .005)).clamp(-1., 1.)
    priority = .56 * closeness + .36 * (independent / .12).tanh() + .08 * (available / .12)
    best, witness = priority.masked_fill(~pair_valid, -torch.inf).max(3)
    pair = best.flatten(1).argsort(dim=1, descending=True, stable=True)[:, :TRIALS]
    plausible = best.flatten(1).gather(1, pair).isfinite()
    after_rank = pair // PAIR_RADIUS
    before_rank = prior_rank[after_rank, pair % PAIR_RADIUS]
    recipient_slot = slot.gather(1, after_rank)
    donor_slot = slot.gather(1, before_rank)
    ref = witness.flatten(1).gather(1, pair)
    by_batch = row[:, None]
    amount = available[by_batch, after_rank, pair % PAIR_RADIUS, ref].masked_fill(~plausible, 0.)
    prior, following = band.gather(1, before_rank), band.gather(1, after_rank)
    difference = in_band.gather(1, before_rank) - in_band.gather(1, after_rank)
    reference = refs.gather(1, ref)
    camera = context['gallery_cameras']
    a_cam, b_cam, r_cam = camera[prior], camera[following], camera[reference]
    appearance = (context['gallery'][prior] * context['gallery'][following]).sum(-1)
    span = (direct[:, :1] - direct[:, -1:]).clamp_min(.025).expand_as(difference)
    observed = torch.stack((
        (after_rank + TOP).to(full.dtype) / LAST, (after_rank - before_rank).to(full.dtype) / PAIR_RADIUS,
        difference, amount, difference / (2. * amount / REFERENCES + .005), span,
        direct.gather(1, recipient_slot) - direct.gather(1, donor_slot), appearance,
        native[by_batch, donor_slot, ref], native[by_batch, recipient_slot, ref],
        peers[by_batch, after_rank, ref] - peers[by_batch, before_rank, ref], full.gather(1, reference),
        ref.to(full.dtype) / (REFERENCES - 1), a_cam.ne(b_cam).to(full.dtype),
        r_cam.eq(b_cam).to(full.dtype), r_cam.eq(a_cam).to(full.dtype),
    ), dim=-1).masked_fill(~plausible[..., None], 0.)
    return dict(donor=donor_slot, recipient=recipient_slot, reference=ref, amount=amount, valid=plausible,
                features=observed, protected=ordered[:, :TOP])


def _intervene(graph, proposals, rows, trials):
    count = len(graph['full_global'])
    selected = {key: value[rows] if torch.is_tensor(value) and value.ndim and len(value) == count else value
                for key, value in graph.items()}
    weights = selected['reference_weights'].clone()
    sample = torch.arange(len(rows), device=rows.device)
    donor, recipient, reference, amount = (proposals[key][rows, trials]
                                           for key in ('donor', 'recipient', 'reference', 'amount'))
    previous = weights[sample, donor, reference]
    remaining = previous - amount
    weights[sample, donor, reference] = remaining
    weights[sample, recipient, reference] += previous - remaining
    selected['reference_weights'] = weights
    if 'base_scores' in selected:
        nonself = selected['candidate_indices'][..., None].ne(selected['reference_indices'][:, None])
        selected['base_scores'] = selected['global_scores'] + weights.masked_fill(~nonself, 0.).sum(-1) / REFERENCES
    return selected


def _measure(graph, proposals, rows, trial, scorer):
    intervened = _intervene(graph, proposals, rows, trial)
    observed = _scores(scorer(intervened, rows), intervened['full_global'])
    prefix = observed.argsort(dim=1, descending=True, stable=True)[:, :TOP]
    return intervened['reference_weights'], observed, prefix.eq(proposals['protected'][rows]).all(1)


def _legal_metrics(scores, eligible, positive):
    order = scores.masked_fill(~eligible, -torch.inf).argsort(dim=1, descending=True, stable=True)
    hits = positive.gather(1, order)
    ranks = torch.arange(1, scores.shape[1] + 1, device=scores.device, dtype=torch.float64)
    ap = ((hits.cumsum(1) / ranks) * hits).sum(1) / hits.sum(1).clamp_min(1)
    return ap, hits[:, 0]


@torch.inference_mode()
def make_episode(graph, context, qp, gp, qc, gc, *, fit_role, baseline_scores, scorer):
    """Measure AP and head costs with the unchanged full scorer on fit rows only."""
    if fit_role not in FIT_ROLES:
        raise ValueError('Q42 identity supervision is restricted to fitting identities')
    full = graph['full_global']
    frozen = _scores(baseline_scores, full)
    qp, gp, qc, gc = (torch.as_tensor(v, device=full.device) for v in (qp, gp, qc, gc))
    if qp.shape != (len(full),) or gp.shape != (full.shape[1],) or qp.shape != qc.shape or gp.shape != gc.shape:
        raise ValueError('Q42 fit identities and cameras must follow the sealed input roster')
    same = qp[:, None].eq(gp)
    legal = gp.ge(0) & ~(same & qc[:, None].eq(gc))
    positive = same & legal
    usable = qp.ge(0) & positive.any(1)
    baseline_ap, baseline_hit = _legal_metrics(frozen, legal, positive)
    proposals = propose(graph, context, frozen)
    trials = proposals['valid'] & usable[:, None]
    outcomes = dict(ap_delta=torch.zeros_like(proposals['amount']), prefix_changed=torch.zeros_like(trials),
                    head_harm=torch.zeros_like(trials), head_gain=torch.zeros_like(trials))
    for action in range(TRIALS):
        rows = trials[:, action].nonzero(as_tuple=True)[0]
        if not len(rows):
            continue
        _, observed, safe = _measure(graph, proposals, rows, action, scorer)
        ap, hit = _legal_metrics(observed, legal[rows], positive[rows])
        outcomes['ap_delta'][rows, action] = (ap - baseline_ap[rows]).float()
        outcomes['prefix_changed'][rows, action] = ~safe
        outcomes['head_harm'][rows, action] = baseline_hit[rows] & ~hit
        outcomes['head_gain'][rows, action] = ~baseline_hit[rows] & hit
    return dict(features=proposals['features'][trials].detach().cpu(),
                **{key: value[trials].detach().cpu() for key, value in outcomes.items()},
                fit_role=fit_role, episode_queries=len(full), measured_queries=int(trials.any(1).sum()), baseline='frozen_full')


class PairPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        width = SETTINGS['width']
        self.register_buffer('mean', torch.zeros(len(FEATURES)))
        self.register_buffer('scale', torch.ones(len(FEATURES)))
        self.encode = nn.Sequential(nn.Linear(len(FEATURES), width), nn.GELU(), nn.Linear(width, 3))

    def forward(self, features):
        estimate = self.encode(((features - self.mean) / self.scale).clamp(-6., 6.))
        return estimate[..., 0].tanh(), estimate[..., 1], estimate[..., 2]


def fit(episodes, device, *, fit_role, steps=240, batch_size=256, seed=4201, resume=None,
        checkpoint=None, checkpoint_every=15):
    """Fit AP and head-cost predictions for a fixed update budget."""
    if (fit_role not in FIT_ROLES or not episodes or min(steps, batch_size, checkpoint_every) < 1
            or any(item['fit_role'] != fit_role or item['baseline'] != 'frozen_full' for item in episodes)):
        raise ValueError('Q42 requires homogeneous sealed fit-role trial packets and a positive budget')
    data = {key: torch.cat([item[key] for item in episodes]).to(device)
            for key, value in episodes[0].items() if torch.is_tensor(value)}
    count = len(data['features'])
    if count < 2 or not bool(data['ap_delta'].ne(0.).any()):
        raise ValueError('Q42 needs real full-rank AP-changing interventions to train a meaningful policy')
    metadata = dict(schema=SCHEMA, fit_role=fit_role, updates=steps, batch=batch_size, seed=seed, observations=count)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = PairPolicy().to(device)
    with torch.no_grad():
        model.mean.copy_(data['features'].mean(0))
        model.scale.copy_(data['features'].std(0, unbiased=False).clamp_min(.005))
        rates = torch.stack([data[key].float().mean() for key in ('head_harm', 'prefix_changed')])
        model.encode[-1].bias[1:].copy_(rates.clamp(.002, .998).logit())
    optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS['lr'])
    generator = torch.Generator(device='cpu').manual_seed(seed)
    totals = torch.zeros(3, device=device)
    step, first = 0, {}
    if resume is not None:
        if resume['metadata'] != metadata or not 0 < resume['step'] <= steps:
            raise ValueError('Q42 checkpoint would alter the registered budget or sampling domain')
        model.load_state_dict(resume['model'], strict=True)
        optimizer.load_state_dict(resume['optimizer'])
        generator.set_state(resume['random'])
        totals.copy_(resume['totals'])
        step, first = resume['step'], resume['first']

    started = perf_counter()
    for step in range(step + 1, steps + 1):
        rows = torch.randint(count, (batch_size,), generator=generator).to(device)
        ap, harm, prefix = model(data['features'][rows])
        target = (data['ap_delta'][rows] / SETTINGS['ap_scale']).clamp(-1., 1.)
        action_loss = F.smooth_l1_loss(ap, target)
        hazard = F.binary_cross_entropy_with_logits(harm, data['head_harm'][rows].float())
        hazard += F.binary_cross_entropy_with_logits(prefix, data['prefix_changed'][rows].float())
        loss = action_loss + .30 * hazard
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if step == 1:
            before = [p.detach().clone() for p in model.parameters()]
        optimizer.step()
        if step == 1:
            change = max(float((p.detach() - old).abs().amax()) for p, old in zip(model.parameters(), before))
            first = dict(first_gradient_norm=float(grad), first_parameter_delta_max=change)
            if not all(0. < value < float('inf') for value in first.values()):
                raise RuntimeError('Q42 optimizer did not update the policy with real fit interventions')
        totals += torch.stack((loss, action_loss, hazard)).detach()
        if checkpoint is not None and (step == 1 or step % checkpoint_every == 0 or step == steps):
            checkpoint(dict(metadata=metadata, step=step, first=first, totals=totals.cpu().clone(),
                            random=generator.get_state(), model=_cpu_tree(model.state_dict()),
                            optimizer=_cpu_tree(optimizer.state_dict())))
    if not bool(totals.isfinite().all()):
        raise RuntimeError('Q42 training produced nonfinite losses')
    packet = dict(schema=SCHEMA, settings=SETTINGS, features=FEATURES, fit_role=fit_role,
                  state_dict=_cpu_tree(model.state_dict()))
    return packet, dict(**first, updates=step, batch_size=batch_size, comparisons=count,
                        usable_queries=sum(item['measured_queries'] for item in episodes),
                        episode_queries=sum(item['episode_queries'] for item in episodes), training_baseline='frozen_full',
                        positive_ap=int(data['ap_delta'].gt(0.).sum()), negative_ap=int(data['ap_delta'].lt(0.).sum()),
                        head_harms=int(data['head_harm'].sum()), head_gains=int(data['head_gain'].sum()),
                        prefix_violations=int(data['prefix_changed'].sum()), losses=(totals / step).tolist(),
                        seconds=perf_counter() - started)


def load(packet, device):
    if ((packet['schema'], packet['features'], packet['settings']) != (SCHEMA, FEATURES, SETTINGS)
            or packet['fit_role'] not in FIT_ROLES):
        raise ValueError('Incompatible Q42 pair intervention policy')
    model = PairPolicy().to(device)
    model.load_state_dict(packet['state_dict'], strict=True)
    return model.eval()


@torch.inference_mode()
def apply_votes(graph, context, *, baseline_scores, scorer):
    """Apply one learned exchange only after exact frozen-scorer prefix parity."""
    proposals = propose(graph, context, baseline_scores)
    ap, harm, prefix = context['pair_interventions'](proposals['features'])
    utility = (SETTINGS['ap_scale'] * ap - SETTINGS['head_cost'] * harm.sigmoid()
               - SETTINGS['prefix_cost'] * prefix.sigmoid()).masked_fill(~proposals['valid'], -torch.inf)
    quality, action = utility.max(1)
    rows = quality.gt(0.).nonzero(as_tuple=True)[0]
    weights = graph['reference_weights']
    stats = dict(q42_eligible_queries=int(proposals['valid'].any(1).sum()), q42_proposed_actions=int(proposals['valid'].sum()),
                 q42_trials_scored=len(rows), q42_prefix_rejected=0, q42_exchanges=0, q42_vote_mass_exchanged=0.)
    if not len(rows):
        return weights, stats
    revised, _, safe = _measure(graph, proposals, rows, action[rows], scorer)
    output = weights.clone()
    output[rows[safe]] = revised[safe]
    stats.update(q42_prefix_rejected=int((~safe).sum()), q42_exchanges=int(safe.sum()),
                 q42_vote_mass_exchanged=float(proposals['amount'][rows[safe], action[rows[safe]]].sum()))
    return output, stats
