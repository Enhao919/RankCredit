"""Learn the effect of retaining an R8 reference from exact fit-only interventions."""

from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F


B5_SETTINGS = {
    'references': 8,
    'candidates': 50,
    'width': 48,
    'positive_scale': .35,
    'negative_scale': .60,
    'learning_rate': .001,
    'rank_loss_weight': .12,
    'version': 'b5_reference_intervention_v1',
}
FEATURES = (
    'query_reference', 'reference_gap_to_first', 'reference_gap_to_eighth', 'reference_position',
    'direct_gap', 'direct_c50_span', 'reference_density', 'reference_reciprocal_density',
    'mean_reference_similarity', 'peak_reference_similarity', 'same_query_camera',
    'mean_native_vote', 'peak_native_vote', 'vote_std', 'vote_to_direct_leader',
    'vote_to_ordinary_leader', 'vote_to_ordinary_runner_up', 'ordinary_leader_vote_advantage',
    'mean_vote_to_direct_top4', 'mean_vote_to_other_candidates', 'unlabeled_first_change_on_delete',
    'unlabeled_peak_drop_on_delete', 'direct_gap_after_delete', 'visible_part_evidence_at_ref',
    'reference_part_visibility', 'top_part_vote_agreement', 'observable_parts_available',
)
FIT_ROLES = ('fit', 'full_train')


def prepare_b5(gallery, neighbor_table, gallery_cameras):
    """Use observable clean gallery descriptors, cameras and exact nearest-neighbor ranks."""
    if gallery.ndim != 2 or len(gallery) < 50 or gallery.dtype != torch.float32:
        raise ValueError('B5 expects a float32 descriptor gallery with at least 50 rows')
    table = torch.as_tensor(neighbor_table, dtype=torch.long, device=gallery.device)
    cameras = torch.as_tensor(gallery_cameras, dtype=torch.long, device=gallery.device)
    if table.ndim != 2 or len(table) != len(gallery) or table.shape[1] < 8 or cameras.shape != (len(gallery),):
        raise ValueError('B5 gallery neighbors and cameras must align with every gallery row')
    table = table[:, :8].contiguous()
    rows = torch.arange(len(gallery), device=gallery.device)
    if bool(((table < 0) | (table >= len(gallery)) | (table == rows[:, None])).any()):
        raise ValueError('B5 expects a valid neighbor table without self edges')
    unit = F.normalize(gallery, dim=1)
    density = []
    for start in range(0, len(rows), 1536):
        stop = min(start + 1536, len(rows))
        distance = (unit[start:stop, None] * unit[table[start:stop]]).sum(dim=-1)
        density.append(distance.mean(dim=-1))
    mutual = (table[table] == rows[:, None, None]).any(dim=-1).float().mean(dim=-1)
    return {'gallery': unit, 'cameras': cameras, 'density': torch.cat(density), 'mutual': mutual}


def _native_votes(graph):
    candidates, refs = (graph[k] for k in ('candidate_indices', 'reference_indices'))
    if (candidates.ndim != 2 or candidates.shape[1] != 50 or not len(candidates)
            or refs.shape != (len(candidates), 8) or not torch.equal(refs, candidates[:, :8])
            or graph['reference_weights'].shape != (len(candidates), 50, 8)
            or graph['global_scores'].shape != candidates.shape or graph['full_global'].shape[0] != len(candidates)):
        raise ValueError('B5 expects native C50/R8 aligned to the current direct affinity graph')
    mask = candidates[..., None] != refs[:, None, :]
    return graph['reference_weights'].masked_fill(~mask, 0.)


def _observations(graph, context, query_cameras, votes, part_scores=None, part_visibility=None):
    candidates, refs, direct = (graph[k] for k in ('candidate_indices', 'reference_indices', 'global_scores'))
    q_cameras = torch.as_tensor(query_cameras, device=refs.device, dtype=torch.long)
    if q_cameras.shape != (len(candidates),):
        raise ValueError('B5 query cameras must follow the batch rows')
    q_ref = graph['full_global'].gather(1, refs)
    base = direct + votes.sum(dim=-1) / 8
    # Resolve score ties by physical gallery order, independent of batch and candidate order.
    position_by_id = candidates.argsort(dim=1, stable=True)
    positions = base.gather(1, position_by_id).argsort(dim=1, descending=True, stable=True)
    first, second = position_by_id.gather(1, positions[:, :2]).unbind(dim=1)
    first_score = base.gather(1, first[:, None])
    first_vote = votes.gather(1, first[:, None, None].expand(-1, -1, 8)).squeeze(1)
    second_vote = votes.gather(1, second[:, None, None].expand(-1, -1, 8)).squeeze(1)
    without = base[..., None] - votes / 8
    without = without.gather(1, position_by_id[..., None].expand_as(without))
    without_best = without.max(dim=1)
    first_ordered = candidates.gather(1, first[:, None])
    changed = candidates.gather(1, position_by_id.gather(1, without_best.indices)) != first_ordered
    within = without.topk(2, dim=1).values

    g_refs = context['gallery'][refs]
    pairwise = torch.bmm(g_refs, g_refs.transpose(1, 2))
    self_ref = torch.eye(8, dtype=torch.bool, device=refs.device)
    ref_mean = pairwise.masked_fill(self_ref, 0.).sum(dim=-1) / 7
    ref_max = pairwise.masked_fill(self_ref, -torch.inf).max(dim=-1).values
    ref_position = (torch.arange(8, device=refs.device, dtype=direct.dtype) / 7).expand_as(q_ref)
    direct_gap = (direct[:, :1] - direct[:, 1:2]).expand_as(q_ref)
    direct_span = (direct[:, :1] - direct[:, -1:]).expand_as(q_ref)
    no_parts = torch.zeros_like(q_ref)
    part_values = (no_parts,) * 4
    if part_scores is not None or part_visibility is not None:
        if part_scores is None or part_visibility is None:
            raise ValueError('Part scores and visibility must both be supplied')
        if part_scores.shape != direct.shape or part_visibility.shape != direct.shape:
            raise ValueError('Current part evidence and visibility must align with C50')
        visible = part_visibility.to(direct).clamp(0, 1)
        evidence = part_scores.to(direct).clamp(-1, 1) * visible
        agreement = (votes * evidence[..., None]).sum(dim=1) / votes.sum(dim=1).clamp_min(1.e-6)
        part_values = (evidence[:, :8], visible[:, :8], agreement, visible.amax(dim=1, keepdim=True).expand_as(q_ref))

    return torch.stack((
        q_ref, q_ref - q_ref[:, :1], q_ref - q_ref[:, -1:], ref_position,
        direct_gap, direct_span, context['density'][refs], context['mutual'][refs],
        ref_mean, ref_max, (q_cameras[:, None] == context['cameras'][refs]).to(direct),
        votes.mean(dim=1), votes.amax(dim=1), votes.std(dim=1, unbiased=False), votes[:, 0],
        first_vote, second_vote, first_vote - second_vote, votes[:, :4].mean(dim=1), votes[:, 4:].mean(dim=1),
        changed.to(direct), first_score - without_best.values, within[:, 0] - within[:, 1], *part_values,
    ), dim=-1)


def _best(values, valid, index, sentinel):
    largest = values.masked_fill(~valid, -torch.inf).amax(dim=-1)
    first = torch.where(valid & (values == largest[..., None]), index, sentinel).amin(dim=-1)
    return largest, first


def _counterfactual(graph, context, votes, query_pids, gallery_pids, query_cameras):
    c50 = graph['candidate_indices']
    full = graph['full_global']
    q_ids, g_ids, q_cam = (torch.as_tensor(x, dtype=torch.long, device=full.device) for x in
                          (query_pids, gallery_pids, query_cameras))
    if q_ids.shape != (len(c50),) or q_cam.shape != q_ids.shape or g_ids.shape != (full.shape[1],):
        raise ValueError('Counterfactual labels must align with fit-only query and gallery rows')
    equivalent = q_ids[:, None] == g_ids[None]
    legal = (g_ids[None] >= 0) & (full > 0) & ~(equivalent & (q_cam[:, None] == context['cameras']))
    good = legal & equivalent
    wrong = legal & ~equivalent
    inside_positive, inside_negative = good.gather(1, c50), wrong.gather(1, c50)
    valid_query = inside_positive.any(dim=1) & wrong.any(dim=1) & (q_ids >= 0)

    outside = torch.ones_like(full, dtype=torch.bool).scatter_(1, c50, False)
    outside_positive, outside_negative = good & outside, wrong & outside
    outside_wrong = full.masked_fill(~outside_negative, -torch.inf).amax(dim=1)
    gall_ids = torch.arange(full.shape[1], device=full.device)
    right_out, gallery_out = _best(full, outside_positive, gall_ids, full.shape[1])
    keep = torch.cat((torch.ones((1, 8), dtype=torch.bool, device=full.device), ~torch.eye(8, dtype=torch.bool, device=full.device)))
    scores = graph['global_scores'][:, None] + (votes[:, None] * keep[None, :, None]).sum(dim=-1) / 8
    right_in, gallery_in = _best(scores, inside_positive[:, None], c50[:, None], full.shape[1])
    take_in = (right_in > right_out[:, None]) | ((right_in == right_out[:, None]) & (gallery_in < gallery_out[:, None]))
    best_correct = torch.where(take_in, right_in, right_out[:, None])
    best_index = torch.where(take_in, gallery_in, gallery_out[:, None])
    strongest_wrong = torch.maximum(scores.masked_fill(~inside_negative[:, None], -torch.inf).amax(dim=-1), outside_wrong[:, None])

    rank_inside = ((scores > best_correct[..., None]) | ((scores == best_correct[..., None])
                   & (c50[:, None] < best_index[..., None]))) & inside_negative[:, None]
    rank_outside = ((full[:, None] > best_correct[..., None]) | ((full[:, None] == best_correct[..., None])
                    & (gall_ids < best_index[..., None]))) & outside_negative[:, None]
    ranks = 1 + rank_inside.sum(dim=-1) + rank_outside.sum(dim=-1)
    retained, removed = best_correct[valid_query, :1], best_correct[valid_query, 1:]
    wrong_retained, wrong_removed = strongest_wrong[valid_query, :1], strongest_wrong[valid_query, 1:]
    rank_retained, rank_removed = ranks[valid_query, :1], ranks[valid_query, 1:]
    correct_gain = retained - removed
    wrong_gain = wrong_retained - wrong_removed
    margin_gain = correct_gain - wrong_gain
    rank_gain = rank_removed - rank_retained
    hit_gain = (rank_retained == 1).float() - (rank_removed == 1).float()
    signed_rank = ((rank_removed.float().log() - rank_retained.float().log()) * 2).tanh()
    target = .50 * (margin_gain / .015).tanh() + .25 * signed_rank + .25 * hit_gain
    return valid_query, {
        'target': target, 'correct_score_gain': correct_gain, 'wrong_score_gain': wrong_gain,
        'margin_gain': margin_gain, 'rank_gain': rank_gain, 'hit_gain': hit_gain,
        'outside_negative': outside_wrong[valid_query], 'inside_positive': inside_positive[valid_query],
        'inside_negative': inside_negative[valid_query],
    }


@torch.no_grad()
def b5_examples(graph, context, query_pids, gallery_pids, query_cameras, *, fit_role, part_scores=None, part_visibility=None):
    """Build supervised events only from annotated fitting identities."""
    if fit_role not in FIT_ROLES:
        raise ValueError('B5 supervision requires fitting or full-training identities')
    votes = _native_votes(graph)
    actual, outcomes = _counterfactual(graph, context, votes, query_pids, gallery_pids, query_cameras)
    features = _observations(graph, context, query_cameras, votes, part_scores, part_visibility)
    observed = dict(features=features[actual], direct=graph['global_scores'][actual], votes=votes[actual], **outcomes)
    return {**{key: value.detach().cpu() for key, value in observed.items()},
            'fit_role': fit_role, 'measured_queries': len(votes), 'usable_queries': int(actual.sum().item())}


class B5(nn.Module):
    """Predict observable per-reference utility without identity inputs."""

    def __init__(self):
        super().__init__()
        self.register_buffer('mean', torch.zeros(len(FEATURES)))
        self.register_buffer('scale', torch.ones(len(FEATURES)))
        self.predict = nn.Sequential(nn.Linear(len(FEATURES), B5_SETTINGS['width']), nn.GELU(),
                                     nn.Linear(B5_SETTINGS['width'], 1))
        nn.init.normal_(self.predict[-1].weight, std=.008)
        nn.init.zeros_(self.predict[-1].bias)

    def forward(self, observations):
        normalized = ((observations - self.mean) / self.scale).clamp(-6, 6)
        return self.predict(normalized).squeeze(-1).tanh()


def _multiplier(estimate):
    return 1 + B5_SETTINGS['positive_scale'] * estimate.clamp_min(0) + B5_SETTINGS['negative_scale'] * estimate.clamp_max(0)


def fit_b5(examples_list, device, *, fit_role, batch_size=1024, steps=400, seed=1234):
    """Fit a small predictor to measured intervention utility and final ranking loss."""
    device = torch.device(device)
    if isinstance(examples_list, dict):
        examples_list = [examples_list]
    total = sum(x['measured_queries'] for x in examples_list)
    if not examples_list or fit_role not in FIT_ROLES or any(x['fit_role'] != fit_role for x in examples_list):
        raise ValueError('B5 fit packets must belong to the same permitted fitting role')
    if not isinstance(batch_size, int) or batch_size < 1 or not isinstance(steps, int) or steps < 1:
        raise ValueError('B5 needs a positive batch size and update count')
    required = ('features', 'direct', 'votes', 'target', 'inside_positive', 'inside_negative', 'outside_negative')
    tensors = {key: torch.cat([item[key] for item in examples_list]).to(device) for key in required}
    count = len(tensors['features'])
    if count < 2 or not torch.isfinite(tensors['features']).all() or not torch.isfinite(tensors['target']).all():
        raise ValueError('Fit cannot proceed without finite measured interventions')
    torch.manual_seed(seed)
    model = B5().to(device)
    with torch.no_grad():
        model.mean.copy_(tensors['features'].mean(dim=(0, 1)))
        model.scale.copy_(tensors['features'].std(dim=(0, 1), unbiased=False).clamp_min(.005))
    optimizer = torch.optim.AdamW(model.parameters(), lr=B5_SETTINGS['learning_rate'])
    generator = torch.Generator(device=device).manual_seed(seed)
    actual_batch = min(batch_size, count)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = perf_counter()
    sums = torch.zeros(3, device=device)
    for step in range(steps):
        indices = torch.randint(count, (actual_batch,), device=device, generator=generator)
        sample = {key: data[indices] for key, data in tensors.items()}
        prediction = model(sample['features'])
        utility = F.smooth_l1_loss(prediction, sample['target'], beta=.16)
        final_scores = sample['direct'] + (sample['votes'] * _multiplier(prediction)[:, None]).sum(dim=-1) / 8
        correct = final_scores.masked_fill(~sample['inside_positive'], -torch.inf).amax(dim=1)
        wrong = final_scores.masked_fill(~sample['inside_negative'], -torch.inf).amax(dim=1)
        wrong = torch.maximum(wrong, sample['outside_negative'])
        ranking = F.softplus((wrong - correct) * 20).mean()
        loss = utility + B5_SETTINGS['rank_loss_weight'] * ranking
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.)
        if step == 0:
            before = [param.detach().clone() for param in model.parameters()]
        optimizer.step()
        if step == 0:
            first_gradient = float(gradient.item())
            first_update = max(float((param.detach() - frozen).abs().max().item())
                               for param, frozen in zip(model.parameters(), before, strict=True))
            if not 0 < first_gradient < float('inf') or not 0 < first_update < float('inf'):
                raise RuntimeError('B5 failed to produce a finite nonzero first update')
        sums += torch.stack((loss.detach(), utility.detach(), ranking.detach()))
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    means = (sums / steps).cpu().tolist()
    if not all(float('-inf') < value < float('inf') for value in means):
        raise RuntimeError('B5 training produced nonfinite objectives')
    packet = {'version': B5_SETTINGS['version'], 'settings': dict(B5_SETTINGS), 'features': list(FEATURES),
              'fit_role': fit_role, 'state_dict': {n: t.detach().cpu() for n, t in model.state_dict().items()}}
    outcome_fields = ('correct_score_gain', 'wrong_score_gain', 'margin_gain', 'rank_gain', 'hit_gain')
    outcomes = {key: torch.cat([sample[key].flatten() for sample in examples_list]) for key in outcome_fields}
    summary = {
        'fit_role': fit_role, 'measured_queries': total, 'usable_queries': count, 'reference_interventions': count * 8,
        'batch_size': actual_batch, 'effective_feature_shape': [actual_batch, 8, len(FEATURES)], 'updates': steps,
        'seconds': elapsed, 'queries_per_second': actual_batch * steps / elapsed, 'seed': seed,
        'first_gradient_norm': first_gradient, 'first_parameter_delta_max': first_update,
        'loss_mean': means[0], 'intervention_loss_mean': means[1], 'ranking_loss_mean': means[2],
        'outcome_means': {key: float(value.float().mean()) for key, value in outcomes.items()},
        'positive_hit_interventions': int((outcomes['hit_gain'] > 0).sum()),
        'negative_hit_interventions': int((outcomes['hit_gain'] < 0).sum()),
    }
    if device.type == 'cuda':
        summary['peak_allocated_mib'] = torch.cuda.max_memory_allocated(device) / 2**20
        summary['peak_reserved_mib'] = torch.cuda.max_memory_reserved(device) / 2**20
    return packet, summary


def load_b5(packet, device):
    if (packet.get('version') != B5_SETTINGS['version'] or packet.get('settings') != B5_SETTINGS
            or packet.get('features') != list(FEATURES) or packet.get('fit_role') not in FIT_ROLES):
        raise ValueError('B5 state differs from the fitted feature definition or scoring recipe')
    model = B5().to(device)
    model.load_state_dict(packet['state_dict'], strict=True)
    return model.eval()


@torch.no_grad()
def score_b5(graph, context, model, query_cameras, *, part_scores=None, part_visibility=None):
    """Modify nonself R8 evidence under a bounded per-reference multiplier."""
    native = _native_votes(graph)
    observations = _observations(graph, context, query_cameras, native, part_scores, part_visibility)
    weight = _multiplier(model(observations))
    revised = native * weight[:, None]
    delta = (revised - native).sum(dim=-1).abs() / 8
    stats = torch.stack(((delta.amax(dim=-1) > 1.e-6).sum(), (weight > 1 + 1.e-6).sum(),
                         (weight < 1 - 1.e-6).sum(), native.sum(), revised.sum())).detach().cpu().tolist()
    return graph['global_scores'] + revised.sum(dim=-1) / 8, {
        'queries': len(native), 'activated_queries': int(stats[0]),
        'reference_votes_strengthened': int(stats[1]), 'reference_votes_discounted': int(stats[2]),
        'original_nonself_mass': stats[3], 'output_nonself_mass': stats[4],
    }
