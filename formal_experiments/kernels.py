"""Candidate, reference, and trainable-vote comparisons for RankCredit."""
from inspect import getsource, unwrap
from types import FunctionType, ModuleType
from pathlib import Path
import importlib
import json
import numpy as np
import torch
from torch.nn.functional import normalize
from torch.nn import functional as F
from vote_norm import legal_reference_mask


# occluded_internal.py
METHODS = {
    'uniform': ('frozen', 'time_q49', 'uniform'),
    'similarity': ('frozen', 'time_q49', 'similarity'),
    'legal_mean': ('frozen', 'time_q49', 'legal_mean'),
    'm2_off': ('frozen', 'time_none', 'uniform'),
    'time_direct': ('frozen', 'time_direct', 'uniform'),
    'time_bridge': ('frozen', 'time_bridge', 'uniform'),
    'time_joint_no_admission': ('frozen', 'time_q48r', 'uniform'),
    'visual_only': ('frozen', 'visual_q41', 'uniform'),
    'aqe': ('aqe', 'time_q49', 'uniform'),
    'weighted_aqe': ('weighted_aqe', 'time_q49', 'uniform'),
    'ordinary_knn': ('ordinary_knn', 'time_q49', 'uniform'),
    'retain_return': ('retain_return', 'time_q49', 'uniform'),
    'restart_025': ('restart_025', 'time_q49', 'uniform'),
    'restart_075': ('restart_075', 'time_q49', 'uniform'),
    'gain_050': ('gain_050', 'time_q49', 'uniform'),
    'gain_100': ('gain_100', 'time_q49', 'uniform'),
    'admission_2': ('frozen', 'sensitivity/max_replacements/2', 'uniform'),
}


# occluded_internal.py
def change_globals(function, updates):
    original = unwrap(function)
    revised = FunctionType(original.__code__, {**original.__globals__, **updates},
                           original.__name__, original.__defaults__, original.__closure__)
    revised.__kwdefaults__ = original.__kwdefaults__
    return revised


# occluded_internal.py
def prepare_a4(module, gallery, neighbors, variants):
    original = module.prepare_a4(gallery, neighbors)
    states = {'frozen': (module.refine_a4, original)}
    if 'ordinary_knn' in variants:
        references = original['neighbors']
        rows = torch.arange(len(gallery), device=gallery.device)
        reverse = references[references].eq(rows[:, None, None])
        weight = ((1. + (gallery[:, None] * gallery[references]).sum(-1)) * .5).clamp(0., 1.).pow(3)
        transition = weight / weight.sum(1, keepdim=True).clamp_min(1.e-12)
        return_two = (transition * (transition[references] * reverse).sum(-1)).sum(-1)
        return_three = gallery.new_empty(len(gallery))
        for start in range(0, len(gallery), 1536):
            stop = min(start + 1536, len(gallery))
            first = references[start:stop]
            second = references[first]
            back = references[second].eq(rows[start:stop, None, None, None])
            return_three[start:stop] = (transition[start:stop, :, None] * transition[first]
                                        * (transition[second] * back).sum(-1)).sum((1, 2))
        restart = module.A4_SETTINGS['restart']
        walk = 1. - restart
        own = restart + restart * walk**2 * return_two + walk**3 * return_three
        states['ordinary_knn'] = (module.refine_a4, {**original, 'transition': transition, 'own_return': own,
                                                    'isolated_gallery_rows': int(weight.sum(1).eq(0.).sum())})
    if 'retain_return' in variants:
        states['retain_return'] = (module.refine_a4, {**original, 'own_return': torch.zeros_like(original['own_return'])})
    for name, parameter, value in (('restart_025', 'restart', .25), ('restart_075', 'restart', .75),
                                    ('gain_050', 'range_gain', .50), ('gain_100', 'range_gain', 1.)):
        if name in variants:
            settings = {**module.A4_SETTINGS, parameter: value}
            refine = change_globals(module.refine_a4, {'A4_SETTINGS': settings})
            context = (change_globals(module.prepare_a4, {'A4_SETTINGS': settings})(gallery, neighbors)
                       if parameter == 'restart' else original)
            states[name] = (refine, context)
    return states


# occluded_internal.py
def expanded_graph(raw, query, gallery, variant, a4_states, local):
    if variant in ('aqe', 'weighted_aqe'):
        refs = gallery[raw['reference_indices']]
        affinity = (query[:, None] * refs).sum(-1).clamp_min(0.)
        power = 0 if variant == 'aqe' else 3
        vector = F.normalize(query + (refs * affinity.pow(power)[..., None]).sum(1), dim=-1)
        scores = (3. - 2. * (vector @ gallery.T).clamp(-1., 1.)).reciprocal()
        scores = scores.masked_fill(raw['full_global'].le(0.), 0.)
        audit = {'queries_refined': int(scores.ne(raw['full_global']).any(1).sum())}
    else:
        function, context = a4_states[variant]
        scores, audit = function(raw, context)
    return local.rebuild_a2_graph(raw, scores, gallery), audit


# occluded_internal.py
def vote_scores(graph, variant):
    legal = legal_reference_mask(graph)
    value = graph['reference_weights'].masked_fill(~legal, 0.)
    if variant == 'similarity':
        factors = graph['full_global'].gather(1, graph['reference_indices'])[:, None] * legal
        addition = (value * factors).sum(-1) / factors.sum(-1).clamp_min(1.e-12)
    elif variant == 'legal_mean':
        addition = value.sum(-1) / legal.sum(-1).clamp_min(1)
    else:
        addition = value.mean(-1)
    return graph['global_scores'] + addition


# occluded_cr.py
LEVELS = {'c40': (40, 8), 'c70': (70, 8), 'r4': (50, 4), 'r12': (50, 12)}


# occluded_cr.py
def resize_qup(source, candidates, references):
    qup = patched(source, {'CANDIDATES = 50': 'CANDIDATES = WIDTH_C',
                           'REFERENCES = 8': 'REFERENCES = WIDTH_R'},
                  WIDTH_C=candidates, WIDTH_R=references)
    admission = patched(importlib.import_module('qup_frame_admission'),
                        {'C50 = 50': 'C50 = WIDTH_C', 'from qup import _inputs': '_inputs = native_inputs'},
                        WIDTH_C=candidates, native_inputs=qup._inputs)
    if not references <= admission.PROTECTED_CANDIDATES < candidates:
        raise ValueError('Q49 must protect the complete original reference prefix')
    return qup, admission


def patched(module, replacements, **globals_):
    source = Path(module.__file__).read_text(encoding='utf-8')
    for old, new in replacements.items():
        if not source.count(old):
            raise ValueError(f'Frozen input interface changed in {module.__name__}: {old}')
        source = source.replace(old,new)
    target = ModuleType('s8_variable_' + module.__name__)
    target.__file__ = module.__file__
    target.__dict__.update(globals_)
    exec(compile(source,module.__file__,'exec'),target.__dict__)
    return target


# matrix_recover_p0.py
def baseline_order(vectors, nq):
    """Historical _plain_metrics float32 CLS kernel and its default tie order."""
    unit = normalize(vectors, dim=1)
    gallery = unit[nq:]
    gallery_norm = gallery.square().sum(1)
    for start in range(0, nq, 96):
        query = unit[start:min(start + 96, nq)]
        distance = query.square().sum(1, keepdim=True) + gallery_norm[None, :]
        distance.addmm_(query, gallery.T, beta=1, alpha=-2)
        yield start, np.argsort(distance.numpy(), axis=1)


# robust_queries.py
def mask_bounds(part, percent):
    height = round(256 * percent / 100)
    return {'upper': 0, 'middle': (256 - height)//2, 'lower': 256-height}[part], height


# occluded_vote_fit.py
VARIANTS = ('b5', 'b51', 'rank_only', 'ap_only', 'no_order_loss')


# occluded_vote_fit.py
def variant_module(source, name, settings=None):
    """Clone the frozen architecture and change only the nominated training objective."""
    variant = ModuleType(f'_stage10_occluded_{name}')
    variant.__file__ = source.__file__
    if name in ('b5', 'b51'):
        variant.__dict__.update(vars(source))
        if name == 'b5':
            # The older voter samples with replacement even when some training
            # queries are ineligible. Preserve a paired optimizer batch.
            body = getsource(source.fit_b5)
            needle = 'actual_batch = min(batch_size, count)'
            if body.count(needle) != 1 or 'torch.randint(count, (actual_batch,)' not in body:
                raise ValueError('Archived B5 replacement sampler changed')
            exec(compile(body.replace(needle, 'actual_batch = batch_size'), source.__file__, 'exec'),
                 variant.__dict__)
        return variant
    variant.__dict__.update(vars(source))
    options = dict(source.SETTINGS)
    if name == 'rank_only':
        options.update(rank_head_weight=1., ap_head_weight=0.)
    elif name == 'ap_only':
        options.update(rank_head_weight=0., ap_head_weight=1.)
    elif name == 'no_order_loss':
        options.update(rank_loss_weight=0.)
    if settings is not None and settings != options:
        raise ValueError('Stored controlled objective differs from source')
    variant.SETTINGS = options
    body = getsource(source.fit_b5) + '\n' + getsource(source.load_b5) + '\n' + getsource(source.score_b5)
    if name in ('rank_only', 'ap_only'):
        selected = name.removesuffix('_only')
        unused = 'ap_head' if selected == 'rank' else 'rank_head'
        a = "heads = {'rank': model.rank_head, 'ap': model.ap_head}"
        if body.count(a) != 1:
            raise ValueError('The archived head-gradient assertion changed')
        body = body.replace(a, f"heads = {{'{selected}': model.{selected}_head}}")

        class SingleOutcome(source.B52):
            def __init__(self):
                super().__init__()
                getattr(self, unused).requires_grad_(False)

        def selected_prediction(rank, ap, observed):
            return rank if selected == 'rank' else ap

        variant.B52 = SingleOutcome
        variant._fuse = selected_prediction
    exec(compile(body, source.__file__, 'exec'), variant.__dict__)
    return variant


# occluded_vote_fit.py
@torch.inference_mode()
def reference_packets(record, views, source, device, width, variants):
    common, a4, local = (source[name] for name in ('stage3_eval_v9', 'manifold_query', 'local_query'))
    qi, gi = common.training_rows(record['pids'], record['cameras'])
    selected = {name: importlib.import_module(name) for name in variants}
    g = F.normalize(views['clean'][gi].to(device, dtype=torch.float32), dim=1)
    table, _ = source['exact_neighbors'](g)
    query_context = a4.prepare_a4(g, table)
    gallery_camera = record['cameras'][gi].to(device)
    vote_context = {name: op.prepare_b5(g, table, gallery_camera) for name, op in selected.items()}
    qp, gp, qc = (data.to(device) for data in (record['pids'][qi], record['pids'][gi], record['cameras'][qi]))
    ops, _, kernel = common.sources()
    results = {name: [] for name in variants}
    episode_counts = {}
    for view in VIEWS:
        q = F.normalize(views[view][qi].to(device, dtype=torch.float32), dim=1)
        offset, sizes = 0, []
        while offset < len(q):
            stop = min(offset + width, len(q))
            try:
                raw = common.native_graph(ops, q[offset:stop], g, offset, len(q))
                direct, _ = a4.refine_a4(raw, query_context)
                graph = local.rebuild_a2_graph(raw, direct, g)
                packets = {name: op.b5_examples(graph, vote_context[name], qp[offset:stop], gp, qc[offset:stop],
                                               fit_role=ROLE) for name, op in selected.items()}
            except torch.cuda.OutOfMemoryError:
                if width <= 1:
                    raise
                raw = direct = graph = packets = None
                width //= 2
                torch.cuda.empty_cache()
                continue
            for name, packet in packets.items():
                if (packet['fit_role'] != ROLE or packet.get('uses_frozen_downstream', False)
                        or ('bonus' in packet and bool(packet['bonus'].ne(0).any()))):
                    raise ValueError('Incorrect training supervision')
                results[name].append(packet)
            sizes.append(stop-offset)
            offset = stop
        episode_counts[view] = {'batches': sizes, 'queries': len(q), 'gallery': len(g)}
        print(json.dumps({'view': view, 'queries': len(q), 'graph_batch': width, 'methods': list(variants)}), flush=True)
    return results, episode_counts, kernel


# occluded_vote_fit.py
def train(args, device, variant_name, module, model_path, packets, budget, episodes, kernel, proof):
    batch, steps, seed = (budget[key] for key in ('batch_size', 'updates', 'seed'))
    lock = dict(dataset='occluded_duke', variant=variant_name, fit_role=ROLE, notes='native A4 exact vote deletion',
                steps=steps, seed=seed, batch=batch, source_sha256=file_hash(module.__file__),
                strict_source_sha256=file_hash(sys.modules['strict_fit'].__file__),
                fitting_code_sha256=file_hash(__file__), training_provenance=proof, device=args.device)
    folder = model_path.parent
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder/'fit_lock.json'
    if marker.exists() and read(marker) != lock:
        raise ValueError('This output already belongs to a different immutable ablation configuration')
    save_json(marker, lock)
    done = folder/'fit.json'
    if done.exists():
        record = read(done)
        if record['fit_lock'] == lock and record['weights_sha256'] == file_hash(model_path):
            return record
        raise ValueError('Completed variant differs from its fitted weight receipt')
    updates = 0

    def counted(optimizer, *_):
        nonlocal updates
        updates += 1
        if updates in (1, 75, 150, 225, steps):
            save_json(folder/'progress.json', {'actual_batch': batch, 'optimizer_updates': updates, 'steps': steps})

    hook = register_optimizer_step_post_hook(counted)
    try:
        weights, result = module.fit_b5(packets, device, fit_role=ROLE, batch_size=batch, steps=steps, seed=seed)
    finally:
        hook.remove()
    if (updates != result['updates'] or updates != steps or result['batch_size'] != batch
            or result.get('uses_frozen_downstream', False)
            or result['first_gradient_norm'] <= 0. or result['first_parameter_delta_max'] <= 0.):
        raise ValueError('Variant failed to complete matching updates with live gradients')
    module.load_b5(weights, device)
    temp = model_path.with_suffix('.tmp')
    torch.save(weights, temp)
    temp.replace(model_path)
    record = dict(verified=True, fit_lock=lock, fit_role=ROLE, fit_data_sha256=proof['fit_data_sha256'],
                  encoder_sha256=proof['encoder_sha256'], weights_sha256=file_hash(model_path), steps=steps,
                  seed=seed, strict_training=True, uses_b13=False, uses_b136=False, official_test_used=False,
                  optimizer_updates=updates, episodes=episodes, fit=result, kernel=kernel)
    save_json(done, record)
    print(json.dumps({'variant': variant_name, 'receipt': str(done), 'optimizer_updates': updates}), flush=True)
    return record


# occluded_vote_compare.py
def fused(operator, scale):
    def weighted(rank, ap, features):
        rank_fraction = .65 - .30 * features[..., operator.FEATURES.index('candidate_position')].clamp(0., 1.)
        return (scale * rank_fraction * rank + (1. - rank_fraction) * ap) / (
                scale * rank_fraction + 1. - rank_fraction)
    return change_globals(operator.score_b5, {'_fuse': weighted})


# occluded_vote_granularity.py
def pooled(operator):
    def score(graph, context, model, query_cameras):
        votes = operator._native_votes(graph)
        fields = operator._observations(graph, context, query_cameras, votes, None, None)
        rank, ap = model(fields)
        individual = operator._multiplier(operator._fuse(rank, ap, fields))
        valid = votes.gt(0)
        count = valid.sum(dim=1, keepdim=True)
        average = individual.masked_fill(~valid, 0.).sum(dim=1, keepdim=True) / count.clamp_min(1)
        shared = torch.where(count > 0, average, 1.)
        weighted = votes * shared
        return graph['global_scores'] + weighted.sum(dim=-1) / votes.shape[-1], dict(
            eligible_edges=int(valid.sum()),
            changed_edges=int((valid & ((shared - individual).abs() > 1.e-6)).sum()),
            queries_with_changed_edges=int((valid & ((shared - individual).abs() > 1.e-6)).flatten(1).any(1).sum()),
        )

    return score


from p4_runtime.reused import ROLE, VIEWS, file_hash, read, save_json
from torch.optim.optimizer import register_optimizer_step_post_hook

# Portable strict-fit implementation used for the provenance field of the preserved fit kernel.
import p4_runtime.reused as strict_fit
import sys
sys.modules.setdefault('strict_fit', strict_fit)
