"""Feature extraction, graph construction and scoring for RankCredit."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.optim.optimizer import register_optimizer_step_pre_hook, register_optimizer_step_post_hook

from local_query import rebuild_a2_graph
from q_scoring_modular import upstream_graph
import propagation_data_v5
import replay_math

METHODS = ('P4',)
benchmark = sys.modules[__name__]

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def sha(path):
    return file_hash(Path(path))

def sources():
    return propagation_data_v5, replay_math, dict(
        graph_sha256=sha(propagation_data_v5.__file__), replay_sha256=sha(replay_math.__file__))



# Encoder views and stripe descriptors.


STRIPES = [(i * 16 // 6, (i + 1) * 16 // 6) for i in range(6)]


def variant_images(images, index, view, donor=None):
    if view == 'clean':
        return images
    yy = torch.arange(256, device=images.device)[None, :, None]
    if donor is None:
        mask = yy < 96 if view == 'upper' else yy >= 160
        return images.masked_fill(mask[:, None], 0.)
    idx = index.to(images.device)[:, None, None]
    xx = torch.arange(128, device=images.device)[None, None, :]
    height = 48 + (idx * 13 % 65)
    width = 56 + (idx * 17 % 73)
    left = idx * 7 % (129 - width)
    offset = idx * 19 % 25
    if view == 'upper':
        top = offset
    elif view == 'lower':
        top = 256 - height - offset
    else:
        top = (256 - height) // 2 - 12 + offset
    inside = ((yy >= top) & (yy < top + height) & (xx >= left) & (xx < left + width))[:, None]
    texture = torch.where((idx[:, None] % 3) == 0, 0., donor.flip(-2))
    return torch.where(inside, texture, images)


class Extractor:
    def __init__(self, model, parts):
        self.model, self.parts = model, parts
        self.tokens = None
        if parts:
            self.model.official.base.norm.register_forward_hook(self.capture)

    def capture(self, _module, _inputs, output):
        self.tokens = output

    def __call__(self, images):
        values = self.model(images)['global'].float()
        if self.parts:
            if self.tokens is None or self.tokens.shape != (len(images), 129, 768):
                raise ValueError('Unexpected PersonViT patch grid')
            patches = self.tokens[:, 1:].reshape(len(images), 16, 8, 768)
            strips = torch.stack([patches[:, start:stop].mean(dim=(1, 2)) for start, stop in STRIPES], dim=1)
            self.tokens = None
        else:
            strips = None
        return values, strips


# Gallery neighborhoods and temporal evidence.


def neighbors(gallery, bank_path=None, seal=None, width=8):
    target = bank_path / 'gallery_neighbors.pt' if bank_path else None
    if width == 8 and target and target.exists():
        receipt = read(bank_path / 'gallery_neighbors.json')
        if receipt['bank_sha256'] != seal['bank_sha256'] or receipt['sha256'] != sha(target):
            raise ValueError('Archived neighbor-list receipt mismatch')
        return torch.load(target, mmap=True, weights_only=True).to(gallery.device)
    count = len(gallery)
    offset, batch, lists = 0, count, []
    while offset < count:
        stop = min(count, offset + batch)
        try:
            score = gallery[offset:stop] @ gallery.T
            row = torch.arange(stop - offset, device=gallery.device)
            score[row, row + offset] = -torch.inf
            lists.append(score.argsort(descending=True, stable=True)[:, :width].contiguous())
            del score
            offset = stop
        except torch.cuda.OutOfMemoryError:
            if batch == 1:
                raise
            batch = max(1, batch // 2)
            torch.cuda.empty_cache()
    return torch.cat(lists)


def native_graph(ops, query, gallery, start, nq, direct_delta=None):
    graph = ops.retrieval_graphs(query, gallery, np.arange(start, start + len(query)),
                                 np.arange(nq, nq + len(gallery)), candidates=50, references=8, return_full=True)
    if direct_delta is not None:
        base = graph['full_global']
        cosine = (3 - base.clamp_min(1e-8).reciprocal()) / 2
        adjusted = (3 - 2 * (cosine + direct_delta).clamp(-1, 1)).reciprocal()
        adjusted = torch.where(base.gt(0) & direct_delta.ne(0), adjusted, base)
        graph = rebuild_a2_graph(graph, adjusted, gallery)
    return graph


def training_rows(pids, cameras):
    """Use the first example per identity/camera when a cross-camera match remains."""
    roster = {}
    for index, (pid, camera) in enumerate(zip(pids.tolist(), cameras.tolist(), strict=True)):
        roster.setdefault(pid, {}).setdefault(camera, []).append(index)
    query = []
    for cameras_of_id in roster.values():
        for camera, rows in cameras_of_id.items():
            if any(cam != camera and len(examples) >= 2 for cam, examples in cameras_of_id.items()):
                query.append(rows[0])
    query = torch.tensor(sorted(query), dtype=torch.long)
    mask = torch.ones(len(pids), dtype=torch.bool)
    mask[query] = False
    return query, mask.nonzero().flatten()


def rank_and_score(replay, graph, candidate):
    return replay.apply_candidates(graph['full_global'].cpu().numpy(), graph['candidate_indices'].cpu().numpy(),
                                   candidate.cpu().numpy())


# Query ordering within each training view.


def fit_camera_groups(record):
    cameras = record['cameras']
    if bool(cameras.ge(0).all()):
        return cameras, True
    groups = record.get('metric_cameras')
    if (record['dataset'] != 'pduke' or not bool(cameras.eq(-1).all())
            or not isinstance(groups, torch.Tensor) or groups.dtype not in (torch.int32, torch.int64)
            or groups.shape != cameras.shape or groups.unique().tolist() != [0, 1]):
        raise ValueError('Unknown fit cameras require the canonical P-Duke occluded/whole role groups')
    return groups, False


# Part-based evidence and ranking metrics.


RANKS = (1, 5, 10)


def file_hash(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, record):
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def stable_topk(scores, count):
    """Match stable descending argsort, limiting the expensive tie fix to cutoffs."""
    values, indices = scores.topk(count, dim=1, largest=True, sorted=True)
    boundary = values[:, -1:]
    cutoff_ties = (scores == boundary).sum(1) > (values == boundary).sum(1)
    candidate_order = indices.sort(dim=1).values
    within_top = scores.gather(1, candidate_order).argsort(dim=1, descending=True, stable=True)
    result = candidate_order.gather(1, within_top)
    if bool(cutoff_ties.any()):
        result[cutoff_ties] = scores[cutoff_ties].argsort(dim=1, descending=True, stable=True)[:, :count]
    return result


@torch.inference_mode()
def exact_neighbors(gallery, width=8, *, initial_batch=4096):
    """Compute exact nonself neighbors with bounded row blocks."""
    count = len(gallery)
    if not 0 < width < count or initial_batch < 1:
        raise ValueError('Neighbor width must be smaller than the gallery')
    if gallery.is_cuda:
        free, _ = torch.cuda.mem_get_info(gallery.device)
        initial_batch = min(initial_batch, max(1, free // (20 * count)))
    else:
        initial_batch = min(initial_batch, max(1, 24_000_000 // count))
    width_rows = min(initial_batch, count - 1)
    result = torch.empty((count, width), dtype=torch.long, device=gallery.device)
    start = 0
    while start < count:
        stop = min(count, start + width_rows)
        retry = False
        try:
            cosine = gallery[start:stop] @ gallery.T
            local = torch.arange(stop - start, device=gallery.device)
            cosine[local, local + start] = -torch.inf
            result[start:stop] = stable_topk(cosine, width)
        except torch.cuda.OutOfMemoryError:
            if width_rows == 1:
                raise
            width_rows = max(1, width_rows // 2)
            retry = True
        finally:
            cosine = None
        if retry:
            torch.cuda.empty_cache()
        else:
            start = stop
    return result, width_rows


def vote_scores(b52, graph, context, model, query_cameras, neutralize_unknown):
    if not neutralize_unknown:
        return b52.score_b5(graph, context, model, query_cameras)[0]
    votes = b52._native_votes(graph)
    observations = b52._observations(graph, context, query_cameras, votes, None, None)
    cameras = context['cameras']
    candidate = cameras[graph['candidate_indices']]
    reference = cameras[graph['reference_indices']]
    known = (
        candidate.ge(0)[..., None] & query_cameras.ge(0)[:, None, None],
        reference.ge(0)[:, None, :] & query_cameras.ge(0)[:, None, None],
        candidate.ge(0)[..., None] & reference.ge(0)[:, None, :],
    )
    for name, mask in zip(('same_query_candidate_camera', 'same_query_reference_camera',
                           'same_candidate_reference_camera'), known, strict=True):
        observations[..., b52.FEATURES.index(name)].masked_fill_(~mask, 0.)
    rank, ap = model(observations)
    weights = b52._multiplier(b52._fuse(rank, ap, observations))
    return graph['global_scores'] + (votes * weights).sum(dim=-1) / 8


class Metrics:
    def __init__(self, count):
        self.ap = np.full(count, np.nan, dtype=np.float64)
        self.hits = np.zeros((count, len(RANKS)), dtype=np.uint8)

    def measure(self, order, start, query_pids, gallery_pids, query_cameras, gallery_cameras):
        for local, permutation in enumerate(order):
            row = start + local
            pid = query_pids[row]
            if pid < 0:
                continue
            expected = gallery_pids[permutation]
            found = expected == pid
            eligible = expected >= 0
            camera = query_cameras[row]
            if camera >= 0:
                eligible &= ~(found & (gallery_cameras[permutation] == camera))
            positives = np.flatnonzero(found[eligible]) + 1
            if positives.size:
                self.hits[row] = positives[0] <= RANKS
                self.ap[row] = (np.arange(1, positives.size + 1) / positives).mean()

    def summary(self):
        valid = np.isfinite(self.ap)
        if not valid.any():
            raise ValueError('No queries have valid gallery positives after the dataset filter')
        return dict(n=int(valid.sum()), skipped=int((~valid).sum()), correct=int(self.hits[valid, 0].sum()),
                    mAP=float(self.ap[valid].mean()),
                    **{f'rank{k}': float(rate) for k, rate in zip(RANKS, self.hits[valid].mean(0), strict=True)})


# Full-gallery ranking for blocks of queries.


def require(test, reason):
    if not test:
        raise ValueError(reason)


def mark(timings, label, start, device):
    torch.cuda.synchronize(device)
    timings[label] += perf_counter() - start
    return perf_counter()


def score_block(s, start, stop, sample=None, measure=False):
    query = s['query'][start:stop]
    gallery = s['gallery']
    raw = s['common'].native_graph(s['ops'], query, gallery, start, s['nq'])
    times, counts, packet = Counter(), {}, {}
    last = perf_counter()
    if measure:
        last = mark(times, 'raw_barrier_seconds', last, gallery.device)
    context = s['timing'] if s['frames'] is None else {
        **s['timing'], 'query_cameras': s['qc'][start:stop], 'query_frames': s['frames'][start:stop]}
    camera = s['qc'][start:stop]
    links_camera = camera.masked_fill(camera.lt(0), -2)
    for method in METHODS:
        changes = Counter()
        graph = raw
        if method == 'P4':
            expanded, stats = s['a4'].refine_a4(raw, s['graphs'])
            graph = s['local'].rebuild_a2_graph(raw, expanded, gallery)
            changes.update({f'a4_{key}': value for key, value in stats.items() if type(value) is int})
            if measure:
                last = mark(times, f'{method}_a4_seconds', last, gallery.device)
            del expanded
        else:
            changes['a4_queries'] = 0
            if measure:
                last = perf_counter()
        original = graph
        graph, native = s['qup'].apply(graph, context, 'q49' if s['frames'] is not None else 'native')
        visual = dict(gallery=gallery, neighbors=s['neighbors'], raw=raw, direct=raw,
                      has_time=s['frames'] is not None, has_camera=camera.ge(0))
        if s['parts'] is not None:
            visual.update(query_parts=s['parts'][start:stop], gallery_parts=s['parts'][s['nq']:])
        graph, policy = upstream_graph(graph, 'Q41', s['registry'], visual)
        for prefix, audit in (('native_', native), ('policy_', policy)):
            changes.update({f'{prefix}{key}': value for key, value in audit.items() if type(value) is int})
        changed_votes = graph['reference_weights'].ne(original['reference_weights'])
        changed_ids = graph['candidate_indices'].ne(original['candidate_indices'])
        changes.update(evidence_queries_changed=int((changed_votes.any(dim=(1, 2)) | changed_ids.any(1)).sum()),
                       evidence_vote_entries_changed=int(changed_votes.sum()),
                       evidence_candidate_entries_changed=int(changed_ids.sum()),
                       q41_visual_eligible_queries=int(camera.lt(0).sum()) if s['frames'] is None else 0,
                       q49_timed_queries=len(query) if s['frames'] is not None else 0)
        if measure:
            last = mark(times, f'{method}_evidence_seconds', last, gallery.device)
        b52 = s['b52']
        if s['unknown']:
            weighted = benchmark.vote_scores(b52, graph, s['vote_ctx'], s['vote_model'], links_camera, True)
        else:
            weighted, audit = b52.score_b5(graph, s['vote_ctx'], s['vote_model'], links_camera)
            changes.update({f'b52_{key}': value for key, value in audit.items() if type(value) is int})
        ordinary = graph['global_scores'] + b52._native_votes(graph).sum(-1) / graph['reference_indices'].size(1)
        effect = (weighted - ordinary).abs().gt(1.e-7)
        changes.update(b52_queries=len(query), b52_queries_weighting_changed=int(effect.any(1).sum()),
                       b52_candidate_scores_changed=int(effect.sum()))
        if measure:
            last = mark(times, f'{method}_b52_seconds', last, gallery.device)
        selected = slice(None) if sample is None else torch.as_tensor(sample, device=gallery.device)
        reduced = {key: graph[key][selected] for key in ('full_global', 'candidate_indices')}
        # Replay the exact Stage 8 score insertion and stable full-gallery order.
        values = s['common'].rank_and_score(s['replay'], reduced, weighted[selected])
        require(np.isfinite(values).all(), f'Non-finite final scores in {method}')
        order = np.argsort(-values, axis=1, kind='stable').astype(np.int32)
        packet[method] = (order, reduced['candidate_indices'].cpu().numpy())
        counts[method] = changes
        if measure:
            last = mark(times, f'{method}_final_ranking_seconds', last, gallery.device)
        del original, graph, weighted, ordinary, reduced, values
    return packet, counts, times


# Training episodes and fitting for the voting head.


VIEWS = ('clean', 'upper', 'lower', 'middle')


CAMERA_FEATURES = ('same_query_candidate_camera', 'same_query_reference_camera',
                   'same_candidate_reference_camera')


ROLE = 'full_train'


@torch.no_grad()
def episode_packets(dataset, record, views, source, device, prior, width):
    common, a4, local, vote = (source[name] for name in
                               ('stage3_eval_v9', 'manifold_query', 'local_query', 'b52'))
    groups, physical = (record['cameras'], True) if dataset == 'oduke' else fit_camera_groups(record)
    ops, _, kernel = common.sources()
    qi, gi = common.training_rows(record['pids'], groups)
    expected = prior['episodes']['clean']
    if (len(qi), len(gi)) != (expected['queries'], expected['gallery']):
        raise ValueError('Training episodes must cover the full training split')
    g = F.normalize(views['clean'][gi].to(device=device, dtype=torch.float32), dim=1)
    if dataset == 'oduke':
        table = common.neighbors(g)
    else:
        table, _ = exact_neighbors(g)
    context = a4.prepare_a4(g, table)
    target_context = vote.prepare_b5(g, table, record['cameras'][gi].to(device))
    target_context = {**target_context, 'cameras': groups[gi].to(device)}
    qp, gp, qg = (data.to(device) for data in (record['pids'][qi], record['pids'][gi], groups[qi]))
    packets, counts = [], {}
    masked_camera_indices = tuple(vote.FEATURES.index(name) for name in CAMERA_FEATURES)
    for view in VIEWS:
        q = F.normalize(views[view][qi].to(device=device, dtype=torch.float32), dim=1)
        sizes, offset, usable, edges = [], 0, 0, 0
        while offset < len(q):
            stop = min(offset + width, len(q))
            raw = adjusted = graph = None
            try:
                raw = common.native_graph(ops, q[offset:stop], g, offset, len(q))
                adjusted, _ = a4.refine_a4(raw, context)
                graph = local.rebuild_a2_graph(raw, adjusted, g)
                if (graph['candidate_indices'].shape != (stop - offset, 50)
                        or not torch.equal(graph['candidate_indices'][:, :8], graph['reference_indices'])):
                    raise ValueError('Expected native A4 C50/R8 candidate and support order')
                packet = vote.b5_examples(graph, target_context, qp[offset:stop], gp, qg[offset:stop], fit_role=ROLE)
            except torch.cuda.OutOfMemoryError:
                if width <= 1:
                    raise
                width //= 2
            else:
                if (packet['fit_role'] != ROLE or packet['uses_frozen_downstream']
                        or bool(packet['bonus'].ne(0).any()) or packet['measured_queries'] != stop - offset):
                    raise ValueError('Label packet includes unapproved supervision')
                if not physical:
                    packet['features'][..., list(masked_camera_indices)] = 0.
                usable += packet['usable_queries']
                edges += int(packet['valid_edges'].sum())
                sizes.append(stop - offset)
                offset = stop
                if packet['usable_queries']:
                    packets.append(packet)
                continue
            del raw, adjusted, graph
            torch.cuda.empty_cache()
        counts[view] = dict(queries=len(qi), gallery=len(gi), graph_batches=sizes,
                            usable_queries=usable, valid_edges=edges)
        print(json.dumps({'event': 'fresh_labels', 'dataset': dataset, 'view': view, **counts[view]}), flush=True)
    return packets, counts, kernel, physical


def train(vote, packets, device, batch, steps, seed, progress):
    updates, first = 0, {}

    def parameters(optimizer):
        return [p for group in optimizer.param_groups for p in group['params']]

    def before(optimizer, *_):
        if updates == 0:
            params = parameters(optimizer)
            first['gradient_norms'] = [float(p.grad.norm()) for p in params]
            first['initial_parameters'] = [p.detach().clone() for p in params]

    def after(optimizer, *_):
        nonlocal updates
        updates += 1
        if updates == 1:
            first['parameter_deltas'] = [float((p.detach() - initial).abs().max()) for p, initial in
                                         zip(parameters(optimizer), first.pop('initial_parameters'), strict=True)]
        if updates in (1, 75, 150, 225, steps):
            save_json(progress, dict(optimizer_updates=updates, steps=steps, actual_batch=batch))

    hooks = register_optimizer_step_pre_hook(before), register_optimizer_step_post_hook(after)
    try:
        weights, fit = vote.fit_b5(packets, device, fit_role=ROLE, batch_size=batch, steps=steps, seed=seed)
    finally:
        for hook in hooks:
            hook.remove()
    if (updates != steps or fit['updates'] != steps or fit['uses_frozen_downstream'] or fit['batch_size'] != batch
            or not all(math.isfinite(value) and value > 0 for value in
                       (*first['gradient_norms'], *first['parameter_deltas']))):
        raise ValueError('Optimizer, training batch or live gradients differ from the strict fit contract')
    # Inference validation of the saved model on actual regenerated training observations.
    model = vote.load_b5(weights, device)
    with torch.no_grad():
        scores = model(packets[0]['features'][:2].to(device))
    if len(scores) != 2 or any(s.shape != (2, 50, 8) or not bool(s.isfinite().all()) for s in scores):
        raise ValueError('B5.2 could not reproduce finite scores on real training observations')
    return weights, fit, updates, first
