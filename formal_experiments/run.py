"""Replay the strict P4 Occluded-Duke appendix from regenerated feature banks."""
from argparse import ArgumentParser, BooleanOptionalAction
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE / 'native')]

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

import p4
from p4 import b52, local_query, manifold_query, qup, qup_frame_prior, reused
import evidence_variants as evidence
import kernels
from qup_frame_votes import apply_votes
from vote_norm import legal_reference_mask


MASKS = {f'{part}_{level:02d}': (part, level)
         for part in ('upper', 'middle', 'lower') for level in (10, 20, 30, 40, 50)}
MAIN = {'F11000': ('frozen', 'time_none', 'uniform'),
        'F11100': ('frozen', 'time_q49', 'uniform'),
        'F11010': ('frozen', 'time_none', 'strict'),
        'F11110': ('frozen', 'time_q49', 'strict')}
VOTE = {
    'candidate_specific': 'strict', 'reference_shared': 'reference_shared',
    'rank_weight_halved': 'rank_weight_halved', 'rank_weight_doubled': 'rank_weight_doubled',
    **{key: key for key in kernels.VARIANTS},
}
CONTROLS = {**kernels.METHODS, **MAIN,
            **{name: ('frozen', 'time_q49', mode) for name, mode in VOTE.items()},
            **{name: ('frozen', name, 'uniform') for name in kernels.LEVELS}}
METRICS = ('rank1', 'rank5', 'rank10', 'mAP')


def rows_for_extraction(args, config):
    if args.scope is None:
        rows, count, cameras, _, _ = p4.input_rows(args, config, training=False)
        return rows, count, 'official', cameras
    scope = reused.read(args.scope)
    fit, held = scope['fit'], scope['confirmation']
    queries, gallery = held['queries'], held['gallery']
    if (set(fit['identities']) & set(held['identities']) or len(queries) != 514
            or set(queries) & set(gallery) or len(set(queries + gallery)) != len(queries + gallery)):
        raise ValueError('The provided scope is not the frozen 514-query identity-disjoint protocol')
    train = {Path(row[0]).name: row for row in p4.train_roster(config, args.dataset)}
    names = queries + gallery
    if set(int(name.split('_')[0]) for name in names) != set(held['identities']):
        raise ValueError('Held roster names disagree with their declared identities')
    rows = [(train[name][0], int(name.split('_')[0]), train[name][2], 1) for name in names]
    return rows, len(queries), 'development', [row[2] for row in rows]


@torch.inference_mode()
def extract_features(args, device, save=True):
    start = perf_counter()
    args.dataset = 'occluded_duke'
    args.work_dir = args.out.parent
    config = p4.make_config(args.dataset, args.data_root, None, args.work_dir)
    rows, count, role, cameras = rows_for_extraction(args, config)
    clean = not args.mask
    checkpoint = torch.load(args.checkpoint, mmap=True, weights_only=True, map_location='cpu')
    if checkpoint['epoch'] != 120:
        raise ValueError('Expected an Occluded-Duke E120 checkpoint')
    weights = checkpoint['model']
    sizes = [value.size(0) for key, value in weights.items() if key.endswith('classifier.weight')]
    if len(sizes) != 1 or (role == 'official' and sizes[0] != 702):
        raise ValueError('Unexpected checkpoint architecture')
    if args.scope is not None:
        expected = len(reused.read(args.scope)['fit']['identities'])
        if sizes[0] != expected:
            raise ValueError('Sensitivity needs an E120 encoder fitted on the held scope training identities')
    encoder = p4.build_encoder(config, sizes[0], initialize=False)
    encoder.load_state_dict(weights, strict=True)
    del checkpoint, weights
    encoder = reused.Extractor(encoder.to(device).eval(), parts=args.parts)
    bound = len(rows) if clean else count
    if args.stop is not None:
        bound = min(bound, args.stop)
    lo = args.start
    if not 0 <= lo < bound:
        raise ValueError('The extraction slice is empty')
    dataset = p4.OrderedCrops(rows[lo:bound], config, training=False)
    loader = DataLoader(dataset, batch_size=args.batch, num_workers=args.workers, shuffle=False,
                        pin_memory=device.type == 'cuda',
                        **({'prefetch_factor': 1} if args.workers else {}))
    features = torch.empty((len(dataset), 768), dtype=torch.float32)
    parts = torch.empty((len(dataset), 6, 768), dtype=torch.float32) if args.parts else None
    upper = height = None
    if args.mask:
        upper, height = kernels.mask_bounds(*MASKS[args.mask])
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    encoding_start = perf_counter()
    completed = 0
    for indices, images in loader:
        images = images.to(device, non_blocking=True)
        if upper is not None:
            images[:, :, upper:upper + height, :] = 0
        values, stripes = encoder(images)
        features[indices] = values.cpu()
        if parts is not None:
            parts[indices] = stripes.cpu()
        completed += len(indices)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    if completed != len(dataset) or not features.isfinite().all():
        raise ValueError('The ordered feature extraction is incomplete or nonfinite')
    metrics = dict(loading_seconds=encoding_start-start, encoding_seconds=perf_counter()-encoding_start,
                   batch=args.batch, device=str(device), rows=len(dataset))
    if device.type == 'cuda':
        metrics['peak_allocated_bytes'] = torch.cuda.max_memory_allocated(device)
        metrics['peak_reserved_bytes'] = torch.cuda.max_memory_reserved(device)
        metrics['gpu'] = torch.cuda.get_device_name(device)
    bank = dict(dataset='occluded_duke', source='occluded_duke', role=role,
                encoder_epoch=120, encoder_sha256=reused.sha(args.checkpoint),
                names=[Path(row[0]).name for row in rows[lo:bound]],
                pids=torch.tensor([row[1] for row in rows[lo:bound]]),
                cameras=torch.tensor(cameras[lo:bound]), num_query=count,
                features={'clean': features}, metric_cameras=torch.tensor(cameras[lo:bound]),
                synchronized_frames=True, input_size=[256, 128], mask=args.mask, rows=[lo, bound],
                scope_sha256=reused.sha(args.scope) if args.scope else None, extraction=metrics)
    if parts is not None:
        bank['parts'] = parts
    if save:
        p4.save_torch(args.out, bank)
    return bank


def load_bank(path):
    bank = torch.load(path, weights_only=True, mmap=True, map_location='cpu')
    values = bank['features']['clean']
    if (bank['dataset'] != 'occluded_duke' or values.shape != (len(bank['names']), 768)
            or values.dtype != torch.float32 or len(bank['pids']) != len(bank['names'])):
        raise ValueError(f'Invalid Occluded-Duke feature bank {path}')
    return bank


def setup(bank, args, device):
    started = perf_counter()
    nq = bank['num_query']
    unit = F.normalize(bank['features']['clean'].to(device), dim=1)
    query, gallery = unit[:nq], unit[nq:]
    cameras = bank['cameras'].to(device)
    if bank['role'] == 'official' and (len(query), len(gallery)) != (2210, 17661):
        raise ValueError('Expected all official Occluded-Duke query and gallery images')
    if bank['role'] == 'development' and (len(query) != 514 or not bank.get('scope_sha256')):
        raise ValueError('Expected the held Occluded-Duke identity-disjoint roster')
    if getattr(args, 'prior', None):
        if bank['role'] == 'development':
            prior_receipt = args.prior.with_name('scope.json')
            if (not prior_receipt.is_file()
                    or reused.read(prior_receipt)['scope_sha256'] != bank['scope_sha256']):
                raise ValueError('Held scoring requires the matching fit-scope-only prior')
        prior_path = args.prior
    else:
        receipt = reused.read(args.fit_dir / 'strict_fit.json')
        prior_path = args.fit_dir / 'frame_prior.pt'
        if reused.sha(prior_path) != receipt['frame_prior_sha256']:
            raise ValueError('The official timing prior does not match the strict fit')
        if bank['role'] != 'official':
            raise ValueError('Supply the fit-scope prior using --prior for held-development analyses')
    prior = qup_frame_prior.load_prior(prior_path, device=device)
    _, frames = qup_frame_prior.parse_observations(bank['names'], cameras, device=device)
    neighbors = reused.exact_neighbors(gallery)[0]
    timed = dict(qup.prepare(gallery, neighbors, cameras[nq:]), frame_prior=prior, gallery_frames=frames[nq:])
    ops, ranking, _ = reused.sources()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return SimpleNamespace(query=query, gallery=gallery, nq=nq, qc=cameras[:nq], gc=cameras[nq:],
                           frames=frames, neighbors=neighbors, timed=timed, ops=ops, ranking=ranking,
                           setup_seconds=perf_counter()-started, parts=bank.get('parts'))


def fit_vote_models(modes, bank, state, args, device):
    names = set(modes) & set(VOTE.values())
    if not names:
        return {}
    standard = names - set(kernels.VARIANTS)
    loaded = {}
    if standard:
        proof = reused.read(args.fit_dir / 'strict_fit.json')
        weights = args.fit_dir / 'strict_vote.pt'
        if (not proof['verified'] or proof['encoder_sha256'] != bank['encoder_sha256']
                or proof['weights_sha256'] != reused.sha(weights)):
            raise ValueError('Strict B5.2 head does not match the official O04 encoder')
        model = b52.load_b5(torch.load(weights, mmap=True, weights_only=True, map_location='cpu'), device)
        choices = dict(strict=b52.score_b5, reference_shared=kernels.pooled(b52),
                       rank_weight_halved=kernels.fused(b52, .5), rank_weight_doubled=kernels.fused(b52, 2.))
        context = b52.prepare_b5(state.gallery, state.neighbors, state.gc)
        loaded.update({key: (choices[key], context, model) for key in standard})
    for name in sorted(names & set(kernels.VARIANTS)):
        if args.refits is None:
            raise ValueError('Generate vote-loss controls with fit-votes and pass --refits')
        operator = vote_module(name)
        target = args.refits / name / 'weights.pt'
        proof = reused.read(target.with_name('fit.json'))
        if (not proof['verified'] or proof['weights_sha256'] != reused.sha(target)
                or proof['encoder_sha256'] != bank['encoder_sha256'] or proof['steps'] != 300
                or proof['official_test_used']):
            raise ValueError(f'Invalid paired training receipt for {name}')
        model = operator.load_b5(torch.load(target, mmap=True, weights_only=True, map_location='cpu'), device)
        context = operator.prepare_b5(state.gallery, state.neighbors, state.gc)
        loaded[name] = (operator.score_b5, context, model)
    return loaded


def vote_module(name):
    if name == 'b5':
        import b5 as source
    elif name == 'b51':
        import b51 as source
    else:
        source = b52
    return kernels.variant_module(source, name)


def size_control(raw, query, state, start, stop, direct, resize):
    c, r, control, admission = resize
    original = state.ops.retrieval_graphs(query, state.gallery, np.arange(start, stop),
                                           np.arange(state.nq, state.nq + len(state.gallery)),
                                           candidates=c, references=r, return_full=True)
    graph = local_query.rebuild_a2_graph(original, direct, state.gallery)
    if (graph['reference_weights'].shape != (len(query), c, r)
            or not torch.equal(graph['reference_indices'], graph['candidate_indices'][:, :r])):
        raise ValueError('Native C/R graph does not match the configured widths')
    timed = {**state.timed, 'query_frames': state.frames[start:stop], 'query_cameras': state.qc[start:stop]}
    revised, admission_info = admission.apply_slate(graph, timed)
    control._inputs(revised, timed)
    votes, timing_info = apply_votes(revised, timed)
    legal = legal_reference_mask(revised)
    return {**revised, 'reference_weights': votes.masked_fill(~legal, 0.)}, {**admission_info, **timing_info}


def ranking_block(state, query, start, stop, options, prepared, votes, sizes):
    gallery = state.gallery
    raw = reused.native_graph(state.ops, query, gallery, start, state.nq)
    done, correction_cache = {}, {}
    for name, (diffusion, correction, voting) in options.items():
        if diffusion not in done:
            done[diffusion] = kernels.expanded_graph(raw, query, gallery, diffusion, prepared, local_query)
        graph, audit = done[diffusion]
        key = diffusion, correction
        if key not in correction_cache:
            if correction in sizes:
                correction_cache[key] = size_control(raw, query, state, start, stop, graph['full_global'],
                                                     sizes[correction])
            else:
                visual = correction.startswith('visual')
                if visual and state.parts is None:
                    raise ValueError('The pure visual comparison needs a clean bank extracted with --parts')
                idx = slice(start, stop)
                parts = state.parts
                kwargs = dict(query_parts=parts[idx].to(gallery.device), gallery_parts=parts[state.nq:].to(gallery.device)) if visual else {}
                correction_cache[key] = evidence.apply(
                    qup, graph, {'gallery': gallery} if visual else state.timed, correction,
                    raw=raw, gallery=gallery, neighbors=state.neighbors,
                    query_cameras=torch.full_like(state.qc[idx], -1) if visual else state.qc[idx],
                    query_frames=None if visual else state.frames[idx], **kwargs)
        graph, correction_audit = correction_cache[key]
        if voting in votes:
            operator, context, model = votes[voting]
            scores, vote_audit = operator(graph, context, model, state.qc[start:stop])
        else:
            scores, vote_audit = kernels.vote_scores(graph, voting), {}
        values = reused.rank_and_score(state.ranking, graph, scores)
        if not np.isfinite(values).all():
            raise ValueError(f'Nonfinite scores for {name}')
        result = np.argsort(-values, axis=1, kind='stable')
        info = Counter({f'{prefix}_{key}': value for prefix, step in
                        (('A4', audit), ('M2', correction_audit), ('M3', vote_audit))
                        for key, value in step.items() if type(value) is int})
        yield name, result, info


class RankingResults:
    def __init__(self, names, bank, output, save_arrays):
        self.n = bank['num_query']
        self.gallery = len(bank['names']) - self.n
        self.labels = self.split(bank['pids'].numpy())
        self.cameras = self.split(bank['metric_cameras'].numpy())
        self.names = bank['names']
        self.output = output
        output.mkdir(parents=True, exist_ok=True)
        self.math = {name: reused.Metrics(self.n) for name in names}
        self.top10 = {name: np.empty((self.n, 10), dtype=np.int32) for name in names}
        self.fingerprints = {name: sha256() for name in names}
        self.activity = {name: Counter() for name in names}
        self.arrays = {name: np.lib.format.open_memmap(output / f'{name}_rankings.npy', mode='w+',
                       dtype=np.uint16, shape=(self.n, self.gallery)) for name in names} if save_arrays else {}

    def split(self, values):
        return values[:self.n], values[self.n:]

    def add(self, name, order, lo, audit):
        hi = lo + len(order)
        if order.shape != (hi-lo, self.gallery):
            raise ValueError(f'Method {name} did not rank the complete gallery')
        self.math[name].measure(order, lo, *self.labels, *self.cameras)
        query_labels, gallery_labels = self.labels
        query_cameras, gallery_cameras = self.cameras
        for row, ranking in enumerate(order, lo):
            label = gallery_labels[ranking]
            legal = (label >= 0) & ((label != query_labels[row]) | (gallery_cameras[ranking] != query_cameras[row]))
            self.top10[name][row] = ranking[legal][:10]
        self.fingerprints[name].update(np.asarray(order, dtype='<u2').tobytes(order='C'))
        self.activity[name].update(audit)
        if name in self.arrays:
            self.arrays[name][lo:hi] = order

    def summary(self, write=True):
        records = {}
        for name, math in self.math.items():
            records[name] = dict(score=math.summary(), diagnostics=dict(self.activity[name]),
                                 raw_uint16_full_ranking_sha256=self.fingerprints[name].hexdigest())
            if write:
                target = self.output / f'{name}_per_query.npz'
                np.savez_compressed(target, ap=math.ap, cmc=math.hits, top10=self.top10[name],
                                    query_names=self.names[:self.n], gallery_names=self.names[self.n:])
                if name in self.arrays:
                    self.arrays[name].flush()
        return records


def score_block_sequence(args, bank, device, results, state, options, mask=None):
    prepared = kernels.prepare_a4(manifold_query, state.gallery, state.neighbors,
                                 {choice[0] for choice in options.values()})
    votes = fit_vote_models((choice[2] for choice in options.values()), bank, state, args, device)
    sizes = {name: (c, r, *kernels.resize_qup(qup, c, r)) for name, (c, r) in kernels.LEVELS.items()
             if name in options}
    query = state.query if mask is None else F.normalize(mask['features']['clean'].to(device), dim=1)
    for start in range(0, len(query), args.batch):
        stop = min(start + args.batch, len(query))
        for name, order, audit in ranking_block(state, query[start:stop], start, stop,
                                               options, prepared, votes, sizes):
            results.add(name, order, start, audit)


def add_direct(record, name, bank, original_kernel=False, query_override=None, batch=192, device='cpu'):
    values = bank['features']['clean']
    nq = bank['num_query']
    if original_kernel:
        if query_override is not None:
            raise ValueError('The D00 CPU distance kernel applies to the clean official comparison')
        for start, order in kernels.baseline_order(values, nq):
            record.add(name, order, start, Counter())
        return
    query = values[:nq] if query_override is None else query_override['features']['clean']
    query, gallery = F.normalize(query.to(device), dim=1), F.normalize(values[nq:].to(device), dim=1)
    for start in range(0, nq, batch):
        order = np.argsort(-(query[start:start+batch] @ gallery.T).cpu().numpy(), axis=1, kind='stable')
        record.add(name, order, start, Counter())


def compare_rosters(anchor, candidate, scope):
    n = anchor['num_query'] if scope == 'query' else len(anchor['names'])
    if (anchor['names'][:n] != candidate['names']
            or not torch.equal(anchor['pids'][:n], candidate['pids'])
            or not torch.equal(anchor['cameras'][:n], candidate['cameras'])):
        raise ValueError(f'Feature bank {scope} order/identity/camera differs')


@torch.inference_mode()
def replay(args, device):
    bank = load_bank(args.bank)
    active = args.methods or list(MAIN)
    options = {key: CONTROLS[key] for key in active if key not in ('D00', 'CLS')}
    started = perf_counter()
    results = RankingResults(active, bank, args.out, args.save_rankings)
    if 'D00' in active:
        if args.original_bank is None:
            raise ValueError('D00 requires --original-bank from the baseline encoder')
        original = load_bank(args.original_bank)
        compare_rosters(bank, original, 'full')
        add_direct(results, 'D00', original, original_kernel=True)
    if 'CLS' in active:
        add_direct(results, 'CLS', bank, original_kernel=True)
    if options:
        ctx = setup(bank, args, device)
        score_block_sequence(args, bank, device, results, ctx, options)
    value = dict(scope=bank['role'], dataset=bank['dataset'], queries=bank['num_query'],
                 gallery=len(bank['names'])-bank['num_query'], settings=options,
                 seconds=perf_counter()-started, source_bank_sha256=reused.sha(args.bank),
                 results=results.summary())
    reused.save_json(args.out / 'metrics.json', value)
    print(json.dumps(value, indent=2))


@torch.inference_mode()
def robustness(args, device):
    bank, original = load_bank(args.bank), load_bank(args.original_bank)
    compare_rosters(bank, original, 'full')
    context = setup(bank, args, device)
    out = args.out
    cases = {}
    for case in args.cases or MASKS:
        o04 = load_bank(args.o04_masks / f'{case}.pt')
        org = load_bank(args.original_masks / f'{case}.pt')
        for clean, masked in ((bank, o04), (original, org)):
            compare_rosters(clean, masked, 'query')
            if masked['mask'] != case or clean['encoder_sha256'] != masked['encoder_sha256']:
                raise ValueError(f'Wrong mask or encoder in {case}')
        results = RankingResults(('personvit_cls', 'o04_cls', 'p4_strict'), bank, out/case, args.save_rankings)
        add_direct(results, 'personvit_cls', original, query_override=org, batch=args.batch, device=device)
        add_direct(results, 'o04_cls', bank, query_override=o04, batch=args.batch, device=device)
        score_block_sequence(args, bank, device, results, context, {'p4_strict': MAIN['F11110']}, mask=o04)
        cases[case] = dict(mask_bounds=list(kernels.mask_bounds(*MASKS[case])), results=results.summary())
        reused.save_json(out/case/'metrics.json', cases[case])
    reused.save_json(out/'metrics.json', cases)
    print(json.dumps(cases, indent=2))


def fit_votes(args, device):
    bank = p4.load_bank(args.bank, 'full_train')
    p4_args = SimpleNamespace(dataset='occluded_duke', bank_role='full_train', device=str(device))
    proof = dict(fit_data_sha256=reused.sha(args.bank), encoder_sha256=bank['encoder_sha256'])
    source = {**p4.SOURCE_MODULES, 'exact_neighbors': reused.exact_neighbors}
    budget = dict(batch_size=8784, updates=300, seed=args.seed)
    methods = args.methods or list(kernels.VARIANTS)
    equivalents = tuple({name if name in ('b5', 'b51') else 'b52' for name in methods})
    packets, episodes, kernel = kernels.reference_packets(bank, bank['features'], source, device,
                                                          args.batch, sorted(equivalents))
    for name in methods:
        base = name if name in ('b5', 'b51') else 'b52'
        kernels.train(p4_args, device, name, vote_module(name), args.out/name/'weights.pt',
                      packets[base], budget, episodes, kernel, proof)


def fit_held_prior(args, device):
    scope = reused.read(args.scope)
    names = scope['fit']['queries'] + scope['fit']['gallery']
    if set(scope['fit']['identities']) & set(scope['confirmation']['identities']):
        raise ValueError('Held identities must be excluded from the timing prior')
    path = args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    checksum = reused.sha(args.scope)
    prior = qup_frame_prior.fit_names(names, fit_role='fit', scope_sha256=checksum, device=device)
    qup_frame_prior.save_prior(prior, path)
    reused.save_json(path.with_name('scope.json'), dict(scope_sha256=checksum, prior_sha256=reused.sha(path)))


def common_scoring(parser):
    parser.add_argument('--bank', type=Path, required=True)
    parser.add_argument('--original-bank', type=Path)
    parser.add_argument('--fit-dir', type=Path, default=ROOT/'runs/occluded_duke/p4',
                        help='Directory containing the strict fit for the O04 encoder')
    parser.add_argument('--prior', type=Path)
    parser.add_argument('--refits', type=Path)
    parser.add_argument('--save-rankings', action='store_true')


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='command', required=True)
    extract = modes.add_parser('extract', help='Encode ordered Occluded-Duke images or masked queries')
    extract.add_argument('--checkpoint', type=Path, required=True)
    extract.add_argument('--data-root', type=Path, default=ROOT/'data')
    extract.add_argument('--parts', action=BooleanOptionalAction, default=False)
    extract.add_argument('--mask', choices=MASKS)
    extract.add_argument('--scope', type=Path)
    extract.add_argument('--workers', type=int, default=3)
    extract.add_argument('--start', type=int, default=0)
    extract.add_argument('--stop', type=int)
    extract.set_defaults(action=extract_features, default_batch=4352)
    ablation = modes.add_parser('replay', help='Run factorial, sensitivity, internal, and vote ablations')
    common_scoring(ablation)
    ablation.add_argument('--methods', nargs='+', choices=('D00', 'CLS', *CONTROLS))
    ablation.set_defaults(action=replay, default_batch=160)
    robust = modes.add_parser('robustness', help='Score fifteen synthetic query-only masks')
    common_scoring(robust)
    robust.add_argument('--o04-masks', type=Path, required=True)
    robust.add_argument('--original-masks', type=Path, required=True)
    robust.add_argument('--cases', nargs='+', choices=MASKS)
    robust.set_defaults(action=robustness, default_batch=192)
    refit = modes.add_parser('fit-votes', help='Refit formal head/loss controls from training-pool features')
    refit.add_argument('--bank', type=Path, required=True)
    refit.add_argument('--methods', nargs='+', choices=kernels.VARIANTS)
    refit.add_argument('--seed', type=int, default=1234)
    refit.set_defaults(action=fit_votes, default_batch=2196)
    prior = modes.add_parser('fit-held-prior')
    prior.add_argument('--scope', type=Path, required=True)
    prior.set_defaults(action=fit_held_prior, default_batch=1)
    for command in (extract, ablation, robust, refit, prior):
        command.add_argument('--device', default='cpu')
        command.add_argument('--batch', type=int)
        command.add_argument('--threads', type=int, default=4)
        command.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.batch = args.batch or args.default_batch
    if args.batch < 1 or args.threads < 1:
        parser.error('Batch and thread counts must be positive')
    if (args.command == 'robustness' or args.command == 'replay' and 'D00' in (args.methods or ())) and args.original_bank is None:
        parser.error('This comparison requires --original-bank')
    device = p4.initialize(args.device)
    torch.set_num_threads(args.threads)
    result = args.action(args, device)
    if args.command == 'extract':
        print(json.dumps(result['extraction'], indent=2))


if __name__ == '__main__':
    main()
