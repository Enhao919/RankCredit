"""Fit the RankCredit voting head and evaluate official person ReID splits."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parent
FROZEN = ROOT / 'p4_runtime/frozen'
sys.path.insert(0, str(FROZEN))
sys.path.insert(0, str(ROOT / 'code/training'))

from p4_runtime import reused
from p4_training_api import EvalImages, build_encoder, eval_roster, make_config, train_roster
from q_methods_modular import Registry
import b52
import local_query
import manifold_query
import qup
import qup_frame_prior


SOURCES = {
    'occluded_duke': (15618, 702, 2196, 13422, 2196, 8784, 768),
    'market': (12936, 751, 3208, 9728, 1536, 12832, 1328),
    'msmt17': (32621, 1041, 4793, 27828, 1536, 19172, 1537),
    'pduke': (12927, 665, 1135, 11792, 1135, 4540, 2163),
}
MARKET_TRANSFER = ('partial_reid', 'occ_reid', 'partial_ilids')
VISUAL_TEST = ('pduke', *MARKET_TRANSFER)
DTYPE = torch.float32
SEED = 1234
STEPS = 300
TRAIN_VIEWS = ('clean', 'upper', 'lower', 'middle')
SOURCE_MODULES = {
    'stage3_eval_v9': reused, 'manifold_query': manifold_query,
    'local_query': local_query, 'b52': b52,
}


def digest_rows(rows):
    return sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest()


def initialize(device_name):
    device = torch.device(device_name)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(4)
    return device


class OrderedCrops(Dataset):
    def __init__(self, rows, config, training):
        self.crops = EvalImages(rows, config)
        self.training = training

    def __len__(self):
        return len(self.crops)

    def __getitem__(self, index):
        image, identity, _ = self.crops[index]
        if not self.training:
            return index, image
        donor = (index + 104729) % len(self.crops)
        while self.crops.samples[donor][1] == identity:
            donor = (donor + 1) % len(self.crops)
        return index, image, self.crops[donor][0]


def input_rows(args, config, training):
    if args.dataset == 'occluded_duke':
        if training:
            declared = sorted(train_roster(config, args.dataset), key=lambda row: Path(row[0]).name)
            rows = [(path, int(Path(path).name.split('_')[0]), camera, 1)
                    for path, _, camera, _ in declared]
            nq = len(rows)
        else:
            rows, nq = eval_roster(config, args.dataset)
        return rows, nq, [row[2] for row in rows], None, True
    from p4_data import build_manifest

    manifest = build_manifest(args.dataset, args.data_root)
    original = manifest['train'] if training else manifest['query'] + manifest['gallery']
    nq = len(original) if training else len(manifest['query'])
    rows = [(path, pid, camera, 1) for path, pid, camera, _, _ in original]
    return (rows, nq, [row[4] for row in original], [row[3] for row in original],
            bool(manifest['synchronized_frames']))


def input_checkpoint(args):
    if args.checkpoint is None or not args.checkpoint.is_file():
        raise FileNotFoundError('Pass the O04 epoch120.pt created by train_p4.py using --checkpoint.')
    packet = torch.load(args.checkpoint, mmap=True, weights_only=True, map_location='cpu')
    if packet.get('epoch') != 120 or 'model' not in packet:
        raise ValueError('Expected a complete O04 E120 checkpoint with its model state')
    state = packet['model']
    source = 'market' if args.dataset in MARKET_TRANSFER else args.dataset
    recorded = packet.get('recipe', {}).get('dataset')
    if recorded is not None and recorded not in (source, 'oduke' if source == 'occluded_duke' else source):
        raise ValueError(f'The {args.dataset} setting uses the {source} O04 backbone')
    classifiers = [tensor.shape[0] for name, tensor in state.items() if name.endswith('classifier.weight')]
    if classifiers != [SOURCES[source][1]]:
        raise ValueError('Unexpected PersonViT classifier size in the E120 state')
    return source, classifiers[0], state


def save_torch(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.pt.partial')
    torch.save(data, temporary)
    temporary.replace(path)


@torch.inference_mode()
def extract_bank(args, device, training):
    if training and args.dataset in MARKET_TRANSFER:
        raise ValueError('Cross-domain target datasets use the Market backbone and strict B5.2 trained on Market.')
    source, num_classes, weights = input_checkpoint(args)
    config = make_config(source, args.data_root, None, args.work_dir)
    rows, nq, metric_cameras, frames, synchronized = input_rows(args, config, training)
    if not rows or not nq or (training and (len(rows), len({row[1] for row in rows})) != SOURCES[source][:2]):
        raise ValueError('The requested split does not match the benchmark counts')
    model = build_encoder(config, num_classes, initialize=False)
    model.load_state_dict(weights, strict=True)
    del weights
    use_parts = not training and args.dataset in VISUAL_TEST
    encoder = reused.Extractor(model.to(device).eval(), parts=use_parts)
    views = TRAIN_VIEWS if training else ('clean',)
    features = {view: torch.empty((len(rows), 768), dtype=DTYPE) for view in views}
    parts = torch.empty((len(rows), 6, 768), dtype=DTYPE) if use_parts else None
    batch = args.extract_batch or (64 if device.type == 'cpu' else (3840 if training else 4352))
    dataset = OrderedCrops(rows, config, training)
    loader = DataLoader(dataset, batch_size=batch, num_workers=args.workers, shuffle=False,
                        pin_memory=device.type == 'cuda', **({'prefetch_factor': 1} if args.workers else {}))
    safe_batch, consumed = batch, 0
    for indices, images, *donor in loader:
        start = 0
        while start < len(indices):
            stop = min(start + safe_batch, len(indices))
            selection = indices[start:stop]
            imgs = targets = feature = stripe = augmented = None
            try:
                imgs = images[start:stop].to(device, non_blocking=True)
                # The donor rectangle is generated at the original row index for all training views.
                targets = donor[0][start:stop].to(device, non_blocking=True) if donor else None
                for view in views:
                    augmented = reused.variant_images(imgs, selection, view, targets)
                    feature, stripe = encoder(augmented)
                    features[view][selection] = feature.cpu()
                    if parts is not None:
                        parts[selection] = stripe.cpu()
                    del feature, stripe, augmented
                    feature = stripe = augmented = None
            except torch.cuda.OutOfMemoryError:
                if safe_batch == 1:
                    raise
                safe_batch = max(1, safe_batch // 2)
                imgs = targets = feature = stripe = augmented = encoder.tokens = None
                torch.cuda.empty_cache()
                continue
            consumed += stop-start
            start = stop
    if consumed != len(rows) or any(not value.isfinite().all() for value in features.values()):
        raise ValueError('Feature extraction is incomplete or nonfinite')
    bank = dict(dataset=args.dataset, source=source, role='full_train' if training else 'official',
                encoder_epoch=120, encoder_sha256=reused.sha(args.checkpoint),
                names=[Path(row[0]).name for row in rows], pids=torch.tensor([row[1] for row in rows]),
                cameras=torch.tensor([row[2] for row in rows]), num_query=nq, features=features,
                metric_cameras=torch.tensor(metric_cameras), synchronized_frames=synchronized, input_size=[256, 128])
    if frames is not None:
        bank['frames'] = torch.tensor(frames)
    if parts is not None:
        bank['parts'] = parts
    target = args.work_dir / ('train_bank.pt' if training else 'official_bank.pt')
    save_torch(target, bank)
    print(f'{target}: {consumed} images, {len(views)} views, last stable batch {safe_batch}', flush=True)


def load_bank(path, role):
    bank = torch.load(path, mmap=True, map_location='cpu', weights_only=True)
    pids = bank['pids']
    views = TRAIN_VIEWS if role == 'full_train' else ('clean',)
    if (bank['role'] != role or bank['encoder_epoch'] != 120 or bank['input_size'] != [256, 128]
            or pids.shape != bank['cameras'].shape or len(pids) != len(bank['names'])
            or set(bank['features']) != set(views)
            or any(value.shape != (len(pids), 768) or value.dtype != DTYPE for value in bank['features'].values())
            or not 0 < bank['num_query'] <= len(pids)):
        raise ValueError(f'Invalid {role} bank: {path}')
    return bank


def strict_fit(args, device):
    bank_path = args.work_dir / 'train_bank.pt'
    bank = load_bank(bank_path, 'full_train')
    if bank['dataset'] != args.dataset or bank['source'] != args.dataset:
        raise ValueError('Fit only on the matching source training split')
    rows, identities, nq, ng, width, batch, _ = SOURCES[args.dataset]
    if (len(bank['pids']), bank['pids'].unique().numel()) != (rows, identities):
        raise ValueError('Training features do not match the expected split dimensions')
    expected = dict(episodes={'clean': dict(queries=nq, gallery=ng)})
    dataset = 'oduke' if args.dataset == 'occluded_duke' else args.dataset
    packets, counts, kernel, _ = reused.episode_packets(
        dataset, bank, bank['features'], SOURCE_MODULES, device, expected, width)
    if sum(item['usable_queries'] for item in packets) != batch:
        raise ValueError('The four training-only episodes differ from the strict query/optimizer budget')
    target = args.work_dir / 'strict_vote.pt'
    weights, fit, updates, first = reused.train(
        b52, packets, device, batch, STEPS, args.seed, args.work_dir / 'fit_progress.json')
    save_torch(target, weights)
    receipt = dict(verified=True, weights_sha256=reused.sha(target), source=args.dataset,
                   encoder_sha256=bank['encoder_sha256'], train_bank_sha256=reused.sha(bank_path),
                   supervision='training identities only, fresh single-vote deletion, downstream bonus zero',
                   fit=fit, episodes=counts, kernel=kernel, first_update=first, updates=updates)
    if args.dataset in ('occluded_duke', 'market'):
        if args.dataset == 'occluded_duke':
            names = bank['names']
        else:
            observed = zip(bank['pids'].tolist(), bank['cameras'].tolist(), bank['frames'].tolist(), strict=True)
            if not bank['synchronized_frames'] or bank['frames'].lt(0).any():
                raise ValueError('Market temporal evidence requires the synchronized official training frame stream')
            names = sorted({f'{pid}_c{cam+1}_f{frame}.jpg' for pid, cam, frame in observed})
        prior = qup_frame_prior.fit_names(names, fit_role='full_train', scope_sha256=digest_rows(sorted(names)))
        prior_path = args.work_dir / 'frame_prior.pt'
        qup_frame_prior.save_prior(prior, prior_path)
        receipt['frame_prior_sha256'] = reused.sha(prior_path)
        receipt['frame_prior_training_scope'] = prior.binding
    reused.save_json(args.work_dir / 'strict_fit.json', receipt)
    print(f'Fit {target} with {updates} optimizer updates, {batch} usable queries.', flush=True)


def scoring_context(dataset, bank, fit_dir, device):
    receipt = reused.read(fit_dir / 'strict_fit.json')
    weight_path = fit_dir / 'strict_vote.pt'
    if (not receipt['verified'] or receipt['source'] != bank['source']
            or receipt['encoder_sha256'] != bank['encoder_sha256'] or receipt['weights_sha256'] != reused.sha(weight_path)):
        raise ValueError('The strict B5.2 fit does not match this source backbone')
    vote_model = b52.load_b5(torch.load(weight_path, mmap=True, map_location='cpu', weights_only=True), device)
    nq = bank['num_query']
    norm = F.normalize(bank['features']['clean'].to(device), dim=1)
    query, gallery = norm[:nq], norm[nq:]
    if dataset == 'occluded_duke':
        neighbors = reused.neighbors(gallery)
    else:
        neighbors, _ = reused.exact_neighbors(gallery)
    cameras = bank['cameras'].to(device)
    qc, gc = cameras[:nq], cameras[nq:]
    timing = qup.prepare(gallery, neighbors, gc)
    frames = parts = None
    if dataset in ('occluded_duke', 'market'):
        prior_path = fit_dir / 'frame_prior.pt'
        if reused.sha(prior_path) != receipt['frame_prior_sha256']:
            raise ValueError('Frame prior does not match its source training fit')
        prior = qup_frame_prior.load_prior(prior_path, device=device)
        if dataset == 'occluded_duke':
            _, frames = qup_frame_prior.parse_observations(bank['names'], cameras, device=device)
        elif bank['synchronized_frames'] and bool(bank['frames'].ge(0).all()):
            frames = bank['frames'].to(device)
        else:
            raise ValueError('Missing synchronized Market test metadata')
        timing.update(frame_prior=prior, gallery_frames=frames[nq:])
    if dataset in VISUAL_TEST:
        parts = bank['parts'].to(device)
        if parts.shape != (len(norm), 6, 768):
            raise ValueError('Visual M2 requires aligned six-part embeddings')
    ops, replay, _ = reused.sources()
    # Keep evaluation identity labels outside this inference state.
    return dict(query=query, gallery=gallery, nq=nq, ops=ops, replay=replay, qc=qc, gc=gc,
                common=reused, a4=manifold_query, local=local_query, qup=qup, b52=b52, parts=parts,
                graphs=manifold_query.prepare_a4(gallery, neighbors), timing=timing,
                frames=frames, neighbors=neighbors, registry=Registry(FROZEN / 'q41_policy.json', 'Q41'),
                vote_ctx=b52.prepare_b5(gallery, neighbors, gc), vote_model=vote_model,
                unknown=bool(cameras.lt(0).any()))


@torch.inference_mode()
def evaluate(args, device):
    official_path = args.work_dir / 'official_bank.pt'
    bank = load_bank(official_path, 'official')
    if bank['dataset'] != args.dataset:
        raise ValueError('Official feature bank belongs to another dataset')
    fit_dir = args.fit_dir or args.work_dir
    started = perf_counter()
    state = scoring_context(args.dataset, bank, fit_dir, device)
    nq, ng = state['nq'], len(state['gallery'])
    batch = args.query_batch or (96 if device.type == 'cpu' else SOURCES[bank['source']][-1])
    pids, cameras = bank['pids'].numpy(), bank['metric_cameras'].numpy()
    metrics, totals = reused.Metrics(nq), Counter()
    partial = args.work_dir / 'gallery_rankings.partial.npy'
    target = args.work_dir / 'gallery_rankings.npy'
    stored = np.lib.format.open_memmap(partial, mode='w+', dtype=np.uint16 if ng < 65536 else np.int32, shape=(nq, ng))
    lo = 0
    while lo < nq:
        hi = min(lo+batch, nq)
        try:
            ranked, activity, _ = reused.score_block(state, lo, hi)
        except torch.cuda.OutOfMemoryError:
            if batch == 1:
                raise
            batch = max(1, batch // 2)
            torch.cuda.empty_cache()
            continue
        rows = ranked['P4'][0]
        metrics.measure(rows, lo, pids[:nq], pids[nq:], cameras[:nq], cameras[nq:])
        stored[lo:hi] = rows
        activity['P4']['b52_queries'] = hi-lo
        totals.update(activity['P4'])
        lo = hi
    stored.flush()
    del stored
    partial.replace(target)
    np.savez_compressed(args.work_dir / 'per_query.npz', ap=metrics.ap, cmc=metrics.hits,
                        names=bank['names'][:nq], query_pid=pids[:nq], query_camera=cameras[:nq])
    report = dict(model='strict P4 F11110', dataset=args.dataset, queries=nq, gallery=ng,
                  score=metrics.summary(), diagnostics=dict(totals), seconds=perf_counter()-started,
                  ranking_sha256=reused.sha(target), official_bank_sha256=reused.sha(official_path),
                  strict_fit_sha256=reused.sha(fit_dir / 'strict_fit.json'), query_batch=batch)
    reused.save_json(args.work_dir / 'metrics.json', report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('extract', 'fit', 'evaluate', 'run'))
    parser.add_argument('--dataset', choices=(*SOURCES, *MARKET_TRANSFER), default='occluded_duke')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--work-dir', type=Path, default=ROOT / 'runs/p4')
    parser.add_argument('--fit-dir', type=Path, help='Required for Market-weight transfer testing')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--role', choices=('train', 'official', 'both'), default='both')
    parser.add_argument('--extract-batch', type=int)
    parser.add_argument('--query-batch', type=int)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args()
    if args.dataset in MARKET_TRANSFER and (
            args.command == 'fit' or args.command in ('evaluate', 'run') and args.fit_dir is None):
        parser.error('A transfer target needs the existing Market strict fit supplied by --fit-dir.')
    args.work_dir.mkdir(parents=True, exist_ok=True)
    device = initialize(args.device)
    if args.command in ('extract', 'run'):
        if args.dataset not in MARKET_TRANSFER and (args.command == 'run' or args.role != 'official'):
            extract_bank(args, device, training=True)
        if args.command == 'run' or args.role != 'train':
            extract_bank(args, device, training=False)
    if args.command in ('fit', 'run') and args.dataset not in MARKET_TRANSFER:
        strict_fit(args, device)
    if args.command in ('evaluate', 'run'):
        evaluate(args, device)


if __name__ == '__main__':
    main()
