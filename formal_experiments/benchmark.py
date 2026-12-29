"""Rerun paired warm retrieval or complete raw-image strict P4 inference."""
from argparse import ArgumentParser, ArgumentTypeError
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from run import HERE, ROOT, compare_rosters, extract_features, load_bank, p4, reused


OFFICIAL_QUERY, OFFICIAL_GALLERY = 2210, 17661


def gpu_pair(value):
    cards = tuple(card.strip() for card in value.split(','))
    if (len(cards) != 2 or any(not card.isascii() or not card.isdecimal() for card in cards)
            or len(set(map(int, cards))) != 2):
        raise ArgumentTypeError('Supply two distinct physical GPU indices, for example 0,1')
    return tuple(str(int(card)) for card in cards)


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def reset_peak(device):
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)


def memory(device, resident):
    if device.type == 'cuda':
        return dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                    incremental_peak_allocated_bytes=torch.cuda.max_memory_allocated(device)-resident)
    return {}


def retrieval(method, state, normalized_original, args, device):
    nq = state['nq']
    phase = Counter()
    output = np.empty((nq, len(state['gallery'])), dtype=np.uint16)
    sync(device)
    reset_peak(device)
    resident = torch.cuda.memory_allocated(device) if device.type == 'cuda' else 0
    began = perf_counter()
    for lo in range(0, nq, args.query_batch):
        hi = min(lo+args.query_batch, nq)
        if method == 'P4':
            results, _, stages = reused.score_block(state, lo, hi, measure=args.phases and device.type == 'cuda')
            output[lo:hi] = results['P4'][0]
            phase.update(stages)
        else:
            q, g = normalized_original
            similarity = (q[lo:hi] @ g.T).cpu().numpy()
            output[lo:hi] = np.argsort(-similarity, axis=1, kind='stable')
    sync(device)
    seconds = perf_counter()-began
    stamp = dict(seconds=seconds, query_per_second=nq/seconds, stage_seconds=dict(phase),
                 **memory(device, resident))
    return stamp, output


def result_details(order, bank):
    count = bank['num_query']
    labels = bank['pids'].numpy()
    cams = bank['metric_cameras'].numpy()
    result = reused.Metrics(count)
    result.measure(order, 0, labels[:count], labels[count:], cams[:count], cams[count:])
    digest = sha256(np.asarray(order, dtype='<u2').tobytes(order='C')).hexdigest()
    return dict(score=result.summary(), raw_uint16_full_ranking_sha256=digest)


def assemble_shards(shards, cards):
    total = OFFICIAL_QUERY + OFFICIAL_GALLERY
    bounds = [(0, total//2), (total//2, total)]
    if len(shards) != 2 or len(cards) != 2:
        raise ValueError('Dual-device timing requires two ordered extraction shards')
    for shard, (start, stop) in zip(shards, bounds, strict=True):
        if (shard['rows'] != [start, stop] or shard['role'] != 'official' or shard['mask'] is not None
                or shard['num_query'] != OFFICIAL_QUERY or len(shard['names']) != stop-start
                or any(shard[key].shape != (stop-start,) for key in ('pids', 'cameras', 'metric_cameras'))):
            raise ValueError('Extracted shard differs from the official query/gallery partition')
    names = shards[0]['names'] + shards[1]['names']
    # A crop can occur both as a query and in the official gallery.
    if (shards[0]['encoder_sha256'] != shards[1]['encoder_sha256']
            or len(set(names[:OFFICIAL_QUERY])) != OFFICIAL_QUERY
            or len(set(names[OFFICIAL_QUERY:])) != OFFICIAL_GALLERY):
        raise ValueError('Extraction shards have different weights or duplicate names within a role')
    bank = {**shards[0], 'rows': [0, total], 'names': names}
    for key in ('pids', 'cameras', 'metric_cameras'):
        bank[key] = torch.cat([shard[key] for shard in shards])
    bank['features'] = {'clean': torch.cat([shard['features']['clean'] for shard in shards])}
    bank['extraction'] = {'shards': [dict(shard['extraction'], physical_gpu=int(card), row_range=shard['rows'])
                                     for shard, card in zip(shards, cards, strict=True)]}
    return bank


def extract_parallel(args, temporary):
    total = OFFICIAL_QUERY + OFFICIAL_GALLERY
    bounds = [(0, total//2), (total//2, total)]
    packets = [temporary / f'shard_{card}.pt' for card in args.gpus]
    command = [sys.executable, '-B', str(HERE/'run.py'), 'extract', '--device', 'cuda:0',
               '--checkpoint', str(args.checkpoint), '--data-root', str(args.data_root),
               '--workers', str(args.workers), '--threads', str(args.threads), '--batch', str(args.extract_batch)]
    workers = []
    try:
        for card, (start, stop), path in zip(args.gpus, bounds, packets, strict=True):
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': card}
            full_command = command + ['--start', str(start), '--stop', str(stop), '--out', str(path)]
            workers.append(subprocess.Popen(full_command, env=env))
        statuses = [worker.wait() for worker in workers]
        if any(statuses):
            raise RuntimeError(f'Official extraction workers exited with {statuses}')
        return assemble_shards([load_bank(path) for path in packets], args.gpus)
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
                worker.wait()


def report_e2e(args, device):
    if args.checkpoint is None:
        raise ValueError('The raw-image benchmark needs --checkpoint')
    began = perf_counter()
    directory = TemporaryDirectory(dir=args.out) if args.gpus else nullcontext()
    with directory as temporary:
        if args.gpus:
            bank = extract_parallel(args, Path(temporary))
            scope = ('two GPU extraction workers from JPEGs with model loads, FP32 encoding and temporary shard '
                     'handoff, followed by fresh graph and full in-memory ranking on the first GPU')
        else:
            bank = extract_features(SimpleNamespace(checkpoint=args.checkpoint, data_root=args.data_root,
                                    out=args.out / 'untimed_bank.pt', mask=None, scope=None, parts=False,
                                    start=0, stop=None, batch=args.extract_batch, workers=args.workers), device, save=False)
            scope = 'single-device JPEG reads, model load, FP32 encoding, fresh graph and full ranking in RAM'
        encoded = perf_counter()
        if args.gpus:
            # Let the extraction worker use all available memory on the ranking card.
            device = p4.initialize(str(device))
            torch.set_num_threads(args.threads)
        state = p4.scoring_context('occluded_duke', bank, args.fit_dir, device)
        sync(device)
        setup_seconds = perf_counter() - encoded
        stats, ranking = retrieval('P4', state, None, args, device)
        elapsed = perf_counter() - began
    return dict(scope=scope, excluded='metric calculation and final receipt writes',
                elapsed_seconds=elapsed, extraction_wall_seconds=encoded-began,
                extraction=bank['extraction'], gallery_setup_seconds=setup_seconds, ranking=stats,
                **result_details(ranking, bank))


def report_paired(args, device):
    if args.original_bank is None or args.o04_bank is None:
        raise ValueError('The paired retrieval benchmark needs --original-bank and --o04-bank')
    setup = perf_counter()
    original = load_bank(args.original_bank)
    count = original['num_query']
    norm = F.normalize(original['features']['clean'].to(device), dim=1)
    normalized_original = norm[:count], norm[count:]
    sync(device)
    first_setup = perf_counter()-setup
    setup = perf_counter()
    bank = load_bank(args.o04_bank)
    compare_rosters(bank, original, 'full')
    state = p4.scoring_context('occluded_duke', bank, args.fit_dir, device)
    sync(device)
    second_setup = perf_counter()-setup
    methods = ('D00_GPU_cosine' if device.type == 'cuda' else 'D00_CPU_cosine', 'P4')
    anchors = {name: retrieval(name, state, normalized_original, args, device)[1] for name in methods}
    trials = {name: [] for name in methods}
    for index in range(args.repeats):
        for name in (methods if index % 2 == 0 else methods[::-1]):
            stat, result = retrieval(name, state, normalized_original, args, device)
            changed = int(np.any(anchors[name] != result, axis=1).sum())
            if changed:
                raise ValueError(f'{name} changed its full ranking for {changed} warm query rows')
            trials[name].append(stat)
    rows = {}
    for name in methods:
        values = [item['seconds'] for item in trials[name]]
        rows[name] = dict(repeats=trials[name], median_seconds=median(values), range_seconds=[min(values), max(values)],
                          **result_details(anchors[name], bank))
    return dict(scope='same-device warm paired retrieval, full stable ranking, one warmup per method',
                excluded='setup, metric calculation, validation and disk I/O',
                setup_seconds={methods[0]: first_setup, 'P4': second_setup}, timings=rows)


@torch.inference_mode()
def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('protocol', choices=('paired', 'end-to-end'))
    parser.add_argument('--original-bank', type=Path)
    parser.add_argument('--o04-bank', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--fit-dir', type=Path, default=ROOT/'runs/occluded_duke/p4',
                        help='Directory containing the strict fit for the O04 encoder')
    parser.add_argument('--data-root', type=Path, default=ROOT/'data')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--gpus', type=gpu_pair, help='Two physical GPU indices for parallel end-to-end extraction; the first GPU ranks')
    parser.add_argument('--query-batch', type=int, default=768)
    parser.add_argument('--extract-batch', type=int, default=4352)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--phases', action='store_true', help='Also synchronize each P4 phase for attribution')
    args = parser.parse_args()
    if min(args.query_batch, args.extract_batch, args.threads, args.repeats) < 1:
        parser.error('Batch counts, threads, and repeats must be positive')
    if args.workers < 0:
        parser.error('Data-loading workers cannot be negative')
    if args.protocol == 'paired' and not (args.original_bank and args.o04_bank):
        parser.error('paired requires --original-bank and --o04-bank')
    if args.protocol == 'end-to-end' and args.checkpoint is None:
        parser.error('end-to-end requires --checkpoint')
    if args.gpus:
        if args.protocol != 'end-to-end' or args.device != 'cuda:0':
            parser.error('--gpus requires end-to-end mode and the default cuda:0 ranking device')
        os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus[0]
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device) if args.gpus else p4.initialize(args.device)
    torch.set_num_threads(args.threads)
    report = (report_paired if args.protocol == 'paired' else report_e2e)(args, device)
    report['environment'] = dict(device=str(device), torch=torch.__version__, cuda=torch.version.cuda,
                                 threads=args.threads, tf32=False, query_batch=args.query_batch,
                                 extraction_gpus=args.gpus, ranking_gpu=args.gpus[0] if args.gpus else None,
                                 gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None)
    reused.save_json(args.out/'benchmark.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
