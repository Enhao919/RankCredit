"""Extract official-split features and evaluate a trained RankCredit model."""

import argparse
from pathlib import Path
import subprocess
import sys

from reproduce import ROOT, TRAINED, TRANSFER


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=(*TRAINED, *TRANSFER), required=True)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--checkpoint', type=Path, required=True, help='Trained epoch120.pt')
    parser.add_argument('--fit-dir', type=Path, required=True, help='Directory produced by p4.py fit')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--extract-batch', type=int)
    parser.add_argument('--query-batch', type=int)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()

    entry = [sys.executable, '-B', str(ROOT / 'p4.py')]
    common = ['--dataset', args.dataset, '--device', args.device,
              '--work-dir', str(args.out.resolve())]
    extract = ['--role', 'official', '--data-root', str(args.data_root.resolve(strict=True)),
               '--checkpoint', str(args.checkpoint.resolve(strict=True)), '--workers', str(args.workers)]
    score = ['--fit-dir', str(args.fit_dir.resolve(strict=True))]
    if args.extract_batch is not None:
        extract += ['--extract-batch', str(args.extract_batch)]
    if args.query_batch is not None:
        score += ['--query-batch', str(args.query_batch)]
    subprocess.run([*entry, 'extract', *common, *extract], check=True, cwd=ROOT)
    subprocess.run([*entry, 'evaluate', *common, *score], check=True, cwd=ROOT)


if __name__ == '__main__':
    main()
