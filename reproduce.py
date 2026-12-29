"""Train the encoder, fit RankCredit voting and evaluate on a benchmark."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
TRAINED = ('occluded_duke', 'market', 'pduke', 'msmt17')
TRANSFER = ('partial_reid', 'occ_reid', 'partial_ilids')


def run(command, cards):
    env = {**os.environ, 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES': cards}
    subprocess.run(command, env=env, cwd=ROOT, check=True)


def encode_parallel(command, cards):
    processes = []
    try:
        for role, card in zip(('train', 'official'), cards, strict=True):
            env = {**os.environ, 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES': card}
            processes.append(subprocess.Popen([*command, 'extract', '--role', role], env=env, cwd=ROOT))
        exits = [process.wait() for process in processes]
        if exits != [0, 0]:
            raise RuntimeError(f'Train and official feature extraction exited with statuses {exits}')
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='occluded_duke', choices=(*TRAINED, *TRANSFER))
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--pretrained', type=Path, default=ROOT / 'weights/checkpoint0260.pth')
    parser.add_argument('--checkpoint', type=Path, help='Start at an existing O04 epoch120.pt')
    parser.add_argument('--fit-dir', type=Path, help='Existing Market voting fit for a transfer test')
    parser.add_argument('--out', type=Path, help='Writes under runs/<dataset> by default')
    parser.add_argument('--gpus', default='0,1', help='Two visible CUDA device indices in PCI order')
    parser.add_argument('--seed', default=1234, type=int)
    args = parser.parse_args()
    cards = args.gpus.split(',')
    if len(cards) != 2 or len(set(cards)) != 2 or not all(card.isdecimal() for card in cards):
        parser.error('--gpus expects two different indices, for example 0,1')
    if args.dataset in TRANSFER and (args.checkpoint is None or args.fit_dir is None):
        parser.error('A transfer requires the Market E120 checkpoint and --fit-dir from the Market run')
    data = args.data_root.expanduser().resolve(strict=True)
    output = (args.out or ROOT / 'runs' / args.dataset).expanduser().resolve()
    checkpoint = args.checkpoint
    if checkpoint is None:
        encoder = output / 'encoder'
        run([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2',
             str(ROOT / 'train.py'), '--dataset', args.dataset, '--data-root', str(data),
             '--pretrained', str(args.pretrained.expanduser().resolve(strict=True)), '--out', str(encoder),
             '--seed', str(args.seed)], args.gpus)
        checkpoint = encoder / 'checkpoints/epoch120.pt'
    command = [sys.executable, '-B', str(ROOT / 'p4.py'), '--dataset', args.dataset,
               '--data-root', str(data), '--checkpoint', str(checkpoint.expanduser().resolve(strict=True)),
               '--work-dir', str(output / 'p4'), '--seed', str(args.seed)]
    if args.dataset in TRANSFER:
        run([*command, '--fit-dir', str(args.fit_dir.expanduser().resolve(strict=True)), 'run'], cards[0])
    else:
        encode_parallel(command, cards)
        run([*command, 'fit'], cards[0])
        run([*command, 'evaluate'], cards[0])


if __name__ == '__main__':
    main()
