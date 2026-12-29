"""Train the RankCredit encoder with torchrun."""

from pathlib import Path
import sys


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'code' / 'training'))
    from train_p4 import main

    main()
