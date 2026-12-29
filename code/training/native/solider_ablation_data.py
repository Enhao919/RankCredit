"""Distributed sampling of complete P×4 identity batches."""

import random

import numpy as np
from torch.utils.data import Sampler


class SOLIDERBatchSampler(Sampler):
    """Split each full official identity batch across two ranks by whole identities."""

    def __init__(self, upstream, seed, rank, world, global_batch, *, minimum_steps_per_epoch=None):
        if world != 2 or not 0 <= rank < world or global_batch < 16 or global_batch % (world * 4):
            raise ValueError("Use two ranks with at least two complete groups of four images per rank")
        if minimum_steps_per_epoch is not None and (
            isinstance(minimum_steps_per_epoch, bool)
            or not isinstance(minimum_steps_per_epoch, int)
            or minimum_steps_per_epoch < 1
        ):
            raise ValueError("minimum_steps_per_epoch must be a positive integer")
        self.upstream = upstream
        self.seed = seed
        self.rank = rank
        self.global_batch = global_batch
        self.local_batch = global_batch // world
        self.minimum_steps_per_epoch = minimum_steps_per_epoch
        self.epoch = None
        self.set_epoch(0)

    def _sample_pass(self, seed):
        random.seed(seed)
        np.random.seed(seed % (2**32))
        indices = list(self.upstream)
        if not indices or len(indices) % self.global_batch:
            raise ValueError("Official sampler returned no complete global batches")
        return indices

    def set_epoch(self, epoch):
        if self.epoch == epoch:
            return
        python_state, numpy_state = random.getstate(), np.random.get_state()
        try:
            seed = self.seed + epoch
            indices = self._sample_pass(seed)
            minimum_draws = (self.minimum_steps_per_epoch or 0) * self.global_batch
            while len(indices) < minimum_draws:
                # Re-sample complete PK batches from fit and keep only the required prefix.
                seed += 65_537
                remaining_draws = minimum_draws - len(indices)
                indices.extend(self._sample_pass(seed)[:remaining_draws])
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)

        self.batches = []
        for offset in range(0, len(indices), self.global_batch):
            start = offset + self.rank * self.local_batch
            local_indices = indices[start:start + self.local_batch]
            self.batches.append([(index, epoch, draw) for draw, index in enumerate(local_indices, start)])
        self.epoch = epoch

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)
