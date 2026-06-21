from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from torch.utils.data import BatchSampler


class BalancedCampusBatchSampler(BatchSampler):
    """
    50:50 C1/C2 batch sampler without permanent downsampling.

    The larger C1 split is used as much as possible within one epoch.
    The smaller C2 split is resampled with replacement to keep batches balanced.
    Shuffling changes every epoch using seed + epoch.
    """

    def __init__(self, dataset, batch_size: int = 64, seed: int = 42, drop_last: bool = False):
        assert batch_size % 2 == 0, "batch_size must be even for balanced C1/C2"
        self.batch_size = batch_size
        self.half = batch_size // 2
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0

        campus = dataset.campus_id.numpy()
        self.idx_c1 = np.where(campus == 1)[0]
        self.idx_c2 = np.where(campus == 2)[0]
        assert len(self.idx_c1) > 0 and len(self.idx_c2) > 0, "Train split must contain both C1 and C2"

        self.max_len = max(len(self.idx_c1), len(self.idx_c2))
        if drop_last:
            self.n_batches = self.max_len // self.half
        else:
            self.n_batches = int(np.ceil(self.max_len / self.half))
        self.required_per_domain = self.n_batches * self.half

    @staticmethod
    def _epoch_indices(indices: np.ndarray, n_required: int, rng: np.random.Generator) -> np.ndarray:
        if len(indices) >= n_required:
            return rng.permutation(indices)[:n_required]
        base = rng.permutation(indices)
        extra = rng.choice(indices, size=n_required - len(indices), replace=True)
        return rng.permutation(np.concatenate([base, extra]))

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1

        c1 = self._epoch_indices(self.idx_c1, self.required_per_domain, rng)
        c2 = self._epoch_indices(self.idx_c2, self.required_per_domain, rng)

        for i in range(self.n_batches):
            start = i * self.half
            end = start + self.half
            batch_c1 = c1[start:end]
            batch_c2 = c2[start:end]
            if self.drop_last and (len(batch_c1) < self.half or len(batch_c2) < self.half):
                continue
            batch = np.empty(len(batch_c1) + len(batch_c2), dtype=np.int64)
            batch[0::2] = batch_c1
            batch[1::2] = batch_c2
            yield batch.tolist()

    def __len__(self) -> int:
        return self.n_batches
