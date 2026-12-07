"""Streaming reader for the shared per-case 2D NPZ cache."""
import csv
import random
from pathlib import Path

import numpy as np
import torch


class CaseBatchStream:
    """Load one case at a time so the complete dataset stays out of RAM/VRAM."""

    def __init__(self, cache_dir, split, batch_size, seed=42):
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        index_path = self.cache_dir / "index.csv"
        if not index_path.exists():
            raise FileNotFoundError(f"Cache index not found: {index_path}")
        with index_path.open(encoding="utf-8-sig", newline="") as f:
            self.rows = [row for row in csv.DictReader(f) if row["split"] == split]
        if not self.rows:
            raise ValueError(f"No cases found for split={split!r} in {index_path}")
        self.num_batches = sum(
            (int(row["num_slices"]) + self.batch_size - 1) // self.batch_size
            for row in self.rows
        )

    def batches(self, epoch=0, shuffle=False, positive_fraction=None):
        rows = list(self.rows)
        rng = random.Random(self.seed + int(epoch))
        if shuffle:
            rng.shuffle(rows)

        for row in rows:
            cache_path = self.cache_dir / row["cache_file"]
            with np.load(cache_path, allow_pickle=False) as case:
                images = case["image"]
                masks = case["mask"]
                if images.ndim != 4 or masks.shape != images.shape:
                    raise ValueError(
                        f"Unexpected image/mask shapes in {cache_path}: "
                        f"{images.shape} and {masks.shape}"
                    )
                order = np.arange(images.shape[0])
                if shuffle:
                    rng.shuffle(order)
                if shuffle and positive_fraction is not None:
                    # Lesion-positive slices are rare. Build balanced batches
                    # with replacement within each case so the model sees
                    # foreground examples regularly without changing val/test.
                    positive_ids = np.flatnonzero(masks.reshape(len(masks), -1).any(axis=1))
                    negative_ids = np.flatnonzero(~masks.reshape(len(masks), -1).any(axis=1))
                    for start in range(0, len(order), self.batch_size):
                        current_size = min(self.batch_size, len(order) - start)
                        n_positive = int(round(current_size * float(positive_fraction)))
                        n_negative = current_size - n_positive
                        if not len(positive_ids):
                            n_negative = current_size
                        elif not len(negative_ids):
                            n_positive = current_size
                        pos = rng.choices(positive_ids.tolist(), k=n_positive) if n_positive else []
                        neg = rng.choices(negative_ids.tolist(), k=n_negative) if n_negative else []
                        ids = np.asarray(pos + neg, dtype=np.int64)
                        rng.shuffle(ids)
                        x = np.asarray(images[ids], dtype=np.float32)
                        y = np.asarray(masks[ids], dtype=np.float32)
                        yield torch.from_numpy(x), torch.from_numpy(y)
                    continue
                for start in range(0, len(order), self.batch_size):
                    ids = order[start:start + self.batch_size]
                    # Convert only this small batch to float32; the compressed
                    # cache stays float16 on disk to keep storage use modest.
                    x = np.asarray(images[ids], dtype=np.float32)
                    y = np.asarray(masks[ids], dtype=np.float32)
                    yield torch.from_numpy(x), torch.from_numpy(y)
