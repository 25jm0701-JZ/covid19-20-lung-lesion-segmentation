import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class Case:
    id: str
    split: str
    slices: int
    path: Path

    def arrays(self):
        with np.load(self.path, allow_pickle=False) as archive:
            image, mask = archive["image"], archive["mask"]
            if str(archive["case_id"]) != self.id or str(archive["split"]) != self.split:
                raise ValueError(f"Case metadata mismatch in {self.path}")
            if image.shape != (self.slices, 1, 256, 256) or mask.shape != image.shape:
                raise ValueError(f"Unexpected cache dimensions in {self.path}")
            if not np.array_equal(archive["slice_index"], np.arange(self.slices)):
                raise ValueError(f"Nonconsecutive slice indices in {self.path}")
        return image, mask


def load_cases(cache, manifest):
    with manifest.open(encoding="utf-8-sig", newline="") as source:
        expected = {row["id"]: row for row in csv.DictReader(source)}
    with (cache / "index.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != len(expected) or {row["case_id"] for row in rows} != set(expected):
        raise ValueError("Shared cache and manifest must contain the same unique cases")
    cases = []
    for row in rows:
        case_id, split = row["case_id"], row["split"]
        slices = int(row["num_slices"])
        if split != expected[case_id]["split"] or slices != int(expected[case_id]["num_slices"]):
            raise ValueError(f"Shared case split or slice count mismatch for {case_id}")
        cases.append(Case(case_id, split, slices, cache / row["cache_file"]))
    return cases


class SliceBank:
    def __init__(self, cases, device):
        shape = (sum(case.slices for case in cases), 1, 256, 256)
        image = np.empty(shape, dtype=np.float16)
        mask = np.empty(shape, dtype=np.uint8)
        start = 0
        for case in cases:
            stop = start + case.slices
            image[start:stop], mask[start:stop] = case.arrays()
            start = stop
        positive = mask.reshape(shape[0], -1).any(axis=1)
        self.positive = np.flatnonzero(positive)
        self.background = np.flatnonzero(~positive)
        self.image = torch.from_numpy(image).to(device)
        self.mask = torch.from_numpy(mask).to(device)

    def batches(self, batch_size):
        return zip(self.image.split(batch_size), self.mask.split(batch_size))

    def validation_grid(self, logits, target, start):
        return logits, target

    @property
    def n_validation_positive(self):
        return len(self.positive)

    def epoch(self, config, epoch):
        """Pair one positive and one background slice without leakage across splits."""
        steps = config["steps_per_epoch"]
        start = (epoch - 1) * steps
        seed = config["seed"]
        columns = [
            shuffled_draw(pool, start, steps, seed, stream)
            for stream, pool in enumerate((self.positive, self.background))
        ]
        indices = np.column_stack(columns).reshape(-1)
        rng = np.random.default_rng(np.random.SeedSequence([seed, 2, epoch]))
        flip = rng.random(len(indices)) < config["augmentation"]["horizontal_flip_probability"]
        indices = torch.as_tensor(indices, device=self.image.device)
        flip = torch.as_tensor(flip, device=self.image.device).view(-1, 1, 1, 1)
        image = self.image.index_select(0, indices)
        mask = self.mask.index_select(0, indices)
        image = torch.where(flip, image.flip(-1), image)
        mask = torch.where(flip, mask.flip(-1), mask)
        return image.split(2), mask.split(2)


def shuffled_draw(pool, start, count, seed, stream):
    """Draw from repeated permutations, covering each pool before its next cycle."""
    if not len(pool):
        raise ValueError("Balanced sampling requires both lesion and background slices")
    segments = []
    while count:
        cycle, offset = divmod(start, len(pool))
        rng = np.random.default_rng(np.random.SeedSequence([seed, stream, cycle]))
        length = min(count, len(pool) - offset)
        segments.append(rng.permutation(pool)[offset:offset + length])
        start += length
        count -= length
    return np.concatenate(segments)
