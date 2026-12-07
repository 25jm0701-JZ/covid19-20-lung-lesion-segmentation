"""Train E5 on lung crops and evaluate on the shared full-field validation grid."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .data import SliceBank, load_cases
from .io import ROOT, config_for, sha256
from .optimize_e4 import ContextBank, initialize_from_e4
from .train import train_experiment


def roi_lookup(case):
    with np.load(case.path, allow_pickle=False) as data:
        x0, y0, x1, y1 = data["crop"]
        width, height, depth = data["native_shape"]
    if depth != case.slices:
        raise ValueError(f"Crop metadata mismatch in {case.path}")
    ids = np.arange(256**2, dtype=np.int32).reshape(256, 256)
    tile = Image.fromarray(ids).resize((int(x1-x0), int(y1-y0)), Image.Resampling.NEAREST)
    native = np.full((height, width), -1, dtype=np.int32)
    native[y0:y1, x0:x1] = np.asarray(tile)
    return native


class ROIValidationBank(ContextBank):
    def __init__(self, cases, full_cases, device, settings):
        super().__init__(cases, device, settings)
        if [case.id for case in cases] != [case.id for case in full_cases]:
            raise ValueError("Crop and shared validation case orders differ")
        shared = SliceBank(full_cases, device)
        self.shared_mask = shared.mask
        self.shared_n_positive = len(shared.positive)
        projected = [np.asarray(Image.fromarray(roi_lookup(case)).resize(
            (256, 256), Image.Resampling.NEAREST,
        )).ravel() for case in cases]
        self.full_lookup = torch.as_tensor(np.stack(projected), device=device, dtype=torch.int64)
        self.case_per_slice = torch.as_tensor(
            np.repeat(np.arange(len(cases)), [case.slices for case in cases]), device=device,
        )

    @property
    def n_validation_positive(self):
        return self.shared_n_positive

    def project(self, logits, start):
        end = start + len(logits)
        coords = self.full_lookup[self.case_per_slice[start:end]]
        projected = torch.gather(logits.flatten(1), 1, coords.clamp_min(0))
        return projected.masked_fill(coords < 0, -torch.inf).view_as(logits)

    def validation_grid(self, logits, target, start):
        return self.project(logits, start), self.shared_mask[start:start+len(logits)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=ROOT / "outputs" / "e5")
    parser.add_argument("--experiment", choices=("E5-roi", "E5-wide"), default="E5-roi")
    parser.add_argument("--parent", type=Path)
    args = parser.parse_args()
    root = args.run_root
    roi_cache = root / "roi_cache"
    shared_cache = ROOT / "preprocessed_2d_seed42"
    manifest = ROOT / "split_seed42.csv"
    parent = args.parent or root / "E5-context" / "selected.pt"
    device = torch.device("cuda")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    config = config_for(args.experiment)
    config["thresholds"] = sorted(set(config["thresholds"]) | {2e-5, 1e-5, .03, .07, .12})
    source_hash = initialize_from_e4(config, parent, root)
    crop = load_cases(roi_cache, roi_cache / "split_train_val.csv")
    full = load_cases(shared_cache, manifest)
    train = ContextBank([case for case in crop if case.split == "train"],
                        device, config["augmentation"], training=True)
    validation = ROIValidationBank(
        [case for case in crop if case.split == "val"], [case for case in full if case.split == "val"],
        device, config["augmentation"],
    )
    train_experiment(config, train, validation, root, {
        "manifest_sha256": sha256(manifest),
        "preprocess_sha256": sha256(roi_cache/"preprocess_config.json"),
        "shared_validation_grid_sha256": sha256(shared_cache/"preprocess_config.json"),
        "parent_checkpoint_sha256": source_hash,
        "device_name": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda, "training_backend": "cuda_graph",
        "validation_only": True,
        "input_view": "roi",
    }, device)


if __name__ == "__main__":
    main()
