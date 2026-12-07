"""Train full-field three-slice attention models initialized from E4."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import SliceBank, load_cases, shuffled_draw
from .io import ROOT, config_for, load_checkpoint, read_json, save_checkpoint, sha256
from .models import build_model
from .train import initialization_architecture, model_input, train_experiment


def adjacent_indices(case_lengths):
    """Build [previous, centre, next] without crossing a case boundary."""
    tables = []
    start = 0
    for length in case_lengths:
        center = np.arange(start, start + length)[:, None]
        tables.append((center + np.array([-1, 0, 1])).clip(start, start + length - 1))
        start += length
    return np.concatenate(tables)


class ContextBank(SliceBank):
    def __init__(self, cases, device, settings, training=False):
        super().__init__(cases, device)
        self.neighbors = torch.as_tensor(
            adjacent_indices([case.slices for case in cases]), device=device,
        )
        if training:
            area = self.mask.sum(dim=(1, 2, 3), dtype=torch.int32).cpu().numpy()
            cutoff = np.quantile(area[self.positive], settings["small_positive_quantile"])
            self.small_positive = np.flatnonzero((area > 0) & (area <= cutoff))
            print(f"Training small-slice sampler: {len(self.small_positive)} slices at area <= {cutoff:g} px",
                  flush=True)

    def input_at(self, index):
        return self.image[:, 0][self.neighbors[index]]

    def batches(self, batch_size):
        all_indices = torch.arange(len(self.image), device=self.image.device)
        for index in all_indices.split(batch_size):
            yield self.input_at(index), self.mask[index]

    def epoch(self, config, epoch):
        steps, seed = config["steps_per_epoch"], config["seed"]
        rng = np.random.default_rng(np.random.SeedSequence([seed, 23, epoch]))
        settings = config["augmentation"]
        start = (epoch - 1) * steps
        positive = shuffled_draw(self.positive, start, steps, seed, 0)
        background = shuffled_draw(self.background, start, steps, seed, 1)
        small_count = round(steps * settings["reserve_small_positive_fraction"])
        chosen = rng.choice(steps, size=small_count, replace=False)
        positive[chosen] = shuffled_draw(
            self.small_positive, (epoch - 1) * small_count, small_count, seed, 2,
        ) if small_count else []
        if config.get("hard_example_fraction"):
            count = round(steps * config["hard_example_fraction"])
            available = np.setdiff1d(np.arange(steps), chosen, assume_unique=True)
            pos_slots = rng.choice(available, size=count, replace=False)
            neg_slots = rng.choice(steps, size=count, replace=False)
            positive[pos_slots] = shuffled_draw(self.hard_positive, (epoch - 1)*count, count, seed, 3)
            background[neg_slots] = shuffled_draw(self.hard_background, (epoch - 1)*count, count, seed, 4)
        index = np.column_stack((positive, background)).reshape(-1)
        transforms = affine_parameters(rng, len(index), settings)
        gain = rng.uniform(*settings["intensity_gain"], len(index))
        offset = rng.uniform(-settings["intensity_offset"], settings["intensity_offset"], len(index))
        device = self.image.device
        x = torch.empty((len(index), 3, 256, 256), device=device, dtype=torch.float16,
                        memory_format=torch.channels_last)
        y = torch.empty((len(index), 1, 256, 256), device=device, dtype=torch.uint8)
        indices = torch.as_tensor(index, device=device)
        for left in range(0, len(index), 48):
            block = slice(left, left + 48)
            image = self.input_at(indices[block]).float()
            label = self.mask[indices[block]].float()
            theta = torch.as_tensor(transforms[block], dtype=torch.float32, device=device)
            grid = F.affine_grid(theta, image.shape, align_corners=False)
            moved = F.grid_sample(image, grid, align_corners=False)
            scale = torch.as_tensor(gain[block], device=device, dtype=torch.float32)[:, None, None, None]
            shift = torch.as_tensor(offset[block], device=device, dtype=torch.float32)[:, None, None, None]
            x[block].copy_((moved * scale + shift).clamp_(0, 1))
            y[block].copy_(F.grid_sample(label, grid, mode="nearest", align_corners=False))
        return x.split(2), y.split(2)


def affine_parameters(rng, count, settings):
    angle = np.deg2rad(rng.uniform(-settings["rotation_degrees"], settings["rotation_degrees"], count))
    scale = rng.uniform(*settings["scale_range"], count)
    sine, cosine = np.sin(angle) / scale, np.cos(angle) / scale
    flip = np.where(rng.random(count) < settings["horizontal_flip_probability"], -1, 1)
    length = 2 * settings["translation_fraction"]
    tx, ty = rng.uniform(-length, length, (2, count))
    return np.column_stack((flip * cosine, -flip * sine, tx, sine, cosine, ty)).reshape(-1, 2, 3)


def double_feature_channels(state, target, noise=0.0, seed=42):
    """Duplicate hidden channels and divide incoming convolution weights before fine-tuning."""
    generator = torch.Generator().manual_seed(seed)
    widened = {}
    for name, expected in target.items():
        if name not in state and name.startswith("auxiliary_heads."):
            widened[name] = expected
            continue
        value = state[name]
        if value.shape == expected.shape:
            widened[name] = value
            continue
        if value.ndim not in (1, 4) or value.ndim != expected.ndim:
            raise ValueError(f"Unsupported widening for {name}: {value.shape} to {expected.shape}")
        input_dim = 0 if name.startswith("upsample.") else 1
        divisor = 1
        for axis, (old, new) in enumerate(zip(value.shape, expected.shape)):
            if new == old:
                continue
            if new != old * 2 or axis >= 2:
                raise ValueError(f"Unsupported widening for {name}: {value.shape} to {expected.shape}")
            value = value.repeat_interleave(2, dim=axis)
            if value.ndim == 4 and axis == input_dim:
                divisor *= 2
        if value.ndim == 4:
            value = value / divisor
            if noise > 0:
                perturbation = torch.randn(value.shape, generator=generator, dtype=value.dtype)
                value = value + perturbation * (noise * value.square().mean().sqrt())
        widened[name] = value
    return widened


def lift_center_slice(kernel):
    lifted = kernel.new_zeros((kernel.shape[0], 3, *kernel.shape[2:]))
    lifted[:, 1:2] = kernel
    return lifted


def initialize_from_e4(config, source, run_root):
    path = run_root / "initialization" / f"{config['initialization']}.pt"
    source_hash = sha256(source)
    if path.is_file():
        if load_checkpoint(path)["parent_sha256"] != source_hash:
            raise ValueError("The saved context initialization has a different parent checkpoint")
        return source_hash
    path.parent.mkdir(parents=True, exist_ok=True)
    initial = load_checkpoint(source)["model"]
    torch.manual_seed(config["seed"])
    model = build_model(config)
    first = "encoder.0.0.weight"
    if initial[first].shape[1] == 1 and config.get("in_channels", 1) == 3:
        initial[first] = lift_center_slice(initial[first])
    if config.get("widen_features"):
        initial = double_feature_channels(initial, model.state_dict(), noise=.01, seed=config["seed"])
    for name in ("head.weight", "head.bias"):
        initial[name] *= config.get("warm_logit_scale", 1.0)
    model.load_state_dict(initial, strict=True)
    save_checkpoint(path, {"architecture": initialization_architecture(config),
                           "model": model.state_dict(), "parent_sha256": source_hash})
    return source_hash


def initialize_nested(config, e4_path, e2_path, run_root):
    reference = read_json(ROOT / "outputs/e4_optimized/e2_reference/shared_validation.json")
    parents = {"parent_checkpoint_sha256": sha256(e4_path), "e2_checkpoint_sha256": sha256(e2_path)}
    if parents["e2_checkpoint_sha256"] != reference["checkpoint_sha256"]:
        raise ValueError("E5-nested requires the verified submitted E2 checkpoint")
    path = run_root / "initialization" / f"{config['initialization']}.pt"
    if path.is_file():
        checkpoint = load_checkpoint(path)
        if any(checkpoint[key] != digest for key, digest in parents.items()):
            raise ValueError("The saved nested initialization has different parents")
        return parents
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config["seed"])
    model = build_model(config)
    submitted = load_checkpoint(e2_path)["model_state"]
    submitted["encoders.0.0.weight"] = lift_center_slice(submitted["encoders.0.0.weight"])
    source = load_checkpoint(e4_path)["model"]
    state = model.state_dict() | submitted
    for key in state:
        if key.startswith(("gates.", "upsample.")):
            block, row, parameter = key.split(".", 2)
            state[key] = source[f"{block}.{config['depth'] - 1 - int(row)}.{parameter}"]
    model.load_state_dict(state, strict=True)
    save_checkpoint(path, {"architecture": initialization_architecture(config), "model": model.state_dict(),
                           **parents})
    return parents


@torch.inference_mode()
def mine_training_examples(bank, config, parent, device):
    model = build_model(config).to(device, memory_format=torch.channels_last).eval()
    model.load_state_dict(load_checkpoint(parent)["model"])
    false_negatives, false_positives = [], []
    with torch.amp.autocast("cuda", dtype=torch.float16):
        for image, truth in bank.batches(config["eval_batch_size"]):
            p = model(model_input(image, device)).float().sigmoid().flatten(1)
            target = truth.flatten(1)
            area = target.sum(dim=1).float()
            false_negatives.append((((1-p) * target).sum(dim=1) / area.clamp_min(64).sqrt()).cpu())
            false_positives.append((p * (1-target)).sum(dim=1).cpu())
    for name, pool, batches in (
        ("hard_positive", bank.positive, false_negatives),
        ("hard_background", bank.background, false_positives),
    ):
        scores = torch.cat(batches).numpy()
        hardest = pool[np.argsort(scores[pool], kind="stable")[-max(1, len(pool)//4):]]
        setattr(bank, name, hardest)
        print(f"{name}: identified {len(hardest)} training slices", flush=True)


def hard_phase_parent(run_root):
    context = run_root / "E4-context"
    table = run_root / "validation" / "validation_candidates.csv"
    if not table.is_file():
        return context / "selected.pt"
    with table.open(encoding="utf-8-sig", newline="") as source:
        rows = [row for row in csv.DictReader(source)
                if row["criterion"] == "dice" and row["members"] == "1"]
    recipe = max(rows, key=lambda row: float(row["dice"]))["recipe"]
    averages = {
        "weight_average": "averaged.pt",
        "weight_average_bn_updated": "averaged_bn_updated.pt",
        "weight_average_bn_axial": "averaged_bn_updated.pt",
    }
    if recipe in averages:
        return table.parent / averages[recipe]
    if recipe.startswith("epoch_"):
        return context / "checkpoints" / f"{recipe}.pt"
    return context / "selected.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "preprocessed_2d_seed42")
    parser.add_argument("--manifest", type=Path, default=ROOT / "split_seed42.csv")
    parser.add_argument("--run-root", type=Path, default=ROOT / "outputs" / "e4_optimized")
    parser.add_argument("--experiment", choices=("E4-context", "E4-hard", "E5-context", "E5-wide", "E5-nested"),
                        default="E4-context")
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--e2-checkpoint", type=Path,
                        default=ROOT/"outputs/e4_optimized/e2_reference/best_validation_dice.pt")
    parser.add_argument("--eager", action="store_true", help="Use eager instead of CUDA Graph updates")
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    config = config_for(args.experiment)
    parent = args.parent
    if parent is None:
        parents = {
            "E4-context": ROOT / "outputs" / "attention_seed42" / "E4-fn07" / "selected.pt",
            "E5-context": ROOT / "outputs" / "e4_optimized" / "E4-context" / "selected.pt",
            "E5-wide": args.run_root / "E5-context" / "selected.pt",
            "E5-nested": ROOT / "outputs" / "e4_optimized" / "E4-context" / "selected.pt",
        }
        parent = hard_phase_parent(args.run_root) if args.experiment == "E4-hard" else parents[args.experiment]
    config["thresholds"] = sorted(set(config["thresholds"]) | {1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5})
    if args.experiment == "E5-nested":
        parents = initialize_nested(config, parent, args.e2_checkpoint, args.run_root)
    else:
        parents = {"parent_checkpoint_sha256": initialize_from_e4(config, parent, args.run_root)}
    cases = load_cases(args.cache, args.manifest)
    train = ContextBank([case for case in cases if case.split == "train"],
                        device, config["augmentation"], training=True)
    val = ContextBank([case for case in cases if case.split == "val"], device, config["augmentation"])
    if config.get("hard_example_fraction"):
        mine_training_examples(train, config, parent, device)
    provenance = {
        "manifest_sha256": sha256(args.manifest),
        "preprocess_sha256": sha256(args.cache / "preprocess_config.json"),
        **parents,
        "device_name": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "training_backend": "eager" if args.eager else "cuda_graph",
        "validation_only": True,
    }
    if args.experiment in {"E5-wide", "E5-nested"}:
        provenance["input_view"] = "full"
    train_experiment(config, train, val, args.run_root, provenance, device)


if __name__ == "__main__":
    main()
