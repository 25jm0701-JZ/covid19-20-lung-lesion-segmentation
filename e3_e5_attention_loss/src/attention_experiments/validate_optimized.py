"""Compare E4 optimization candidates and the submitted E2 on validation only."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image
import torch
from torch import nn

from .data import load_cases, shuffled_draw
from .io import ROOT, load_checkpoint, read_json, save_checkpoint, sha256, write_csv, write_json
from .metrics import binary_scores
from .models import build_model
from .native import component_grid, on_same_grid, orientation_to_ras, read_pair, voxel_volume_mm3
from .optimize_e4 import ContextBank
from .train import model_input


CORE = ("dice", "iou", "precision", "recall", "small_mean_coverage")
DICE_MARGIN = 0.03


def small_voxel_indices(cases, raw, cutoff, image_size=256, lookup_for_case=None):
    """Map native GT voxels to the exact pixel used by nearest-neighbor back-projection."""
    indexes = np.arange(image_size ** 2, dtype=np.int32).reshape(image_size, image_size)
    result = []
    offset = 0
    for case in cases:
        ct, gt = read_pair(raw, case.id)
        if not on_same_grid(ct, gt):
            raise ValueError(f"CT and GT grids differ for {case.id}")
        bounds, labels, sizes = component_grid(gt)
        small = np.flatnonzero((sizes > 0) & (sizes * voxel_volume_mm3(gt) <= cutoff))
        small = small[small != 0]
        if small.size:
            crop_voxels = np.nonzero(np.isin(labels, small))
            coordinates = np.array([axis + bound.start for axis, bound in zip(crop_voxels, bounds)]).T
            ras = orientation_to_ras(gt)
            xyz = nib.affines.apply_affine(np.linalg.inv(nib.orientations.inv_ornt_aff(ras, gt.shape)),
                                          coordinates).astype(int)
            nx, ny, nz = nib.as_closest_canonical(ct).shape
            if nz != case.slices:
                raise ValueError(f"RAS slice count mismatch in {case.id}")
            if lookup_for_case is None:
                lookup = np.asarray(Image.fromarray(indexes).resize((nx, ny), Image.Resampling.NEAREST))
            else:
                lookup = lookup_for_case(case)
            pixels = lookup[xyz[:, 1], xyz[:, 0]]
            flat = np.where(pixels < 0, -1, (xyz[:, 2] + offset) * image_size**2 + pixels)
            component_ids = labels[crop_voxels]
            result.extend(flat[component_ids == component] for component in small)
        offset += case.slices
    return result


class ValidationGrid:
    def __init__(self, mask, lesions, device):
        self.mask = mask
        self.lesions = lesions
        self.observed = int(mask.sum())
        logits = np.arange(65536, dtype=np.uint16).view(np.float16)
        self.probs_by_code = torch.from_numpy(logits).to(device).float().sigmoid().cpu().numpy()
        self.thresholds, self.bin = np.unique(self.probs_by_code, return_inverse=True)

    def score(self, logits, native_logits=None):
        codes = logits.view(np.uint16)
        total = np.zeros(65536, dtype=np.int64)
        lesion = np.zeros_like(total)
        for block, truth in zip(np.array_split(codes, 40), np.array_split(self.mask, 40)):
            total += np.bincount(block.ravel(), minlength=65536)
            lesion += np.bincount(block[truth], minlength=65536)
        totals = np.bincount(self.bin, weights=total, minlength=len(self.thresholds)).astype(np.int64)
        positives = np.bincount(self.bin, weights=lesion, minlength=len(self.thresholds)).astype(np.int64)
        if totals[np.isnan(self.thresholds)].any():
            raise ValueError("Nonfinite model scores during validation")
        predicted = totals.sum() - np.cumsum(totals)
        tp = self.observed - np.cumsum(positives)
        indexes = np.flatnonzero((totals > 0) & (predicted > 0) & (self.thresholds < 1))
        # Use midpoints to avoid ties caused by tiny FP32 sigmoid rounding differences.
        p = (self.thresholds[indexes].astype(np.float64) + self.thresholds[indexes + 1]) / 2
        tp = tp[indexes]
        predicted = predicted[indexes]
        small_coverage = np.zeros(len(p))
        small_misses = np.zeros(len(p), dtype=np.int32)
        flat = codes.ravel()
        for i, coordinates in enumerate(self.lesions):
            code = flat[coordinates] if native_logits is None else native_logits[i].view(np.uint16)
            values = np.sort(self.probs_by_code[code])
            detected = len(values) - np.searchsorted(values, p, side="right")
            small_coverage += detected / len(values)
            small_misses += detected == 0
        return {
            "threshold": p,
            "dice": 2 * tp / (predicted + self.observed),
            "iou": tp / (predicted + self.observed - tp),
            "precision": tp / predicted,
            "recall": tp / self.observed,
            "small_mean_coverage": small_coverage / len(self.lesions),
            "small_complete_misses": small_misses,
            "tp": tp, "fp": predicted - tp, "fn": self.observed - tp,
        }


def shortlist(run):
    with (run / "validation_thresholds.csv").open(encoding="utf-8-sig") as source:
        rows = sorted(csv.DictReader(source), key=lambda item: float(item["dice"]), reverse=True)
    peaks = []
    for row in rows:
        epoch = int(row["epoch"])
        if all(abs(epoch - previous) >= 3 for previous in peaks):
            peaks.append(epoch)
        if len(peaks) == 4:
            break
    return peaks


def save_weight_average(paths, destination):
    states = [load_checkpoint(path)["model"] for path in paths]
    model = {
        name: torch.stack([state[name].float() for state in states]).mean(0)
        if parameter.is_floating_point() else parameter
        for name, parameter in states[-1].items()
    }
    save_checkpoint(destination, {"model": model, "members": [str(p) for p in paths]})


def load_model(config, path, device):
    model = build_model(config).to(device, memory_format=torch.channels_last)
    model.load_state_dict(load_checkpoint(path)["model"])
    return model.eval()


@torch.no_grad()
def update_batch_norm(model, training):
    norm = [layer for layer in model.modules() if isinstance(layer, nn.BatchNorm2d)]
    for layer in norm:
        layer.reset_running_stats()
        layer.momentum = None
        layer.train()
    indices = np.column_stack([
        shuffled_draw(pool, 0, 512, 42, stream)
        for stream, pool in enumerate((training.positive, training.background))
    ]).ravel()
    with torch.amp.autocast("cuda", dtype=torch.float16):
        for index in torch.as_tensor(indices, device=training.image.device).split(8):
            model(model_input(training.input_at(index), training.image.device))
    model.eval()


@dataclass(frozen=True)
class Recipe:
    name: str
    weights: tuple
    mirror: bool = False
    axial_average: bool = False


@torch.inference_mode()
def inference(recipe, config, bank, device):
    models = [load_model(config, path, device) for path in recipe.weights]
    scores = np.empty((len(bank.image), 256, 256), dtype=np.float16)
    start = 0
    with torch.amp.autocast("cuda", dtype=torch.float16):
        for image, _ in bank.batches(config["eval_batch_size"]):
            image = model_input(image, device)
            logits = torch.zeros_like(image[:, :1], dtype=torch.float32)
            for model in models:
                logits += model(image).float()
                if recipe.mirror:
                    reversed_image = image.flip(-1)
                    logits += model(reversed_image).float().flip(-1)
            views = len(models) * (2 if recipe.mirror else 1)
            scores[start:start + len(image)] = (logits / views).half()[:, 0].cpu().numpy()
            start += len(image)
    if recipe.axial_average:
        return smooth_axially(scores, bank.neighbors.cpu().numpy())
    return scores


def smooth_axially(scores, neighbors):
    output = np.empty_like(scores)
    for start in range(0, len(scores), 32):
        block = neighbors[start:start + 32]
        nearby = scores[block].astype(np.float32)
        output[start:start + 32] = .15 * nearby[:, 0] + .70 * nearby[:, 1] + .15 * nearby[:, 2]
    return output


def choose_threshold(grid, targets):
    winning = sum((grid[key] > targets[key]).astype(int) for key in CORE)
    fewer_misses = grid["small_complete_misses"] < targets["small_complete_misses"]
    large = grid["dice"] >= targets["dice"] + DICE_MARGIN
    pass_all = large & (winning == len(CORE)) & fewer_misses
    ranked = np.lexsort((grid["small_mean_coverage"], grid["dice"], fewer_misses, winning, pass_all))
    picks = {"joint": int(ranked[-1]), "dice": int(np.argmax(grid["dice"]))}
    scores = []
    for strategy, i in picks.items():
        scores.append({
            "criterion": strategy, **{key: value[i].item() for key, value in grid.items()},
            "leading_core_metrics": int(winning[i]), "fewer_complete_misses": bool(fewer_misses[i]),
            "goal_met": bool(pass_all[i]),
        })
    return scores


def per_case_scores(cases, logits, mask, probs_by_code, threshold):
    rows = []
    offset = 0
    for case in cases:
        end = offset + case.slices
        predicted = probs_by_code[logits[offset:end].view(np.uint16)] > threshold
        truth = mask[offset:end]
        rows.append({"case_id": case.id, **binary_scores(
            np.count_nonzero(predicted & truth), np.count_nonzero(predicted & ~truth),
            np.count_nonzero(~predicted & truth),
        )})
        offset = end
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=ROOT / "outputs" / "e4_optimized")
    parser.add_argument("--experiment", choices=("E4-context", "E4-hard"), default="E4-context")
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    run = args.run_root / args.experiment
    summary = read_json(run / "complete.json")
    config = read_json(run / "config.json")
    audit = ROOT / "outputs" / "e4_goal_validation" / "summary.json"
    controls = read_json(audit)["original"]
    e2 = read_json(args.run_root / "e2_reference" / "shared_validation.json")
    controls.append({"experiment": "E2", "epoch": e2["epoch"], "threshold": e2["threshold"],
                     **e2["validation"]})
    targets = {key: max(row[key] for row in controls) for key in CORE}
    targets["small_complete_misses"] = min(row["small_complete_misses"] for row in controls)
    cutoff = read_json(ROOT / "outputs" / "attention_seed42" / "evaluation"
                       / "small_lesion_definition.json")["cutoff_mm3"]
    cases = load_cases(ROOT / "preprocessed_2d_seed42", ROOT / "split_seed42.csv")
    validation = [case for case in cases if case.split == "val"]
    bank = ContextBank(validation, device, config["augmentation"])
    mask = bank.mask[:, 0].cpu().numpy().astype(bool)
    grid = ValidationGrid(mask, small_voxel_indices(validation, ROOT / "Train", cutoff), device)
    assert len(grid.lesions) == e2["validation"]["small_n_lesions"]

    destination = args.run_root / ("validation" if args.experiment == "E4-context" else "validation_hard")
    destination.mkdir(exist_ok=True)
    epoch_paths = [run / "checkpoints" / f"epoch_{epoch:03}.pt" for epoch in shortlist(run)]
    recipes = [Recipe("selected", (run / "selected.pt",)), Recipe("selected_mirror", (run / "selected.pt",), True)]
    recipes.extend(Recipe(path.stem, (path,)) for path in epoch_paths
                   if sha256(path) != summary["selected"]["sha256"])
    recipes.append(Recipe("checkpoint_ensemble", tuple(epoch_paths[:3]), True))
    final_epoch = summary["epochs"]
    tail = [run / "checkpoints" / f"epoch_{epoch:03}.pt"
            for epoch in range(max(1, final_epoch - 12), final_epoch + 1, 3)]
    average = destination / "averaged.pt"
    save_weight_average(tail, average)
    recipes.append(Recipe("weight_average", (average,), True))
    training = ContextBank([case for case in cases if case.split == "train"], device, config["augmentation"])
    averaged_model = load_model(config, average, device)
    update_batch_norm(averaged_model, training)
    recalibrated = destination / "averaged_bn_updated.pt"
    save_checkpoint(recalibrated, {"model": averaged_model.state_dict(), "parent_sha256": sha256(average)})
    del training, averaged_model
    recipes.append(Recipe("weight_average_bn_updated", (recalibrated,), True))
    recipes.append(Recipe("weight_average_bn_axial", (recalibrated,), True, True))
    if args.experiment == "E4-hard":
        context_average = args.run_root / "validation" / "averaged_bn_updated.pt"
        recipes.append(Recipe("cross_stage_ensemble", (context_average, recalibrated), True))
        recipes.append(Recipe("cross_stage_axial", (context_average, recalibrated), True, True))

    recipe_index = {
        recipe.name: [{"path": str(path), "sha256": sha256(path)} for path in recipe.weights]
        for recipe in recipes
    }
    write_json(destination / "recipes.json", recipe_index)
    metrics = []
    champion = None
    for recipe in recipes:
        logits = inference(recipe, config, bank, device)
        scores = choose_threshold(grid.score(logits), targets)
        for score in scores:
            row = {"recipe": recipe.name, "members": len(recipe.weights), "horizontal_mirror": recipe.mirror,
                   "axial_average": recipe.axial_average,
                   **score}
            metrics.append(row)
        row = metrics[-2]
        key = (row["goal_met"], row["leading_core_metrics"], row["fewer_complete_misses"], row["dice"])
        if champion is None or key > champion[0]:
            champion = (key, recipe, row)
            write_csv(destination / "selected_validation_per_case.csv", per_case_scores(
                validation, logits, mask, grid.probs_by_code, row["threshold"],
            ))
        print(f"{recipe.name}: Dice {metrics[-1]['dice']:.4f}, "
              f"{row['leading_core_metrics']}/5 core metrics ahead at joint threshold", flush=True)
        write_csv(destination / "validation_candidates.csv", metrics)
    _, recipe, winner = champion
    write_json(destination / "selection.json", {
        "split": "validation", "experiment": args.experiment, "baseline_dice_margin_target": DICE_MARGIN,
        "controls": controls, "reference_best": targets,
        "candidate": winner, "small_n_lesions": len(grid.lesions), "small_cutoff_mm3": cutoff,
        "checkpoint_files": recipe_index[recipe.name],
    })


if __name__ == "__main__":
    main()
