"""Evaluate 3D hysteresis and component-volume thresholds on validation predictions."""

import argparse
import math
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
import torch

from .data import load_cases
from .io import ROOT, read_json, sha256, write_csv, write_json
from .metrics import binary_scores
from .native import read_pair, voxel_volume_mm3
from .optimize_e4 import ContextBank
from .validate_optimized import (CORE, DICE_MARGIN, Recipe, ValidationGrid, inference,
                                 small_voxel_indices)


def case_geometry(cases, lesions, raw):
    sections = []
    offset = 0
    plane = 256 ** 2
    for case in cases:
        stop = offset + case.slices
        ct, gt = read_pair(raw, case.id)
        nx, ny, _ = nib.as_closest_canonical(ct).shape
        volume = voxel_volume_mm3(gt) * nx * ny / plane
        voxels = [members - offset * plane for members in lesions
                  if offset * plane <= members[0] < stop * plane]
        sections.append((slice(offset, stop), volume, voxels))
        offset = stop
    return sections


def component_statistics(logits, cutoff, probs, target, geometry):
    """Build per-component score, GT overlap, and native lesion membership."""
    sizes, volumes, peak_logits, true_positive, memberships = [], [], [], [], []
    offset = 1
    structure = ndimage.generate_binary_structure(3, 3)
    codes = logits.view(np.uint16)
    for block, voxel_mm3, lesion_voxels in geometry:
        active = probs[codes[block]] > cutoff
        labels, count = ndimage.label(active, structure=structure)
        size = np.bincount(labels[active], minlength=count + 1)[1:]
        tp = np.bincount(labels[active & target[block]], minlength=count + 1)[1:]
        maximum = np.full(count + 1, -np.inf, dtype=np.float32)
        np.maximum.at(maximum, labels[active], logits[block][active].astype(np.float32))
        flattened = labels.ravel()
        for positions in lesion_voxels:
            ids = flattened[positions]
            memberships.append(np.where(ids == 0, 0, ids + offset - 1))
        sizes.extend(size)
        volumes.extend(size * voxel_mm3)
        peak_logits.extend(maximum[1:])
        true_positive.extend(tp)
        offset += count
    return (np.asarray(sizes, dtype=np.int64), np.asarray(volumes), np.asarray(peak_logits),
            np.asarray(true_positive, dtype=np.int64), memberships)


def apply_component_rule(volume, peaks, seed_logit, min_volume):
    # Position zero is reserved for native GT voxels outside the proposal.
    keep = volume >= min_volume
    if seed_logit is not None:
        keep &= peaks > seed_logit
    return np.concatenate(([False], keep))


def filtered_logits(logits, grid, geometry, rule):
    """Apply a frozen 3D rule and return a binary mask encoded as signed logits."""
    output = np.empty_like(logits)
    structure = ndimage.generate_binary_structure(3, 3)
    for block, voxel_mm3, _ in geometry:
        scores = logits[block]
        active = grid.probs_by_code[scores.view(np.uint16)] > rule["threshold"]
        labels, count = ndimage.label(active, structure=structure)
        sizes = np.bincount(labels[active], minlength=count + 1)
        peaks = np.full(count + 1, -np.inf, dtype=np.float32)
        np.maximum.at(peaks, labels[active], scores[active].astype(np.float32))
        keep = apply_component_rule(sizes[1:] * voxel_mm3, peaks[1:],
                                    rule["seed_logit"], rule["minimum_component_mm3"])
        output[block] = np.where(keep[labels], np.inf, -np.inf)
    return output


def evaluate_cutoffs(logits, grid, geometry, reference_cutoff, targets):
    raw = grid.score(logits)
    cutoffs = {reference_cutoff}
    for recall in (.70, .74, .78, .82):
        feasible = np.flatnonzero(raw["recall"] >= recall)
        if feasible.size:
            cutoffs.add(raw["threshold"][feasible[-1]].item())
    candidates = []
    for low in sorted(cutoffs):
        sizes, volumes, peaks, positive, membership = component_statistics(
            logits, low, grid.probs_by_code, grid.mask, geometry,
        )
        floor = math.log(low / (1-low))
        anchor = math.log(reference_cutoff / (1-reference_cutoff))
        high = [None, *sorted({max(floor + .0001, anchor + span) for span in (1, 4, 7)})]
        for seed in high:
            for minimum in (0, 30, 100):
                keep = apply_component_rule(volumes, peaks, seed, minimum)
                tp = int(positive[keep[1:]].sum())
                n_pred = int(sizes[keep[1:]].sum())
                coverage = np.array([keep[labels].mean() for labels in membership])
                row = {
                    "threshold": low, "seed_logit": seed, "minimum_component_mm3": minimum,
                    **binary_scores(tp, n_pred - tp, grid.observed - tp),
                    "small_mean_coverage": float(coverage.mean()),
                    "small_complete_misses": int(np.count_nonzero(coverage == 0)),
                }
                row["leading_core_metrics"] = sum(row[key] > targets[key] for key in CORE)
                row["fewer_complete_misses"] = row["small_complete_misses"] < targets["small_complete_misses"]
                row["goal_met"] = (row["leading_core_metrics"] == len(CORE) and row["fewer_complete_misses"]
                                   and row["dice"] >= targets["dice"] + DICE_MARGIN)
                candidates.append(row)
    return candidates


def joint_rank(result):
    return (result["goal_met"], result["leading_core_metrics"], result["fewer_complete_misses"],
            result["dice"], result["small_mean_coverage"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=ROOT / "outputs" / "e4_optimized")
    args = parser.parse_args()
    options = [args.run_root / name / "selection.json" for name in ("validation", "validation_hard")]
    selections = [read_json(path) for path in options if path.is_file()]
    device = torch.device("cuda")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    cases = [case for case in load_cases(ROOT / "preprocessed_2d_seed42", ROOT / "split_seed42.csv")
             if case.split == "val"]
    cutoff = selections[0]["small_cutoff_mm3"]
    lesions = small_voxel_indices(cases, ROOT / "Train", cutoff)
    geometry = case_geometry(cases, lesions, ROOT / "Train")
    config = read_json(args.run_root / selections[0]["experiment"] / "config.json")
    bank = ContextBank(cases, device, config["augmentation"])
    grid = ValidationGrid(bank.mask[:, 0].cpu().numpy().astype(bool), lesions, device)
    destination = args.run_root / "validation_components"
    destination.mkdir(exist_ok=True)
    trial_rows = []
    winner = None
    best_dice = None
    best_dice_checkpoints = None
    for selection in selections:
        experiment = selection["experiment"]
        candidate = selection["candidate"]
        paths = tuple(Path(item["path"]) for item in selection["checkpoint_files"])
        if any(sha256(path) != item["sha256"] for path, item in zip(paths, selection["checkpoint_files"])):
            raise ValueError("A validation checkpoint has changed")
        recipe = Recipe(candidate["recipe"], paths, candidate["horizontal_mirror"], candidate["axial_average"])
        logits = inference(recipe, config, bank, device)
        scores = evaluate_cutoffs(logits, grid, geometry, candidate["threshold"], selection["reference_best"])
        rows = [{
            "experiment": experiment, "recipe": recipe.name, "members": len(paths),
            "horizontal_mirror": recipe.mirror, "axial_average": recipe.axial_average,
            **row,
        } for row in scores]
        trial_rows.extend(rows)
        selected = max(rows, key=joint_rank)
        if winner is None or joint_rank(selected) > joint_rank(winner["candidate"]):
            winner = selection | {"candidate": selected, "postprocessing": "3D hysteresis"}
        highest = max(rows, key=lambda row: row["dice"])
        if best_dice is None or highest["dice"] > best_dice["dice"]:
            best_dice = highest
            best_dice_checkpoints = selection["checkpoint_files"]
        print(f"{experiment} 3D component rules: best Dice {highest['dice']:.4f}, "
              f"joint measures above baseline {selected['leading_core_metrics']}/5", flush=True)
        write_csv(destination / "validation_candidates.csv", trial_rows)
    write_json(destination / "selection.json", winner | {
        "best_dice_candidate": best_dice, "best_dice_checkpoint_files": best_dice_checkpoints,
    })


if __name__ == "__main__":
    main()
