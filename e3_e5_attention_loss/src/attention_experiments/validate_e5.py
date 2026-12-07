"""Compare full-field and cropped E5 on the common validation split."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit, logit

from .data import load_cases
from .e2_reference import load_e2
from .io import ROOT, read_json, save_checkpoint, sha256, write_csv, write_json
from .optimize_e4 import ContextBank
from .train_e5_roi import ROIValidationBank, roi_lookup
from .train import model_input
from .validate_optimized import (
    CORE, DICE_MARGIN, Recipe, ValidationGrid, choose_threshold, inference, load_model,
    per_case_scores, save_weight_average, shortlist, small_voxel_indices, smooth_axially, update_batch_norm,
)


def reference_baselines():
    reference = read_json(ROOT / "outputs" / "e4_optimized" / "E4_优化候选配置.json")
    controls = reference["controls"]
    controls.append({"experiment": "E4-optimized-joint", **{
        key: reference["candidate"][key] for key in (*CORE, "small_complete_misses")
    }})
    controls.append({"experiment": "E4-optimized-dice", **{
        key: float(reference["best_dice_candidate"][key]) for key in CORE
    }, "small_complete_misses": int(reference["best_dice_candidate"]["small_complete_misses"])})
    targets = {key: max(row[key] for row in controls) for key in CORE}
    targets["small_complete_misses"] = min(row["small_complete_misses"] for row in controls)
    return controls, targets


def cropped_to_shared(logits, cases, lookup):
    shared = np.empty_like(logits)
    start = 0
    for case in cases:
        end = start + case.slices
        locations = lookup[case.id]
        source = logits[start:end].reshape(case.slices, -1)
        output = shared[start:end].reshape(case.slices, -1)
        output[:] = source[:, np.maximum(locations, 0)]
        output[:, locations < 0] = -np.inf
        start = end
    return shared


def combine_shared(full, cropped, cases, lookup, fraction):
    reply = full.copy()
    start = 0
    for case in cases:
        end = start + case.slices
        supported = lookup[case.id] >= 0
        # The crop contributes only where it has a prediction.
        for index in range(start, end, 16):
            block = slice(index, min(index+16, end))
            destination = reply[block].reshape(-1, 256**2)
            left = full[block].reshape(-1, 256**2)[:, supported].astype(np.float32)
            right = cropped[block].reshape(-1, 256**2)[:, supported].astype(np.float32)
            destination[:, supported] = (1 - fraction) * left + fraction * right
        start = end
    return reply


def native_values(logits, indices):
    flattened = logits.ravel()
    return [np.where(points >= 0, flattened[np.maximum(points, 0)], -np.inf).astype(np.float16)
            for points in indices]


def combine_native(full, cropped, crop_positions, fraction):
    return [np.where(p >= 0, (1-fraction) * a.astype(np.float32) + fraction * b.astype(np.float32), a)
            .astype(np.float16) for a, b, p in zip(full, cropped, crop_positions)]


@dataclass
class Candidate:
    recipe: Recipe
    experiment: str
    input_view: str
    shared: np.ndarray
    native: list
    scores: list

    def checkpoint_files(self):
        return [{"experiment": self.experiment, "path": str(path), "sha256": sha256(path),
                 "input_view": self.input_view, "horizontal_mirror": self.recipe.mirror,
                 "axial_average": self.recipe.axial_average}
                for path in self.recipe.weights]


def validation_recipes(run, destination, config, train_cases, device):
    selected = run / "selected.pt"
    peaks = [run / "checkpoints" / f"epoch_{epoch:03}.pt" for epoch in shortlist(run)[:3]]
    last_epoch = read_json(run / "complete.json")["epochs"]
    snapshots = [run/"checkpoints"/f"epoch_{e:03}.pt" for e in range(max(1, last_epoch-12), last_epoch+1, 3)]
    average = destination / f"{run.name}_average.pt"
    save_weight_average(snapshots, average)
    model = load_model(config, average, device)
    update_batch_norm(model, ContextBank(train_cases, device, config["augmentation"]))
    averaged_bn = destination / f"{run.name}_average_bn.pt"
    save_checkpoint(averaged_bn, {"model": model.state_dict(), "parent_sha256": sha256(average)})
    recipes = [
        Recipe("selected", (selected,)), Recipe("selected_mirror", (selected,), True),
        Recipe("checkpoint_ensemble", tuple(peaks), True),
        Recipe("parameter_average", (averaged_bn,), True),
    ]
    if config.get("freeze_batch_norm_statistics"):
        recipes.append(Recipe("parameter_average_fixed_bn", (average,), True))
    return recipes


def assess(name, scores, native, grid, targets, experiment):
    result = choose_threshold(grid.score(scores, native), targets)
    rows = [{"experiment": experiment, "recipe": name, **score} for score in result]
    print(f"{experiment}/{name}: best Dice {rows[1]['dice']:.4f}; "
          f"joint point wins {rows[0]['leading_core_metrics']}/5", flush=True)
    return rows


def joint_rank(row):
    return (row["goal_met"], row["leading_core_metrics"], row["fewer_complete_misses"], row["dice"])


def blend_centered(left, right, left_boundary, right_boundary, fraction, blend):
    s1 = left.astype(np.float32) - left_boundary
    s2 = right.astype(np.float32) - right_boundary
    if blend == "logit":
        return ((1 - fraction) * s1 + fraction * s2).astype(np.float16)
    p1, p2 = expit(s1), expit(s2)
    probability = (1 - fraction) * p1 + fraction * p2
    return logit(probability.clip(1e-7, 1 - 1e-7)).astype(np.float16)


def blend_validation_scores(left, right, left_cutoff, right_cutoff, fraction, blend):
    left_shared, left_native = left
    right_shared, right_native = right
    b1, b2 = logit(left_cutoff), logit(right_cutoff)
    shared = np.empty_like(left_shared)
    for start in range(0, len(shared), 24):
        block = slice(start, start + 24)
        shared[block] = blend_centered(left_shared[block], right_shared[block], b1, b2, fraction, blend)
    native = [blend_centered(x, y, b1, b2, fraction, blend) for x, y in zip(left_native, right_native)]
    return shared, native


@torch.inference_mode()
def e2_predictions(bank, device):
    reference = ROOT / "outputs/e4_optimized/e2_reference"
    path = reference / "best_validation_dice.pt"
    details = read_json(reference / "shared_validation.json")
    if sha256(path) != details["checkpoint_sha256"]:
        raise ValueError("Submitted E2 checkpoint hash mismatch")
    model = load_e2(path, device)
    shape = (len(bank.image), 256, 256)
    scores = np.empty(shape, dtype=np.float16)
    tta_scores = np.empty_like(scores)
    start = 0
    with torch.amp.autocast("cuda", dtype=torch.float16):
        for image in bank.image.split(8):
            image = model_input(image, device)
            original = model(image).float()
            mirrored = model(image.flip(-1)).float().flip(-1)
            block = slice(start, start + len(image))
            scores[block] = original.half()[:, 0].cpu().numpy()
            tta_scores[block] = ((original + mirrored) * .5).half()[:, 0].cpu().numpy()
            start += len(image)
    return scores, tta_scores, {"path": str(path), "sha256": details["checkpoint_sha256"],
                                "threshold": details["threshold"]}


def compare_e2_fusion(proposals, cases, bank, grid, native_indices, targets, device, destination):
    from .e5_diagnostics import compare_cases, compare_small_lesions

    e2, tta, e2_config = e2_predictions(bank, device)
    tta_native = native_values(tta, native_indices)
    tta_dice = choose_threshold(grid.score(tta, tta_native), targets)[1]
    modes = [
        ("submitted", e2, native_values(e2, native_indices), e2_config["threshold"]),
        ("mirror", tta, tta_native, tta_dice["threshold"]),
    ]
    rows = []
    sources = {}
    best_joint = None
    best_shared = None
    best_native = None
    for name, (candidate, files), (e5_shared, e5_native) in proposals:
        sources[name] = {"candidate": candidate, "checkpoint_files": files}
        for mode, e2_scores, e2_native, boundary in modes:
            for blend in ("probability", "logit"):
                for fraction in (.35, .50, .65, .80):
                    shared, native = blend_validation_scores(
                        (e5_shared, e5_native), (e2_scores, e2_native),
                        candidate["threshold"], boundary, fraction, blend,
                    )
                    for score in choose_threshold(grid.score(shared, native), targets):
                        row = {"e5_source": name, "e2_mode": mode, "blend": blend,
                               "e2_fraction": fraction, "e2_center_threshold": boundary, **score}
                        rows.append(row)
                        if best_joint is None or joint_rank(row) > joint_rank(best_joint):
                            best_joint, best_shared, best_native = row, shared, native
            print(f"E5 and E2 fusion ({name}, {mode}): highest Dice "
                  f"{max(row['dice'] for row in rows if row['e5_source'] == name and row['e2_mode'] == mode):.4f}",
                  flush=True)
    write_csv(destination / "e5_e2_fusion_candidates.csv", rows)
    independent_threshold = proposals[1][1][0]["threshold"]
    independent_logits, independent_native = proposals[1][2]
    compare_cases(cases, grid.mask, grid, [
        ("E2", e2, e2_config["threshold"]), ("E5", independent_logits, independent_threshold),
        ("E5 + E2", best_shared, best_joint["threshold"]),
    ], destination)
    compare_small_lesions(cases, grid, [
        ("E2", modes[0][2], e2_config["threshold"]), ("E5", independent_native, independent_threshold),
        ("E5 + E2", best_native, best_joint["threshold"]),
    ], destination)
    return {"method": "E5 and E2 inference fusion after centering at validation operating points",
            "e5_sources": sources,
            "e2_checkpoint": e2_config,
            "e2_mirror_only_highest_dice": tta_dice,
            "joint_candidate": best_joint,
            "highest_dice_candidate": max(rows, key=lambda row:row["dice"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=ROOT / "outputs" / "e5")
    parser.add_argument("--compare-e2-fusion", action="store_true",
                        help="Separately assess inference fusion with the submitted E2")
    args = parser.parse_args()
    root = args.run_root
    destination = root / "validation"
    destination.mkdir(exist_ok=True)
    device = torch.device("cuda")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    controls, targets = reference_baselines()
    cutoff = read_json(ROOT / "outputs/attention_seed42/evaluation/small_lesion_definition.json")["cutoff_mm3"]
    all_full = load_cases(ROOT/"preprocessed_2d_seed42", ROOT/"split_seed42.csv")
    all_roi = load_cases(root/"roi_cache", root/"roi_cache/split_train_val.csv")
    val_full, val_roi = [[c for c in group if c.split == "val"] for group in (all_full, all_roi)]
    full_small = small_voxel_indices(val_full, ROOT/"Train", cutoff)
    native_lookup = {case.id: roi_lookup(case) for case in val_roi}
    roi_small = small_voxel_indices(val_full, ROOT/"Train", cutoff,
                                   lookup_for_case=lambda case: native_lookup[case.id])
    if [len(coords) for coords in full_small] != [len(coords) for coords in roi_small]:
        raise ValueError("Full and cropped native lesion indices do not agree")
    context_config = read_json(root/"E5-context/config.json")
    roi_config = read_json(root/"E5-roi/config.json")
    context_bank = ContextBank(val_full, device, context_config["augmentation"])
    roi_bank = ROIValidationBank(val_roi, val_full, device, roi_config["augmentation"])
    lookup = {case.id: coords for case, coords in zip(val_roi, roi_bank.full_lookup.cpu().numpy())}
    mask = context_bank.mask[:, 0].cpu().numpy().astype(bool)
    grid = ValidationGrid(mask, full_small, device)
    views = {
        "full": (all_full, val_full, context_bank, full_small),
        "roi": (all_roi, val_roi, roi_bank, roi_small),
    }
    studies = [("E5-context", "full", context_config), ("E5-roi", "roi", roi_config)]
    if (root/"E5-wide/complete.json").is_file():
        wide_config = read_json(root/"E5-wide/config.json")
        studies.append(("E5-wide", wide_config["input_view"], wide_config))

    metrics = []
    weights = {}
    best_dice = None
    best_dice_arrays = None
    best_joint = None
    best_joint_arrays = None
    phase_best = {}
    for experiment, view, config in studies:
        cases, validation, bank, native_index = views[view]
        trained_on = [case for case in cases if case.split == "train"]
        per_phase = None
        evaluated = validation_recipes(root/experiment, destination, config, trained_on, device)
        evaluations = []
        for recipe in evaluated:
            evaluations.append((recipe, False))
            if args.compare_e2_fusion and recipe.name in {"checkpoint_ensemble", "parameter_average"}:
                evaluations.append((Recipe(f"{recipe.name}_axial", recipe.weights, recipe.mirror, True), True))
        array = None
        for recipe, axial_from_previous in evaluations:
            if axial_from_previous:
                array = smooth_axially(array, bank.neighbors.cpu().numpy())
            else:
                array = inference(recipe, config, bank, device)
            native = native_values(array, native_index)
            shared = cropped_to_shared(array, validation, lookup) if view == "roi" else array
            rows = assess(recipe.name, shared, native, grid, targets, experiment)
            candidate = Candidate(recipe, experiment, view, shared, native, rows)
            files = candidate.checkpoint_files()
            metrics.extend(rows)
            weights[f"{experiment}/{recipe.name}"] = files
            if per_phase is None or rows[1]["dice"] > per_phase.scores[1]["dice"]:
                per_phase = candidate
            if best_joint is None or joint_rank(rows[0]) > joint_rank(best_joint[0]):
                best_joint = rows[0], files
                if args.compare_e2_fusion:
                    best_joint_arrays = shared, native
                write_csv(destination / "joint_validation_per_case.csv", per_case_scores(
                    val_full, shared, mask, grid.probs_by_code, rows[0]["threshold"],
                ))
            if best_dice is None or rows[1]["dice"] > best_dice[0]["dice"]:
                best_dice = rows[1], files
                if args.compare_e2_fusion:
                    best_dice_arrays = shared, native
                write_csv(destination / "highest_dice_validation_per_case.csv", per_case_scores(
                    val_full, shared, mask, grid.probs_by_code, rows[1]["threshold"],
                ))
            write_csv(destination / "validation_candidates.csv", metrics)
        if view not in phase_best or per_phase.scores[1]["dice"] > phase_best[view].scores[1]["dice"]:
            phase_best[view] = per_phase

    full_best, roi_best = phase_best["full"], phase_best["roi"]
    for fraction in (.35, .50, .65):
        experiment, name = "E5-two-view", f"crop_{fraction:.2f}"
        shared = combine_shared(full_best.shared, roi_best.shared, val_full, lookup, fraction)
        native = combine_native(full_best.native, roi_best.native, roi_small, fraction)
        files = full_best.checkpoint_files() + roi_best.checkpoint_files()
        rows = assess(name, shared, native, grid, targets, experiment)
        metrics.extend(rows)
        weights[f"{experiment}/{name}"] = files
        if joint_rank(rows[0]) > joint_rank(best_joint[0]):
            best_joint = rows[0], files
            if args.compare_e2_fusion:
                best_joint_arrays = shared, native
            write_csv(destination / "joint_validation_per_case.csv", per_case_scores(
                val_full, shared, mask, grid.probs_by_code, rows[0]["threshold"],
            ))
        if rows[1]["dice"] > best_dice[0]["dice"]:
            best_dice = rows[1], files
            if args.compare_e2_fusion:
                best_dice_arrays = shared, native
            write_csv(destination / "highest_dice_validation_per_case.csv", per_case_scores(
                val_full, shared, mask, grid.probs_by_code, rows[1]["threshold"],
            ))
        write_csv(destination / "validation_candidates.csv", metrics)
    write_json(destination / "recipes.json", weights)
    summary = {
        "split": "validation", "controls": controls, "reference_best": targets,
        "baseline_dice_margin_target": DICE_MARGIN, "small_n_lesions": len(full_small),
        "small_cutoff_mm3": cutoff, "joint_candidate": best_joint[0],
        "joint_checkpoint_files": best_joint[1], "highest_dice_candidate": best_dice[0],
        "highest_dice_checkpoint_files": best_dice[1],
    }
    if args.compare_e2_fusion:
        if best_joint[0]["goal_met"]:
            from .e5_diagnostics import compare_cases, compare_small_lesions

            e2, _, e2_config = e2_predictions(context_bank, device)
            compare_cases(val_full, mask, grid, [
                ("E2", e2, e2_config["threshold"]),
                ("E5", best_joint_arrays[0], best_joint[0]["threshold"]),
            ], destination)
            compare_small_lesions(val_full, grid, [
                ("E2", native_values(e2, full_small), e2_config["threshold"]),
                ("E5", best_joint_arrays[1], best_joint[0]["threshold"]),
            ], destination)
        else:
            proposals = [("highest_dice", best_dice, best_dice_arrays),
                         ("joint", best_joint, best_joint_arrays)]
            summary["e2_assisted_e5"] = compare_e2_fusion(
                proposals, val_full, context_bank, grid, full_small, targets, device, destination,
            )
            best_assisted_dice = summary["e2_assisted_e5"]["highest_dice_candidate"]["dice"]
            print(f"Auxiliary E2 fusion best Dice {best_assisted_dice:.4f}", flush=True)
    write_json(destination / "selection.json", summary)


if __name__ == "__main__":
    main()
