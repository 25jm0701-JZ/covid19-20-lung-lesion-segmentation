"""Evaluate the E4-and-E2 initialized E5 model on the common validation split."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .data import load_cases
from .e5_diagnostics import compare_cases, compare_small_lesions
from .io import ROOT, read_json, sha256, write_csv, write_json
from .optimize_e4 import ContextBank
from .train_e5_roi import ROIValidationBank, roi_lookup
from .validate_e4_components import case_geometry, evaluate_cutoffs, filtered_logits
from .validate_e5 import (
    Candidate, assess, blend_validation_scores, combine_native, combine_shared, cropped_to_shared,
    e2_predictions, joint_rank, native_values, validation_recipes,
)
from .validate_optimized import (
    Recipe, ValidationGrid, inference, per_case_scores, small_voxel_indices, smooth_axially,
)


def independent_prediction(root, selection, validation, bank, full_indices, device):
    candidate = selection["highest_dice_candidate"]
    records = selection["highest_dice_checkpoint_files"]
    cutoff = selection["small_cutoff_mm3"]
    all_scores = {}
    roi_indices = None
    for view in ("full", "roi"):
        files = [record for record in records if record["input_view"] == view]
        if not files:
            continue
        paths = tuple(Path(file["path"]) for file in files)
        if any(sha256(path) != file["sha256"] for path, file in zip(paths, files)):
            raise ValueError("An E5 checkpoint changed during validation")
        selected = files[0]
        config = read_json(root / selected["experiment"] / "config.json")
        recipe = Recipe(candidate["recipe"], paths, selected["horizontal_mirror"], selected["axial_average"])
        if view == "full":
            scores = inference(recipe, config, bank, device)
            all_scores[view] = scores, native_values(scores, full_indices)
        else:
            roi = [case for case in load_cases(root/"roi_cache", root/"roi_cache/split_train_val.csv")
                   if case.split == "val"]
            roi_bank = ROIValidationBank(roi, validation, device, config["augmentation"])
            positions = {case.id: roi_lookup(case) for case in roi}
            lookup = {case.id: coords for case, coords in zip(roi, roi_bank.full_lookup.cpu().numpy())}
            roi_indices = small_voxel_indices(validation, ROOT/"Train", cutoff,
                                              lookup_for_case=lambda case: positions[case.id])
            if [len(points) for points in roi_indices] != [len(points) for points in full_indices]:
                raise ValueError("Full and cropped native lesion indices do not agree")
            scores = inference(recipe, config, roi_bank, device)
            all_scores[view] = cropped_to_shared(scores, roi, lookup), native_values(scores, roi_indices)
    if len(all_scores) == 1:
        return next(iter(all_scores.values()))
    fraction = float(candidate["recipe"].removeprefix("crop_"))
    full, cropped = all_scores["full"], all_scores["roi"]
    return (combine_shared(full[0], cropped[0], validation, lookup, fraction),
            combine_native(full[1], cropped[1], roi_indices, fraction))


def score_transfer_fusion(raw_transfer, raw_logits, selection, root, validation, bank, grid, targets, device):
    independent = selection["highest_dice_candidate"]
    fields = independent_prediction(root, selection, validation, bank, grid.lesions, device)
    transferred = raw_logits, native_values(raw_logits, grid.lesions)
    trial_rows = []
    joint = None
    joint_fields = None
    for blend in ("probability", "logit"):
        for fraction in (.35, .5, .65, .80):
            shared, native = blend_validation_scores(
                fields, transferred, independent["threshold"], raw_transfer["threshold"], fraction, blend,
            )
            recipe = f"{blend}_{fraction:.2f}"
            rows = assess(recipe, shared, native, grid, targets, "E5-transfer-fusion")
            trial_rows.extend([{"transfer_fraction": fraction, "blend": blend, **row} for row in rows])
            if joint is None or joint_rank(trial_rows[-2]) > joint_rank(joint):
                joint, joint_fields = trial_rows[-2], (shared, native)
    return {"highest_dice_candidate": max(trial_rows, key=lambda row: row["dice"]),
            "joint_candidate": joint}, trial_rows, joint_fields


def score_assisted_components(selection, root, validation, bank, grid, targets, e2_scores, device, destination):
    assisted = selection["e2_assisted_e5"]
    geometry = case_geometry(validation, grid.lesions, ROOT/"Train")
    modes = dict(zip(("submitted", "mirror"), e2_scores))
    seen = set()
    e5_arrays = {}
    rows = []
    best = None
    best_logits = None
    for criterion in ("highest_dice_candidate", "joint_candidate"):
        candidate = assisted[criterion]
        name, mode, blend, weight = (candidate[key] for key in ("e5_source", "e2_mode", "blend", "e2_fraction"))
        recipe_key = name, mode, blend, weight
        if recipe_key in seen:
            continue
        seen.add(recipe_key)
        source = assisted["e5_sources"][name]
        if name not in e5_arrays:
            recipe = selection | {"highest_dice_candidate": source["candidate"],
                                  "highest_dice_checkpoint_files": source["checkpoint_files"]}
            e5_arrays[name] = independent_prediction(root, recipe, validation, bank, grid.lesions, device)
        e2 = modes[mode]
        array, _ = blend_validation_scores(
            e5_arrays[name], (e2, native_values(e2, grid.lesions)), source["candidate"]["threshold"],
            candidate["e2_center_threshold"], weight, blend,
        )
        for status in evaluate_cutoffs(array, grid, geometry, candidate["threshold"], targets):
            row = {"source_candidate": criterion, "postprocessing": "3D hysteresis", **status}
            rows.append(row)
            if best is None or joint_rank(row) > joint_rank(best):
                best, best_logits = row, array
    highest = max(rows, key=lambda row: row["dice"])
    result = filtered_logits(best_logits, grid, geometry, best)
    write_csv(destination / "e2_assisted_component_per_case.csv", per_case_scores(
        validation, result, grid.mask, grid.probs_by_code, .5,
    ))
    compare_small_lesions(validation, grid, [
        ("E5 + E2", native_values(result, grid.lesions), .5),
    ], destination, filename="e2_assisted_component_small_lesions.csv")
    print(f"E5 and E2 with 3D hysteresis: highest Dice {highest['dice']:.4f}; "
          f"joint point wins {best['leading_core_metrics']}/5", flush=True)
    return {"highest_dice_candidate": highest, "joint_candidate": best}, rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=ROOT / "outputs/e5")
    args = parser.parse_args()
    root = args.run_root
    selection_path = root / "validation/selection.json"
    selection = read_json(selection_path)
    destination = root / "validation_transfer"
    destination.mkdir(exist_ok=True)
    device = torch.device("cuda")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    cases = load_cases(ROOT/"preprocessed_2d_seed42", ROOT/"split_seed42.csv")
    train = [case for case in cases if case.split == "train"]
    validation = [case for case in cases if case.split == "val"]
    native_indices = small_voxel_indices(validation, ROOT/"Train", selection["small_cutoff_mm3"])
    if len(native_indices) != selection["small_n_lesions"]:
        raise ValueError("Native validation lesion count differs from the common analysis")

    experiment = "E5-nested"
    run = root / experiment
    config = read_json(run / "config.json")
    bank = ContextBank(validation, device, config["augmentation"])
    mask = bank.mask[:, 0].cpu().numpy().astype(bool)
    grid = ValidationGrid(mask, native_indices, device)
    targets = selection["reference_best"]
    metrics, weights = [], {}
    highest = None
    highest_logits = None
    joint = None
    joint_logits = None
    joint_native = None
    for base in validation_recipes(run, destination, config, train, device):
        logits = inference(base, config, bank, device)
        variants = [(base, logits)]
        if base.name in {"checkpoint_ensemble", "parameter_average", "parameter_average_fixed_bn"}:
            axial = Recipe(f"{base.name}_axial", base.weights, base.mirror, True)
            variants.append((axial, smooth_axially(logits, bank.neighbors.cpu().numpy())))
        for recipe, array in variants:
            native = native_values(array, native_indices)
            rows = assess(recipe.name, array, native, grid, targets, experiment)
            files = Candidate(recipe, experiment, "full", array, native, rows).checkpoint_files()
            metrics.extend(rows)
            weights[recipe.name] = files
            if highest is None or rows[1]["dice"] > highest["dice"]:
                highest, highest_logits = rows[1], array
            if joint is None or joint_rank(rows[0]) > joint_rank(joint):
                joint, joint_logits, joint_native = rows[0], array, native
            write_csv(destination / "validation_candidates.csv", metrics)
    raw_transfer, raw_logits = highest, highest_logits
    highest_threshold, joint_threshold = highest["threshold"], joint["threshold"]
    if not joint["goal_met"]:
        geometry = case_geometry(validation, native_indices, ROOT/"Train")
        candidates = [(highest, highest_logits)]
        if joint["recipe"] != highest["recipe"]:
            candidates.append((joint, joint_logits))
        component_rows = []
        for source, logits in candidates:
            rows = [{"experiment": experiment, "recipe": source["recipe"], "postprocessing": "3D hysteresis",
                     **row} for row in evaluate_cutoffs(logits, grid, geometry, source["threshold"], targets)]
            component_rows.extend(rows)
            best = max(rows, key=lambda row: row["dice"])
            if best["dice"] > highest["dice"]:
                highest, highest_threshold = best, .5
                highest_logits = filtered_logits(logits, grid, geometry, best)
            best = max(rows, key=joint_rank)
            if joint_rank(best) > joint_rank(joint):
                joint, joint_threshold = best, .5
                joint_logits = filtered_logits(logits, grid, geometry, best)
                joint_native = native_values(joint_logits, native_indices)
        write_csv(destination / "validation_component_candidates.csv", component_rows)
    write_csv(destination / "highest_dice_validation_per_case.csv", per_case_scores(
        validation, highest_logits, mask, grid.probs_by_code, highest_threshold,
    ))
    e2, e2_mirror, e2_config = e2_predictions(bank, device)
    case_comparisons = [
        ("E2", e2, e2_config["threshold"]), ("E5", joint_logits, joint_threshold),
    ]
    small_comparisons = [
        ("E2", native_values(e2, native_indices), e2_config["threshold"]),
        ("E5", joint_native, joint_threshold),
    ]
    if not joint["goal_met"]:
        fusion, rows, (fusion_logits, fusion_native) = score_transfer_fusion(
            raw_transfer, raw_logits, selection, root, validation, bank, grid, targets, device,
        )
        fusion["transfer_candidate"] = raw_transfer
        fusion["transfer_checkpoint_files"] = weights[raw_transfer["recipe"]]
        selection["e5_transfer_fusion"] = fusion
        fusion_threshold = fusion["joint_candidate"]["threshold"]
        case_comparisons.append(("E5 + 迁移", fusion_logits, fusion_threshold))
        small_comparisons.append(("E5 + 迁移", fusion_native, fusion_threshold))
        write_csv(destination / "validation_fusion_candidates.csv", rows)
        if "e2_assisted_e5" in selection and not fusion["joint_candidate"]["goal_met"]:
            components, rows = score_assisted_components(
                selection, root, validation, bank, grid, targets, (e2, e2_mirror), device, destination,
            )
            selection["e2_assisted_e5_components"] = components
            write_csv(destination / "e2_assisted_component_candidates.csv", rows)
    compare_cases(validation, mask, grid, case_comparisons, destination, e5_label="E5 嵌套迁移")
    compare_small_lesions(validation, grid, small_comparisons, destination)
    write_json(destination / "recipes.json", weights)
    transfer = {
        "experiment": experiment, "highest_dice_candidate": highest,
        "highest_dice_checkpoint_files": weights[highest["recipe"]],
        "joint_candidate": joint, "joint_checkpoint_files": weights[joint["recipe"]],
        "initialization": {key: config[key] for key in
                           ("parent_checkpoint_sha256", "e2_checkpoint_sha256", "initial_sha256")},
    }
    selection["e2_transferred_e5"] = transfer
    write_json(selection_path, selection)
    print(f"E5 nested transfer: highest Dice {highest['dice']:.4f}; joint point wins "
          f"{joint['leading_core_metrics']}/5", flush=True)


if __name__ == "__main__":
    main()
