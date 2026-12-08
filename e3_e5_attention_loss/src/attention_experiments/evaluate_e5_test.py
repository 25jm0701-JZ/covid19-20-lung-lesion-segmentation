"""One-shot locked test-set evaluation for frozen validation-selected E5 candidates.

Strictly applies frozen checkpoints, recipes, centering thresholds, blend weights,
and 3D hysteresis parameters recorded in outputs/e5/validation/selection.json to the
untouched 30-case test split (1,947 slices, 56 native 3D small lesions <= 505.464 mm^3).
No threshold, weight, or post-processing parameter is tuned on the test set.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from .data import load_cases
from .e5_roi import lung_crop, prepare_case
from .io import ROOT, read_json, sha256, write_csv, write_json
from .metrics import binary_scores
from .optimize_e4 import ContextBank
from .train_e5_roi import ROIValidationBank, roi_lookup
from .validate_e4_components import case_geometry, filtered_logits
from .validate_e5 import (
    blend_validation_scores,
    combine_native,
    combine_shared,
    cropped_to_shared,
    e2_predictions,
    native_values,
)
from .validate_optimized import (
    Recipe,
    ValidationGrid,
    inference,
    per_case_scores,
    small_voxel_indices,
)


def prepare_test_roi(cache: Path, manifest: Path, raw: Path, destination: Path,
                     margin: int = 17, minimum_side: int = 176):
    """Build pure-CT image-derived lung ROI crops for the 30 test cases."""
    destination.mkdir(parents=True, exist_ok=True)
    cases = [c for c in load_cases(cache, manifest) if c.split == "test"]
    index_rows, audit_rows = [], []
    for i, case in enumerate(cases, 1):
        target = destination / f"{case.id}.npz"
        if target.is_file():
            with np.load(target, allow_pickle=False) as f:
                crop = f["crop"].tolist()
                kept = int(f["native_kept"])
                total = int(f["native_total"])
        else:
            crop, kept, total = prepare_case(case, raw, target, margin, minimum_side)
        index_rows.append({
            "case_id": case.id, "split": case.split,
            "num_slices": case.slices, "cache_file": target.name,
        })
        audit_rows.append({
            "case_id": case.id, "split": case.split,
            "x0": crop[0], "y0": crop[1], "x1": crop[2], "y1": crop[3],
            "gt_voxels": total, "gt_kept": kept,
        })
        if i % 10 == 0 or i == len(cases):
            print(f"Test ROI cache: {i}/{len(cases)} cases", flush=True)
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        test_manifest = [row for row in csv.DictReader(f) if row["split"] == "test"]
    write_csv(destination / "split_test.csv", test_manifest)
    write_csv(destination / "index.csv", index_rows)
    write_csv(destination / "crop_audit.csv", audit_rows)
    total_gt = sum(r["gt_voxels"] for r in audit_rows)
    kept_gt = sum(r["gt_kept"] for r in audit_rows)
    retention = kept_gt / total_gt if total_gt else 1.0
    print(f"Test ROI pure-CT crop retains {kept_gt}/{total_gt} native GT voxels ({retention:.4%})", flush=True)
    return {
        "n_cases": len(cases),
        "gt_voxels": total_gt,
        "gt_kept": kept_gt,
        "retention": retention,
    }


def resolve_ckpt(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    return ROOT / p


def verify_records(records):
    paths = []
    for rec in records:
        p = resolve_ckpt(rec["path"])
        if not p.is_file():
            raise FileNotFoundError(f"Missing frozen checkpoint: {p}")
        actual = sha256(p)
        if actual != rec["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {p}: expected {rec['sha256']}, got {actual}")
        paths.append(p)
    return tuple(paths)


def eval_logits_at_threshold(name: str, group: str, recipe: str, shared_logits: np.ndarray,
                             native_list: list, threshold: float, mask: np.ndarray,
                             test_cases, grid: ValidationGrid, extra: dict | None = None):
    """Evaluate a frozen logit array + native lesion logits at a single locked probability threshold."""
    probs = grid.probs_by_code[shared_logits.view(np.uint16)]
    pred = probs > threshold
    tp = int(np.count_nonzero(pred & mask))
    fp = int(np.count_nonzero(pred & ~mask))
    fn = int(np.count_nonzero(~pred & mask))
    scores = binary_scores(tp, fp, fn)
    coverages = []
    for vals in native_list:
        p_nat = grid.probs_by_code[vals.view(np.uint16)]
        coverages.append(float(np.mean(p_nat > threshold)))
    cov_arr = np.asarray(coverages, dtype=np.float64)
    case_rows = per_case_scores(test_cases, shared_logits, mask, grid.probs_by_code, threshold)
    macro_dice = float(np.mean([r["dice"] for r in case_rows]))
    macro_dice_std = float(np.std([r["dice"] for r in case_rows]))
    row = {
        "name": name,
        "group": group,
        "recipe": recipe,
        "threshold": float(threshold),
        "dice": float(scores["dice"]),
        "iou": float(scores["iou"]),
        "precision": float(scores["precision"]),
        "recall": float(scores["recall"]),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "macro_case_dice": macro_dice,
        "macro_case_dice_std": macro_dice_std,
        "small_n_lesions": len(coverages),
        "small_mean_coverage": float(cov_arr.mean()),
        "small_complete_misses": int(np.count_nonzero(cov_arr == 0.0)),
    }
    if extra:
        row.update(extra)
    print(
        f"[TEST] {name:32s} | Dice {row['dice']:.4f} | IoU {row['iou']:.4f} | "
        f"P {row['precision']:.4f} | R {row['recall']:.4f} | "
        f"SmallCov {row['small_mean_coverage']*100:5.2f}% | Miss {row['small_complete_misses']:2d}/{row['small_n_lesions']}",
        flush=True,
    )
    return row, case_rows, pred


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=ROOT / "outputs" / "e5")
    args = parser.parse_args()
    t0 = time.time()
    root = args.run_root
    selection = read_json(root / "validation" / "selection.json")
    out_dir = root / "test_evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True

    # 1. Load 30 test cases & build pure-CT lung ROI test cache
    all_cases = load_cases(ROOT / "preprocessed_2d_seed42", ROOT / "split_seed42.csv")
    test_cases = [c for c in all_cases if c.split == "test"]
    assert len(test_cases) == 30, f"Expected 30 test cases, found {len(test_cases)}"
    total_slices = sum(c.slices for c in test_cases)
    print(f"Loaded {len(test_cases)} test cases ({total_slices} slices).", flush=True)

    roi_test_dir = root / "roi_cache_test"
    roi_audit = prepare_test_roi(
        ROOT / "preprocessed_2d_seed42", ROOT / "split_seed42.csv", ROOT / "Train", roi_test_dir
    )

    cutoff_mm3 = float(selection["small_cutoff_mm3"])
    full_indices = small_voxel_indices(test_cases, ROOT / "Train", cutoff_mm3)
    print(f"Native 3D test small lesions (<= {cutoff_mm3:.3f} mm^3): {len(full_indices)}", flush=True)

    # Full-view test bank & grid
    ctx_cfg = read_json(root / "E5-context" / "config.json")
    full_bank = ContextBank(test_cases, device, ctx_cfg["augmentation"])
    mask = full_bank.mask[:, 0].cpu().numpy().astype(bool)
    grid = ValidationGrid(mask, full_indices, device)
    geometry = case_geometry(test_cases, full_indices, ROOT / "Train")

    # ROI-view test bank
    wide_cfg = read_json(root / "E5-wide" / "config.json")
    roi_cases = load_cases(roi_test_dir, roi_test_dir / "split_test.csv")
    roi_bank = ROIValidationBank(roi_cases, test_cases, device, wide_cfg["augmentation"])
    positions = {c.id: roi_lookup(c) for c in roi_cases}
    lookup = {c.id: coords for c, coords in zip(roi_cases, roi_bank.full_lookup.cpu().numpy())}
    roi_indices = small_voxel_indices(
        test_cases, ROOT / "Train", cutoff_mm3,
        lookup_for_case=lambda c: positions[c.id],
    )
    if [len(p) for p in roi_indices] != [len(p) for p in full_indices]:
        raise ValueError("Full and ROI native test lesion indices mismatch!")

    # 2. Run frozen E5-context (full), E5-wide (roi), E5-nested (full), and E2 (full)
    # E5-wide (ROI)
    wide_recs = selection["joint_checkpoint_files"]
    wide_paths = verify_records(wide_recs)
    wide_recipe = Recipe("checkpoint_ensemble_axial", wide_paths,
                         wide_recs[0]["horizontal_mirror"], wide_recs[0]["axial_average"])
    print("Running E5-wide (ROI) inference...", flush=True)
    wide_raw_logits = inference(wide_recipe, wide_cfg, roi_bank, device)
    wide_shared = cropped_to_shared(wide_raw_logits, roi_cases, lookup)
    wide_native = native_values(wide_raw_logits, roi_indices)

    # E5-context (full)
    ctx_recs = [r for r in selection["highest_dice_checkpoint_files"] if r["input_view"] == "full"]
    ctx_paths = verify_records(ctx_recs)
    ctx_recipe = Recipe("checkpoint_ensemble_axial", ctx_paths,
                        ctx_recs[0]["horizontal_mirror"], ctx_recs[0]["axial_average"])
    print("Running E5-context (full) inference...", flush=True)
    ctx_shared = inference(ctx_recipe, ctx_cfg, full_bank, device)
    ctx_native = native_values(ctx_shared, full_indices)

    # E5-two-view (crop_0.65: 0.35 full + 0.65 roi)
    crop_frac = float(selection["highest_dice_candidate"]["recipe"].removeprefix("crop_"))
    twoview_shared = combine_shared(ctx_shared, wide_shared, test_cases, lookup, crop_frac)
    twoview_native = combine_native(ctx_native, wide_native, roi_indices, crop_frac)

    # E5-nested (Transfer full)
    nested_cfg = read_json(root / "E5-nested" / "config.json")
    nested_recs = selection["e5_transfer_fusion"]["transfer_checkpoint_files"]
    nested_paths = verify_records(nested_recs)
    nested_recipe = Recipe("parameter_average_axial", nested_paths,
                           nested_recs[0]["horizontal_mirror"], nested_recs[0]["axial_average"])
    print("Running E5-nested (transfer) inference...", flush=True)
    nested_shared = inference(nested_recipe, nested_cfg, full_bank, device)
    nested_native = native_values(nested_shared, full_indices)

    # E2 UNet++ (sanity check + E2-assisted fusion)
    print("Running E2 UNet++ inference (sanity check + assisted fusion)...", flush=True)
    e2_sub_shared, e2_mir_shared, e2_cfg = e2_predictions(full_bank, device)
    e2_sub_native = native_values(e2_sub_shared, full_indices)
    e2_mir_native = native_values(e2_mir_shared, full_indices)

    results = []
    per_case_map = {}
    pred_masks = {}

    def record(name, group, recipe_str, sh, nat, thr, extra=None):
        row, c_rows, pred = eval_logits_at_threshold(
            name, group, recipe_str, sh, nat, thr, mask, test_cases, grid, extra
        )
        results.append(row)
        per_case_map[name] = c_rows
        pred_masks[name] = pred
        return row

    # Sanity check: E2 submitted & E2 mirror
    record("E2-UNet++ (submitted)", "reference", "submitted",
           e2_sub_shared, e2_sub_native, e2_cfg["threshold"])
    record("E2-UNet++ (mirror)", "reference", "mirror",
           e2_mir_shared, e2_mir_native, selection["e2_assisted_e5"]["e2_mirror_only_highest_dice"]["threshold"])

    # Independent E5
    wide_thr = float(selection["joint_candidate"]["threshold"])
    record("E5-wide (ROI, Joint)", "E5-independent", "checkpoint_ensemble_axial",
           wide_shared, wide_native, wide_thr)

    twoview_thr = float(selection["highest_dice_candidate"]["threshold"])
    record("E5-two-view (crop_0.65)", "E5-independent", f"crop_{crop_frac:.2f}",
           twoview_shared, twoview_native, twoview_thr)

    # E5-nested (Transfer)
    nested_joint_thr = float(selection["e2_transferred_e5"]["joint_candidate"]["threshold"])
    record("E5-nested (Transfer, Joint)", "E5-transfer", "parameter_average_axial",
           nested_shared, nested_native, nested_joint_thr)

    nested_raw_thr = float(selection["e5_transfer_fusion"]["transfer_candidate"]["threshold"])
    record("E5-nested (Transfer, Dice raw)", "E5-transfer", "parameter_average_axial",
           nested_shared, nested_native, nested_raw_thr)

    nested_hyst_rule = selection["e2_transferred_e5"]["highest_dice_candidate"]
    nested_hyst_shared = filtered_logits(nested_shared, grid, geometry, nested_hyst_rule)
    nested_hyst_native = native_values(nested_hyst_shared, full_indices)
    record("E5-nested (Transfer, Dice+3Dhyst)", "E5-transfer", "parameter_average_axial+3Dhyst",
           nested_hyst_shared, nested_hyst_native, 0.5)

    # E5-transfer-fusion (Dual-Model Fusion: Independent E5-two-view + E5-nested)
    tf_dice = selection["e5_transfer_fusion"]["highest_dice_candidate"]
    tf_dice_sh, tf_dice_nat = blend_validation_scores(
        (twoview_shared, twoview_native), (nested_shared, nested_native),
        twoview_thr, nested_raw_thr, float(tf_dice["transfer_fraction"]), tf_dice["blend"],
    )
    record("E5 Dual-Model Fusion (Dice)", "E5-dual-fusion", tf_dice["recipe"],
           tf_dice_sh, tf_dice_nat, float(tf_dice["threshold"]))

    tf_joint = selection["e5_transfer_fusion"]["joint_candidate"]
    tf_joint_sh, tf_joint_nat = blend_validation_scores(
        (twoview_shared, twoview_native), (nested_shared, nested_native),
        twoview_thr, nested_raw_thr, float(tf_joint["transfer_fraction"]), tf_joint["blend"],
    )
    record("E5 Dual-Model Fusion (Joint)", "E5-dual-fusion", tf_joint["recipe"],
           tf_joint_sh, tf_joint_nat, float(tf_joint["threshold"]))

    # E5 + E2 Assisted (strictly labeled as E2-assisted)
    ast = selection["e2_assisted_e5"]
    ast_dice = ast["highest_dice_candidate"]
    ast_dice_sh, ast_dice_nat = blend_validation_scores(
        (wide_shared, wide_native), (e2_mir_shared, e2_mir_native),
        wide_thr, float(ast_dice["e2_center_threshold"]),
        float(ast_dice["e2_fraction"]), ast_dice["blend"],
    )
    record("E5 + E2 Assisted (Dice raw)", "E5+E2-assisted",
           f"{ast_dice['blend']}_{ast_dice['e2_fraction']:.2f}",
           ast_dice_sh, ast_dice_nat, float(ast_dice["threshold"]))

    ast_dice_hyst_rule = selection["e2_assisted_e5_components"]["highest_dice_candidate"]
    ast_dice_hyst_sh = filtered_logits(ast_dice_sh, grid, geometry, ast_dice_hyst_rule)
    ast_dice_hyst_nat = native_values(ast_dice_hyst_sh, full_indices)
    record("E5 + E2 Assisted (Dice+3Dhyst)", "E5+E2-assisted",
           f"{ast_dice['blend']}_{ast_dice['e2_fraction']:.2f}+3Dhyst",
           ast_dice_hyst_sh, ast_dice_hyst_nat, 0.5)

    ast_joint = ast["joint_candidate"]
    ast_joint_sh, ast_joint_nat = blend_validation_scores(
        (wide_shared, wide_native), (e2_mir_shared, e2_mir_native),
        wide_thr, float(ast_joint["e2_center_threshold"]),
        float(ast_joint["e2_fraction"]), ast_joint["blend"],
    )
    record("E5 + E2 Assisted (Joint raw)", "E5+E2-assisted",
           f"{ast_joint['blend']}_{ast_joint['e2_fraction']:.2f}",
           ast_joint_sh, ast_joint_nat, float(ast_joint["threshold"]))

    ast_joint_hyst_rule = selection["e2_assisted_e5_components"]["joint_candidate"]
    ast_joint_hyst_sh = filtered_logits(ast_joint_sh, grid, geometry, ast_joint_hyst_rule)
    ast_joint_hyst_nat = native_values(ast_joint_hyst_sh, full_indices)
    record("E5 + E2 Assisted (Joint+3Dhyst)", "E5+E2-assisted",
           f"{ast_joint['blend']}_{ast_joint['e2_fraction']:.2f}+3Dhyst",
           ast_joint_hyst_sh, ast_joint_hyst_nat, 0.5)

    # 3. Save summary metrics & per-case tables
    write_csv(out_dir / "e5_test_metrics.csv", results)
    for key, fname in [
        ("E5-wide (ROI, Joint)", "per_case_e5_wide.csv"),
        ("E5-two-view (crop_0.65)", "per_case_e5_two_view.csv"),
        ("E5-nested (Transfer, Joint)", "per_case_e5_nested_joint.csv"),
        ("E5 Dual-Model Fusion (Dice)", "per_case_e5_dual_fusion_dice.csv"),
        ("E5 Dual-Model Fusion (Joint)", "per_case_e5_dual_fusion_joint.csv"),
        ("E5 + E2 Assisted (Dice+3Dhyst)", "per_case_e5_e2_assisted_dice.csv"),
    ]:
        write_csv(out_dir / fname, per_case_map[key])

    # 4. Export representative qualitative test slices (CT, GT, E4-fn07, E2, E5-two-view, E5-nested, E5 Dual-Fusion)
    e4_pred_dir = ROOT / "outputs" / "attention_seed42" / "evaluation" / "predictions"
    ct_all = full_bank.image[:, 0].cpu().numpy()  # (N, 256, 256)
    e2_pred = pred_masks["E2-UNet++ (submitted)"]
    e5_ind_pred = pred_masks["E5-two-view (crop_0.65)"]
    e5_nes_pred = pred_masks["E5-nested (Transfer, Joint)"]
    e5_fus_pred = pred_masks["E5 Dual-Model Fusion (Dice)"]
    e5_fus_j_pred = pred_masks["E5 Dual-Model Fusion (Joint)"]

    # Load E4-fn07 test predictions if available
    e4_fn07_pred = np.zeros_like(mask)
    offset = 0
    for c in test_cases:
        stop = offset + c.slices
        p_file = e4_pred_dir / "E4-fn07" / f"{c.id}.npz"
        if not p_file.is_file():
            # Try flat naming
            alt = e4_pred_dir / f"E4-fn07_{c.id}.npz"
            p_file = alt if alt.is_file() else p_file
        if p_file.is_file():
            with np.load(p_file, allow_pickle=False) as f:
                arr = f["pred"] if "pred" in f else f[list(f.keys())[0]]
                e4_fn07_pred[offset:stop] = arr.astype(bool)
        offset = stop

    # Find top informative test slices where GT has clear lesions and E5 Dual-Fusion clearly improves over E4-fn07 / E2
    slice_candidates = []
    offset = 0
    for c in test_cases:
        stop = offset + c.slices
        crop_256 = lung_crop(ct_all[offset:stop], margin=17, minimum_side=176)
        for local_z in range(c.slices):
            idx = offset + local_z
            g = mask[idx]
            gt_area = int(g.sum())
            if gt_area < 180 or gt_area > 5500:
                continue
            def s_dice(p):
                inter = int((p & g).sum())
                denom = int(p.sum()) + gt_area
                return (2.0 * inter / denom) if denom else 1.0
            d_e4 = s_dice(e4_fn07_pred[idx])
            d_e2 = s_dice(e2_pred[idx])
            d_e5i = s_dice(e5_ind_pred[idx])
            d_e5n = s_dice(e5_nes_pred[idx])
            d_e5f = s_dice(e5_fus_pred[idx])
            d_e5fj = s_dice(e5_fus_j_pred[idx])
            gain_vs_e2 = d_e5f - d_e2
            gain_vs_e4 = d_e5f - d_e4
            if d_e5f >= 0.78 and gain_vs_e4 >= 0.08:
                slice_candidates.append({
                    "case_id": c.id, "local_z": local_z, "global_idx": idx,
                    "gt_area": gt_area, "crop_256": list(crop_256),
                    "d_e4": d_e4, "d_e2": d_e2, "d_e5i": d_e5i,
                    "d_e5n": d_e5n, "d_e5f": d_e5f, "d_e5fj": d_e5fj,
                    "score": d_e5f + 0.8 * gain_vs_e2 + 0.5 * gain_vs_e4,
                })
        offset = stop

    slice_candidates.sort(key=lambda r: r["score"], reverse=True)
    # Pick top 5 distinct cases
    picked = []
    seen_cases = set()
    for sc in slice_candidates:
        if sc["case_id"] in seen_cases:
            continue
        seen_cases.add(sc["case_id"])
        picked.append(sc)
        if len(picked) >= 5:
            break

    qual_dir = out_dir / "qualitative_slices"
    qual_dir.mkdir(exist_ok=True)
    for rank_i, sc in enumerate(picked, 1):
        idx = sc["global_idx"]
        np.savez_compressed(
            qual_dir / f"rank{rank_i}_{sc['case_id']}_z{sc['local_z']:03d}.npz",
            ct=ct_all[idx].astype(np.float32),
            gt=mask[idx].astype(np.uint8),
            e4_fn07=e4_fn07_pred[idx].astype(np.uint8),
            e2=e2_pred[idx].astype(np.uint8),
            e5_ind=e5_ind_pred[idx].astype(np.uint8),
            e5_nested=e5_nes_pred[idx].astype(np.uint8),
            e5_fusion_dice=e5_fus_pred[idx].astype(np.uint8),
            e5_fusion_joint=e5_fus_j_pred[idx].astype(np.uint8),
            crop_256=np.array(sc["crop_256"], dtype=np.int32),
        )

    summary = {
        "split": "test",
        "protocol": "Locked one-shot evaluation using frozen validation thresholds from outputs/e5/validation/selection.json",
        "n_cases": len(test_cases),
        "n_slices": total_slices,
        "small_cutoff_mm3": cutoff_mm3,
        "small_n_lesions": len(full_indices),
        "test_roi_audit": roi_audit,
        "results": results,
        "qualitative_candidates": picked,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    write_json(out_dir / "e5_test_summary.json", summary)
    print(f"Done in {summary['elapsed_seconds']}s. Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
