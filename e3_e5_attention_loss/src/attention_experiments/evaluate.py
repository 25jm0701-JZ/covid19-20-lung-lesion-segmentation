import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage

from .data import load_cases
from .io import (EXPERIMENTS, ROOT, config_for, load_checkpoint, read_json, sha256, write_csv,
                 write_json)
from .metrics import binary_scores
from .models import build_model
from .native import component_grid, component_location, read_pair, to_original_gt, voxel_volume_mm3
from .train import model_input, precision


DISPLAY_ORDER = ("E1-repro", "E2-shared", "E3", "E4-fn07", "E4-symmetric")


def freeze_selection(run_root, experiments, manifest, cache, destination):
    experiments = tuple(experiments)
    requested = {}
    for experiment in experiments:
        folder = run_root / experiment
        config = read_json(folder / "config.json")
        run = read_json(folder / "complete.json")
        checkpoint = folder / "selected.pt"
        if sha256(manifest) != config["manifest_sha256"]:
            raise ValueError(f"Different split manifest used for {experiment}")
        if sha256(cache / "preprocess_config.json") != config["preprocess_sha256"]:
            raise ValueError(f"Different preprocessing cache used for {experiment}")
        if sha256(checkpoint) != run["selected"]["sha256"]:
            raise ValueError(f"Selected checkpoint hash mismatch for {experiment}")
        requested[experiment] = {"validation": run["selected"], "config": config,
                                 "shared_threshold": 0.5}
    lock = destination / "locked_selection.json"
    if lock.exists() and read_json(lock) != requested:
        raise ValueError("Test selection was already frozen with different checkpoints")
    write_json(lock, requested)
    return requested


@torch.inference_mode()
def predict(model, image, batch_size, threshold, device):
    chosen, fixed = [], []
    for batch in torch.from_numpy(image).split(batch_size):
        with precision(device):
            logits = model(model_input(batch, device))
        probability = logits.float().sigmoid()
        chosen.append((probability > threshold).cpu().numpy()[:, 0])
        fixed.append((probability > 0.5).cpu().numpy()[:, 0])
    return np.concatenate(chosen), np.concatenate(fixed)


@torch.inference_mode()
def inference_profile(model, device):
    if device.type != "cuda":
        return {}
    image = model_input(torch.zeros(1, 1, 256, 256), device)
    with precision(device):
        for _ in range(30):
            model(image)
        torch.cuda.synchronize(device)
        resident = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        events = [torch.cuda.Event(enable_timing=True) for _ in range(101)]
        events[0].record()
        for end in events[1:]:
            model(image)
            end.record()
        torch.cuda.synchronize(device)
    times = [start.elapsed_time(end) for start, end in zip(events, events[1:])]
    peak = torch.cuda.max_memory_allocated(device)
    return {
        "device": torch.cuda.get_device_name(device), "batch": 1, "iterations": len(times),
        "latency_mean_ms": float(np.mean(times)), "latency_p50_ms": float(np.median(times)),
        "latency_p95_ms": float(np.quantile(times, 0.95)),
        "peak_allocated_mib": peak / 2 ** 20,
        "additional_peak_allocated_mib": (peak - resident) / 2 ** 20,
    }


def collect_predictions(cases, selection, run_root, destination, device):
    output = destination / "predictions"
    output.mkdir(exist_ok=True)
    profiles = {}
    for experiment, spec in selection.items():
        folder = output / experiment
        folder.mkdir(exist_ok=True)
        if all((folder / f"{case.id}.npz").is_file() for case in cases) and (
            folder / "profile.json"
        ).is_file():
            profiles[experiment] = read_json(folder / "profile.json")
            continue
        model = build_model(spec["config"]).to(device=device, memory_format=torch.channels_last)
        model.load_state_dict(load_checkpoint(run_root / experiment / "selected.pt")["model"])
        model.eval()
        threshold = spec["validation"]["threshold"]
        for case in cases:
            target = folder / f"{case.id}.npz"
            if target.exists():
                continue
            image, _ = case.arrays()
            mask, fixed = predict(model, image, spec["config"]["eval_batch_size"], threshold, device)
            temporary = target.with_suffix(".tmp")
            with temporary.open("wb") as file:
                np.savez_compressed(file, mask=mask, fixed=fixed)
            temporary.replace(target)
        profiles[experiment] = inference_profile(model, device)
        write_json(folder / "profile.json", profiles[experiment])
        print(f"{experiment}: {len(cases)} test predictions at locked threshold {threshold:g}",
              flush=True)
        del model
    return profiles


def cached_mask(destination, experiment, case_id, key="mask"):
    with np.load(destination / "predictions" / experiment / f"{case_id}.npz") as source:
        return source[key]


def measure_training_lesions(cases, raw_dir, connectivity, quantile, destination):
    lesions = []
    for case in cases:
        gt = nib.load(raw_dir / f"{case.id}_seg.nii.gz")
        _, _, sizes = component_grid(gt, connectivity)
        voxel_mm3 = voxel_volume_mm3(gt)
        lesions.extend(
            {"case_id": case.id, "component": index, "gt_voxels": int(size),
             "volume_mm3": float(size * voxel_mm3)}
            for index, size in enumerate(sizes[1:], 1)
        )
    cutoff = float(np.quantile([row["volume_mm3"] for row in lesions], quantile))
    write_csv(destination / "training_lesion_volumes.csv", lesions)
    return cutoff, len(lesions)


def training_cutoff(cases, args, settings, destination):
    definition = settings | {"manifest_sha256": sha256(args.manifest),
                             "raw_source": str(args.raw.resolve())}
    metadata = destination / "small_lesion_definition.json"
    if metadata.is_file():
        stored = read_json(metadata)
        if stored["source"] != definition or stored["volumes_sha256"] != sha256(
            destination / "training_lesion_volumes.csv"
        ):
            raise ValueError("Cached small-lesion definition differs from the requested data")
        return stored["cutoff_mm3"], stored["training_lesions"]
    cutoff, count = measure_training_lesions(
        cases, args.raw, settings["connectivity"], settings["train_quantile"], destination
    )
    write_json(metadata, {
        "source": definition, "cutoff_mm3": cutoff, "training_lesions": count,
        "volumes_sha256": sha256(destination / "training_lesion_volumes.csv"),
    })
    return cutoff, count


def compare_cases(cases, selection, raw_dir, destination, cutoff, connectivity):
    counts, lesions, slices = [], [], []
    for case in cases:
        ct, gt = read_pair(raw_dir, case.id)
        bounds, labels, sizes = component_grid(gt, connectivity)
        positives = labels > 0
        voxel_mm3 = voxel_volume_mm3(gt)
        _, truth_2d = case.arrays()
        truth_2d = truth_2d[:, 0].astype(bool)
        case_lesions = {}
        boxes = ndimage.find_objects(labels)
        for component, size in enumerate(sizes[1:], 1):
            volume = float(size * voxel_mm3)
            if volume <= cutoff:
                case_lesions[component] = {
                    "case_id": case.id, "component": component, "volume_mm3": volume,
                    "gt_voxels": int(size), **component_location(
                        component, boxes[component - 1], labels, bounds, gt
                    ),
                }
        if case_lesions:
            cache_gt_native = to_original_gt(truth_2d, ct, gt)
            represented = np.bincount(labels[positives & cache_gt_native[bounds]], minlength=len(sizes))
            for component, row in case_lesions.items():
                row["cache_gt_roundtrip_coverage"] = float(represented[component] / sizes[component])
        per_slice = [{"case_id": case.id, "ras_z": z, "gt": int(mask.sum())}
                     for z, mask in enumerate(truth_2d)]
        for experiment in selection:
            predicted = cached_mask(destination, experiment, case.id)
            tp = (truth_2d & predicted).sum(axis=(1, 2))
            fp = (~truth_2d & predicted).sum(axis=(1, 2))
            fn = (truth_2d & ~predicted).sum(axis=(1, 2))
            fixed = cached_mask(destination, experiment, case.id, "fixed")
            fixed_tp = int(np.count_nonzero(truth_2d & fixed))
            fixed_fp = int(np.count_nonzero(fixed)) - fixed_tp
            fixed_fn = int(np.count_nonzero(truth_2d)) - fixed_tp
            counts.append({
                "case_id": case.id, "experiment": experiment, "n_slices": case.slices,
                **binary_scores(tp.sum(), fp.sum(), fn.sum()),
                **{f"fixed05_{key}": value for key, value in
                   binary_scores(fixed_tp, fixed_fp, fixed_fn).items()},
            })
            for z, row in enumerate(per_slice):
                row.update({f"{experiment}_fp": int(fp[z]), f"{experiment}_fn": int(fn[z]),
                            f"{experiment}_tp": int(tp[z])})
            if case_lesions:
                native = to_original_gt(predicted, ct, gt)
                overlap = labels[positives & native[bounds]]
                covered = np.bincount(overlap, minlength=len(sizes))
                for component, row in case_lesions.items():
                    row[f"{experiment}_covered"] = int(covered[component])
                    row[f"{experiment}_coverage"] = float(covered[component] / sizes[component])
        lesions.extend(case_lesions.values())
        slices.extend(per_slice)
    write_csv(destination / "test_per_case.csv", counts)
    write_csv(destination / "test_small_lesions_per_component.csv", lesions)
    write_csv(destination / "test_per_slice_counts.csv", slices)
    return counts, lesions


def summarize(counts, lesions, selection, cutoff):
    results, small = [], []
    for experiment, spec in selection.items():
        cases = [row for row in counts if row["experiment"] == experiment]
        tp, fp, fn = [sum(row[key] for row in cases) for key in ("tp", "fp", "fn")]
        fixed = [sum(row[f"fixed05_{key}"] for row in cases) for key in ("tp", "fp", "fn")]
        validation = spec["validation"]
        row = {
            "experiment": experiment, "epoch": validation["epoch"],
            "threshold": validation["threshold"], "n_cases": len(cases),
            "n_slices": sum(case["n_slices"] for case in cases),
            **{f"val_{name}": validation[name] for name in ("dice", "iou", "precision", "recall")},
            **binary_scores(tp, fp, fn),
            **{f"fixed05_{key}": value for key, value in binary_scores(*fixed).items()},
            "macro_case_dice": float(np.mean([case["dice"] for case in cases])),
        }
        results.append(row)
        value = [lesion[f"{experiment}_coverage"] for lesion in lesions]
        small.append({
            "experiment": experiment, "volume_cutoff_mm3": cutoff, "n_lesions": len(value),
            "n_cases": len({lesion["case_id"] for lesion in lesions}),
            "mean_coverage": float(np.mean(value)) if value else None,
            "median_coverage": float(np.median(value)) if value else None,
            "zero_coverage_lesions": int(np.count_nonzero(np.asarray(value) == 0)),
        })
    return results, small


def main():
    parser = argparse.ArgumentParser(description="Locked test evaluation and native-grid lesion coverage")
    parser.add_argument("--run-root", type=Path, default=ROOT / "outputs" / "attention_seed42")
    parser.add_argument("--cache", type=Path, default=ROOT / "preprocessed_2d_seed42")
    parser.add_argument("--raw", type=Path, default=ROOT / "Train")
    parser.add_argument("--manifest", type=Path, default=ROOT / "split_seed42.csv")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=DISPLAY_ORDER)
    parser.add_argument("--training-lesions-only", action="store_true",
                        help="Measure the train-derived volume cutoff before the test evaluation")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(4)
    destination = args.run_root / "evaluation"
    destination.mkdir(parents=True, exist_ok=True)
    cases = load_cases(args.cache, args.manifest)
    train_cases = [case for case in cases if case.split == "train"]
    if args.training_lesions_only:
        cutoff, n_train = training_cutoff(train_cases, args, config_for("E3")["lesions"], destination)
        print(f"{n_train} train lesions; Q1 cutoff {cutoff:.6g} mm³", flush=True)
        return
    selection = freeze_selection(args.run_root, args.experiments, args.manifest, args.cache, destination)
    if (destination / "summary.json").is_file():
        print("Evaluation exists for the locked checkpoints.", flush=True)
        return
    test_cases = [case for case in cases if case.split == "test"]
    first_config = next(iter(selection.values()))["config"]
    connectivity = first_config["lesions"]["connectivity"]
    quantile = first_config["lesions"]["train_quantile"]
    cutoff, n_train = training_cutoff(train_cases, args, first_config["lesions"], destination)
    print(f"{n_train} train lesions; Q{quantile:g} cutoff {cutoff:.6g} mm³", flush=True)
    profiles = collect_predictions(test_cases, selection, args.run_root, destination, device)
    counts, lesions = compare_cases(test_cases, selection, args.raw, destination, cutoff, connectivity)
    metrics, small = summarize(counts, lesions, selection, cutoff)
    differences = []
    for first, second in (("E3", "E1-repro"), ("E4-symmetric", "E3"),
                          ("E4-fn07", "E3"), ("E4-fn07", "E4-symmetric")):
        if first not in selection or second not in selection or not lesions:
            continue
        delta = [row[f"{first}_coverage"] - row[f"{second}_coverage"] for row in lesions]
        differences.append({"experiment": first, "reference": second,
                            "mean_coverage_difference": float(np.mean(delta)),
                            "components_improved": int(np.count_nonzero(np.asarray(delta) > 0)),
                            "components_worse": int(np.count_nonzero(np.asarray(delta) < 0))})
    write_csv(destination / "validation_test_metrics.csv", metrics)
    write_csv(destination / "small_lesion_comparison.csv", small)
    write_csv(destination / "small_lesion_paired_differences.csv", differences)
    write_csv(destination / "inference_profile.csv", [
        {"experiment": name, **profile} for name, profile in profiles.items()
    ])
    write_json(destination / "summary.json", {
        "test_metrics": metrics, "small_lesions": small, "paired_differences": differences,
        "definition": {"connectivity": connectivity, "quantile": quantile,
                       "training_lesions": n_train, "cutoff_mm3": cutoff},
        "cache_gt_roundtrip": {
            "mean_coverage": float(np.mean([row["cache_gt_roundtrip_coverage"] for row in lesions]))
            if lesions else None,
            "zero_coverage_lesions": sum(row["cache_gt_roundtrip_coverage"] == 0 for row in lesions),
        },
        "inference_profiles": profiles,
    })
    print(f"Evaluated {len(test_cases)} test cases and {len(lesions)} small lesions", flush=True)


if __name__ == "__main__":
    main()
