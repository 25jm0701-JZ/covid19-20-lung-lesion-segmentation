"""Prepare image-derived lung crops for E5 on the training and validation splits."""

import argparse
import csv
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image
from scipy import ndimage

from .data import load_cases
from .io import ROOT, read_json, sha256, write_csv, write_json
from .native import on_same_grid, read_pair


def lung_crop(image, margin=17, minimum_side=176):
    """Estimate a square XY crop on the shared CT. Input data alone determine the crop."""
    depth, height, width = image.shape
    slices = np.unique(np.linspace(.05 * (depth - 1), .95 * (depth - 1), 27).round().astype(int))
    boxes = []
    for z in slices:
        view = image[z]
        tissue = ndimage.binary_closing(view > .25, iterations=2)
        components, count = ndimage.label(tissue)
        if not count:
            continue
        sizes = np.bincount(components[tissue], minlength=count + 1)
        interior = ndimage.binary_fill_holes(components == sizes.argmax())
        air = (view > .028) & (view < .42) & interior
        air = ndimage.binary_opening(air)
        lungs, count = ndimage.label(air)
        if not count:
            continue
        sizes = np.bincount(lungs[air], minlength=count + 1)
        eligible = np.flatnonzero(sizes >= 100)
        selected = eligible[np.argsort(sizes[eligible])[-3:]]
        yy, xx = np.nonzero(np.isin(lungs, selected))
        if len(xx) >= 220:
            boxes.append((xx.min(), yy.min(), xx.max() + 1, yy.max() + 1))
    if len(boxes) < min(5, len(slices)):
        return 0, 0, width, height
    left, top = np.quantile(np.asarray(boxes)[:, :2], .04, axis=0) - margin
    right, bottom = np.quantile(np.asarray(boxes)[:, 2:], .96, axis=0) + margin
    side = min(width, height, max(minimum_side, int(np.ceil(max(right-left, bottom-top)))))
    x = int(np.clip(round((left + right - side) / 2), 0, width - side))
    y = int(np.clip(round((top + bottom - side) / 2), 0, height - side))
    return x, y, x + side, y + side


def native_box(crop, shape):
    width, height = shape[:2]
    x0, y0, x1, y1 = crop
    return (x0 * width // 256, y0 * height // 256,
            min(width, (x1 * width + 255) // 256), min(height, (y1 * height + 255) // 256))


def prepare_case(case, raw, target, margin, minimum_side):
    shared_image, _ = case.arrays()
    ct, gt = read_pair(raw, case.id)
    if not on_same_grid(ct, gt):
        raise ValueError(f"CT and GT grid mismatch for {case.id}")
    ct_ras, gt_ras = nib.as_closest_canonical(ct), nib.as_closest_canonical(gt)
    crop = native_box(lung_crop(shared_image[:, 0], margin, minimum_side), ct_ras.shape)
    x0, y0, x1, y1 = crop
    if ct_ras.shape[2] != case.slices:
        raise ValueError(f"Unexpected RAS slice count for {case.id}")
    image = np.asanyarray(ct_ras.dataobj)[x0:x1, y0:y1]
    reference = np.asanyarray(gt_ras.dataobj) > 0
    mask = reference[x0:x1, y0:y1]
    native_kept, native_total = int(mask.sum()), int(reference.sum())
    images = np.empty((case.slices, 1, 256, 256), dtype=np.float16)
    masks = np.empty((case.slices, 1, 256, 256), dtype=np.uint8)
    for z in range(case.slices):
        plane = (np.clip(image[:, :, z].T.astype(np.float32), -1000, 400) + 1000) / 1400
        gt_plane = mask[:, :, z].T.astype(np.uint8)
        resized_ct = Image.fromarray(plane).resize((256, 256), Image.Resampling.BILINEAR)
        resized_gt = Image.fromarray(gt_plane).resize((256, 256), Image.Resampling.NEAREST)
        images[z, 0], masks[z, 0] = np.asarray(resized_ct), np.asarray(resized_gt)
    pending = target.with_suffix(".tmp")
    with pending.open("wb") as file:
        np.savez_compressed(
            file, image=images, mask=masks, case_id=np.array(case.id), split=np.array(case.split),
            slice_index=np.arange(case.slices, dtype=np.int16), crop=np.array(crop),
            native_shape=np.array(ct_ras.shape), native_kept=native_kept, native_total=native_total,
        )
    pending.replace(target)
    return crop, native_kept, native_total


def prepare(cache, manifest, raw, destination, margin=17, minimum_side=176):
    settings = {"manifest_sha256": sha256(manifest), "preprocess_sha256": sha256(cache/"preprocess_config.json"),
                "margin_shared_pixels": margin, "minimum_side_shared_pixels": minimum_side,
                "selection": "train_and_val", "window_hu": [-1000, 400]}
    destination.mkdir(parents=True, exist_ok=True)
    config_path = destination / "preprocess_config.json"
    if config_path.is_file() and read_json(config_path) != settings:
        raise ValueError(f"Crop preprocessing settings differ from {config_path}")
    write_json(config_path, settings)
    cases = [case for case in load_cases(cache, manifest) if case.split in ("train", "val")]
    index, audit = [], []
    for i, case in enumerate(cases, 1):
        target = destination / f"{case.id}.npz"
        if target.is_file():
            with np.load(target, allow_pickle=False) as file:
                crop, kept, total = file["crop"].tolist(), int(file["native_kept"]), int(file["native_total"])
        else:
            crop, kept, total = prepare_case(case, raw, target, margin, minimum_side)
        index.append({"case_id": case.id, "split": case.split, "num_slices": case.slices,
                      "cache_file": target.name})
        audit.append({"case_id": case.id, "split": case.split, "x0": crop[0], "y0": crop[1],
                      "x1": crop[2], "y1": crop[3], "gt_voxels": total, "gt_kept": kept})
        if i % 20 == 0 or i == len(cases):
            print(f"E5 ROI cache: {i}/{len(cases)} cases", flush=True)
    with manifest.open(encoding="utf-8-sig", newline="") as source:
        development = [row for row in csv.DictReader(source) if row["split"] in ("train", "val")]
    write_csv(destination / "split_train_val.csv", development)
    write_csv(destination / "index.csv", index)
    write_csv(destination / "crop_audit.csv", audit)
    for split in ("train", "val"):
        rows = [row for row in audit if row["split"] == split]
        total = sum(row["gt_voxels"] for row in rows)
        retained = sum(row["gt_kept"] for row in rows)
        print(f"{split}: crop retains {retained}/{total} native GT voxels ({retained/total:.4%})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=ROOT/"outputs"/"e5"/"roi_cache")
    args = parser.parse_args()
    prepare(ROOT/"preprocessed_2d_seed42", ROOT/"split_seed42.csv", ROOT/"Train", args.destination)


if __name__ == "__main__":
    main()
