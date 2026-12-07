"""Audit raw NIfTI pairs and export patient-level lesion volumes and QC overlays."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image


NIFTI_DTYPES = {
    2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32,
    64: np.float64, 256: np.int8, 512: np.uint16, 768: np.uint32,
}


def header_info(path: Path) -> dict:
    with gzip.open(path, "rb") as stream:
        header = stream.read(352)
    if len(header) < 352:
        raise ValueError(f"Invalid NIfTI header: {path}")
    little = struct.unpack_from("<i", header, 0)[0] == 348
    endian = "<" if little else ">"
    if struct.unpack_from(endian + "i", header, 0)[0] != 348:
        raise ValueError(f"Invalid NIfTI header size: {path}")
    dims = struct.unpack_from(endian + "8h", header, 40)
    shape = tuple(int(v) for v in dims[1:4])
    datatype = struct.unpack_from(endian + "h", header, 70)[0]
    if datatype not in NIFTI_DTYPES:
        raise ValueError(f"Unsupported NIfTI datatype {datatype}: {path}")
    pixdim = struct.unpack_from(endian + "8f", header, 76)
    spacing = tuple(abs(float(x)) for x in pixdim[1:4])
    qcode = struct.unpack_from(endian + "h", header, 252)[0]
    scode = struct.unpack_from(endian + "h", header, 254)[0]
    if scode:
        values = struct.unpack_from(endian + "12f", header, 280)
        affine = np.eye(4, dtype=np.float64)
        affine[:3, :4] = np.asarray(values, dtype=np.float64).reshape(3, 4)
    elif qcode:
        b, c, d = struct.unpack_from(endian + "3f", header, 256)
        a = max(0.0, 1.0 - b * b - c * c - d * d) ** 0.5
        rotation = np.asarray([
            [a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)],
            [2*(b*c+a*d), a*a+c*c-b*b-d*d, 2*(c*d-a*b)],
            [2*(b*d-a*c), 2*(c*d+a*b), a*a+d*d-c*c-b*b],
        ], dtype=np.float64)
        qfac = -1.0 if pixdim[0] < 0 else 1.0
        affine = np.eye(4, dtype=np.float64)
        affine[:3, :3] = rotation @ np.diag([spacing[0], spacing[1], spacing[2] * qfac])
        affine[:3, 3] = struct.unpack_from(endian + "3f", header, 268)
    else:
        raise ValueError(f"No qform/sform orientation: {path}")
    return {"shape": shape, "spacing": spacing, "affine": affine,
            "endian": endian, "datatype": datatype, "header": header}


def read_nifti_array(path: Path, info: dict) -> np.ndarray:
    with gzip.open(path, "rb") as stream:
        blob = stream.read()
    offset = int(struct.unpack_from(info["endian"] + "f", info["header"], 108)[0])
    dtype = np.dtype(info["endian"] + np.dtype(NIFTI_DTYPES[info["datatype"]]).str[1:])
    count = int(np.prod(info["shape"]))
    array = np.frombuffer(blob, dtype=dtype, count=count, offset=offset).reshape(info["shape"], order="F")
    slope = struct.unpack_from(info["endian"] + "f", info["header"], 112)[0]
    intercept = struct.unpack_from(info["endian"] + "f", info["header"], 116)[0]
    if slope not in (0, 1) or intercept:
        array = array.astype(np.float32) * (slope if slope else 1.0) + intercept
    return array


def save_overlay(image: np.ndarray, mask: np.ndarray, path: Path) -> None:
    gray = np.clip(image[0].astype(np.float32), 0, 1)
    rgb = np.repeat((gray * 255).astype(np.uint8)[..., None], 3, axis=2)
    lesion = mask[0] > 0
    red = np.zeros_like(rgb)
    red[..., 0] = 255
    rgb[lesion] = (0.55 * rgb[lesion] + 0.45 * red[lesion]).astype(np.uint8)
    out = Image.fromarray(rgb, mode="RGB").resize((768, 768), Image.Resampling.NEAREST)
    out.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    qc_dir = args.output_dir / "qc_overlays"
    qc_dir.mkdir(exist_ok=True)

    with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    if len(manifest) != 199:
        raise ValueError(f"Expected 199 manifest cases, found {len(manifest)}")

    rows = []
    errors = []
    spacing_values = []
    overlay_done = set()
    for row in manifest:
        case = row["id"]
        ct_path = args.train_dir / f"{case}_ct.nii.gz"
        mask_path = args.train_dir / f"{case}_seg.nii.gz"
        if not ct_path.is_file() or not mask_path.is_file():
            errors.append({"case_id": case, "error": "missing CT or mask"})
            continue
        ct_info = header_info(ct_path)
        mask_info = header_info(mask_path)
        if ct_info["shape"] != mask_info["shape"]:
            errors.append({"case_id": case, "error": "CT/mask shape mismatch",
                           "ct_shape": ct_info["shape"], "mask_shape": mask_info["shape"]})
        if not np.allclose(ct_info["affine"], mask_info["affine"], atol=1e-4):
            errors.append({"case_id": case, "error": "CT/mask affine mismatch"})
        if not np.allclose(ct_info["spacing"], mask_info["spacing"], atol=1e-5):
            errors.append({"case_id": case, "error": "CT/mask spacing mismatch"})

        mask = read_nifti_array(mask_path, mask_info)
        labels = np.unique(mask)
        if not np.isin(labels, [0, 1]).all():
            errors.append({"case_id": case, "error": "mask is not binary", "labels": labels.tolist()})
        lesion_voxels = int(np.count_nonzero(mask))
        manifest_voxels = int(row["lesion_voxels"])
        if lesion_voxels != manifest_voxels:
            errors.append({"case_id": case, "error": "manifest lesion voxel count differs from mask",
                           "mask_voxels": lesion_voxels, "manifest_voxels": manifest_voxels})

        sx, sy, sz = ct_info["spacing"]
        voxel_volume = sx * sy * sz
        lesion_volume_mm3 = lesion_voxels * voxel_volume
        result = {
            "case_id": case,
            "split": row["split"],
            "seed": row["seed"],
            "shape_xyz": "x".join(map(str, ct_info["shape"])),
            "spacing_x_mm": sx,
            "spacing_y_mm": sy,
            "spacing_z_mm": sz,
            "lesion_voxels": lesion_voxels,
            "voxel_volume_mm3": voxel_volume,
            "lesion_volume_mm3": lesion_volume_mm3,
            "lesion_volume_ml": lesion_volume_mm3 / 1000.0,
        }
        rows.append(result)
        spacing_values.append(ct_info["spacing"])

        if row["split"] not in overlay_done:
            cache_path = args.cache_dir / f"{case}.npz"
            with np.load(cache_path, allow_pickle=False) as cache:
                images = cache["image"]
                masks = cache["mask"]
                positive_slices = np.flatnonzero(masks.reshape(len(masks), -1).any(axis=1))
                if len(positive_slices):
                    z = int(positive_slices[len(positive_slices) // 2])
                    save_overlay(images[z], masks[z], qc_dir / f"{row['split']}_{case}_z{z:03d}.png")
                    overlay_done.add(row["split"])

    with (args.output_dir / "lesion_volumes.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if spacing_values:
        spacing_array = np.asarray(spacing_values)
        spacing_summary = {axis: {"min": float(spacing_array[:, i].min()),
                                  "median": float(np.median(spacing_array[:, i])),
                                  "max": float(spacing_array[:, i].max())}
                           for i, axis in enumerate(("x_mm", "y_mm", "z_mm"))}
    else:
        spacing_summary = {}
    report = {
        "case_count": len(rows),
        "split_counts": {split: sum(row["split"] == split for row in rows)
                         for split in ("train", "val", "test")},
        "ct_mask_pairs_checked": len(rows),
        "errors": errors,
        "all_pairs_pass": not errors and len(rows) == 199,
        "spacing_summary": spacing_summary,
        "qc_overlays": sorted(path.name for path in qc_dir.glob("*.png")),
        "volume_method": "raw binary lesion voxels multiplied by original voxel spacing product; no resized cache labels used",
    }
    with (args.output_dir / "data_quality_report.json").open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps({"cases": len(rows), "split_counts": report["split_counts"],
                      "errors": len(errors), "overlays": report["qc_overlays"]}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
