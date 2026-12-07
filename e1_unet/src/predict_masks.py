"""Export per-case E1 predictions for qualitative E1/E2 comparison figures.

Reads the shared preprocessed 2D cache (one NPZ per case), runs the trained E1
checkpoint over a split, and writes one binary mask PNG per slice (plus an
optional probability PNG) in a layout that is trivial to feed into a figure
script.

Example
-------
python src/predict_masks.py ^
    --checkpoint results/E1_balanced_softdice/last_checkpoint.pt ^
    --cache-dir "..\\<shared-data-package>\\preprocessed_2d_seed42" ^
    --split val --threshold 0.0005 --out-dir preds_e1

Output layout
-------------
<out-dir>/<split>/<case_id>/<slice_index:04d>.png       binary mask, 0 or 255
<out-dir>/<split>/<case_id>/<slice_index:04d>_prob.png  optional, 0..255
<out-dir>/<split>/pred_index.csv                        case_id,slice_index,file,predicted_pixels
<out-dir>/<split>/run_summary.json                      checkpoint, epoch, threshold, split, counts

The slice index is the index inside the case NPZ (0-based, same order as the
cache); it is not the original DICOM/NIfTI slice number. Mask geometry is the
shared 256x256 cache geometry, so predictions line up pixel-for-pixel with the
cached CT slices and ground-truth masks.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from unet import UNet2D


def load_model(checkpoint_path, device):
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = state.get("config", {}) or {}
    model = UNet2D(
        in_channels=int(cfg.get("in_channels", 1)),
        out_channels=int(cfg.get("out_channels", 1)),
        base_channels=int(cfg.get("base_channels", 16)),
    ).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, state


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="Path to an E1 .pt checkpoint")
    p.add_argument("--cache-dir", required=True, help="Path to preprocessed_2d_seed42 (contains index.csv)")
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--threshold", type=float, default=0.0005,
                   help="Probability threshold. E1 official value is 0.0005 (validation-selected).")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--save", default="mask", choices=["mask", "prob", "both"])
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--limit", type=int, default=None, help="Only export the first N cases (debugging)")
    p.add_argument("--case", default=None, help="Only export one case id")
    args = p.parse_args()

    cache_dir = Path(args.cache_dir).resolve()
    out_root = Path(args.out_dir).resolve() / args.split
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, state = load_model(Path(args.checkpoint).resolve(), device)
    epoch = state.get("epoch")

    with (cache_dir / "index.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == args.split]
    if args.case:
        rows = [r for r in rows if r["case_id"] == args.case]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit(f"No cases for split={args.split!r} in {cache_dir / 'index.csv'}")

    index_rows = []
    started = time.perf_counter()
    total_slices = 0
    npix = 0
    with torch.inference_mode():
        for row in rows:
            case_dir = out_root / row["case_id"]
            case_dir.mkdir(parents=True, exist_ok=True)
            with np.load(cache_dir / row["cache_file"], allow_pickle=False) as data:
                images = data["image"]
                for start in range(0, len(images), args.batch_size):
                    stop = start + args.batch_size
                    x = torch.from_numpy(np.asarray(images[start:stop], dtype=np.float32)).to(device)
                    with torch.autocast(device_type="cuda", dtype=torch.float16,
                                        enabled=device.type == "cuda"):
                        logits = model(x)
                    probs = torch.sigmoid(logits.float()).cpu().numpy()[:, 0]
                    preds = probs >= args.threshold
                    for offset in range(preds.shape[0]):
                        slice_index = start + offset
                        pred = preds[offset]
                        stem = case_dir / f"{slice_index:04d}"
                        mask_path = stem.with_suffix(".png")
                        if args.save in ("mask", "both"):
                            Image.fromarray(pred.astype(np.uint8) * 255).save(mask_path)
                        if args.save in ("prob", "both"):
                            Image.fromarray(np.rint(probs[offset] * 255).clip(0, 255).astype(np.uint8)).save(
                                case_dir / f"{slice_index:04d}_prob.png"
                            )
                        index_rows.append({
                            "case_id": row["case_id"],
                            "slice_index": slice_index,
                            "file": str(mask_path.relative_to(out_root)).replace("\\", "/"),
                            "predicted_pixels": int(pred.sum()),
                        })
                        npix += int(pred.sum())
                    total_slices += int(preds.shape[0])

    with (out_root / "pred_index.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["case_id", "slice_index", "file", "predicted_pixels"])
        writer.writeheader()
        writer.writerows(index_rows)

    seconds = time.perf_counter() - started
    summary = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "epoch": epoch,
        "threshold": args.threshold,
        "split": args.split,
        "cases": len(rows),
        "slices": total_slices,
        "saved": args.save,
        "predicted_pixels_total": npix,
        "seconds": round(seconds, 1),
        "seconds_per_slice": round(seconds / max(total_slices, 1), 5),
        "device": str(device),
        "note": "Binary masks are probabilities thresholded at the given threshold; "
                "no post-processing (no connected components, no size filtering).",
    }
    (out_root / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
