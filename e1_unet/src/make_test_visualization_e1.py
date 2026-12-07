"""Save one fixed, representative test-slice comparison for inspection."""
import csv
import json
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from unet import UNet2D


def tint(gray, mask, color, alpha=0.65):
    base = np.repeat(gray[:, :, None], 3, axis=2).astype(np.float32)
    color = np.asarray(color, dtype=np.float32)
    base[mask] = base[mask] * (1 - alpha) + color * alpha
    return np.clip(base, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "e1.json"))
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    root = config_path.parents[1]
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    out_dir = (root / cfg["output_dir"]).resolve()
    cache_dir = (root / cfg["cache_dir"]).resolve()
    selection = json.loads((out_dir / "validation_threshold_sweep.json").read_text(encoding="utf-8"))
    chosen = selection["best_validation_choice"]
    threshold = float(chosen["threshold"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet2D(cfg["in_channels"], cfg["out_channels"], cfg["base_channels"]).to(device)
    state = torch.load(out_dir / chosen["checkpoint"], map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()

    with (cache_dir / "index.csv").open(encoding="utf-8-sig", newline="") as f:
        cases = [r for r in csv.DictReader(f) if r["split"] == "test"]
    selected = None
    for row in cases:
        with np.load(cache_dir / row["cache_file"], allow_pickle=False) as data:
            masks = data["mask"]
            areas = masks.reshape(len(masks), -1).sum(axis=1)
            if areas.max() > 0:
                selected = (row, int(np.argmax(areas)))
                break
    if selected is None:
        raise RuntimeError("No positive lesion slice found in test split")

    row, slice_index = selected
    with np.load(cache_dir / row["cache_file"], allow_pickle=False) as data:
        image = np.asarray(data["image"][slice_index, 0], dtype=np.float32)
        truth = data["mask"][slice_index, 0] >= 1
    x = torch.from_numpy(image[None, None]).to(device)
    with torch.inference_mode():
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=(cfg["amp"] and device.type == "cuda")):
            logits = model(x)
        probs = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
    pred = probs >= threshold

    gray = np.clip(image * 255, 0, 255).astype(np.uint8)
    panels = [
        ("CT", np.repeat(gray[:, :, None], 3, axis=2)),
        ("Ground truth mask", tint(gray, truth, (0, 220, 90))),
        (f"U-Net prediction (t={threshold:g})", tint(gray, pred, (255, 60, 50))),
    ]
    combined = np.repeat(gray[:, :, None], 3, axis=2).astype(np.float32)
    only_truth, only_pred, overlap = truth & ~pred, pred & ~truth, truth & pred
    combined[only_truth] = combined[only_truth] * 0.35 + np.array([0, 220, 90]) * 0.65
    combined[only_pred] = combined[only_pred] * 0.35 + np.array([255, 60, 50]) * 0.65
    combined[overlap] = combined[overlap] * 0.35 + np.array([255, 220, 0]) * 0.65
    panels.append(("Overlay: green=label, red=prediction, yellow=overlap", np.clip(combined, 0, 255).astype(np.uint8)))

    scale, label_h = 2, 42
    tile_w = tile_h = 256 * scale
    canvas = Image.new("RGB", (tile_w * 2, (tile_h + label_h) * 2), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (title, array) in enumerate(panels):
        x0, y0 = (i % 2) * tile_w, (i // 2) * (tile_h + label_h)
        draw.text((x0 + 8, y0 + 8), title, fill=(20, 30, 45))
        panel = Image.fromarray(array).resize((tile_w, tile_h), Image.Resampling.NEAREST)
        canvas.paste(panel, (x0, y0 + label_h))
    image_path = out_dir / "test_slice_visualization.png"
    canvas.save(image_path)
    summary = {"case_id": row["case_id"], "slice_index": slice_index, "threshold": threshold,
               "label_pixels": int(truth.sum()), "predicted_pixels": int(pred.sum()),
               "checkpoint": chosen["checkpoint"], "image": str(image_path)}
    (out_dir / "test_slice_visualization.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
