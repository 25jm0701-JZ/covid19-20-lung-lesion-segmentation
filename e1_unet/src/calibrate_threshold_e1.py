"""Compare checkpoint/threshold choices on validation cases only."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from unet import UNet2D


def evaluate_checkpoint(model, cache_dir, batch_size, amp, device, thresholds):
    with (cache_dir / "index.csv").open(encoding="utf-8-sig", newline="") as f:
        cases = [r for r in csv.DictReader(f) if r["split"] == "val"]
    totals = {t: [0, 0, 0] for t in thresholds}  # tp, fp, fn
    with torch.inference_mode():
        for row in cases:
            with np.load(cache_dir / row["cache_file"], allow_pickle=False) as data:
                images, masks = data["image"], data["mask"]
                for start in range(0, len(images), batch_size):
                    end = start + batch_size
                    x = torch.from_numpy(np.asarray(images[start:end], dtype=np.float32)).to(device)
                    y = np.asarray(masks[start:end]) >= 1
                    with torch.autocast(device_type="cuda", dtype=torch.float16,
                                        enabled=(amp and device.type == "cuda")):
                        logits = model(x)
                    probs = torch.sigmoid(logits.float()).cpu().numpy()
                    for t in thresholds:
                        pred = probs >= t
                        totals[t][0] += int(np.count_nonzero(pred & y))
                        totals[t][1] += int(np.count_nonzero(pred & ~y))
                        totals[t][2] += int(np.count_nonzero(~pred & y))
    results = []
    for t in thresholds:
        tp, fp, fn = totals[t]
        results.append({"threshold": t, "dice": 2 * tp / max(2 * tp + fp + fn, 1),
                        "iou": tp / max(tp + fp + fn, 1),
                        "precision": tp / max(tp + fp, 1),
                        "recall": tp / max(tp + fn, 1),
                        "tp": tp, "fp": fp, "fn": fn})
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "e1.json"))
    p.add_argument("--cache-dir", default=None,
                   help="Override cache_dir from the config (folder containing index.csv)")
    args = p.parse_args()
    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    root = cfg_path.parents[1]
    cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else (root / cfg["cache_dir"]).resolve()
    out_dir = (root / cfg["output_dir"]).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    thresholds = [0.000001, 0.0000025, 0.000005, 0.00001, 0.000025,
                  0.00005, 0.000075, 0.0001, 0.00015, 0.0002,
                  0.0003, 0.0005, 0.00075, 0.001, 0.002, 0.005,
                  0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
    all_rows = []
    for name in ("best_val_positive_soft_dice.pt", "best_val_dice.pt", "last_checkpoint.pt"):
        path = out_dir / name
        if not path.exists():
            continue
        model = UNet2D(cfg["in_channels"], cfg["out_channels"], cfg["base_channels"]).to(device)
        state = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        model.eval()
        for row in evaluate_checkpoint(model, cache_dir, cfg["batch_size"], cfg["amp"], device, thresholds):
            all_rows.append({"checkpoint": name, "epoch": state["epoch"], **row})
        del model, state
        if device.type == "cuda":
            torch.cuda.empty_cache()

    csv_path = out_dir / "validation_threshold_sweep.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)
    best = max(all_rows, key=lambda r: (r["dice"], r["precision"], -r["threshold"]))
    summary = {"validation_cases": 30, "device": str(device), "best_validation_choice": best,
               "results_file": str(csv_path)}
    (out_dir / "validation_threshold_sweep.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
