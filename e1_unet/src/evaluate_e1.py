"""One-time held-out test evaluation for the trained E1 checkpoint."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from unet import UNet2D


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "e1.json"))
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--cache-dir", default=None,
                   help="Override cache_dir from the config (folder containing index.csv)")
    args = p.parse_args()
    cfg_path = Path(args.config).resolve(); cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    root = cfg_path.parents[1]
    cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else (root / cfg["cache_dir"]).resolve()
    out_dir = (root / cfg["output_dir"]).resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    calibration_path = out_dir / "validation_threshold_sweep.json"
    calibration = json.loads(calibration_path.read_text(encoding="utf-8")) if calibration_path.exists() else {}
    selected = calibration.get("best_validation_choice", {})
    ckpt_path = Path(args.checkpoint).resolve() if args.checkpoint else out_dir / selected.get("checkpoint", "best_val_dice.pt")
    threshold = args.threshold if args.threshold is not None else selected.get("threshold", cfg["threshold"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet2D(cfg["in_channels"], cfg["out_channels"], cfg["base_channels"]).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"]); model.eval()
    with (cache_dir / "index.csv").open(encoding="utf-8-sig", newline="") as f:
        cases = [r for r in csv.DictReader(f) if r["split"] == "test"]
    rows=[]; total_tp=total_fp=total_fn=0; total_slices=0; infer_seconds=0.0
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for row in cases:
            with np.load(cache_dir / row["cache_file"]) as data:
                images=data["image"]; masks=data["mask"]
                tp=fp=fn=0; n=images.shape[0]
                for start in range(0,n,cfg["batch_size"]):
                    x=torch.from_numpy(np.asarray(images[start:start+cfg["batch_size"]],dtype=np.float32)).to(device)
                    y=np.asarray(masks[start:start+cfg["batch_size"]])>=1
                    if device.type=="cuda": torch.cuda.synchronize()
                    t0=time.perf_counter()
                    with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=(cfg["amp"] and device.type=="cuda")):
                        logits=model(x)
                    if device.type=="cuda": torch.cuda.synchronize()
                    infer_seconds+=time.perf_counter()-t0
                    pred=(torch.sigmoid(logits.float()).cpu().numpy()>=threshold)
                    tp+=int(np.count_nonzero(pred & y)); fp+=int(np.count_nonzero(pred & ~y)); fn+=int(np.count_nonzero(~pred & y))
                eps=1e-8
                result={"case_id":row["case_id"],"num_slices":n,
                        "dice":2*tp/max(2*tp+fp+fn,eps),"iou":tp/max(tp+fp+fn,eps),
                        "precision":tp/max(tp+fp,eps),"recall":tp/max(tp+fn,eps)}
                rows.append(result); total_tp+=tp; total_fp+=fp; total_fn+=fn; total_slices+=n
    with (out_dir/"test_per_case.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    eps=1e-8
    summary={"cases":len(rows),"slices":total_slices,"dice":2*total_tp/max(2*total_tp+total_fp+total_fn,eps),
             "iou":total_tp/max(total_tp+total_fp+total_fn,eps),"precision":total_tp/max(total_tp+total_fp,eps),
             "recall":total_tp/max(total_tp+total_fn,eps),"parameters":sum(p.numel() for p in model.parameters()),
             "inference_seconds_per_slice":infer_seconds/max(total_slices,1),"device":str(device),
             "peak_cuda_memory_mb":torch.cuda.max_memory_allocated(device)/1024**2 if device.type=="cuda" else None,
             "checkpoint":str(ckpt_path),"threshold":threshold}
    (out_dir/"test_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__": main()
