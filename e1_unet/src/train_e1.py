"""Train E1 (U-Net + BCE + Dice) from the shared case split and NPZ cache."""
import argparse
import csv
from html import escape
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import CaseBatchStream
from unet import UNet2D


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def bce_dice_loss(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)
    intersection = (probs * target).sum(dims)
    denom = probs.sum(dims) + target.sum(dims)
    dice = ((2 * intersection + 1.0) / (denom + 1.0)).mean()
    return 0.5 * bce + 0.5 * (1.0 - dice)


def write_progress(path, payload):
    if path is None:
        return
    path = Path(path)
    payload["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(path)
    pct = max(0.0, min(100.0, float(payload.get("progress_pct", 0))))
    stage = escape(str(payload.get("stage", "Starting")))
    epoch_text = f"第 {payload.get('epoch', 0)}/{payload.get('max_epochs', 0)} 轮"
    batch_text = f"{payload.get('batch', 0)} / {payload.get('total_batches', 0)}"
    loss = payload.get("loss")
    dice = payload.get("dice_so_far", payload.get("best_val_positive_soft_dice", payload.get("best_val_dice")))
    loss_text = "—" if loss is None else f"{float(loss):.4f}"
    dice_text = "—" if dice is None else f"{float(dice):.4f}"
    dashboard = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta http-equiv="refresh" content="1">
<title>E1 U-Net 训练进度</title><style>
body{{font:16px/1.5 "Microsoft YaHei UI","Segoe UI",sans-serif;background:#f3f6fb;color:#192536;margin:0;padding:8vh 18px}}
main{{max-width:760px;margin:auto;background:white;padding:32px;border-radius:18px;box-shadow:0 12px 40px #20355218}}
h1{{font-size:26px;margin:0 0 8px}}.muted,.label{{color:#6b7788}}.status{{display:flex;justify-content:space-between;margin:28px 0 10px;font-weight:600}}
.track{{height:24px;background:#e6edf5;border-radius:999px;overflow:hidden}}.bar{{height:100%;width:{pct}%;background:linear-gradient(90deg,#2f80ed,#38b89a)}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:24px}}.card{{padding:16px;background:#f7f9fc;border-radius:12px}}.label{{font-size:13px}}.value{{margin-top:4px;font-size:20px;font-weight:650}}footer{{margin-top:24px;font-size:13px;color:#6b7788}}
</style><main><h1>E1：U-Net 病灶分割训练</h1><div class="muted">页面每秒自动刷新，训练数据和模型都保存在本机。</div>
<div class="status"><span>{stage}：{epoch_text}</span><span>{pct:.1f}%</span></div><div class="track"><div class="bar"></div></div>
<section class="grid"><div class="card"><div class="label">当前阶段批次</div><div class="value">{batch_text}</div></div>
<div class="card"><div class="label">当前平均损失</div><div class="value">{loss_text}</div></div>
<div class="card"><div class="label">阶段 Dice（验证时为正切片软 Dice）</div><div class="value">{dice_text}</div></div>
<div class="card"><div class="label">计算设备</div><div class="value">{escape(str(payload.get('device', '等待中')))}</div></div></section>
<footer>最后更新：{escape(str(payload['updated_at']))} · 训练日志与 checkpoint 在 outputs\\E1</footer></main></html>'''
    dashboard_path = path.with_name("progress_dashboard.html")
    dashboard_path.write_text(dashboard, encoding="utf-8")


def run_epoch(model, batches, device, optimizer=None, scaler=None, amp=False, threshold=0.5, augment=False,
              progress_label="", total_batches=None, progress_path=None, epoch=0, max_epochs=0, phase=""):
    training = optimizer is not None
    model.train(training)
    loss_total = 0.0
    samples = 0
    tp = fp = fn = 0
    positive_soft_dice_total = 0.0
    positive_soft_dice_count = 0
    total_batches = total_batches or 0
    report_every = max(1, total_batches // 20) if total_batches else 1
    for batch_idx, (x, y) in enumerate(batches, start=1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if augment and random.random() < 0.5:
            x = torch.flip(x, dims=(-1,))
            y = torch.flip(y, dims=(-1,))
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(amp and device.type == "cuda")):
                logits = model(x)
                loss = bce_dice_loss(logits.float(), y)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        probs = torch.sigmoid(logits.detach().float())
        positive_slices = y.sum(dim=(1, 2, 3)) > 0
        if positive_slices.any():
            intersections = (probs * y).sum(dim=(1, 2, 3))
            denominators = probs.sum(dim=(1, 2, 3)) + y.sum(dim=(1, 2, 3))
            soft_dice = (2 * intersections + 1.0) / (denominators + 1.0)
            positive_soft_dice_total += float(soft_dice[positive_slices].sum())
            positive_soft_dice_count += int(positive_slices.sum())
        n = x.shape[0]
        loss_total += float(loss.detach()) * n
        samples += n
        pred = torch.sigmoid(logits.detach().float()) >= threshold
        truth = y >= 0.5
        tp += int((pred & truth).sum())
        fp += int((pred & ~truth).sum())
        fn += int((~pred & truth).sum())
        if progress_label and (batch_idx == 1 or batch_idx % report_every == 0 or batch_idx == total_batches):
            pct = 100.0 * batch_idx / max(total_batches, 1)
            bar_width = 24
            filled = int(bar_width * batch_idx / max(total_batches, 1))
            bar = "#" * filled + "-" * (bar_width - filled)
            msg = f"{progress_label} [{bar}] {pct:5.1f}%  batch {batch_idx}/{total_batches}  loss {loss_total / max(samples, 1):.4f}"
            sys.stdout.write("\r" + msg)
            sys.stdout.flush()
            write_progress(progress_path, {
                "stage": phase,
                "epoch": epoch,
                "max_epochs": max_epochs,
                "batch": batch_idx,
                "total_batches": total_batches,
                "progress_pct": round(pct, 1),
                "loss": round(loss_total / max(samples, 1), 6),
                "dice_so_far": round(2 * tp / max(2 * tp + fp + fn, 1), 6),
                "device": str(device),
            })
            if batch_idx == total_batches:
                sys.stdout.write("\n")
    eps = 1e-8
    return {"loss": loss_total / max(samples, 1),
            "dice": 2 * tp / max(2 * tp + fp + fn, eps),
            "positive_soft_dice": positive_soft_dice_total / max(positive_soft_dice_count, 1),
            "iou": tp / max(tp + fp + fn, eps),
            "precision": tp / max(tp + fp, eps),
            "recall": tp / max(tp + fn, eps)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "e1.json"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--cache-dir", default=None,
                        help="Override cache_dir from the config (folder containing index.csv)")
    args = parser.parse_args()
    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if args.epochs is not None: cfg["max_epochs"] = args.epochs
    if args.batch_size is not None: cfg["batch_size"] = args.batch_size
    data_root = cfg_path.parents[1]
    cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else (data_root / cfg["cache_dir"]).resolve()
    out_dir = (data_root / cfg["output_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print("Device:", torch.cuda.get_device_name(0), "| VRAM GiB:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))
    else:
        print("Device: CPU (training will be much slower)")
    model = UNet2D(cfg["in_channels"], cfg["out_channels"], cfg["base_channels"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg["amp"] and device.type == "cuda"))
    train_stream = CaseBatchStream(cache_dir, "train", cfg["batch_size"], cfg["seed"])
    val_stream = CaseBatchStream(cache_dir, "val", cfg["batch_size"], cfg["seed"])
    print(f"Cases: train={len(train_stream.rows)}, val={len(val_stream.rows)} | "
          f"batches/epoch: train={train_stream.num_batches}, val={val_stream.num_batches}", flush=True)
    print(f"Model: 2D U-Net | base channels={cfg['base_channels']} | batch size={cfg['batch_size']} | "
          f"max epochs={cfg['max_epochs']} | selection=positive-slice validation soft Dice | "
          f"train positive-slice fraction={cfg.get('positive_slice_fraction', 0.5)}", flush=True)
    log_path = out_dir / "training_log.csv"
    progress_path = out_dir / "progress.json"
    write_progress(progress_path, {"stage": "Starting", "epoch": 0, "max_epochs": cfg["max_epochs"],
                                   "batch": 0, "total_batches": train_stream.num_batches,
                                   "progress_pct": 0, "device": str(device)})
    best_dice = -1.0
    stale = 0
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "train_dice", "val_loss", "val_dice", "val_positive_soft_dice", "val_iou", "val_precision", "val_recall", "seconds"])
        writer.writeheader()
        for epoch in range(1, cfg["max_epochs"] + 1):
            t0 = time.time()
            train_metrics = run_epoch(
                model, train_stream.batches(epoch, shuffle=True, positive_fraction=cfg.get("positive_slice_fraction", 0.5)), device, optimizer, scaler,
                cfg["amp"], cfg["threshold"], augment=True,
                progress_label=f"Epoch {epoch}/{cfg['max_epochs']} train",
                total_batches=train_stream.num_batches,
                progress_path=progress_path, epoch=epoch, max_epochs=cfg["max_epochs"], phase="Training",
            )
            with torch.no_grad():
                val_metrics = run_epoch(
                    model, val_stream.batches(shuffle=False), device,
                    threshold=cfg["threshold"],
                    progress_label=f"Epoch {epoch}/{cfg['max_epochs']} validation",
                    total_batches=val_stream.num_batches,
                    progress_path=progress_path, epoch=epoch, max_epochs=cfg["max_epochs"], phase="Validation",
                )
            elapsed = time.time() - t0
            row = {"epoch": epoch, "train_loss": train_metrics["loss"], "train_dice": train_metrics["dice"],
                   "val_loss": val_metrics["loss"], "val_dice": val_metrics["dice"], "val_positive_soft_dice": val_metrics["positive_soft_dice"], "val_iou": val_metrics["iou"],
                   "val_precision": val_metrics["precision"], "val_recall": val_metrics["recall"], "seconds": round(elapsed, 1)}
            writer.writerow(row); f.flush()
            print("Epoch", epoch, "| train loss", round(row["train_loss"],4), "| val loss", round(row["val_loss"],4), "| val Dice@0.5", round(row["val_dice"],4), "| val positive-slice soft Dice", round(row["val_positive_soft_dice"],4), "| seconds", row["seconds"], flush=True)
            state = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": cfg, "val_metrics": val_metrics}
            torch.save(state, out_dir / "last_checkpoint.pt")
            if val_metrics["positive_soft_dice"] > best_dice:
                best_dice = val_metrics["positive_soft_dice"]; stale = 0
                torch.save(state, out_dir / "best_val_positive_soft_dice.pt")
            else:
                stale += 1
                if stale >= cfg["early_stopping_patience"]:
                    print("Early stopping at epoch", epoch)
                    break
    write_progress(progress_path, {"stage": "Complete", "epoch": epoch, "max_epochs": cfg["max_epochs"],
                                   "batch": 1, "total_batches": 1, "progress_pct": 100,
                                   "best_val_positive_soft_dice": round(best_dice, 6), "device": str(device)})
    print("Training complete. Best validation positive-slice soft Dice:", round(best_dice, 4), "| output:", out_dir)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "e1.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        out_dir = cfg_path.parents[1] / cfg["output_dir"]
        progress_path = out_dir / "progress.json"
        try:
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            progress = {"epoch": 0, "max_epochs": cfg["max_epochs"], "batch": 0,
                        "total_batches": 0, "progress_pct": 0, "device": "unknown"}
        progress["stage"] = "Paused"
        write_progress(progress_path, progress)
        print("Training paused by user. Progress state saved; no final checkpoint is written for an unfinished epoch.")
        raise SystemExit(130)
