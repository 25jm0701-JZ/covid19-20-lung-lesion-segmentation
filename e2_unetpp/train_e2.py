"""Train and evaluate E2 (UNet++ + BCE/Dice) on the shared NPZ cache."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

from models.unetpp import UNetPlusPlus, count_parameters


SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CaseSliceDataset(Dataset):
    """Load one split into CPU memory once; each NPZ remains case-level on disk."""

    def __init__(self, data_dir: Path, split: str, augment: bool = False) -> None:
        self.data_dir = data_dir
        self.split = split
        self.augment = augment
        self.images: dict[str, np.ndarray] = {}
        self.masks: dict[str, np.ndarray] = {}
        self.case_ids: list[str] = []
        self.samples: list[tuple[str, int]] = []
        self.positive: list[int] = []
        self.negative: list[int] = []

        with (data_dir / "index.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = [row for row in csv.DictReader(stream) if row["split"] == split]
        if not rows:
            raise ValueError(f"No cases found for split={split!r} in {data_dir / 'index.csv'}")

        for row in rows:
            case = row["case_id"]
            with np.load(data_dir / row["cache_file"], allow_pickle=False) as cache:
                images = np.asarray(cache["image"], dtype=np.float16)
                masks = np.asarray(cache["mask"], dtype=np.uint8)
            if images.ndim != 4 or images.shape[1:] != (1, 256, 256):
                raise ValueError(f"Unexpected image shape for {case}: {images.shape}")
            if masks.shape != images.shape:
                raise ValueError(f"Image/mask cache shape mismatch for {case}: {images.shape} vs {masks.shape}")
            if not np.isin(np.unique(masks), [0, 1]).all():
                raise ValueError(f"Non-binary mask cache for {case}")
            self.images[case] = images
            self.masks[case] = masks
            self.case_ids.append(case)
            for z in range(len(images)):
                sample_idx = len(self.samples)
                self.samples.append((case, z))
                if masks[z].any():
                    self.positive.append(sample_idx)
                else:
                    self.negative.append(sample_idx)

        print(f"Loaded {split}: {len(rows)} cases, {len(self.samples)} slices "
              f"({len(self.positive)} positive, {len(self.negative)} other)", flush=True)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        case, z = self.samples[index]
        image = torch.from_numpy(self.images[case][z].astype(np.float32))
        mask = torch.from_numpy(self.masks[case][z].astype(np.float32))
        if self.augment and random.random() < 0.5:
            image = torch.flip(image, dims=(-1,))
            mask = torch.flip(mask, dims=(-1,))
        return image, mask


class BalancedBatchSampler(Sampler[list[int]]):
    """Draw equal positive/other slices in each batch, repeating positives as needed."""

    def __init__(self, dataset: CaseSliceDataset, batch_size: int, seed: int) -> None:
        if batch_size < 2 or batch_size % 2:
            raise ValueError("batch_size must be an even integer >= 2")
        if not dataset.positive or not dataset.negative:
            raise ValueError("Balanced sampling requires both positive and other training slices")
        self.positive = dataset.positive
        self.negative = dataset.negative
        self.per_class = batch_size // 2
        self.steps = math.ceil(max(len(self.positive), len(self.negative)) / self.per_class)
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return self.steps

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    @staticmethod
    def _draw(pool: list[int], count: int, rng: np.random.Generator) -> list[int]:
        if len(pool) >= count:
            return rng.permutation(pool)[:count].tolist()
        return rng.choice(pool, size=count, replace=True).tolist()

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        count = self.steps * self.per_class
        positives = self._draw(self.positive, count, rng)
        negatives = self._draw(self.negative, count, rng)
        for start in range(0, count, self.per_class):
            batch = positives[start:start + self.per_class] + negatives[start:start + self.per_class]
            rng.shuffle(batch)
            yield batch


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probability = torch.sigmoid(logits.float())
    target = target.float()
    dims = (1, 2, 3)
    intersection = (probability * target).sum(dim=dims)
    denominator = probability.sum(dim=dims) + target.sum(dim=dims)
    return (1.0 - (2.0 * intersection + eps) / (denominator + eps)).mean()


def criterion(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    bce = nn.functional.binary_cross_entropy_with_logits(logits.float(), target.float())
    return 0.5 * bce + 0.5 * soft_dice_loss(logits, target)


@torch.inference_mode()
def validate_epoch(model: nn.Module, loader: DataLoader, device: torch.device,
                   amp: bool) -> tuple[float, float, dict[str, int]]:
    model.eval()
    losses: list[float] = []
    positive_soft_dice: list[float] = []
    counts = {"tp": 0, "fp": 0, "fn": 0}
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(images)
            loss = criterion(logits, masks)
        losses.append(float(loss.item()))
        probability = torch.sigmoid(logits.float())
        target = masks > 0.5
        pred = probability >= 0.5
        counts["tp"] += int((pred & target).sum().item())
        counts["fp"] += int((pred & ~target).sum().item())
        counts["fn"] += int((~pred & target).sum().item())
        target_float = masks.float()
        target_sum = target_float.sum(dim=(1, 2, 3))
        positive = target_sum > 0
        if positive.any():
            intersection = (probability * target_float).sum(dim=(1, 2, 3))[positive]
            probability_sum = probability.sum(dim=(1, 2, 3))[positive]
            denom = probability_sum + target_sum[positive]
            positive_soft_dice.extend(((2 * intersection + 1e-6) / (denom + 1e-6)).cpu().tolist())
    return (float(np.mean(losses)), float(np.mean(positive_soft_dice)), counts)


def metric_values(tp: int, fp: int, fn: int) -> dict[str, float]:
    return {
        "dice": (2 * tp) / max(2 * tp + fp + fn, 1),
        "iou": tp / max(tp + fp + fn, 1),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
    }


@torch.inference_mode()
def search_thresholds(model: nn.Module, loader: DataLoader, device: torch.device,
                      amp: bool, thresholds: np.ndarray) -> list[dict[str, float]]:
    model.eval()
    threshold_tensor = torch.as_tensor(thresholds, device=device, dtype=torch.float32)[:, None]
    tp = torch.zeros(len(thresholds), device=device, dtype=torch.int64)
    fp = torch.zeros_like(tp)
    fn = torch.zeros_like(tp)
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            probability = torch.sigmoid(model(images).float()).flatten()
        target = masks.flatten() > 0.5
        predicted = probability[None, :] >= threshold_tensor
        target_row = target[None, :]
        tp += (predicted & target_row).sum(dim=1)
        fp += (predicted & ~target_row).sum(dim=1)
        fn += (~predicted & target_row).sum(dim=1)
    results = []
    for i, threshold in enumerate(thresholds):
        values = metric_values(int(tp[i].item()), int(fp[i].item()), int(fn[i].item()))
        results.append({"threshold": float(threshold), **values})
    return results


@torch.inference_mode()
def evaluate_test(model: nn.Module, dataset: CaseSliceDataset, data_dir: Path,
                  out_dir: Path, device: torch.device, amp: bool,
                  threshold: float) -> tuple[list[dict[str, float]], dict[str, float]]:
    model.eval()
    prediction_dir = out_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, float]] = []
    global_counts = {"tp": 0, "fp": 0, "fn": 0}
    infer_seconds = 0.0
    slice_count = 0

    for case in dataset.case_ids:
        images = dataset.images[case]
        masks = dataset.masks[case]
        preds: list[np.ndarray] = []
        case_counts = {"tp": 0, "fp": 0, "fn": 0}
        for start in range(0, len(images), 2):
            stop = min(start + 2, len(images))
            batch = torch.from_numpy(images[start:stop].astype(np.float32)).to(device)
            target = masks[start:stop] > 0
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            begin = time.perf_counter()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                probability = torch.sigmoid(model(batch).float())
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            infer_seconds += time.perf_counter() - begin
            slice_count += stop - start
            pred = (probability >= threshold).cpu().numpy().astype(np.uint8)
            preds.extend(list(pred))
            target_np = target.astype(bool)
            pred_np = pred.astype(bool)
            case_counts["tp"] += int(np.logical_and(pred_np, target_np).sum())
            case_counts["fp"] += int(np.logical_and(pred_np, ~target_np).sum())
            case_counts["fn"] += int(np.logical_and(~pred_np, target_np).sum())

        global_counts = {key: global_counts[key] + case_counts[key] for key in global_counts}
        values = metric_values(**case_counts)
        values.update({"case_id": case, "slices": len(images), **case_counts})
        rows.append(values)
        np.savez_compressed(prediction_dir / f"{case}.npz",
                            prediction=np.asarray(preds, dtype=np.uint8),
                            target=masks.astype(np.uint8))

    macro = {key: float(np.mean([row[key] for row in rows]))
             for key in ("dice", "iou", "precision", "recall")}
    pooled = metric_values(**global_counts)
    summary = {
        "threshold": float(threshold),
        "macro_case_metrics": macro,
        "pooled_voxel_metrics": pooled,
        "counts": global_counts,
        "inference_seconds": infer_seconds,
        "inference_seconds_per_slice": infer_seconds / max(slice_count, 1),
        "slices_per_second": slice_count / max(infer_seconds, 1e-12),
        "device": str(device),
    }
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="preprocessed_2d_seed42 directory containing index.csv and case NPZs")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/e2_unetpp"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--cpu", action="store_true", help="force CPU even when CUDA is available")
    parser.add_argument("--resume", action="store_true",
                        help="resume model and optimizer from output-dir/last_training.pt")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    amp = device.type == "cuda"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.output_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    train_data = CaseSliceDataset(args.data_dir, "train", augment=True)
    val_data = CaseSliceDataset(args.data_dir, "val", augment=False)
    train_sampler = BalancedBatchSampler(train_data, args.batch_size, args.seed)
    train_loader = DataLoader(train_data, batch_sampler=train_sampler, num_workers=0,
                              pin_memory=amp)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=amp)

    model_config = {"in_channels": 1, "out_channels": 1,
                    "base_channels": args.base_channels, "depth": args.depth,
                    "deep_supervision": False}
    model = UNetPlusPlus(**{k: v for k, v in model_config.items() if k != "deep_supervision"}).to(device)
    params = count_parameters(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    print(f"Device={device}; AMP={amp}; train_steps/epoch={len(train_sampler)}; "
          f"learnable_parameters={params:,}", flush=True)

    history: list[dict[str, float]] = []
    best_soft = -1.0
    stale_epochs = 0
    start_epoch = 1
    if args.resume:
        last_path = args.output_dir / "last_training.pt"
        if not last_path.exists():
            raise FileNotFoundError(f"Cannot resume; checkpoint not found: {last_path}")
        state = torch.load(last_path, map_location=device, weights_only=False)
        if state["model_config"] != model_config:
            raise ValueError(f"Resume model config mismatch: {state['model_config']} vs {model_config}")
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        history = list(state.get("history", []))
        start_epoch = int(state["epoch"]) + 1
        scores = [float(row["val_positive_slice_soft_dice"]) for row in history]
        best_soft = max(scores, default=-1.0)
        for score in reversed(scores):
            if score >= best_soft:
                break
            stale_epochs += 1
        print(f"Resuming at epoch {start_epoch}; prior epochs={len(history)}; "
              f"best validation positive-slice soft Dice={best_soft:.5f}", flush=True)
    started = time.perf_counter()
    for epoch in range(start_epoch, args.epochs + 1):
        train_sampler.set_epoch(epoch)
        model.train()
        train_losses: list[float] = []
        epoch_start = time.perf_counter()
        for images, masks in train_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(images)
                loss = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.detach().item()))

        val_loss, val_soft, val_counts = validate_epoch(model, val_loader, device, amp)
        epoch_path = ckpt_dir / f"epoch_{epoch:03d}.pt"
        torch.save({"model_state": model.state_dict(), "model_config": model_config,
                    "epoch": epoch, "learnable_parameters": params,
                    "validation_positive_slice_soft_dice": val_soft}, epoch_path)
        record = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": val_loss,
            "val_positive_slice_soft_dice": val_soft,
            "val_dice_at_0_5": metric_values(**val_counts)["dice"],
            "seconds": time.perf_counter() - epoch_start,
            "checkpoint": str(epoch_path.name),
        }
        history.append(record)
        with (args.output_dir / "history.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        torch.save({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "model_config": model_config, "epoch": epoch, "history": history,
                    "learnable_parameters": params}, args.output_dir / "last_training.pt")
        print(f"Epoch {epoch:03d}/{args.epochs}: train_loss={record['train_loss']:.5f} "
              f"val_loss={val_loss:.5f} val_positive_soft_dice={val_soft:.5f} "
              f"time={record['seconds']:.1f}s", flush=True)

        if val_soft > best_soft:
            best_soft = val_soft
            stale_epochs = 0
            torch.save({"model_state": model.state_dict(), "model_config": model_config,
                        "epoch": epoch, "learnable_parameters": params,
                        "validation_positive_slice_soft_dice": val_soft},
                       args.output_dir / "best_positive_soft_dice.pt")
        else:
            stale_epochs += 1
        if stale_epochs >= args.patience:
            print(f"Early stopping after {epoch} epochs (patience={args.patience}).", flush=True)
            break

    elapsed = time.perf_counter() - started
    thresholds = np.unique(np.concatenate((np.geomspace(1e-5, 1e-2, 40),
                                           np.linspace(0.01, 0.99, 99),
                                           np.array([0.0005, 0.5]))))
    threshold_rows: list[dict[str, float]] = []
    candidate_paths = sorted(ckpt_dir.glob("epoch_*.pt"))
    for checkpoint_path in candidate_paths:
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state"])
        result = search_thresholds(model, val_loader, device, amp, thresholds)
        for row in result:
            threshold_rows.append({"epoch": int(state["epoch"]), **row})
        best_for_epoch = max(result, key=lambda row: row["dice"])
        print(f"Tuned epoch {state['epoch']}: val_dice={best_for_epoch['dice']:.5f} "
              f"threshold={best_for_epoch['threshold']:.5g}", flush=True)

    with (args.output_dir / "validation_threshold_search.csv").open(
            "w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", "threshold", "dice", "iou", "precision", "recall"])
        writer.writeheader()
        writer.writerows(threshold_rows)
    best_selection = max(threshold_rows, key=lambda row: row["dice"])
    selected_epoch = int(best_selection["epoch"])
    selected_threshold = float(best_selection["threshold"])
    selected_path = ckpt_dir / f"epoch_{selected_epoch:03d}.pt"
    selected = torch.load(selected_path, map_location=device, weights_only=False)
    model.load_state_dict(selected["model_state"])
    torch.save({**selected, "selected_threshold": selected_threshold,
                "selection_metric": "pooled validation Dice across threshold grid"},
               args.output_dir / "best_validation_dice.pt")
    with (args.output_dir / "selection.json").open("w", encoding="utf-8") as stream:
        json.dump({"selected_epoch": selected_epoch, "selected_threshold": selected_threshold,
                   "validation_metrics": best_selection,
                   "checkpoint_by_positive_slice_soft_dice": "best_positive_soft_dice.pt",
                   "checkpoint_selected_after_threshold_search": "best_validation_dice.pt",
                   "selection_rule": "maximize pooled validation Dice over saved epochs and thresholds",
                   "threshold_candidates": thresholds.tolist()}, stream, indent=2)

    del train_loader, train_data, val_loader, val_data
    test_data = CaseSliceDataset(args.data_dir, "test", augment=False)
    per_case, test_summary = evaluate_test(model, test_data, args.data_dir,
                                           args.output_dir, device, amp, selected_threshold)
    with (args.output_dir / "test_per_case.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_case[0]))
        writer.writeheader()
        writer.writerows(per_case)
    report = {
        "experiment": "E2",
        "model": "UNet++",
        "loss": "0.5 * BCEWithLogits + 0.5 * Soft Dice",
        "optimizer": "AdamW",
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "max_epochs": args.epochs,
        "epochs_completed": len(history),
        "early_stopping_patience": args.patience,
        "augmentation": "random horizontal flip on train split only",
        "balanced_sampler": "half lesion-positive and half other slices per training batch",
        "seed": args.seed,
        "model_config": model_config,
        "learnable_parameters": params,
        "training_device": str(device),
        "amp_fp16": amp,
        "training_and_validation_seconds": elapsed,
        "selected_epoch": selected_epoch,
        "selected_threshold": selected_threshold,
        "test": test_summary,
        "test_case_count": len(per_case),
        "test_slice_count": sum(int(row["slices"]) for row in per_case),
    }
    with (args.output_dir / "experiment_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(f"E2 complete: selected epoch={selected_epoch}, threshold={selected_threshold:.5g}, "
          f"test macro Dice={test_summary['macro_case_metrics']['dice']:.4f}, "
          f"pooled Dice={test_summary['pooled_voxel_metrics']['dice']:.4f}", flush=True)


if __name__ == "__main__":
    main()
