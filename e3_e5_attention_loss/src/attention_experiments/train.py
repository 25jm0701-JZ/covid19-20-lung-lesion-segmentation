import argparse
import inspect
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import torch

from .cuda_step import CapturedStep
from .data import SliceBank, load_cases
from .io import (EXPERIMENTS, ROOT, config_for, load_checkpoint, read_json,
                 save_checkpoint, sha256, write_csv, write_json)
from .losses import segmentation_loss
from .metrics import ThresholdCounts
from .models import build_model


def initialize(config, run_root):
    directory = run_root / "initialization"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (config["initialization"] + ".pt")
    architecture = initialization_architecture(config)
    if not path.exists():
        torch.manual_seed(config["seed"])
        initial_model = build_model(config)
        save_checkpoint(path, {"architecture": architecture, "model": initial_model.state_dict()})
    checkpoint = load_checkpoint(path)
    if checkpoint["architecture"] != architecture:
        raise ValueError(f"Incompatible initialization at {path}")
    return path, checkpoint["model"]


def initialization_architecture(config):
    keys = (
        "attention", "channels", "seed", "in_channels", "deep_supervision",
        "architecture", "depth", "base_channels", "out_channels",
    )
    return {key: config[key] for key in keys if key in config}


def precision(device):
    return torch.cuda.amp.autocast(enabled=device.type == "cuda", dtype=torch.float16)


def model_input(image, device):
    return image.to(
        device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32,
        memory_format=torch.channels_last,
    )


@torch.inference_mode()
def validate(model, bank, config, device):
    model.eval()
    hist = ThresholdCounts(config["thresholds"], device)
    totals = torch.zeros(2, device=device)
    batch_size = config["eval_batch_size"]
    start = 0
    for image, target in bank.batches(batch_size):
        with precision(device):
            logits = model(model_input(image, device))
        totals[0] += segmentation_loss(logits, target, config["loss"]) * image.shape[0]
        logits, target = bank.validation_grid(logits, target, start)
        start += len(image)
        probability = logits.float().sigmoid()
        foreground = target.sum(dim=(1, 2, 3), dtype=torch.int32).float()
        tp = (probability * target).sum(dim=(1, 2, 3))
        mass = probability.sum(dim=(1, 2, 3)) + foreground
        soft = (2 * tp + 1) / (mass + 1)
        totals[1] += (soft * (foreground > 0)).sum()
        hist.update(probability, target)
    loss, soft_dice = totals.tolist()
    return loss / len(bank.image), soft_dice / bank.n_validation_positive, hist.scores()


def optimize(model, images, masks, config, device, optimizer, scaler):
    total_loss = torch.zeros((), device=device)
    for image, mask in zip(images, masks):
        optimizer.zero_grad(set_to_none=True)
        with precision(device):
            logits = model(model_input(image, device))
        loss = segmentation_loss(logits, mask, config["loss"])
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.detach()
    return total_loss.item() / config["steps_per_epoch"]


def optimizer_for(model, config, device, capture=False):
    options = {key: config["optimizer"][key] for key in ("lr", "weight_decay")}
    if device.type == "cuda":
        if "fused" in inspect.signature(torch.optim.AdamW).parameters:
            options["fused"] = True
            options["capturable"] = capture
        elif capture:
            raise RuntimeError("CUDA Graph training requires a PyTorch build with fused AdamW")
        else:
            options["foreach"] = True
    if capture and "min_lr" in config["optimizer"]:
        # A captured fused AdamW kernel reads the rate from this device tensor.
        options["lr"] = torch.tensor(options["lr"], device=device)
    return torch.optim.AdamW(model.parameters(), **options)


def train_experiment(config, train_bank, val_bank, run_root, provenance, device):
    folder = run_root / config["id"]
    folder.mkdir(parents=True, exist_ok=True)
    candidates = folder / "checkpoints"
    candidates.mkdir(exist_ok=True)
    initial_path, initial = initialize(config, run_root)
    config = config | provenance | {
        "initial_checkpoint": str(initial_path.relative_to(run_root)),
        "initial_sha256": sha256(initial_path),
        "n_train_slices": len(train_bank.image),
        "n_train_lesion_slices": len(train_bank.positive),
        "n_val_slices": len(val_bank.image),
        "n_val_lesion_slices": val_bank.n_validation_positive,
    }
    config_path = folder / "config.json"
    if config_path.is_file() and read_json(config_path) != config:
        raise ValueError(f"Existing configuration mismatch in {folder}; use a fresh run directory")
    write_json(config_path, config)
    if (folder / "complete.json").is_file():
        print(f"{config['id']}: already completed", flush=True)
        return

    model = build_model(config).to(device=device, memory_format=torch.channels_last)
    model.load_state_dict(initial)
    capture = config["training_backend"] == "cuda_graph"
    optimizer = optimizer_for(model, config, device, capture)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    last = folder / "last.pt"
    history, threshold_history = [], []
    best_soft, best_selected = None, None
    start_time = datetime.now(timezone.utc).isoformat()
    if last.is_file():
        checkpoint = load_checkpoint(last)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if capture and "min_lr" in config["optimizer"]:
            for group in optimizer.param_groups:
                group["lr"] = torch.as_tensor(group["lr"], device=device)
        scaler.load_state_dict(checkpoint["scaler"])
        history, threshold_history = checkpoint["history"], checkpoint["threshold_history"]
        best_soft, best_selected = checkpoint["best_soft"], checkpoint["best_selected"]
        start_time = checkpoint["start_utc"]

    max_epochs = config["max_epochs"]
    patience = config["early_stop_patience"]
    stepper = None
    print(f"{config['id']}: {device}, starting at epoch {len(history) + 1}, "
          f"{config['steps_per_epoch']} batches per epoch", flush=True)
    for epoch in range(len(history) + 1, max_epochs + 1):
        if (best_soft and epoch > config.get("min_epochs", 0)
                and epoch - 1 - best_soft["epoch"] >= patience):
            break
        start = perf_counter()
        learning_rate = config["optimizer"]["lr"]
        if "min_lr" in config["optimizer"]:
            low = config["optimizer"]["min_lr"]
            fraction = (epoch - 1) / max(1, max_epochs - 1)
            learning_rate = low + (learning_rate - low) * (1 + math.cos(math.pi * fraction)) / 2
            for group in optimizer.param_groups:
                if capture:
                    group["lr"].fill_(learning_rate)
                else:
                    group["lr"] = learning_rate
        model.train()
        if config.get("freeze_batch_norm_statistics"):
            for layer in model.modules():
                if isinstance(layer, torch.nn.BatchNorm2d):
                    layer.eval()
        images, masks = train_bank.epoch(config, epoch)
        if capture and stepper is None:
            stepper = CapturedStep(model, optimizer, scaler, config["loss"], images[0], masks[0])
        if stepper is None:
            train_loss = optimize(model, images, masks, config, device, optimizer, scaler)
        else:
            train_loss = stepper.epoch(images, masks)
        train_seconds = perf_counter() - start
        val_loss, soft, scores = validate(model, val_bank, config, device)
        if not all(torch.isfinite(torch.tensor([train_loss, val_loss, soft])).tolist()):
            raise FloatingPointError(f"{config['id']} epoch {epoch}: nonfinite loss or Dice")
        at_05 = next(score for score in scores if score["threshold"] == 0.5)
        selected = max(scores, key=lambda score: (score["dice"], score["threshold"]))
        improved_soft = best_soft is None or soft > best_soft["dice"]
        improved_binary = best_selected is None or (
            selected["dice"], selected["threshold"]
        ) > (best_selected["dice"], best_selected["threshold"])
        candidate = f"epoch_{epoch:03}.pt"
        if improved_soft or improved_binary or config.get("save_all_epochs"):
            save_checkpoint(candidates / candidate, {"epoch": epoch, "model": model.state_dict()})
        if improved_soft:
            best_soft = {"epoch": epoch, "dice": soft, "checkpoint": candidate}
        if improved_binary:
            best_selected = selected | {"epoch": epoch, "checkpoint": candidate}
        threshold_history.extend({"epoch": epoch, **score} for score in scores)
        row = {
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            "val_positive_soft_dice": soft, "val_dice_at_0_5": at_05["dice"],
            "val_grid_dice": selected["dice"], "val_grid_threshold": selected["threshold"],
            "train_seconds": train_seconds, "val_seconds": perf_counter() - start - train_seconds,
        }
        if "min_lr" in config["optimizer"]:
            row["learning_rate"] = learning_rate
        history.append(row)
        save_checkpoint(last, {
            "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "history": history, "threshold_history": threshold_history,
            "best_soft": best_soft, "best_selected": best_selected, "start_utc": start_time,
        })
        write_csv(folder / "history.csv", history)
        write_csv(folder / "validation_thresholds.csv", threshold_history)
        print(f"{config['id']} {epoch:02}/{max_epochs}: train {train_loss:.4f}, "
              f"val soft {soft:.4f}, val Dice {selected['dice']:.4f} "
              f"@ {selected['threshold']:g} ({train_seconds:.1f}s train, {row['val_seconds']:.1f}s val)",
              flush=True)

    for name, result in (("selected", best_selected), ("best_soft", best_soft)):
        temporary = folder / f"{name}.pt.tmp"
        shutil.copyfile(candidates / result["checkpoint"], temporary)
        temporary.replace(folder / f"{name}.pt")
    write_csv(folder / "history.csv", history)
    write_csv(folder / "validation_thresholds.csv", threshold_history)
    write_json(folder / "complete.json", {
        "id": config["id"], "epochs": len(history),
        "stop": "early_stopping" if len(history) < max_epochs else "max_epochs",
        "train_seconds": sum(row["train_seconds"] for row in history),
        "validation_seconds": sum(row["val_seconds"] for row in history),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "device": config["device_name"], "start_utc": start_time,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "best_soft": best_soft | {"checkpoint": "best_soft.pt"},
        "selected": best_selected | {
            "checkpoint": "selected.pt", "sha256": sha256(folder / "selected.pt"),
        },
    })


def main():
    parser = argparse.ArgumentParser(description="Train the shared Attention U-Net comparison.")
    parser.add_argument("--cache", type=Path, default=ROOT / "preprocessed_2d_seed42")
    parser.add_argument("--manifest", type=Path, default=ROOT / "split_seed42.csv")
    parser.add_argument("--run-root", type=Path, default=ROOT / "outputs" / "attention_seed42")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cuda-graph", action="store_true", help="Replay FP16 CUDA training steps")
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=EXPERIMENTS)
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.cuda_graph and device.type != "cuda":
        parser.error("--cuda-graph requires a CUDA device")
    torch.set_num_threads(4)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("This run requires a CUDA-enabled PyTorch installation")
        torch.backends.cudnn.benchmark = True
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    splits = load_cases(args.cache, args.manifest)
    train_bank = SliceBank([case for case in splits if case.split == "train"], device)
    val_bank = SliceBank([case for case in splits if case.split == "val"], device)
    provenance = {
        "manifest_sha256": sha256(args.manifest),
        "preprocess_sha256": sha256(args.cache / "preprocess_config.json"),
        "device_name": device_name,
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "training_backend": "cuda_graph" if args.cuda_graph else "eager",
    }
    dataset_revision = args.run_root.parent / "data_revision.txt"
    if dataset_revision.is_file():
        provenance["data_revision"] = dataset_revision.read_text(encoding="utf-8").strip()
    args.run_root.mkdir(parents=True, exist_ok=True)
    for experiment in args.experiments:
        train_experiment(config_for(experiment), train_bank, val_bank, args.run_root, provenance, device)


if __name__ == "__main__":
    main()
