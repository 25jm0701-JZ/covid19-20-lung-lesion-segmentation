import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .data import load_cases
from .io import ROOT, config_for, sha256, write_csv, write_json
from .losses import foreground_counts, segmentation_loss
from .models import build_model
from .train import initialize, model_input, optimizer_for, precision


def loss_checks(device):
    probabilities = torch.tensor([0.75, 0.5, 0.25], device=device)
    target = torch.tensor([1.0, 1.0, 0.0], device=device)
    tp, fn, fp = [count.item() for count in foreground_counts(probabilities, target)]
    assert (tp, fn, fp) == (1.25, 0.75, 0.25)
    settings = ["E3", "E4-fn07", "E4-symmetric"]
    rows = []
    for name in settings:
        config = config_for(name)
        if name != "E3":
            error = config["loss"]["fn_weight"] * fn + config["loss"]["fp_weight"] * fp
            expected = (error / (tp + error + config["loss"]["smooth"])) ** 0.75
            measured = segmentation_loss(probabilities.logit(), target, config["loss"]).item()
            assert abs(measured - expected) < 1e-6
        for kind in ("lesion", "background", "perfect"):
            logits = torch.linspace(-2, 2, 2 * 16 * 16, device=device).reshape(2, 1, 16, 16)
            truth = torch.zeros_like(logits)
            if kind == "lesion":
                truth[0, 0, 5:10, 4:9] = 1
            if kind == "perfect":
                logits.fill_(-100)
            logits.requires_grad_()
            loss = segmentation_loss(logits, truth, config["loss"])
            gradient, = torch.autograd.grad(loss, logits)
            assert torch.isfinite(loss) and torch.isfinite(gradient).all()
            if kind != "perfect":
                assert (gradient[truth == 0] > 0).all()
            if kind == "lesion":
                assert (gradient[truth > 0] < 0).all()
            norm = gradient.norm().item()
            assert norm > 0 or kind == "perfect"
            rows.append({"experiment": name, "batch": kind, "loss": loss.item(),
                         "gradient_l2": norm, "finite": True})
    return rows


def overfit(cases, config, initial, device, steps):
    slices, images, masks = [], [], []
    for case in cases:
        image, mask = case.arrays()
        fractions = mask.mean(axis=(1, 2, 3))
        distances = np.where(fractions > 0.02, abs(fractions - 0.06), np.inf)
        z = int(distances.argmin())
        if not np.isfinite(distances[z]):
            continue
        images.append(image[z])
        masks.append(mask[z])
        slices.append({"case_id": case.id, "ras_z": z, "lesion_fraction": float(fractions[z])})
        if len(slices) == 4:
            break
    if len(slices) < 4:
        raise ValueError("Smoke check needs four lesion-positive training cases")
    model = build_model(config).to(device=device, memory_format=torch.channels_last)
    model.load_state_dict(initial)
    optimizer = optimizer_for(model, config, device)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    image = model_input(torch.from_numpy(np.stack(images)), device)
    target = torch.from_numpy(np.stack(masks)).to(device)
    points = []
    start = perf_counter()
    for step in range(steps + 1):
        if step % 20 == 0 or step == steps:
            model.eval()
            with torch.inference_mode(), precision(device):
                logits = model(image)
            predicted = logits > 0
            dims = (1, 2, 3)
            tp = (predicted & target.bool()).sum(dim=dims)
            dice = (2 * tp / (predicted.sum(dim=dims) + target.sum(dim=dims))).tolist()
            point = {"step": step, "mean_dice": float(np.mean(dice)),
                     "loss": segmentation_loss(logits, target, config["loss"]).item()}
            points.append(point)
            print(f"Overfit {step:03}: mean hard Dice {point['mean_dice']:.4f}", flush=True)
            if point["mean_dice"] >= 0.93 or step == steps:
                break
        model.train()
        offset = 2 * (step % 2)
        optimizer.zero_grad(set_to_none=True)
        with precision(device):
            logits = model(image[offset:offset + 2])
        loss = segmentation_loss(logits, target[offset:offset + 2], config["loss"])
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    return slices, points, dice, perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description="Check attention and loss before training")
    parser.add_argument("--cache", type=Path, default=ROOT / "preprocessed_2d_seed42")
    parser.add_argument("--manifest", type=Path, default=ROOT / "split_seed42.csv")
    parser.add_argument("--run-root", type=Path, default=ROOT / "outputs" / "attention_seed42")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=400)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    checks = args.run_root / "checks"
    checks.mkdir(parents=True, exist_ok=True)
    config = config_for("E3")
    initial_path, initial = initialize(config, args.run_root)
    with torch.inference_mode(), precision(device):
        model = build_model(config).eval().to(device=device, memory_format=torch.channels_last)
        model.load_state_dict(initial)
        dimensions = tuple(model(torch.zeros(2, 1, 256, 256, device=device)).shape)
        assert dimensions == (2, 1, 256, 256)
    losses = loss_checks(device)
    write_csv(checks / "loss_gradient_checks.csv", losses)
    cases = [case for case in load_cases(args.cache, args.manifest) if case.split == "train"]
    slices, points, dice, elapsed = overfit(cases, config, initial, device, args.steps)
    write_csv(checks / "small_sample_curve.csv", points)
    write_json(checks / "preflight.json", {
        "output_shape": dimensions, "initial_sha256": sha256(initial_path),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "count_check": {"tp": 1.25, "fn": 0.75, "fp": 0.25, "power": 0.75},
        "slices": slices, "initial_mean_hard_dice": points[0]["mean_dice"],
        "final_mean_hard_dice": points[-1]["mean_dice"], "final_slice_dice": dice,
        "steps": points[-1]["step"], "seconds": elapsed,
        "pass": points[-1]["mean_dice"] >= 0.90,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
    })
    if points[-1]["mean_dice"] < 0.90:
        raise SystemExit("Four-slice overfit check did not reach mean Dice 0.90")


if __name__ == "__main__":
    main()
