"""Plot matched validation cases for the frozen E5 candidates."""

import numpy as np

from .figures import FN, FP, MUTED, TP, rgb_mask, save, style
from .io import ROOT, write_csv, write_json
from .metrics import binary_scores
from .native import read_pair, voxel_volume_mm3

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def compare_small_lesions(cases, grid, models, destination, filename="matched_validation_small_lesions.csv"):
    case_ends = np.cumsum([case.slices for case in cases]) * 256**2
    offsets = np.searchsorted(case_ends, [points[0] for points in grid.lesions], side="right")
    counts = {}
    sizes = {}
    rows = []
    for i, points in enumerate(grid.lesions):
        case = cases[offsets[i]]
        if case.id not in sizes:
            _, gt = read_pair(ROOT / "Train", case.id)
            sizes[case.id] = voxel_volume_mm3(gt)
        counts[case.id] = counts.get(case.id, 0) + 1
        row = {"case_id": case.id, "small_lesion_index": counts[case.id],
               "gt_voxels": len(points), "volume_mm3": len(points) * sizes[case.id]}
        for name, native_scores, threshold in models:
            probability = grid.probs_by_code[native_scores[i].view(np.uint16)]
            covered = int(np.count_nonzero(probability > threshold))
            row[f"{name}_covered_voxels"] = covered
            row[f"{name}_coverage"] = covered / len(points)
        rows.append(row)
    write_csv(destination / filename, rows)


def compare_cases(cases, mask, grid, models, destination, e5_label="E5"):
    # E2, independent E5, and optionally the separate E5–E2 fusion.
    rows = []
    start = 0
    for case in cases:
        stop = start + case.slices
        block = slice(start, stop)
        truth = mask[block]
        row = {"case_id": case.id, "gt_voxels": int(truth.sum()), "start": start, "stop": stop}
        for name, logits, threshold in models:
            prediction = grid.probs_by_code[logits[block].view(np.uint16)] > threshold
            scores = binary_scores(
                np.count_nonzero(prediction & truth), np.count_nonzero(prediction & ~truth),
                np.count_nonzero(~prediction & truth),
            )
            row.update({f"{name}_{key}": value for key, value in scores.items()})
        rows.append(row)
        start = stop

    write_csv(destination / "matched_validation_cases.csv", [
        {key: value for key, value in row.items() if key not in {"start", "stop"}} for row in rows
    ])
    # Larger GT cases make the two opposite outcomes legible on the same slice.
    eligible = [row for row in rows if row["gt_voxels"] >= 500]
    if len(eligible) < 3:
        return
    ordered = sorted(eligible, key=lambda row: row["E5_dice"] - row["E2_dice"])
    choices = [("E5 的 Dice 差值最高", ordered[-1]), ("E5 的 Dice 差值最低", ordered[0])]
    hardest = max(ordered[1:-1], key=lambda row: min(row["E2_fn"], row["E5_fn"]))
    choices.append(("两模型共同漏检", hardest))
    case_by_id = {case.id: case for case in cases}
    titles = ["CT", "GT", *[e5_label if name == "E5" else name for name, _, _ in models]]
    style()
    fig, axes = plt.subplots(len(choices), len(titles), figsize=(11.6, 7.7), squeeze=False)
    examples = []
    for i, (label, row) in enumerate(choices):
        case = case_by_id[row["case_id"]]
        block = slice(row["start"], row["stop"])
        truth = mask[block]
        # Use the GT's largest slice to hold the anatomical view fixed across models.
        local_z = int(truth.sum(axis=(1, 2)).argmax())
        case_image, _ = case.arrays()
        hu = case_image[local_z, 0] * 1400 - 1000
        actual = truth[local_z]
        predicted = [
            grid.probs_by_code[logits[block][local_z].view(np.uint16)] > threshold
            for _, logits, threshold in models
        ]
        for j, ax in enumerate(axes[i]):
            ax.imshow(hu, cmap="gray", vmin=-1000, vmax=400, origin="lower")
            ax.set_axis_off()
            if i == 0:
                ax.set_title(titles[j], fontsize=10, fontweight="bold")
            if j == 1:
                ax.imshow(rgb_mask(actual, TP), origin="lower", interpolation="nearest")
            if j >= 2:
                pred = predicted[j - 2]
                for pixels, tint in ((actual & pred, TP), (actual & ~pred, FN), (~actual & pred, FP)):
                    ax.imshow(rgb_mask(pixels, tint), origin="lower", interpolation="nearest")
        delta = row["E5_dice"] - row["E2_dice"]
        case_label = case.id.removeprefix("volume-covid19-")
        axes[i, 0].text(
            -.07, .53, f"{label}\n{case_label} · 第 {local_z + 1} 层\n病例 Dice 差 {delta:+.1%}",
            transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=8.5, color=MUTED,
        )
        examples.append({"reason": label, "case_id": case.id, "ras_z": local_z, "dice_delta": delta})
    fig.suptitle("验证病例对照 · 同一 256 × 256 网格", fontsize=15, fontweight="bold")
    fig.subplots_adjust(left=.175, right=.985, bottom=.076, top=.904, wspace=.04, hspace=.12)
    fig.legend([Patch(color=value) for value in (TP, FN, FP)],
               ["正确覆盖 TP / GT", "漏检 FN", "误检 FP"], loc="lower center",
               ncols=3, bbox_to_anchor=(.55, .015), fontsize=9)
    save(fig, destination / "E5_验证病例对照.png")
    write_json(destination / "validation_figure_cases.json", examples)
