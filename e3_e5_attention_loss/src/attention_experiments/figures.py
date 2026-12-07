import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyBboxPatch, Patch
from matplotlib.ticker import PercentFormatter

from .evaluate import DISPLAY_ORDER, cached_mask
from .io import ROOT, read_json, write_json
from .native import display_planes, orientation_to_ras, read_pair, to_original_gt


MODEL_NAMES = {
    "E1-repro": "E1 复跑",
    "E3": "E3",
    "E4-fn07": "E4  0.7 / 0.3",
    "E4-symmetric": "E4  0.5 / 0.5",
}
COLORS = dict(zip(DISPLAY_ORDER, ("#67718B", "#127C82", "#BB553C", "#795AA3")))
INK, MUTED, GRID = "#18283A", "#526276", "#DAE2EA"
TP, FN, FP = "#21C7B2", "#FFBC56", "#F06F9D"


def style():
    installed = {font.name for font in font_manager.fontManager.ttflist}
    font = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei")
                 if name in installed), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": list(dict.fromkeys((font, "DejaVu Sans"))),
        "axes.unicode_minus": False, "font.size": 10, "axes.labelcolor": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "legend.frameon": False, "figure.facecolor": "white", "axes.axisbelow": True,
        "grid.color": GRID, "grid.alpha": 0.74, "savefig.facecolor": "white",
    })


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def save(fig, target):
    fig.savefig(target, dpi=220, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def attention_diagram(target):
    fig, (network, details) = plt.subplots(
        1, 2, figsize=(11.5, 4.8), gridspec_kw={"width_ratios": (1.12, 1)}, layout="constrained"
    )
    edge = "#42657D"

    def box(ax, x, y, label, width=1.24, face="#DDECF2", outline=edge):
        patch = FancyBboxPatch((x-width/2, y-.24), width, 0.48,
                               boxstyle="round,pad=0.07,rounding_size=0.08",
                               ec=outline, fc=face, lw=1.05, zorder=3)
        ax.add_patch(patch)
        ax.text(x, y, label, ha="center", va="center", fontsize=9.3, zorder=4)

    def arrow(ax, src, dst, color=edge, scale=12):
        ax.annotate("", xy=dst, xytext=src, arrowprops={
            "arrowstyle": "-|>", "lw": 1.2, "color": color,
            "mutation_scale": scale, "shrinkA": 0, "shrinkB": 0,
        })

    network.set(xlim=(-.4, 6.3), ylim=(-.2, 5.8), title="Attention U-Net 的四级跳连")
    details.set(xlim=(-.4, 6.0), ylim=(-.2, 5.8), title="同尺度加性注意力门")
    for ax in (network, details):
        ax.set_axis_off()
        ax.title.set_fontweight("bold")
        ax.title.set_color(INK)
    channels = (16, 32, 64, 128)
    for level, channel in enumerate(channels):
        y = 4.7 - level
        box(network, .53, y, f"{256//2**level}² × {channel}", 1.5)
        box(network, 2.95, y, "注意力门", 1.31, "#E4F3EF", "#4A8D83")
        box(network, 5.35, y, f"{256//2**level}² × {channel}", 1.5)
        arrow(network, (1.34, y), (2.23, y), "#4A8D83")
        arrow(network, (3.67, y), (4.54, y), "#4A8D83")
        arrow(network, (.53, y-.31), (.53, y-.68))
        arrow(network, (5.35, y-.69), (5.35, y-.31))
    box(network, 2.95, .7, "16² × 256", 1.75, "#EDE8F2", "#785681")
    arrow(network, (.53, .7), (1.99, .7))
    arrow(network, (3.91, .7), (5.35, .7))
    network.text(.53, 5.2, "编码器", ha="center", color=MUTED)
    network.text(5.35, 5.2, "解码器", ha="center", color=MUTED)
    network.text(5.35, -.06, "转置卷积上采样", ha="center", fontsize=8.5, color=MUTED)
    network.text(.53, -.06, "2 × 2 最大池化", ha="center", fontsize=8.5, color=MUTED)

    box(details, .65, 4.8, "编码跳连  x", 1.67)
    box(details, 4.85, 4.8, "上采样特征  g", 1.8)
    box(details, .65, 3.8, "1 × 1  Wₓ", 1.46)
    box(details, 4.85, 3.8, "1 × 1  Wg", 1.46)
    box(details, 2.75, 2.9, "相加  →  ReLU", 2.1, "#E4F3EF", "#4A8D83")
    box(details, 2.75, 1.95, "1 × 1  ψ  →  sigmoid", 2.65, "#E4F3EF", "#4A8D83")
    box(details, 2.75, 1.0, "α ⊙ x", 1.66, "#E4F3EF", "#4A8D83")
    for x in (.65, 4.85):
        arrow(details, (x, 4.48), (x, 4.11))
        arrow(details, (x, 3.49), (2.75, 3.22))
    arrow(details, (2.75, 2.58), (2.75, 2.27))
    arrow(details, (2.75, 1.63), (2.75, 1.32))
    details.text(2.75, .39, "加权跳连和 g 沿通道拼接", ha="center", color=MUTED)
    save(fig, target)


def training_curves(run_root, figures, experiments):
    names = ("train_loss", "val_loss", "val_positive_soft_dice", "val_grid_dice")
    titles = ("训练损失", "验证损失", "验证正切片软 Dice", "验证阈值网格最优 Dice")
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.7), layout="constrained")
    for experiment in experiments:
        folder = run_root / experiment
        history = read_csv(folder / "history.csv")
        epochs = [int(row["epoch"]) for row in history]
        chosen = read_json(folder / "complete.json")["selected"]["epoch"]
        for ax, key, title in zip(axes.flat, names, titles):
            ys = [float(row[key]) for row in history]
            ax.plot(epochs, ys, lw=1.7, color=COLORS[experiment], label=MODEL_NAMES[experiment])
            if key == "val_grid_dice":
                ax.scatter(chosen, ys[chosen - 1], color=COLORS[experiment],
                           s=41, edgecolors="white", zorder=5)
            ax.set(title=title, xlabel="训练轮次")
            ax.grid(axis="y")
    axes[0, 0].legend(ncols=2, fontsize=8.5)
    save(fig, figures / "training_curves.png")

    fig, ax = plt.subplots(figsize=(8.6, 4.15), layout="constrained")
    for experiment in experiments:
        folder = run_root / experiment
        selected = read_json(folder / "complete.json")["selected"]
        rows = [row for row in read_csv(folder / "validation_thresholds.csv")
                if int(row["epoch"]) == selected["epoch"]]
        ax.semilogx([float(row["threshold"]) for row in rows],
                    [float(row["dice"]) for row in rows], lw=2,
                    c=COLORS[experiment], label=MODEL_NAMES[experiment])
        ax.scatter(selected["threshold"], selected["dice"], c=COLORS[experiment],
                   s=48, edgecolors="white", zorder=6)
    ax.set(title="选定 checkpoint 在验证集上的阈值曲线", xlabel="前景概率阈值", ylabel="微平均 Dice")
    ax.legend(ncols=2, fontsize=9)
    ax.grid(axis="y")
    save(fig, figures / "validation_thresholds.png")


def small_lesion_chart(summary, lesions, figures, experiments):
    rows = {item["experiment"]: item for item in summary["small_lesions"]}
    values = [rows[experiment]["mean_coverage"] for experiment in experiments]
    fig, (mean, distribution) = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    order = np.arange(len(experiments))
    labels = [MODEL_NAMES[name] for name in experiments]
    bars = mean.barh(order, values, color=[COLORS[experiment] for experiment in experiments], height=.53)
    mean.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=5, fontsize=10.5)
    mean.set(yticks=order, yticklabels=labels, xlabel="平均 GT 体素覆盖率",
             title=f"小病灶覆盖率   n = {len(lesions)}")
    mean.set_xlim(0, min(1.16, max(values)*1.30 + .045))
    mean.invert_yaxis()
    mean.xaxis.set_major_formatter(PercentFormatter(1))
    mean.grid(axis="x")
    levels = ("完全漏检", "覆盖 < 50%", "覆盖 ≥ 50%", "完全覆盖")
    palette = ("#C9D1DC", "#E3B361", "#59A4A9", "#246376")
    for i, name in enumerate(experiments):
        coverage = np.array([float(row[f"{name}_coverage"]) for row in lesions])
        groups = ((coverage == 0), (coverage > 0) & (coverage < .5),
                  (coverage >= .5) & (coverage < 1), (coverage == 1))
        left = 0.
        for group, color in zip(groups, palette):
            size = group.mean()
            distribution.barh(i, size, left=left, color=color, height=.53)
            left += size
    distribution.set(xlim=(0, 1), yticks=order, yticklabels=labels,
                     xlabel="占小病灶总数比例", title="覆盖率分布")
    distribution.invert_yaxis()
    distribution.xaxis.set_major_formatter(PercentFormatter(1))
    distribution.legend([Patch(color=color) for color in palette], levels,
                        ncols=2, loc="lower center", bbox_to_anchor=(.5, -0.41))
    save(fig, figures / "small_lesion_coverage.png")


def training_volume_chart(definition, volumes, figures):
    sizes = np.array([float(row["volume_mm3"]) for row in volumes])
    cutoff = definition["cutoff_mm3"]
    left = 10 ** np.floor(np.log10(sizes.min()))
    right = 10 ** np.ceil(np.log10(sizes.max()))
    bins = np.geomspace(left, right, 42)
    fig, ax = plt.subplots(figsize=(8.9, 3.9), layout="constrained")
    ax.hist(sizes, bins=bins, color="#668B9C", edgecolor="white", linewidth=.45)
    ax.axvspan(left, cutoff, color="#127C82", alpha=.10)
    ax.axvline(cutoff, color="#127C82", lw=2, label=f"Q1 {cutoff:.3f} mm³")
    ax.set(xscale="log", xlim=(left, right), xlabel="三维病灶体积（mm³）",
           ylabel="病灶数", title=f"训练集原始 GT 的病灶体积分布   n = {len(sizes):,}")
    ax.legend()
    ax.grid(axis="y")
    save(fig, figures / "training_lesion_volumes.png")


def metric_chart(summary, per_case, figures, experiments):
    fig, (micro, per) = plt.subplots(1, 2, figsize=(11.5, 4.5), layout="constrained")
    keys = ("dice", "iou", "precision", "recall")
    results = {row["experiment"]: row for row in summary["test_metrics"]}
    locations = np.arange(len(keys))
    width = .18
    for i, name in enumerate(experiments):
        row = results[name]
        micro.bar(locations + (i - (len(experiments) - 1) / 2) * width,
                  [row[k] for k in keys], width, label=MODEL_NAMES[name], color=COLORS[name])
        vals = [float(row["dice"]) for row in per_case if row["experiment"] == name]
        jitter = np.random.default_rng(42).uniform(-.10, .10, len(vals))
        per.scatter(i + jitter, vals, color=COLORS[name], alpha=.59, s=20, linewidths=0)
        per.plot([i-.17, i+.17], [np.median(vals)]*2, c=COLORS[name], lw=3)
    micro.set(xticks=locations, xticklabels=["Dice", "IoU", "Precision", "Recall"],
              ylim=(0, 1), title="测试集微平均分割指标")
    micro.legend(ncols=2, fontsize=8.5)
    per.set(xticks=np.arange(len(experiments)), xticklabels=[MODEL_NAMES[n] for n in experiments],
            ylim=(-.02, 1), ylabel="病例 Dice", title="逐病例 Dice 与中位数")
    for ax in (micro, per):
        ax.grid(axis="y")
    save(fig, figures / "test_performance.png")


def example_rows(lesions, slices):
    chosen = []
    used = set()
    if lesions:
        small = max(lesions, key=lambda row: (
            abs(float(row["E3_coverage"]) - float(row["E1-repro_coverage"])),
            float(row["volume_mm3"]),
        ))
        chosen.append({"category": "小病灶局部", **small})
        used.add(small["case_id"])
    ranks = (
        ("FN 差异", lambda row: int(row["E3_fn"]) - int(row["E4-fn07_fn"])),
        ("FP 差异", lambda row: int(row["E4-fn07_fp"]) - int(row["E3_fp"])),
        ("共同漏检", lambda row: min(int(row[f"{name}_fn"]) for name in DISPLAY_ORDER)),
    )
    for label, key in ranks:
        candidates = [row for row in slices if row["case_id"] not in used]
        row = max(candidates, key=key)
        chosen.append({"category": label, "selection_value": key(row), **row})
        used.add(row["case_id"])
    return chosen


def rgb_mask(mask, color):
    rgb = matplotlib.colors.to_rgb(color)
    result = np.empty((*mask.shape, 4), dtype=np.float32)
    result[..., :3] = rgb
    result[..., 3] = .70 * mask
    return result


def draw_case_grid(raw, destination, figures, examples):
    fig, axes = plt.subplots(len(examples), 6, figsize=(12.65, 2.32*len(examples) + .5))
    for zrow, (row, group) in enumerate(zip(examples, axes)):
        z = int(row["ras_z"])
        ct, gt = read_pair(raw, row["case_id"])
        hu, truth = display_planes(ct, gt, z)
        crop = (slice(None), slice(None))
        if "ras_center_x" in row:
            x, y = float(row["ras_center_x"]), float(row["ras_center_y"])
            crop = (slice(max(0, int(y) - 21), min(hu.shape[0], int(y) + 22)),
                    slice(max(0, int(x) - 21), min(hu.shape[1], int(x) + 22)))
        for col, ax in enumerate(group):
            ax.imshow(hu[crop], cmap="gray", vmin=-1000, vmax=400, origin="lower")
            ax.set_axis_off()
            if zrow == 0:
                title = ["CT", "GT", *[MODEL_NAMES[name] for name in DISPLAY_ORDER]][col]
                ax.set_title(title, fontsize=10.2, fontweight="bold", pad=6)
            if col == 1:
                ax.imshow(rgb_mask(truth[crop], TP), origin="lower", interpolation="nearest")
            if col >= 2:
                cache_mask = cached_mask(destination, DISPLAY_ORDER[col - 2], row["case_id"])
                native = to_original_gt(cache_mask, ct, gt)
                canonical = nib.orientations.apply_orientation(native, orientation_to_ras(gt))
                predicted = canonical[:, :, z].T
                for mask, color in ((truth & predicted, TP), (truth & ~predicted, FN),
                                    (~truth & predicted, FP)):
                    ax.imshow(rgb_mask(mask[crop], color), origin="lower", interpolation="nearest")
            if "ras_center_x" in row:
                ax.add_patch(Circle((x-crop[1].start, y-crop[0].start), 4.5,
                                    fill=False, ec="white", lw=.8, alpha=.85))
        group[0].text(-.06, .51, f"{row['category']}\n{row['case_id'].removeprefix('volume-covid19-')}\n轴位 {z}",
                      transform=group[0].transAxes, ha="right", va="center",
                      fontsize=9, color=MUTED)
    fig.subplots_adjust(left=.11, right=.99, bottom=.065, top=.94, wspace=.024, hspace=.10)
    fig.legend([Patch(color=value) for value in (TP, FN, FP)],
               ["正确覆盖 TP / GT", "漏检 FN", "误检 FP"],
               loc="lower center", ncols=3, bbox_to_anchor=(.54, .008), fontsize=9.5)
    save(fig, figures / "case_comparison.png")


def smoke_chart(run_root, figures):
    points = read_csv(run_root / "checks" / "small_sample_curve.csv")
    fig, ax = plt.subplots(figsize=(7.6, 3.3), layout="constrained")
    steps = [int(row["step"]) for row in points]
    dice = [float(row["mean_dice"]) for row in points]
    ax.plot(steps, dice, "-o", lw=2.1, color=COLORS["E3"], ms=4)
    ax.axhline(.90, c=MUTED, lw=1, linestyle="--")
    ax.set(xlabel="优化步数", ylabel="平均 Dice", title="四张训练切片的小样本过拟合", ylim=(-.03, 1.04))
    ax.annotate(f"{dice[-1]:.3f}", (steps[-1], dice[-1]), xytext=(6, -14), textcoords="offset points")
    ax.grid(axis="y")
    save(fig, figures / "small_sample_overfit.png")


def main():
    parser = argparse.ArgumentParser(description="Draw figures for the Attention U-Net report")
    parser.add_argument("--run-root", type=Path, default=ROOT / "outputs" / "attention_seed42")
    parser.add_argument("--raw", type=Path, default=ROOT / "Train")
    parser.add_argument("--preflight-only", action="store_true",
                        help="Draw the architecture and preflight figures before evaluation")
    args = parser.parse_args()
    style()
    figures = args.run_root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    attention_diagram(figures / "attention_gate.png")
    smoke_chart(args.run_root, figures)
    if args.preflight_only:
        return
    evaluation = args.run_root / "evaluation"
    summary = read_json(evaluation / "summary.json")
    selection = {row["experiment"] for row in summary["test_metrics"]}
    experiments = [name for name in DISPLAY_ORDER if name in selection]
    training_curves(args.run_root, figures, experiments)
    metric_chart(summary, read_csv(evaluation / "test_per_case.csv"), figures, experiments)
    training_volume_chart(summary["definition"], read_csv(evaluation / "training_lesion_volumes.csv"),
                          figures)
    lesions_path = evaluation / "test_small_lesions_per_component.csv"
    lesions = read_csv(lesions_path) if lesions_path.exists() else []
    if lesions:
        small_lesion_chart(summary, lesions, figures, experiments)
    if set(DISPLAY_ORDER) == selection:
        cases = example_rows(lesions, read_csv(evaluation / "test_per_slice_counts.csv"))
        write_json(evaluation / "figure_cases.json", cases)
        draw_case_grid(args.raw, evaluation, figures, cases)


if __name__ == "__main__":
    main()
