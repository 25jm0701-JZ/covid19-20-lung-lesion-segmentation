import argparse
import csv
import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[3]
ORDER = ("E1-repro", "E3", "E4-fn07", "E4-symmetric")
NAMES = {"E1-repro": "E1 复跑", "E3": "E3", "E4-fn07": "E4  0.7 / 0.3", "E4-symmetric": "E4  0.5 / 0.5"}
FONT = "Microsoft YaHei"
INK, SLATE, RULE = "18283A", "526276", "D9D9D9"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pct(value, digits=1):
    return f"{value:.{digits}%}" if value is not None else "—"


def delta(a, b):
    direction = "高" if a >= b else "低"
    return f"{direction} {abs(a-b)*100:.2f} 个百分点"


def font(style, size, color, bold=False):
    style.font.name = FONT
    style.font.size = Pt(size)
    style.font.color.rgb = RGBColor.from_string(color)
    style.font.bold = bold
    style.font.italic = False
    style.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), FONT)


def style_document(doc):
    doc.core_properties.author = "陈少鹏"
    doc.core_properties.title = "肺部 CT 病灶分割中的注意力与损失函数"
    doc.core_properties.subject = "COVID-19-20 课程项目 E3 与 E4"
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.27), Inches(11.69)
    section.top_margin, section.bottom_margin = Inches(.68), Inches(.62)
    section.left_margin, section.right_margin = Inches(.71), Inches(.71)
    section.header_distance, section.footer_distance = Inches(.27), Inches(.27)
    specifications = {
        "Normal": (10.1, INK, False, 0, 5),
        "Title": (25, "000000", True, 0, 7),
        "Subtitle": (11, "000000", False, 0, 12),
        "Heading 1": (17, "000000", True, 2, 8),
        "Heading 2": (12, "000000", True, 7, 3),
        "Caption": (8.4, SLATE, False, 3, 8),
        "Header": (8.4, "000000", False, 0, 2),
        "Footer": (8.4, SLATE, False, 0, 0),
    }
    for name, (size, color, bold, before, after) in specifications.items():
        style = doc.styles[name]
        font(style, size, color, bold)
        style.paragraph_format.line_spacing = 1.23
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        ppr = style.element.get_or_add_pPr()
        border = ppr.find(qn("w:pBdr"))
        if border is not None:
            ppr.remove(border)
    header = section.header.paragraphs[0]
    header.text = "COVID-19-20 课程项目   ·   肺部 CT 病灶分割"
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run("陈少鹏   ·   ")
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)


def table(doc, headings, rows, widths):
    grid = doc.add_table(rows=0, cols=len(headings))
    grid.alignment = WD_TABLE_ALIGNMENT.CENTER
    grid.autofit = False
    properties = grid._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        item = OxmlElement(f"w:{side}")
        item.set(qn("w:val"), "single")
        item.set(qn("w:sz"), "4")
        item.set(qn("w:color"), RULE)
        borders.append(item)
    properties.append(borders)
    margin = OxmlElement("w:tblCellMar")
    for side, spacing in (("top", "65"), ("bottom", "65"), ("left", "100"), ("right", "100")):
        item = OxmlElement(f"w:{side}")
        item.set(qn("w:w"), spacing)
        item.set(qn("w:type"), "dxa")
        margin.append(item)
    properties.append(margin)
    for column, width in zip(grid.columns, widths):
        column.width = Inches(width)
    for index, values in enumerate((headings, *rows)):
        row = grid.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        if index == 0:
            row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for col, (cell, value, width) in enumerate(zip(row.cells, values, widths)):
            cell.width = Inches(width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            fill = "DCE8F0" if index == 0 else ("F4F7FA" if index % 2 == 0 else "FFFFFF")
            shade = OxmlElement("w:shd")
            shade.set(qn("w:fill"), fill)
            cell._tc.get_or_add_tcPr().append(shade)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if col == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.1
            run = p.add_run(str(value))
            run.font.size = Pt(8.7)
            run.bold = index == 0
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def picture(doc, path, width, caption):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.keep_with_next = True
    shape = p.add_run().add_picture(str(path), width=Inches(width))
    shape._inline.docPr.set("descr", caption)
    doc.add_paragraph(caption, style="Caption")


def generate(run_root, target):
    evaluation = run_root / "evaluation"
    figures = run_root / "figures"
    summary = read(evaluation / "summary.json")
    checks = read(run_root / "checks" / "preflight.json")
    runs = {name: read(run_root / name / "complete.json") for name in ORDER}
    configs = {name: read(run_root / name / "config.json") for name in ORDER}
    results = {row["experiment"]: row for row in summary["test_metrics"]}
    tiny = {row["experiment"]: row for row in summary["small_lesions"]}
    groups = read(evaluation / "figure_cases.json")
    best = max(results, key=lambda experiment: results[experiment]["dice"])
    best_small = max(tiny, key=lambda experiment: tiny[experiment]["mean_coverage"])
    cutoff = summary["definition"]["cutoff_mm3"]
    e1, e3, fn, symmetrical = (results[name] for name in ORDER)
    cfg = configs["E3"]

    doc = Document()
    style_document(doc)
    doc.add_paragraph("肺部 CT 病灶分割中的注意力与损失函数", style="Title")
    doc.add_paragraph("陈少鹏   ·   神经网络与深度学习课程项目", style="Subtitle")
    doc.add_paragraph(
        f"在 30 例测试 CT 上，{NAMES[best]} 的体素微平均 Dice 为 {results[best]['dice']:.4f}，"
        f"四组最高。训练集病灶体积 Q1 为 {cutoff:.3f} mm³，"
        f"测试集中共有 {tiny[best_small]['n_lesions']} 个小病灶。"
        f"{NAMES[best_small]} 的平均覆盖率最高，达到 {pct(tiny[best_small]['mean_coverage'])}。"
    )
    doc.add_heading("注意力结构", level=1)
    doc.add_paragraph(
        f"骨架采用 16、32、64、128、256 通道。编码器使用两次 3 × 3 卷积和 2 × 2 最大池化，"
        f"解码器使用 2 × 2 转置卷积。E3 和两组 E4 在四条跳连上加入同尺度空间注意力门，"
        f"各有 {runs['E3']['parameters']:,} 个可学习参数，"
        f"E1 复跑有 {runs['E1-repro']['parameters']:,} 个。"
    )
    picture(doc, figures / "attention_gate.png", 6.69,
            "图 1  跳连与上采样特征先投影并相加，空间权重 α 再逐位置乘到跳连上。")
    doc.add_heading("损失函数对照", level=1)
    table(doc, ("实验", "损失", "FN 权重", "FP 权重"), (
        ("E3", "0.5 BCEWithLogits + 0.5 Soft Dice Loss", "—", "—"),
        ("E4 主配置", "Focal Tversky", "0.7", "0.3"),
        ("E4 对称", "Focal Tversky", "0.5", "0.5"),
    ), (1.10, 3.44, 1.11, 1.11))
    doc.add_paragraph(
        "用 p = sigmoid(logit) 计算整批前景软计数。TP = Σ(py)，FN = Σ((1 − p)y)，"
        "FP = Σ(p(1 − y))。Focal Tversky 的 TI 分子为 TP + 1，分母再加"
        " wFN·FN + wFP·FP。损失函数采用 (1 − TI) 的 0.75 次幂，对应 γ = 4/3。"
    )

    doc.add_heading("训练与验证", level=1).paragraph_format.page_break_before = True
    doc.add_paragraph(
        f"按 seed42 固定划分 139 例训练、30 例验证、30 例测试。CT 截断到 [−1000, 400] HU，"
        "归一化后与标签一起以 RAS 轴位缓存为 256 × 256。训练采用 AdamW，学习率 0.001、"
        f"权重衰减 0.0001、CUDA FP16 AMP 和随机水平翻转。三组共享初始化，每轮 {cfg['steps_per_epoch']} 批，"
        "每批各取一张有病灶切片和一张背景切片。最多 50 轮，验证正切片软 Dice 连续 10 轮"
        "无提升则停止。最终阈值和权重由验证集微平均 Dice 共同确定。"
    )
    with (run_root / "checks" / "loss_gradient_checks.csv").open(encoding="utf-8-sig") as file:
        gradient_rows = list(csv.DictReader(file))
    fn_empty = next(row for row in gradient_rows if row["experiment"] == "E4-fn07"
                    and row["batch"] == "background")
    sym_empty = next(row for row in gradient_rows if row["experiment"] == "E4-symmetric"
                     and row["batch"] == "background")
    doc.add_paragraph(
        f"模型输出为 B × 1 × 256 × 256。4 张训练切片在 {checks['steps']} 次更新后，"
        f"平均二值 Dice 由 {checks['initial_mean_hard_dice']:.4f} 升至 "
        f"{checks['final_mean_hard_dice']:.4f}。手算样例核对 TP = 1.25、FN = 0.75、FP = 0.25。"
        "两种 Tversky 权重在阳性和全背景 batch "
        f"的损失及梯度均有限。全背景 logit 梯度范数依次为 "
        f"{float(fn_empty['gradient_l2']):.2e} 和 {float(sym_empty['gradient_l2']):.2e}。"
    )
    picture(doc, figures / "training_curves.png", 6.51,
            "图 2  右下角实心点标出最终选择轮次。训练损失的数值尺度随损失定义变化。")
    table(doc, ("实验", "训练轮数", "软 Dice 最佳轮", "最终轮次", "阈值", "训练分钟"),
          [(NAMES[name], runs[name]["epochs"], runs[name]["best_soft"]["epoch"],
            results[name]["epoch"], f"{results[name]['threshold']:g}",
            f"{runs[name]['train_seconds']/60:.1f}") for name in ORDER],
          (1.29, 1.02, 1.33, 1.03, .91, 1.18))
    doc.add_paragraph(
        f"设备为 {cfg['device_name']}。PyTorch {cfg['torch']}，CUDA {cfg['cuda_runtime']}。"
        "训练分钟合计各轮参数更新时间。完整记录同时保留验证耗时和阈值候选指标。",
        style="Caption",
    )
    profiles = summary["inference_profiles"]
    if all("latency_mean_ms" in profiles[name] for name in ORDER):
        doc.add_paragraph(
            "同一 RTX 4060 上以 batch 1 计时 100 次。依表中顺序，平均单张耗时为 "
            + "、".join(f"{profiles[name]['latency_mean_ms']:.2f}" for name in ORDER)
            + " ms，峰值已分配显存为 "
            + "、".join(f"{profiles[name]['peak_allocated_mib']:.1f}" for name in ORDER)
            + " MiB。",
            style="Caption",
        )

    doc.add_heading("测试结果与小病灶覆盖", level=1).paragraph_format.page_break_before = True
    table(doc, ("实验", "验证 Dice", "测试 Dice", "IoU", "Precision", "Recall", "0.5 Dice"),
          [(NAMES[name], *[f"{results[name][metric]:.4f}" for metric in
          ("val_dice", "dice", "iou", "precision", "recall", "fixed05_dice")]) for name in ORDER],
          (1.29, .94, .94, .81, .94, .88, .96))
    doc.add_paragraph(
        f"测试共 {e3['n_cases']} 例、{e3['n_slices']:,} 张切片。主指标在 256 × 256 网格"
        "上汇总体素后计算。固定阈值 0.5 的结果来自相同测试前向。团队 E1 公布的测试 Dice "
        "为 0.3835。该权重的公开记录给出了汇总结果，图表中的 E1 来自本文复跑。",
        style="Caption",
    )
    doc.add_paragraph(
        f"相对 E1 复跑，E3 的 Dice {delta(e3['dice'], e1['dice'])}，Recall "
        f"{delta(e3['recall'], e1['recall'])}。对称 E4 的 Dice 比 E3 "
        f"{delta(symmetrical['dice'], e3['dice'])}。主配置相对对称 E4 的 Recall "
        f"{delta(fn['recall'], symmetrical['recall'])}，Precision "
        f"{delta(fn['precision'], symmetrical['precision'])}。"
        f"固定阈值 0.5 时，主配置的 Recall 比对称组 {delta(fn['fixed05_recall'], symmetrical['fixed05_recall'])}，"
        f"Precision {delta(fn['fixed05_precision'], symmetrical['fixed05_precision'])}。"
    )
    doc.add_heading("原始三维网格上的覆盖率", level=2)
    doc.add_paragraph(
        f"原始 GT 按 26 邻域标记连通域。训练集 {summary['definition']['training_lesions']:,} 个病灶"
        f"的体积 Q1 为 {cutoff:.3f} mm³，等于 Q1 的病灶也纳入。二值预测以最近邻还原"
        "到原始 GT 网格，逐病灶计算命中体素数除以 GT 体素数，再对全部小病灶等权平均。"
        "数据中 3 例训练标签的 NIfTI 长度单位未标注，按团队间距约定以 mm 计算。"
    )
    table(doc, ("实验", "病灶数", "病例数", "平均覆盖", "中位覆盖", "完全漏检"), [
        (NAMES[name], row["n_lesions"], row["n_cases"], pct(row["mean_coverage"]),
         pct(row["median_coverage"]), row["zero_coverage_lesions"])
        for name in ORDER for row in (tiny[name],)
    ], (1.34, .96, .95, 1.19, 1.17, 1.15))
    picture(doc, figures / "small_lesion_coverage.png", 6.50,
            "图 3  测试集小病灶覆盖分布。各组评价相同的原始 GT 连通域。")

    doc.add_heading("病例对照与错例", level=1).paragraph_format.page_break_before = True
    picture(doc, figures / "case_comparison.png", 6.71,
            "图 4  各行共用同一原始轴位和视野。小病灶行放大圆圈周围。轴位序号从 0 开始。")
    small = groups[0]
    identifier = small["case_id"].removeprefix("volume-covid19-")
    fn_example = next(example for example in groups if example["category"] == "FN 差异")
    fp_example = next(example for example in groups if example["category"] == "FP 差异")
    doc.add_paragraph(
        f"{identifier} 的放大图展示 {int(small['gt_voxels'])} 个体素的小病灶。"
        "按图中模型顺序，整块病灶的覆盖率依次为 "
        + "、".join(pct(float(small[f"{name}_coverage"])) for name in ORDER)
        + "。"
        f"在 FN 差异行，主配置与 E3 的漏检体素分别为 "
        f"{int(fn_example['E4-fn07_fn']):,} 与 {int(fn_example['E3_fn']):,}。"
        f"在 FP 差异行，两者误检体素分别为 {int(fp_example['E4-fn07_fp']):,} "
        f"与 {int(fp_example['E3_fp']):,}。体素数在 256 × 256 网格上取得。"
        "共同漏检行按四组中最小的 FN 体素数择最大值。"
    )
    observations = evaluation / "case_observations.json"
    if observations.is_file():
        doc.add_paragraph(read(observations)["text"])
    roundtrip = summary["cache_gt_roundtrip"]
    doc.add_paragraph(
        f"将缓存标签用相同插值回投后，{roundtrip['zero_coverage_lesions']} 个小病灶的原始 GT "
        f"覆盖率为零，平均覆盖为 {pct(roundtrip['mean_coverage'])}。"
        f"E3 相对 E1 复跑的小病灶覆盖率 "
        f"{delta(tiny['E3']['mean_coverage'], tiny['E1-repro']['mean_coverage'])}。"
        f"主配置相对对称 E4 的覆盖率 "
        f"{delta(tiny['E4-fn07']['mean_coverage'], tiny['E4-symmetric']['mean_coverage'])}。"
    )
    doc.add_heading("资料来源", level=2)
    doc.add_paragraph(
        "CT 与 GT 来源为 MedOtter 发布的 COVID-19-20。"
        "Roth 等，COVID-19-20 Challenge，Medical Image Analysis 82，102605。"
        "Oktay 等，Attention U-Net，arXiv:1804.03999。"
        "Abraham 与 Khan，Focal Tversky Loss，ISBI 2019，arXiv:1810.07842。",
        style="Caption",
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    doc.save(target)


def main():
    parser = argparse.ArgumentParser(description="Build the editable report from completed experiments")
    parser.add_argument("--run-root", type=Path, default=ROOT / "outputs" / "attention_seed42")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    target = args.output or args.run_root / "report" / "陈少鹏_注意力与损失函数实验报告.docx"
    generate(args.run_root, target)


if __name__ == "__main__":
    main()
