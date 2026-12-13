# E3–E5: Attention U-Net, Focal Tversky Loss Ablation & Standalone E5-wide — Chen Shaopeng

PART 3 covers two strictly separated tracks on the shared [`split_seed42.csv`](../split_seed42.csv) (`139 train / 30 val / 30 test`, `100%` from scratch, zero test-set tuning):

1. **Controlled Shared-Recipe Ablation (`E1-repro`, `E2-shared`, `E3`, `E4-fn07`, `E4-symmetric`)**: identical `1×256×256` cache v1, `512 steps/epoch`, `batch_size=2`, `seed=42`, and 29-threshold validation-locked selection.
2. **Route B — Separate Input/Loss Track (Standalone `E5-wide`)**: a single standalone widened Attention U-Net (`7.85M` params, **zero fusion and zero E1/E2 weights**) with 3 adjacent axial slices `(z−1, z, z+1)` on a pure-CT lung ROI resized to `256×256` (`99.9979%` native test GT retained), deep supervision (`DS 0.1 / 0.2`), and calibrated hybrid loss `0.55 Focal Tversky (0.7/0.3, γ=4/3) + 0.45 BCE(pos_weight=1.25)`.

## Model Parameter Counts

| Config | Architecture | Input | Trainable Params |
|---|---|---|---:|
| `E1-repro` | Standard 2D U-Net (`[16, 32, 64, 128, 256]`) | 1-slice `256²` | 1,943,761 |
| `E2-shared` | Dense Nested UNet++ (`[16, 32, 64, 128, 256]`) | 1-slice `256²` | 2,291,681 |
| `E3` / `E4-fn07` / `E4-symmetric` | 4-level Attention U-Net (`[16, 32, 64, 128, 256]`) | 1-slice `256²` | 1,965,885 |
| **`E5-wide` (Route B · Standalone)** | Widened Attention U-Net + DS (`[32, 64, 128, 256, 512]`) | 3-slice Lung ROI `256²` | 7,853,943 |

## Summary Results (Pooled 256×256 Voxels & Native 3D Small Lesions)

All checkpoints and thresholds were frozen strictly on the 30 validation cases before one-shot evaluation on the 30 test cases (`1,947` slices, `56` native 3D small lesions `≤ Q1 = 505.464 mm³`):

### A. Controlled Comparable Table (Same 512-Step, 1-Slice 256² Recipe)

| Model | Frozen Selection | Val Dice | **Test Dice** | **Test IoU** | Test Prec. | Test Rec. | Macro Case Dice | Test Small Cov. (Miss/56) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`E1-repro`** (U-Net baseline) | ep 35, `t = 0.20` | 0.6418 | **0.5821** | **0.4106** | 0.5210 | 0.6596 | **0.4950** | 15.96% (47) |
| `E2-shared` (UNet++ nested skips) | ep 14, `t = 0.15` | 0.5822 | 0.5105 | 0.3427 | 0.4516 | 0.5869 | 0.4088 | 6.76% (50) |
| `E3` (Att U-Net + BCE/Dice) | ep 28, `t = 0.05` | 0.5751 | 0.4889 | 0.3235 | 0.3753 | 0.7012 | 0.4669 | 16.69% (46) |
| **`E4-fn07`** (Att U-Net + FT 0.7/0.3) | ep 47, `t = 0.0001` | **0.6498** | 0.5716 | 0.4001 | **0.5469** | 0.5986 | 0.4731 | **17.12% (45)** |
| `E4-symmetric` (Att U-Net + FT 0.5/0.5) | ep 32, `t = 0.0005` | 0.5650 | 0.4846 | 0.3198 | 0.3690 | **0.7056** | 0.4351 | 16.04% (47) |

### B. Route B — Separate Track (Standalone, Zero Fusion, Zero E1/E2 Weights)

| Model | Frozen Recipe | Val Dice | **Test Dice** | **Test IoU** | Test Prec. | Test Rec. | Macro Case Dice | Test Small Cov. (Miss/56) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`E5-wide`** (Standalone ROI) | same-run 3-ckpt axial, `t = 0.1319` | **0.7217** | **0.6941** | **0.5315** | **0.6264** | **0.7781** | **0.5885** | 6.92% (50) |

> `E5-wide` changes input view (3 adjacent slices on pure-CT lung ROI resized to `256×256`), model width (`7.85M`), calibrated hybrid loss (`0.55 FT + 0.45 wBCE` + DS), and budget (`768 steps/epoch`). It is reported separately from the controlled `E1–E4` table and beats `E1-repro` on **27/30** test cases and `E4-fn07` on **25/30** test cases with zero cross-model fusion. (Additional archived exploration runs are preserved in [`results/e5_optimization/e5_test_metrics.csv`](results/e5_optimization/e5_test_metrics.csv) for provenance.)

## Directory Layout

```text
e3_e5_attention_loss/
├── README.md                              this file
├── requirements-attention.txt             Python dependencies (install PyTorch CUDA/CPU first)
├── configs/                               shared.json + E1-repro*, E2-shared*, E3, E4-*, E5-* configs
├── docs/
│   ├── E3_E5_RESULTS_CN.md                complete E3–E5 & Route B analysis + figures (Chinese)
│   └── ATTENTION_EXPERIMENTS_CN.md        implementation, training & reproducibility notes (Chinese)
├── results/                               frozen CSVs, JSONs & figures (no weights/NPZs)
│   ├── e2_shared/                         E2-shared UNet++ controlled rerun results
│   ├── e3_e4_controlled/                  E1-repro, E3, E4-fn07, E4-symmetric val/test & small-lesion CSVs
│   ├── e4_optimized/                      E4-context validation candidates & selection JSON
│   └── e5_optimization/                   standalone E5-wide per-case CSV, locked test CSV/JSON & figures
└── src/
    └── attention_experiments/             modular Python package (models, losses, train, validate, test eval)
```

## How to Run

Run from the **repository root** with `PYTHONPATH=e3_e5_attention_loss\src`:

```powershell
python -m pip install -r e3_e5_attention_loss\requirements-attention.txt
python prepare_data.py --train-dir Train
$env:PYTHONPATH = "e3_e5_attention_loss\src"

# 1) Controlled E1-repro, E2-shared, E3, E4-fn07, E4-symmetric
python -m attention_experiments.smoke
python -m attention_experiments.train
python -m attention_experiments.evaluate
python -m attention_experiments.figures

# 2) Route B: Standalone E5-wide (pure-CT lung ROI + 3-slice + hybrid FT/wBCE + DS)
python -m attention_experiments.e5_roi
python -m attention_experiments.train_e5_roi
python -m attention_experiments.train_e5_roi --experiment E5-wide --parent outputs/e5/E5-roi/selected.pt
python -m attention_experiments.validate_e5
python -m attention_experiments.evaluate_e5_test --run-root outputs/e5
```

All training outputs, caches, and checkpoints write to `./outputs/` (git-ignored).

## Docs & Frozen Artifacts

- [E3–E5 受控消融与 Route B 独立 `E5-wide` 完整报告](docs/E3_E5_RESULTS_CN.md)
- [实现细节与复现指南](docs/ATTENTION_EXPERIMENTS_CN.md)
- [E3/E4 受控对比表](results/e3_e4_controlled/validation_test_metrics.csv) · [E3/E4 逐病例测试指标](results/e3_e4_controlled/test_per_case.csv) · [E3/E4 原生 3D 小病灶对比](results/e3_e4_controlled/small_lesion_comparison.csv)
- [E2-shared 受控重训结果](results/e2_shared/validation_test_metrics.csv)
- [Route B 纯独立 `E5-wide` 逐病例测试指标](results/e5_optimization/per_case_e5_wide.csv) · [E5 锁定 30 例测试集汇总表](results/e5_optimization/e5_test_metrics.csv) · [E5 验证冻结配置](results/e5_optimization/e5_validation_selection.json)
- 公共基线与可比性说明：[DATA_AND_PREPROCESSING.md](../DATA_AND_PREPROCESSING.md) · [COMPARABILITY_CN.md](../COMPARABILITY_CN.md) · [split_seed42.csv](../split_seed42.csv) · [E1](../e1_unet/README.md) · [E2](../e2_unetpp/README.md)
