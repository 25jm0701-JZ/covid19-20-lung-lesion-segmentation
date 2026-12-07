# E3–E5: Attention U-Net, Focal Tversky Loss Ablation & E5 Optimization — Chen Shaopeng

PART 3 covers controlled architecture & loss ablation (**E3** Attention U-Net, **E4** Focal Tversky ablation) and the 100% from-scratch `256×256` optimization suite (**E5**: calibrated hybrid loss, 3-slice axial context, pure-CT lung ROI dual-view fusion, widened deep-supervision Attention U-Net, and residual E4 attention gate transfer onto UNet++).

All models use the shared [`split_seed42.csv`](../split_seed42.csv) (`139 train / 30 val / 30 test`), the shared `[-1000, 400]` HU `256×256` cache (`prepare_data.py`), and strictly validation-locked checkpoints, thresholds, and fusion weights (zero test-set tuning).

## Model Parameter Counts

| Config | Architecture | Input | Trainable Params |
|---|---|---|---:|
| `E1-repro` | Standard 2D U-Net (`[16, 32, 64, 128, 256]`) | 1-slice `256²` | 1,943,761 |
| `E3` / `E4-fn07` / `E4-symmetric` | 4-level Attention U-Net (`[16, 32, 64, 128, 256]`) | 1-slice `256²` | 1,965,885 |
| `E4-context` / `E5-context` | 4-level Attention U-Net (`[16, 32, 64, 128, 256]`) | 3-slice `256²` | 1,966,173 |
| `E5-wide` | Widened Attention U-Net + DS (`[32, 64, 128, 256, 512]`) | 3-slice Lung ROI `256²` | 7,853,943 |
| `E5-nested` | Dense Nested UNet++ + Residual E4 Attention Gates | 3-slice `256²` | 2,488,417 |

## Summary Results (Pooled 256×256 Voxels & Native 3D Small Lesions)

All thresholds and fusion weights were frozen strictly on the 30 validation cases before one-shot evaluation on the 30 test cases (`1,947` slices, `56` native 3D small lesions `≤ Q1 = 505.464 mm³`):

| Model / Variant | Frozen Threshold / Recipe | Val Dice | **Test Dice** | **Test IoU** | Test Prec. | Test Rec. | Macro Case Dice | Test Small Cov. (Miss/56) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `E1-repro` (controlled U-Net) | ep 35, `t = 0.20` | 0.6418 | 0.5821 | 0.4106 | 0.5210 | 0.6596 | 0.4950 | 15.96% (47) |
| **`E3`** (Att U-Net + BCE/Dice) | ep 28, `t = 0.05` | 0.5751 | 0.4889 | 0.3235 | 0.3753 | 0.7012 | 0.4669 | 16.69% (46) |
| **`E4-fn07`** (Att U-Net + FT 0.7/0.3) | ep 47, `t = 0.0001` | 0.6498 | 0.5716 | 0.4001 | 0.5469 | 0.5986 | 0.4731 | **17.12% (45)** |
| `E4-symmetric` (Att U-Net + FT 0.5/0.5) | ep 32, `t = 0.0005` | 0.5650 | 0.4846 | 0.3198 | 0.3690 | 0.7056 | 0.4351 | 16.04% (47) |
| `E2 UNet++` (repo reference, verified) | ep 19, `t = 0.05` | 0.7206 | 0.6650 | 0.4982 | 0.5855 | 0.7696 | 0.5949 | 25.30% (40) |
| **`E5-wide`** (Independent ROI, Joint) | 3-ckpt axial, `t = 0.1319` | 0.7217 | **0.6941** | **0.5315** | 0.6264 | 0.7781 | 0.5885 | 6.92% (50) |
| `E5-two-view` (Independent `crop_0.65`) | 0.35 full + 0.65 ROI, `t = 0.1055` | 0.7219 | 0.6772 | 0.5119 | 0.5982 | 0.7802 | 0.5807 | 6.67% (50) |
| `E5-nested` (Transfer, Joint) | weight-avg axial, `t = 0.0329` | 0.7274 | 0.6756 | 0.5101 | 0.5743 | 0.8202 | 0.6068 | 20.53% (42) |
| `E5-nested` (Transfer, Dice + 3D hyst) | weight-avg axial + 3D hyst | 0.7295 | 0.6907 | 0.5275 | 0.6106 | 0.7950 | 0.6213 | 9.34% (50) |
| **`E5 Dual-Model Fusion` (Dice)** | `logit_0.65`, `t = 0.4762` | 0.7382 | **0.6980** | **0.5361** | 0.6146 | 0.8077 | 0.6211 | 11.45% (47) |
| `E5 Dual-Model Fusion` (Joint) | `logit_0.80`, `t = 0.2252` | 0.7320 | 0.6773 | 0.5120 | 0.5690 | **0.8364** | 0.6144 | 20.00% (42) |
| `E5 + E2 Assisted` (Dice + 3D hyst)* | `prob_0.50` + 3D hyst | **0.7433** | **0.7076** | **0.5475** | **0.6398** | 0.7914 | 0.6189 | 10.14% (50) |

\* `E5 + E2 Assisted` explicitly combines `E5-wide` with the repository's `E2 UNet++` mirror predictions; `E5-wide` (`0.6941`) and `E5-two-view` (`0.6772`) use **zero** E2 weights.

## Directory Layout

```text
e3_e5_attention_loss/
├── README.md                              this file
├── requirements-attention.txt             Python dependencies (install PyTorch CUDA/CPU first)
├── configs/                               shared.json + E1-repro, E3, E4-*, E5-* configs
├── docs/
│   ├── E3_E5_RESULTS_CN.md                complete E3–E5 results, test evaluation & analysis (Chinese)
│   └── ATTENTION_EXPERIMENTS_CN.md        implementation, training & reproducibility notes (Chinese)
├── results/                               frozen CSVs, JSONs & summary figures (no weights/NPZs)
│   ├── e3_e4_controlled/                  E1-repro, E3, E4-fn07, E4-symmetric val/test & small-lesion CSVs
│   ├── e4_optimized/                      E4-context validation candidates & selection JSON
│   └── e5_optimization/                   E5 val selection, locked 30-case test CSVs/JSON & figures
└── src/
    └── attention_experiments/             modular Python package (models, losses, train, validate, test eval)
```

## How to Run

Run from the **repository root** with `PYTHONPATH=e3_e5_attention_loss/src` (PowerShell syntax below). Install PyTorch for your CUDA/CPU environment first, then install dependencies and build the shared `preprocessed_2d_seed42` cache:

```powershell
python -m pip install -r e3_e5_attention_loss\requirements-attention.txt
python prepare_data.py --train-dir Train
$env:PYTHONPATH = "e3_e5_attention_loss\src"

# 1) Controlled E3 & E4 experiments (E1-repro, E3, E4-fn07, E4-symmetric)
python -m attention_experiments.smoke
python -m attention_experiments.train
python -m attention_experiments.evaluate
python -m attention_experiments.figures

# 2) E4-optimized (3-slice context + hard-example phase)
python -m attention_experiments.optimize_e4
python -m attention_experiments.validate_optimized

# 3) E5 optimization (hybrid FT+wBCE, pure-CT lung ROI, widened E5-wide, E5-nested transfer)
python -m attention_experiments.optimize_e4 --experiment E5-context --run-root outputs/e5
python -m attention_experiments.e5_roi
python -m attention_experiments.train_e5_roi
python -m attention_experiments.train_e5_roi --experiment E5-wide --parent outputs/e5/E5-roi/selected.pt
python -m attention_experiments.validate_e5 --compare-e2-fusion
python -m attention_experiments.optimize_e4 --experiment E5-nested --run-root outputs/e5
python -m attention_experiments.validate_e5_transfer --run-root outputs/e5

# 4) Locked one-shot 30-case test evaluation for frozen E5 candidates
python -m attention_experiments.evaluate_e5_test --run-root outputs/e5
```

All training outputs, caches, and checkpoints write to `./outputs/` (git-ignored).

## Docs & Frozen Artifacts

- [E3–E5 完整实验结果与锁定测试集分析](docs/E3_E5_RESULTS_CN.md)
- [实现细节与复现指南](docs/ATTENTION_EXPERIMENTS_CN.md)
- [E3/E4 受控对比表](results/e3_e4_controlled/validation_test_metrics.csv) · [E3/E4 逐病例测试指标](results/e3_e4_controlled/test_per_case.csv) · [E3/E4 原生 3D 小病灶对比](results/e3_e4_controlled/small_lesion_comparison.csv)
- [E5 锁定 30 例测试集汇总表](results/e5_optimization/e5_test_metrics.csv) · [E5 双模型融合逐病例指标](results/e5_optimization/per_case_e5_dual_fusion_dice.csv) · [E5 验证冻结配置](results/e5_optimization/e5_validation_selection.json)
- 公共基线与协议：[DATA_AND_PREPROCESSING.md](../DATA_AND_PREPROCESSING.md) · [split_seed42.csv](../split_seed42.csv) · [MODEL_EXPERIMENT_PROTOCOL_CN.md](../MODEL_EXPERIMENT_PROTOCOL_CN.md) · [E1](../e1_unet/README.md) · [E2](../e2_unetpp/README.md)
