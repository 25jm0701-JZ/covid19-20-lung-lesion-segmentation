# COVID-19-20 Lung Lesion Segmentation

A course project comparing deep-learning approaches for segmenting COVID-19 lesions in chest CT. This repository is the project coordination and reproducibility hub: it contains the fixed case split, the shared preprocessing method, and the per-experiment code and result tables — but **does not contain CT scans, masks, cached image data, or model weights**. Each group member downloads the public data locally and prepares it with the same script and configuration.

## Shared Data & Protocol → E1 → E2 → E3–E5

- **Shared Data & Protocol:** [preprocessing](DATA_AND_PREPROCESSING.md), [fixed split](split_seed42.csv), [experiment protocol](MODEL_EXPERIMENT_PROTOCOL_CN.md), [project handoff](PROJECT_HANDOFF_FOR_AI_CN.md).
- **E1:** [2D U-Net](e1_unet/README.md).
- **E2:** [UNet++ entry point](e2_unetpp/README.md), [experiment note](e2_unetpp/E2_MODEL_NOTE_LUOLIN.md), [results and verified comparison](e2_unetpp/E2_RESULTS_CN.md), [implementation](e2_unetpp/E2_IMPLEMENTATION_CN.md), [per-case metrics](e2_unetpp/E2_test_per_case.csv), [data processing report](e2_unetpp/DATA_PROCESSING_REPORT_CN.md).
- **E3–E5:** [Attention U-Net, Loss Ablation & E5 Optimization entry point](e3_e5_attention_loss/README.md), [complete E3–E5 results & locked test report](e3_e5_attention_loss/docs/E3_E5_RESULTS_CN.md), [implementation notes](e3_e5_attention_loss/docs/ATTENTION_EXPERIMENTS_CN.md), [E3/E4 metrics](e3_e5_attention_loss/results/e3_e4_controlled/validation_test_metrics.csv), [E5 locked test metrics](e3_e5_attention_loss/results/e5_optimization/e5_test_metrics.csv).

## Project workflow

1. Download the public `Train` data from [MedOtter/COVID-19-20](https://huggingface.co/datasets/MedOtter/COVID-19-20/tree/main/Train).
2. Use [`split_seed42.csv`](split_seed42.csv) as the only case-level split: 139 train, 30 validation, 30 test.
3. Run [`prepare_data.py`](prepare_data.py) with [`preprocess_config.json`](preprocess_config.json) to create the shared 2D cache locally (default output: `./preprocessed_2d_seed42`, git-ignored).
4. Build and compare the assigned models using the same split and cache. Keep the test set for the final comparison.
5. Add work on a feature branch and open a pull request to `main` so the project history, results, and report materials stay organized.

## Repository layout

```text
covid19-20-lung-lesion-segmentation/
├── README.md                       this file
├── DATA_AND_PREPROCESSING.md       how to build the shared cache
├── MODEL_EXPERIMENT_PROTOCOL_CN.md shared experiment rules (Chinese)
├── PROJECT_HANDOFF_FOR_AI_CN.md    project handoff + AI prompt (Chinese)
├── COMPARABILITY_CN.md             which experiments may be compared, and known deviations
├── prepare_data.py                 shared preprocessing script
├── preprocess_config.json          shared preprocessing settings (v1)
├── split_seed42.csv                the only case-level split: 139 / 30 / 30
├── create_data_deliverables.py     shared CT/mask audit and QC exports
├── e1_unet/                        E1 — standard 2D U-Net baseline
│   ├── README.md                   model, results, run commands
│   ├── configs/                    round-1 and official (round-2) configs
│   ├── docs/                       results write-up + metric protocol
│   ├── results/                    frozen CSVs/JSONs (no weights)
│   └── src/                        model, data loader, train/calibrate/evaluate/predict
├── e2_unetpp/                      E2 — UNet++ code, notes and metrics
│   ├── models/unetpp.py            network implementation
│   ├── train_e2.py                 training and evaluation entry point
│   └── README.md                   E2 run commands and result links
└── e3_e5_attention_loss/           E3–E5 — Attention U-Net, Focal Tversky ablation & E5 optimization
    ├── README.md                   models, val/test summary, run commands
    ├── configs/                    E1-repro, E3, E4-*, E5-* JSON configs
    ├── docs/                       results report & implementation notes (Chinese)
    ├── results/                    frozen val/test CSVs, JSONs & figures (no weights)
    └── src/attention_experiments/  models, losses, train/validate/test evaluation package
```

Each experiment lives in its own top-level folder (`e1_unet/`, `e2_unetpp/`, `e3_e5_attention_loss/`, …) so that
the shared files stay at the root and the E1 → E2 → E3 → E4 → E5 chain stays readable.

## Experiments

| ID | Model | Status | Validation Dice | Test Dice | Where |
|---|---|---|---:|---:|---|
| **E1-repro** | U-Net retrained on the shared recipe | **baseline** for E3/E4 (t=0.20, ep 35) | 0.6418 | **0.5821** | [`e3_e5_attention_loss/`](e3_e5_attention_loss/README.md) |
| E1 | Standard 2D U-Net (legacy recipe) | done (t=0.0005, ep 41) — recipe-superseded | 0.4513 | 0.3835 | [`e1_unet/`](e1_unet/README.md) |
| E2 | UNet++ (independent recipe) | done (t=0.05, ep 19) — **not recipe-matched**, superseded | 0.7206 | 0.6650 | [`e2_unetpp/`](e2_unetpp/README.md) |
| **E2-shared** | UNet++ on the shared recipe | **done** — no gain: −0.0717 vs E1-repro (t=0.15, ep 14) | 0.5822 | **0.5105** | [`e3_e5_attention_loss/results/e2_shared/`](e3_e5_attention_loss/results/e2_shared/) |
| E3 | Attention U-Net (BCE + Soft Dice) | **done** (threshold 0.05, epoch 28) | 0.5751 | 0.4889 | [`e3_e5_attention_loss/`](e3_e5_attention_loss/README.md) |
| E4 | Attention U-Net + Focal Tversky (`0.7/0.3`) | **done** (threshold 0.0001, epoch 47) | 0.6498 | 0.5716 | [`e3_e5_attention_loss/`](e3_e5_attention_loss/README.md) |
| E5 | Standalone `E5-wide` (Widened Att U-Net + DS) | **done** — separate Route B (`256²` pure-CT lung ROI, 3 adjacent slices, zero fusion) | 0.7217 | **0.6941** | [`e3_e5_attention_loss/`](e3_e5_attention_loss/README.md) |

All Dice values in the table use pooled voxel counts on the shared `256×256` grid. Case-macro test Dice: E1 `0.3568`, E2 `0.5949`, E1-repro `0.4950`, E2-shared `0.4088`, E3 `0.4669`, E4-fn07 `0.4731`, standalone `E5-wide` `0.5885` (zero E1/E2 weights; beats E1-repro on 27/30 cases; additional archived fusion explorations are recorded in [`e5_test_metrics.csv`](e3_e5_attention_loss/results/e5_optimization/e5_test_metrics.csv) for provenance). Sampling, Soft Dice smoothing and validation-search details are documented in [E2 implementation](e2_unetpp/E2_IMPLEMENTATION_CN.md) and [E3–E5 results](e3_e5_attention_loss/docs/E3_E5_RESULTS_CN.md).

**The comparable row set is `E1-repro / E2-shared / E3 / E4`** — identical 512-step recipe, shared cache,
same evaluation script. **Under that matched recipe UNet++ does not win**: E2-shared scores 0.5105 vs
E1-repro 0.5821 (Δ −0.0717) and early-stops at epoch 21 after plateauing from epoch 11. The earlier E2
result of 0.6650 therefore reflects its much larger training budget (6,142 steps/epoch, ~129k updates vs
`E2-shared`'s ~10.7k), not the nested skip connections.
`E1` and `E2` stay in the table only for provenance (legacy / independent recipe), and `E5` changes the input
resolution and channel count. The naive E1→E2 gap of 0.2815 must not be quoted as a structural gain. Plan
deviations and the per-experiment recipes are listed in [`COMPARABILITY_CN.md`](COMPARABILITY_CN.md) (Chinese).

Before quoting any cross-experiment gap, check the recipe behind each number and report the threshold with it.

## Branch suggestions

- `junwei/e1-unet` (merged)
- `luolin/e2-unetpp`
- `shaopeng/e3-e4-attention-loss`

Use pull requests to merge completed work into `main`. Keep model weights and local datasets out of GitHub; share large artifacts through the team's approved storage.

## Data and preprocessing

See [`DATA_AND_PREPROCESSING.md`](DATA_AND_PREPROCESSING.md) for the beginner-friendly explanation and the exact reproducible command. The shared preprocessing v1 uses HU clipping `[-1000, 400]`, scales CT values to `[0,1]`, standardizes axial orientation, and resizes paired CT/mask slices to `256×256` (bilinear CT, nearest-neighbor mask). All-background slices are retained; physical spacing is recorded, not resampled.

For the current E1 baseline and the shared rules for comparing U-Net variants, see [`MODEL_EXPERIMENT_PROTOCOL_CN.md`](MODEL_EXPERIMENT_PROTOCOL_CN.md) (Chinese). It defines the shared training settings, validation-only checkpoint/threshold selection, required metrics, and explains model weights versus hyperparameters and checkpoints.

For a concise project handoff and a copy-ready prompt for other AI assistants, see [`PROJECT_HANDOFF_FOR_AI_CN.md`](PROJECT_HANDOFF_FOR_AI_CN.md) (Chinese).

## Citation and license

Dataset source: [MedOtter/COVID-19-20](https://huggingface.co/datasets/MedOtter/COVID-19-20). CT images are CC BY 4.0 and annotations CC0 according to the dataset card. Cite:

> Roth HR, Xu Z, Tor-Díez C, et al. “Rapid artificial intelligence solutions in a pandemic — The COVID-19-20 Lung CT Lesion Segmentation Challenge.” *Medical Image Analysis*, 82:102605, 2022. doi:10.1016/j.media.2022.102605.
