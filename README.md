# COVID-19-20 Lung Lesion Segmentation

A course project comparing deep-learning approaches for segmenting COVID-19 lesions in chest CT. This repository is the project coordination and reproducibility hub: it contains the fixed case split, the shared preprocessing method, and the per-experiment code and result tables — but **does not contain CT scans, masks, cached image data, or model weights**. Each group member downloads the public data locally and prepares it with the same script and configuration.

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
├── prepare_data.py                 shared preprocessing script
├── preprocess_config.json          shared preprocessing settings (v1)
├── split_seed42.csv                the only case-level split: 139 / 30 / 30
└── e1_unet/                        E1 — standard 2D U-Net baseline
    ├── README.md                   model, results, run commands
    ├── configs/                    round-1 and official (round-2) configs
    ├── docs/                       results write-up + metric protocol
    ├── results/                    frozen CSVs/JSONs (no weights)
    └── src/                        model, data loader, train/calibrate/evaluate/predict
```

Each experiment lives in its own top-level folder (`e1_unet/`, later `e2_unetpp/`, …) so that
the shared files stay at the root and the E1 → E2 → E3 → E4 chain stays readable.

## Experiments

| ID | Model | Status | Validation Dice | Test Dice | Where |
|---|---|---|---:|---:|---|
| E1 | Standard 2D U-Net | **done** (round 2, threshold 0.0005) | 0.4513 | 0.3835 | [`e1_unet/`](e1_unet/README.md) |
| E2 | U-Net++ | in progress | — | — | branch `luolin/e2-unetpp` |
| E3 | Attention U-Net | planned | — | — | — |
| E4 | Loss ablation | planned | — | — | — |

E1 is the reference row: any new model must be trained and selected under the same rules,
and its numbers must be reported with the threshold and the aggregation used.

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
