# COVID-19-20 Lung Lesion Segmentation

A course project comparing deep-learning approaches for segmenting COVID-19 lesions in chest CT. This repository is the project coordination and reproducibility hub: it contains the fixed case split and shared preprocessing method, but **does not contain CT scans, masks, or cached image data**. Each group member downloads the public data locally and prepares it with the same script and configuration.

## Project workflow

1. Download the public `Train` data from [MedOtter/COVID-19-20](https://huggingface.co/datasets/MedOtter/COVID-19-20/tree/main/Train).
2. Use [`split_seed42.csv`](split_seed42.csv) as the only case-level split: 139 train, 30 validation, 30 test.
3. Run [`prepare_data.py`](prepare_data.py) with [`preprocess_config.json`](preprocess_config.json) to create the shared 2D cache locally.
4. Build and compare the assigned models using the same split and cache. Keep the test set for the final comparison.
5. Add work on a feature branch and open a pull request to `main` so the project history, results, and report materials stay organized.

## Branch suggestions

- `junwei/e1-unet`
- `luolin/e2-unetpp`
- `shaopeng/e3-e4-attention-loss`

Use pull requests to merge completed work into `main`. Keep model weights and local datasets out of GitHub; share large artifacts through the team's approved storage.

## Data and preprocessing

See [`DATA_AND_PREPROCESSING.md`](DATA_AND_PREPROCESSING.md) for the beginner-friendly explanation and the exact reproducible command. The shared preprocessing v1 uses HU clipping `[-1000, 400]`, scales CT values to `[0,1]`, standardizes axial orientation, and resizes paired CT/mask slices to `256×256` (bilinear CT, nearest-neighbor mask). All-background slices are retained; physical spacing is recorded, not resampled.

For the current E1 baseline and the shared rules for comparing U-Net variants, see [`MODEL_EXPERIMENT_PROTOCOL_CN.md`](MODEL_EXPERIMENT_PROTOCOL_CN.md) (Chinese). It defines the shared training settings, validation-only checkpoint/threshold selection, required metrics, and explains model weights versus hyperparameters and checkpoints.

## E2: UNet++

Experiment summary and per-case metrics: [Luolin E2 note](E2_MODEL_NOTE_LUOLIN.md) and [test results](E2_test_per_case.csv).

`models/unetpp.py` implements the nested UNet++ with one final output head and no deep-supervision heads. Its defaults use 1 input/output channel, base width 16, and depth 4. `train_e2.py` trains with the E1 protocol's BCE + Soft Dice loss, AdamW, batch size 2, balanced positive/other-slice batches, train-only horizontal flips, FP16 AMP when CUDA is available, and seed 42. It selects a checkpoint and probability threshold from validation data before one final test evaluation.

Install PyTorch for your platform from the [official selector](https://pytorch.org/get-started/locally/), plus NumPy:

```powershell
python -m pip install -r .\requirements-e2.txt
```

For this RTX 4060 machine, the selected official Windows wheel is PyTorch 2.7.1 with CUDA 12.8:

```powershell
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
```

```powershell
python .\train_e2.py `
  --data-dir "D:\path\to\preprocessed_2d_seed42" `
  --output-dir "D:\path\to\e2_unetpp"
```

The output folder contains epoch checkpoints, training history, validation threshold search, the selected checkpoint, test metrics by case, and saved test predictions. Keep those outputs and all CT/cache files out of GitHub. The script's inference timing reflects the local device; the group's T4 timing should be collected through the common evaluator.

For the raw NIfTI pair audit, original-grid lesion volume table, and one CT/mask overlay per split, run [`create_data_deliverables.py`](create_data_deliverables.py). The Chinese summary is in [`DATA_PROCESSING_REPORT_CN.md`](DATA_PROCESSING_REPORT_CN.md).

Implementation details and the remaining E1 handoff needed for paired figures are documented in [`E2_IMPLEMENTATION_CN.md`](E2_IMPLEMENTATION_CN.md).

## Citation and license

Dataset source: [MedOtter/COVID-19-20](https://huggingface.co/datasets/MedOtter/COVID-19-20). CT images are CC BY 4.0 and annotations CC0 according to the dataset card. Cite:

> Roth HR, Xu Z, Tor-Díez C, et al. “Rapid artificial intelligence solutions in a pandemic — The COVID-19-20 Lung CT Lesion Segmentation Challenge.” *Medical Image Analysis*, 82:102605, 2022. doi:10.1016/j.media.2022.102605.
