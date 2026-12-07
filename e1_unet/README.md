# E1 — Standard 2D U-Net baseline

E1 is the reference model of the project: a plain 2D U-Net applied slice by slice to the
shared 256×256 cache. This folder holds the code that produced the numbers, the frozen
result tables, and the metric definition used for the E1/E2 comparison.

## Layout

```text
e1_unet/
├── README.md                 this file
├── configs/
│   ├── e1_balanced_softdice.json   official run (round 2)
│   └── e1.json                     round 1, kept for provenance
├── docs/
│   ├── E1_RESULTS_EN.md            both rounds, epoch/threshold provenance
│   └── METRICS_AND_EVAL_PROTOCOL.md formal metric + selection definitions
├── results/
│   └── E1_balanced_softdice/
│       ├── test_summary.json              official test metrics
│       ├── test_per_case.csv              per-case test Dice/IoU/Precision/Recall
│       ├── training_log.csv               41 epochs, train/val metrics
│       ├── validation_threshold_sweep.csv 26 thresholds × 3 candidate checkpoints
│       ├── validation_threshold_sweep.json selected checkpoint + threshold
│       ├── test_slice_visualization.png   CT / label / prediction / overlay example
│       └── test_slice_visualization.json  which case/slice that example used
└── src/
    ├── unet.py                     model definition
    ├── data.py                     streaming reader for the shared NPZ cache
    ├── train_e1.py                 training loop
    ├── calibrate_threshold_e1.py   validation-only checkpoint/threshold sweep
    ├── evaluate_e1.py              one-time test evaluation
    ├── predict_masks.py            per-case mask export (for E1/E2 figures)
    └── make_test_visualization_e1.py  single-slice 4-panel figure
```

**Checkpoints are not stored in GitHub.** Training writes `last_checkpoint.pt` and
`best_val_positive_soft_dice.pt` into `results/E1_balanced_softdice/` (ignored by
`.gitignore`, ~23 MB each). Get them from the team's artifact storage, or retrain.

## Results

Model: 4-level 2D U-Net, base channels 16, 1 input / 1 output channel, **1,942,289**
parameters. Loss `0.5·BCEWithLogits + 0.5·soft Dice`, AdamW (lr 1e-3, wd 1e-4), batch 2,
AMP fp16, random horizontal flip on the training split only.

Split: 139 train / 30 validation / 30 test cases (`split_seed42`).

| Split | Cases | Slices | Threshold | Dice | IoU | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 30 | 2,115 | 0.0005 | 0.4513 | 0.2914 | 0.4968 | 0.4134 |
| Test | 30 | 1,947 | 0.0005 | 0.3835 | 0.2373 | 0.2805 | 0.6060 |

Pooled pixel counts — test: TP 260,856 · FP 668,988 · FN 169,613;
validation: TP 236,540 · FP 239,609 · FN 335,635.

![E1 on a test slice](results/E1_balanced_softdice/test_slice_visualization.png)

*`volume-covid19-A-0031`, slice 35 — CT, ground truth, prediction at t = 0.0005, overlay
(green = label, red = prediction, yellow = overlap).*

> The operating threshold is **0.0005**, not 0.5. The model's probabilities are poorly
> calibrated (almost all background pixels get tiny values), so a 0.5-threshold E1 row
> only makes sense as a "no calibration" baseline. Always report the threshold.

Selected checkpoint: `last_checkpoint.pt`, epoch 41 (early stopping at 41).
`best_val_positive_soft_dice.pt` (epoch 31) is the best *soft-Dice* checkpoint but was
**not** the one selected by the protocol — do not swap it in silently when comparing
against E2.

## How to run

Prerequisite: the shared cache created by the root `prepare_data.py`
(`preprocessed_2d_seed42/` with `index.csv` at the repository root). The configs point at
`../preprocessed_2d_seed42`, i.e. one level above `e1_unet/`; if your cache lives
elsewhere, pass `--cache-dir` explicitly.

```powershell
# from the repository root

# 1) train the official run (~90 min on an RTX 3050 4 GB)
python e1_unet\src\train_e1.py --config e1_unet\configs\e1_balanced_softdice.json

# 2) validation-only checkpoint/threshold sweep (writes validation_threshold_sweep.*)
python e1_unet\src\calibrate_threshold_e1.py --config e1_unet\configs\e1_balanced_softdice.json

# 3) one-time test evaluation (writes test_summary.json / test_per_case.csv)
python e1_unet\src\evaluate_e1.py --config e1_unet\configs\e1_balanced_softdice.json `
  --checkpoint e1_unet\results\E1_balanced_softdice\last_checkpoint.pt --threshold 0.0005

# 4) export masks for a figure
python e1_unet\src\predict_masks.py `
  --checkpoint e1_unet\results\E1_balanced_softdice\last_checkpoint.pt `
  --cache-dir .\preprocessed_2d_seed42 --split test --threshold 0.0005 --out-dir .\e1_preds
```

Steps 2 and 3 overwrite the committed files in `results/E1_balanced_softdice/`; run them
on a copy if you want to keep the shipped numbers untouched.

Tested with Python 3.11, PyTorch 2.11 (CPU or CUDA). CPU inference is a few ms per slice.

## Metrics

For a threshold `t`, `pred = sigmoid(logit) >= t`, and TP/FP/FN are **pooled over every
pixel of every slice of every case** in the split before dividing:

- Dice = 2·TP / (2·TP + FP + FN)
- IoU = TP / (TP + FP + FN)
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)

The pooled test Dice (0.3835) is not the mean of per-case Dice (0.3568, median 0.3685,
min 0.0 on 3 cases, max 0.8046). State which aggregation you report. Details:
[`docs/METRICS_AND_EVAL_PROTOCOL.md`](docs/METRICS_AND_EVAL_PROTOCOL.md).

## Checklist for comparing E1 with E2/E3

1. Same split (`split_seed42`), same cache, same 256×256 geometry.
2. Select checkpoint and threshold on **validation only**; never on test.
3. Report the threshold with every number.
4. Use the pooled formulas above for both models, or state the aggregation.
5. Keep post-processing identical (E1 used none: no connected components, no minimum
   lesion size, no test-time augmentation).
6. E1's test split was already evaluated once. Do not tune on those images.

## Caveats

- 2D slice-wise model: no inter-slice context, masks can flicker between neighbours.
- Low test precision (0.2805), high recall (0.6060): the operating point is deliberately
  recall-leaning.
- 0.0005 is a data-driven operating point, not a calibrated probability.
- Metrics are computed at 256×256 in resized pixel space, not in mm² — do not convert
  predicted pixel areas into lesion volumes.
- Round 1 (fixed 0.5 threshold, no positive-slice sampling) reached test Dice 0.2893 and is
  superseded; see [`docs/E1_RESULTS_EN.md`](docs/E1_RESULTS_EN.md).

## Provenance

- Training: AdamW, lr 1e-3, weight decay 1e-4, batch 2, AMP fp16, random horizontal flip
  on the training split only, `0.5·BCEWithLogits + 0.5·soft Dice`, max 50 epochs,
  early-stopping patience 10 on positive-slice validation soft Dice. Stopped at epoch 41;
  ~89 minutes on an RTX 3050 4 GB.
- Selection: 26 thresholds from 1e-6 to 0.5 compared on the 30 validation cases for three
  candidate checkpoints; best tuple by (Dice, Precision, lower threshold).
- Test: single evaluation of the frozen choice (epoch 41, t = 0.0005).
- `predict_masks.py` was added for the handoff; the other files are the code that produced
  the numbers.
