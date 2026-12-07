# E1 Results (English summary)

Two runs of the standard 2D U-Net were completed on the fixed split. Round 2 is the
current baseline; round 1 is kept for provenance because earlier drafts quoted its
numbers.

Model in both rounds: 4-level 2D U-Net, base channels 16, 1 input / 1 output channel,
1,942,289 parameters. Loss 0.5·BCEWithLogits + 0.5·soft Dice. AdamW, lr 1e-3, weight
decay 1e-4, batch 2, AMP, random horizontal flip on the training split only. All slices
(including empty ones) are kept. No spacing resampling; shared 256×256 cache v1.

Split: 139 train / 30 validation / 30 test cases (`split_seed42`).

## Round 1 — fixed 0.5 threshold, no positive-slice sampling

- Early stopping at epoch 11 (patience 10 on validation Dice @ 0.5).
- With the fixed 0.5 threshold, validation Dice was **0** for all 11 epochs. Probabilities
  were extremely low, so the validation split was used to compare checkpoints and
  thresholds instead.
- Validation-only sweep selected epoch 11 with t = 1e-5.
- Test evaluated once (30 cases / 1,947 slices).

| Split | Threshold | Dice | IoU | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Validation | 1e-5 | 0.3380 | 0.2034 | 0.3283 | 0.3484 |
| Test | 1e-5 | 0.2893 | 0.1691 | 0.2107 | 0.4616 |

Round 1 is superseded: it shows the model can learn something but is dominated by
background and needs an extremely low operating threshold.

## Round 2 — positive-slice sampling + positive-slice soft-Dice checkpoint selection

Only two training-rule changes versus round 1: each training batch is drawn with a target
50/50 mix of lesion-containing and other slices (with replacement, training split only),
and model saving/early stopping use the mean soft Dice over validation slices that contain
lesion. Loss, architecture, split, and preprocessing are unchanged.

- Early stopping at epoch 41; training + validation took ~89 minutes on an RTX 3050 4 GB.
- Best positive-slice soft Dice: epoch 31 (0.342) → `best_val_positive_soft_dice.pt`.
- That checkpoint's own validation Dice at 0.5 is 0.407; the best validation Dice at 0.5
  across epochs is epoch 40 (0.514). Different criteria favour different epochs — this is
  exactly why the protocol fixes one selection rule.
- Validation-only checkpoint/threshold sweep then chose **epoch 41, t = 0.0005**
  (validation Dice 0.4513).
- Test evaluated once with that frozen pair.

| Split | Threshold | Dice | IoU | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Validation | 5e-4 | 0.4513 | 0.2914 | 0.4968 | 0.4134 |
| Test | 5e-4 | 0.3835 | 0.2373 | 0.2805 | 0.6060 |

Test pooled counts: TP 260,856 · FP 668,988 · FN 169,613. Validation pooled counts:
TP 236,540 · FP 239,609 · FN 335,635.

Per-case test spread (30 cases): mean Dice 0.3568, median 0.3685, min 0.0 (3 cases),
max 0.8046 (best: `volume-covid19-A-0038`, 0.8046; worst: `volume-covid19-A-0237`, 0.0).
The pooled test Dice (0.3835) is higher than the mean per-case Dice because case-level
pixel mass differs.

## Interpretation

- Positive-slice sampling + soft-Dice selection raised test Dice from 0.2893 to 0.3835
  (+0.094), i.e. the model stopped collapsing to background. The gain is real but modest.
- Precision remains low (0.2805 on test): the model still fires on non-lesion areas, and
  the operating point deliberately favours recall.
- The selected threshold (0.0005) is far below 0.5, which is a calibration failure, not a
  modelling trick. Always report the threshold with the score.
- Because round 2 changed the training sampling rule, E2/E3 must retrain with the same
  rule before being compared with these numbers. If the group instead keeps round 1 as
  the baseline, use the round-1 row — just never mix rows from different rounds in one
  table.

## Artifacts

| File | Meaning |
|---|---|
| `results/E1_balanced_softdice/last_checkpoint.pt` | Round 2, epoch 41 — the official E1 model (**not in git**, ~23 MB, write it locally with `train_e1.py`) |
| `results/E1_balanced_softdice/best_val_positive_soft_dice.pt` | Round 2, epoch 31 — best soft Dice, reference only (**not in git**) |
| `results/E1_balanced_softdice/training_log.csv` | 41 epochs, train/val loss, Dice, soft Dice, IoU/P/R, seconds |
| `results/E1_balanced_softdice/validation_threshold_sweep.csv` | 26 thresholds × 3 candidate checkpoints on validation |
| `results/E1_balanced_softdice/validation_threshold_sweep.json` | The selected checkpoint/threshold and its validation metrics |
| `results/E1_balanced_softdice/test_summary.json` | Official test metrics |
| `results/E1_balanced_softdice/test_per_case.csv` | Per-case test Dice/IoU/Precision/Recall |
| `results/E1_balanced_softdice/test_slice_visualization.png` | CT / label / prediction / overlay for `volume-covid19-A-0031`, slice 35 |

Per-case binary masks at t = 0.0005 (`preds/E1_epoch41_thr0.0005/{val,test}/`) are not
shipped either; regenerate them with `src/predict_masks.py` (git-ignored `preds/` folder).

Note: the round-1 run directory (`results/E1/`) is not shipped; only its numbers are
quoted above. All shipped artifacts belong to round 2, which is the current baseline.
