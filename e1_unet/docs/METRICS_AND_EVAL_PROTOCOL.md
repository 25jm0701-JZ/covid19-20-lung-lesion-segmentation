# Metric Definition and Evaluation Protocol (E1 reference implementation)

This note fixes the measurement convention for the E1 baseline. E2 (and E3/E4) must use
the same convention, otherwise the comparison mixes model quality with metric choices.

The authoritative implementation is `src/evaluate_e1.py` (test) and
`src/calibrate_threshold_e1.py` (validation sweep). The formulas below are exactly what
those files compute.

## 1. Unit of prediction

- Input: one axial CT slice, 256×256, single channel, HU clipped to [-1000, 400] then
  scaled to [0, 1] (shared preprocessing v1).
- Output: one logit map, 256×256.
- Probability: `p = sigmoid(logit)`, computed in float32 (AMP fp16 may be used for the
  forward pass, then logits are cast to float32 before the sigmoid).
- Binary prediction at threshold `t`: `pred = p >= t`.
- Ground truth: `gt = mask >= 1` (mask is 0/1 after nearest-neighbour resizing).
- Empty (all-background) slices are **included**. They can only contribute FP or TN.

No test-time augmentation, no flipping ensemble, no connected-component filtering, no
minimum-lesion-size rule, no morphological opening/closing. A mask is used as produced by
the threshold.

## 2. Pixel counts

For one slice, with `&` / `~` applied pixel-wise:

```text
tp = count(pred &  gt)
fp = count(pred & ~gt)
fn = count(~pred & gt)
tn = count(~pred & ~gt)
```

## 3. Split-level metrics (the numbers in the report)

Sum the counts over **every slice of every case in the split**, then divide once:

```text
Dice      = 2 * TP / (2 * TP + FP + FN)
IoU       =     TP / (     TP + FP + FN)
Precision =     TP / (     TP + FP)
Recall    =     TP / (     TP + FN)
```

Equivalently Dice = 2|A∩B| / (|A| + |B|), where A is the ground-truth pixel set and B the
prediction set over the whole split. This is "pooled" / "micro" aggregation: large
lesions and cases with many slices dominate, which matches how segmentation challenges
usually report a single score.

Concrete E1 test row (t = 0.0005): TP = 260,856 · FP = 668,988 · FN = 169,613 →

- Dice = 2·260856 / (2·260856 + 668988 + 169613) = 0.3835
- IoU = 260856 / (260856 + 668988 + 169613) = 0.2373
- Precision = 260856 / (260856 + 668988) = 0.2805
- Recall = 260856 / (260856 + 169613) = 0.6060

## 4. Do not confuse it with per-case or per-slice averaging

`results/E1_balanced_softdice/test_per_case.csv` applies the same four formulas **per
case**. Those rows are diagnostics, not the split score. For E1 test:

| Aggregation | Dice |
|---|---:|
| Pooled over all pixels (the reported number) | 0.3835 |
| Mean of the 30 per-case Dice values | 0.3568 |
| Median of per-case Dice | 0.3685 |
| Min / max per-case Dice | 0.0 / 0.8046 |

The gap comes from small lesions (some cases reach Dice 0.0) and from weighting cases by
their pixel mass. If you report mean per-case Dice for E2, you must also report it for E1;
never mix the two in one table.

## 5. Threshold

A threshold is part of the model's operating point, not a detail. E1 uses `t = 0.0005`.

Why so low: the sigmoid outputs are extremely compressed toward 0; at `t = 0.5` the
validation Dice is 0 (round 1) or much lower. The threshold was chosen on the validation
split only, from this fixed grid:

```text
1e-6, 2.5e-6, 5e-6, 1e-5, 2.5e-5, 5e-5, 7.5e-5, 1e-4, 1.5e-4, 2e-4,
3e-4, 5e-4, 7.5e-4, 1e-3, 2e-3, 5e-3, 0.01, 0.025, 0.05, 0.075,
0.1, 0.15, 0.2, 0.3, 0.4, 0.5
```

Tie-breaking in `calibrate_threshold_e1.py` is `max(rows, key=(dice, precision, -threshold))`:
highest Dice, then higher Precision, then the lower threshold. This is only used to break
exact ties.

## 6. Checkpoint selection (training-time)

Checkpoints are ranked by the **positive-slice mean soft Dice** on validation, not by
thresholded Dice:

For each validation slice whose ground truth contains at least one lesion pixel:

```text
soft_dice_slice = (2 * sum(p * y) + 1) / (sum(p) + sum(y) + 1)
```

`p` is the sigmoid probability map, `y` the 0/1 mask, both float32; the sums are over all
pixels of the slice. The epoch score is the mean over those slices only (empty slices are
excluded from this selection metric, although they are still included in the reported
test/validation metrics). The `+1` smoothing makes empty-prediction slices non-degenerate
during training; it never appears in the reported Dice.

E1 round 2: epoch 31 scored best (0.342) and was saved as
`best_val_positive_soft_dice.pt`. Then a validation-only sweep over checkpoints and
thresholds picked epoch 41 with t = 0.0005 (validation Dice 0.4513), and *that* pair was
frozen for the single test evaluation.

## 7. Order of operations (must be preserved)

1. Train on the 139 training cases only; validation for early stopping/selection.
2. Freeze model + threshold using validation only.
3. Evaluate the test split **once**; no further changes to model, threshold, or
   post-processing based on test results.
4. Report: checkpoint epoch, threshold, split sizes, Dice/IoU/Precision/Recall, and the
   aggregation rule (pooled pixels).

E1 already consumed its single test evaluation. Re-running `evaluate_e1.py` reproduces it;
it must not become a tuning loop.

## 8. Reproduce

```powershell
python .\src\evaluate_e1.py `
  --config .\configs\e1_balanced_softdice.json `
  --checkpoint .\outputs\E1_balanced_softdice\last_checkpoint.pt `
  --threshold 0.0005

python .\src\calibrate_threshold_e1.py --config .\configs\e1_balanced_softdice.json
```

`evaluate_e1.py` reads the split from `preprocessed_2d_seed42/index.csv` (column
`split == "test"`), iterates cases in cache order, and accumulates TP/FP/FN directly; it
never loads the whole dataset into memory. This is why the numbers do not depend on batch
size or case order.

## 9. Comparison pitfalls

| Pitfall | Effect | Avoid by |
|---|---|---|
| Comparing at 0.5 while E1 uses 0.0005 | E1 looks far worse; the comparison measures calibration, not architecture | Select and report a per-model threshold on validation |
| Averaging per-case Dice but pooling for E2 | Scores are not comparable | Use pooled pixels for the headline table |
| Excluding empty slices | Inflates Dice and hides false positives | Include all slices; state it |
| Different cache/preprocessing | Different pixel geometry and HU range | Use the shared `preprocessed_2d_seed42` |
| Adding post-processing for one model | Improves one side only | Apply identical post-processing (E1: none) |
| Reporting 256×256 pixel areas as mm² | Wrong physical size | Resized pixel space only; no spacing resampling was applied |
| Tuning on test | Invalid test estimate | Freeze before test; evaluate once |
