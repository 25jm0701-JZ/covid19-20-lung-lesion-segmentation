# Part 1: Data, Preprocessing and the E1 Baseline

Zhang Junwei (2330026213)

Scope: This part covers the shared data, the fixed patient-level split, the preprocessing pipeline, and the E1-repro U-Net baseline. It ends with the handoff to the later E2, E3 and E4 model comparisons.

Note on experiment names: E1 round 1 is the early trial with test Dice 0.2893. Initial E1 is round 2, with test Dice 0.3835. E1-repro is the controlled baseline with test Dice 0.5821. Unless stated otherwise, Dice, IoU, precision and recall are pooled over all pixels of a split, not averaged per case. Thresholds are always reported with the scores.

## 1. Project and Data

The project addresses COVID-19 lung-lesion segmentation on chest CT. The input is one axial CT slice; the output is a pixel-wise lesion probability map, which is thresholded into a binary mask. The mask can be used to estimate lesion volume or lesion burden. Manual contouring is slow and reader-dependent, especially for ground-glass opacities (GGO) with hazy margins, so a reproducible pipeline is needed.

The task is difficult for three reasons. First, the lesion is small and the background dominates: only 4,947 of 13,705 axial slices (36.1%) contain lesion, and about 64% of all slices are empty. Second, GGO boundaries are gradual, so two experts may disagree on the same edge. Third, lesion size varies widely: the per-case lesion volume ranges from 1.42 mL to 1,680.30 mL, with a median of 104.96 mL, a spread of nearly 1,000 times.

The data come from MedOtter/COVID-19-20, the public training part of the COVID-19-20 Lung CT Lesion Segmentation Challenge. It contains 199 cases, each with a 3D CT volume in Hounsfield units (HU) and an aligned binary expert mask (0 for background, 1 for lesion). The 199 cases contain 13,705 axial slices. CT images are licensed under CC BY 4.0 and annotations under CC0. The official validation masks are not public and the official test set is not downloadable, so the project uses a fixed internal split of the 199 labeled cases. The trade-off is a small test set of 30 cases; the benefit is that every model is evaluated on the same cases with expert masks.

Data integrity was checked: 199/199 CT-mask pairs, 199/199 NPZ caches, and 0 case-ID overlaps between the three splits. The split is patient-level: all slices of a patient belong to exactly one split. This prevents leakage, in which slices from the same patient appear in both training and test and inflate the test score. The split file is split_seed42.csv, with seed 42. Table 1 summarises the fixed split.

**Table 1. Fixed patient-level split.**

| Split | Cases | Slices | Lesion slices | Lesion % |
|---|---:|---:|---:|---:|
| Train | 139 | 9,643 | 3,501 | 36.3% |
| Validation | 30 | 2,115 | 828 | 39.1% |
| Test | 30 | 1,947 | 618 | 31.7% |
| **Total** | **199** | **13,705** | **4,947** | **36.1%** |

A fixed split is necessary for a fair comparison. If each model used a different random split, a difference in Dice could reflect an easier set of cases rather than a better model. With one fixed test set, one set of ground-truth masks and one metric definition, the comparison can be attributed to the model. The validation set is used only for model and threshold selection; each model is evaluated on the test set once, after its checkpoint and threshold are frozen. Thresholds are always reported with the scores.

## 2. Data Preparation and Preprocessing

The split is defined by split_seed42.csv. Each row gives a case ID and its split; each case ID corresponds to one CT file and one mask file, and both follow the split of the case. A case cannot be split across sets, and no slice-level randomization is used.

Preprocessing v1 is applied by prepare_data.py and recorded in preprocess_config.json. Table 2 lists the settings.

**Table 2. Preprocessing v1 settings.**

| Step | Setting |
|---|---|
| 1. Read and orient | Reorient NIfTI CT and mask to RAS; use axial slices. |
| 2. Clip HU | [-1000, 400]; clamp, not crop. |
| 3. Normalize | (HU + 1000) / 1400 -> [0, 1]. |
| 4. Keep every slice | Include all-background slices. |
| 5. Resize | 256 x 256; CT bilinear, mask nearest; mask stays 0/1. |
| 6. Spacing | No resampling; record spacing in NPZ and index.csv. |
| 7. Augmentation | None in cache; training-only horizontal flip, p = 0.5. |

The reasons for these settings are as follows. RAS orientation avoids left-right or anterior-posterior flips across cases. The HU clamp limits the intensity range without cropping the image area. Normalization keeps the network input scale stable. Keeping every axial slice is necessary because the model must see background during training and because background slices can contribute false positives during evaluation; removing empty slices would inflate Dice. Bilinear interpolation preserves smooth CT intensity transitions, while nearest-neighbour interpolation keeps the mask binary. No spacing resampling avoids an expensive 3D interpolation that would change the geometry; all segmentation metrics are therefore computed in the 256 x 256 pixel space, not in square millimetres, while physical quantities such as lesion volume and the small-lesion cutoff are computed on the native 3D grid. Augmentation is applied online to the training split only; the cache itself is not augmented.

Each case is stored as one compressed NPZ file. The image array has shape (number of slices, 1, 256, 256) and dtype float16; the mask array has the same shape and dtype uint8. The file also stores case_id, split, slice_index, spacing_mm and source_shape. index.csv maps each case to its split, cache file, slice count, original spacing and source shape. The data loader reads cases one by one, so the full dataset is not loaded into memory. There are 199 NPZ files and 13,705 slices at 256 x 256.

The 256 x 256 size is an engineering compromise, not a claim that 256 is optimal. The initial E1 run trained on a 4 GB RTX 3050 with batch size 2; a 512 x 512 input has about four times the pixels and activations and would likely exceed memory or force batch size 1. A shared 256 x 256 cache also makes the E1-E4 comparison practical within the course schedule. The cost is that the original in-plane resolution is often 512 x 512, so 256 x 256 is a 2x downsample and small lesions are at risk. E1-repro covers only 15.96% of the 56 test small lesions and misses 47 of them completely. The later E5 route uses a lung ROI and 3-slice input to address this limitation; E5 is outside the personal scope of this part.

One caveat should be stated. The project files confirm that all models use the same preprocessing configuration (v1) and the same 256 x 256 geometry. They do not prove that caches generated on different machines are byte-identical. The Part 1 slides say "byte-identical inputs", but the E2-shared run record notes that metadata hashes differ across machines and that matching metadata text or voxel counts does not establish bitwise-identical images or masks. This report therefore says "same preprocessing configuration and same geometry", not "identical files". The point is recorded in Table 9.

## 3. The E1 Baseline Model

The input to the 2D U-Net is one axial CT slice after preprocessing: a single-channel 1 x 256 x 256 image whose pixels are normalized HU values in [0, 1]. The encoder repeatedly applies 3 x 3 convolution, batch normalization, ReLU and max pooling. Each down-step halves the resolution and doubles the number of channels; E1 uses 16, 32, 64, 128 and 256 channels at resolutions 256 x 256, 128 x 128, 64 x 64, 32 x 32 and 16 x 16. The bottleneck is the 16 x 16 feature map with 256 channels. The decoder uses transposed convolutions to upsample step by step, concatenates the matching encoder feature map through a skip connection, and applies convolutions. The skip connections return high-resolution detail to the decoder and help recover lesion boundaries. The output is a 1 x 256 x 256 logit map. At inference, a sigmoid converts each logit into a lesion probability, and a threshold converts the probability map into a binary mask.

The model is a pixel-wise binary classifier: each pixel is classified as lesion or background, and the positive pixels form the lesion mask. It does not directly output a lesion count or volume; volume must be computed on the native grid from the mask and spacing. A 2D model is used because it is much cheaper in memory and computation than a 3D model. The cost is that inter-slice continuity is ignored, so masks can flicker between adjacent slices. E1 is intended as a simple, reproducible and reasonably strong control, not as a clinical model; the 3-slice input is explored later in E5.

The original E1 is a four-level 2D U-Net with base width 16, one input channel and one output channel, and 1,942,289 trainable parameters. E1-repro uses the same architecture with one implementation difference: its convolution layers have bias, which adds 1,472 parameters and gives 1,943,761 parameters. Table 3 lists the training configuration.

**Table 3. Training configuration of E1-repro.**

| Setting | E1-repro |
|---|---|
| Input -> output | 1 x 256 x 256 -> 1 x 256 x 256 logit |
| Network | 4-level 2D U-Net; channels 16/32/64/128/256 |
| Parameters | 1,943,761 (initial E1: 1,942,289) |
| Loss | 0.5 BCEWithLogits + 0.5 Soft Dice (smooth 1.0) |
| Optimizer | AdamW; lr 1e-3; weight decay 1e-4 |
| Batch size | 2 |
| Precision | FP16 AMP |
| Sampling | one lesion + one other slice per batch, cross-case; training only |
| Augmentation | random horizontal flip, p = 0.5, training only |
| Steps per epoch | 512 |
| Max epochs | 50 |
| Early stopping | mean positive-slice soft Dice; patience 10 |
| Seed | 42; from scratch, fixed initial-weight record |
| Model / threshold selection | validation only; 29 thresholds, 1e-4 to 0.99 |
| Final test | 30 cases / 1,947 slices, once |

Some terms may need explanation. BCE (binary cross-entropy) is a pixel-wise classification loss. Soft Dice is a Dice loss computed on probabilities rather than binary masks; it is sensitive to overlap of the lesion foreground. Using half BCE and half Soft Dice gives pixel-level stability while reducing the effect of strong foreground-background imbalance. AdamW is a gradient-based optimizer; the learning rate controls the step size and weight decay limits large weights. AMP uses FP16 for part of the forward and backward pass to save memory and speed up training. A checkpoint is a saved set of weights at one epoch, and a threshold is the probability cutoff that turns a probability map into a binary mask.

Validation is used in two stages. During training, the mean soft Dice over lesion-containing validation slices is used for early stopping and for ranking checkpoints. This metric is computed on probabilities and does not depend on a threshold, which makes it suitable for comparing epochs during training. It is not the same as the final binary Dice: soft Dice measures overlap of probability maps, while binary Dice measures overlap of thresholded masks, and the two can favor different epochs. The initial E1 run illustrates this: its best soft-Dice checkpoint was epoch 31, but the final selected checkpoint was epoch 41.

After training, all candidate checkpoints are compared with all 29 thresholds on the validation set. The pair with the highest pooled validation Dice is selected. Ties are broken by a higher threshold and then by an earlier epoch. The selected checkpoint and threshold are frozen, and the test set is evaluated once. E1-repro selected epoch 35 and threshold 0.20. The value 0.20 is an operating point selected on validation, not a calibrated probability; it is lower than 0.5, which shows that 0.5 is not a natural cutoff for this model. The threshold must be reported with the score, because the same model can give different Dice at 0.5 and at 0.20.

## 4. From Initial E1 to E1-repro

E1 was run in two rounds. Table 4 compares the two records.

**Table 4. E1 round 1 versus initial E1 (round 2).**

| Item | E1 round 1 | Initial E1 (round 2) |
|---|---|---|
| Training sampling | all slices | about 50% lesion slices per batch |
| Checkpoint rule | validation Dice at 0.5 | mean positive-slice soft Dice |
| Early stop | epoch 11 | epoch 41 |
| Selected threshold | 1e-5 | 5e-4 |
| Validation Dice | 0.3380 | 0.4513 |
| Test Dice | 0.2893 | 0.3835 |
| Role | provenance | the E1 row in the main comparison |

Round 1 used all slices, early stopping on validation Dice at a fixed 0.5 threshold, and selected epoch 11 with threshold 1e-5. Its validation Dice was 0.3380 and its test Dice was 0.2893. At a 0.5 threshold the validation Dice was zero for all 11 epochs: the model assigned very low probabilities and collapsed to background. Round 2 changed only two training rules: each batch was drawn with about 50% lesion-containing slices, and checkpoint selection and early stopping used the mean soft Dice over lesion-containing validation slices. The loss, network, split and preprocessing were unchanged. Round 2 stopped at epoch 41, its best soft-Dice checkpoint was epoch 31, and the validation-only sweep selected epoch 41 with threshold 0.0005. Validation Dice was 0.4513 and test Dice was 0.3835. The test precision was still only 0.2805, so false positives remained frequent, and the very low threshold indicated poor probability calibration.

In this report, "initial E1" means round 2, the 0.3835 row. Round 1 with 0.2893 is kept only as provenance and is not compared with any later model. Table 5 compares the initial E1 and E1-repro.

**Table 5. Initial E1 versus E1-repro.**

| Item | Initial E1 | E1-repro |
|---|---|---|
| Network | 4-level U-Net, 16-256 | same; convolution layers have bias |
| Parameters | 1,942,289 | 1,943,761 |
| Steps per epoch | about 4,854 (full pass) | 512 |
| Sampling | intra-case, about 50% positive | cross-case, 1 positive + 1 background |
| Threshold grid | 26; low-threshold tie-break | 29; high-threshold tie-break |
| Selected | epoch 41, t = 0.0005 | epoch 35, t = 0.20 |
| Validation Dice | 0.4513 | 0.6418 |
| Test Dice | 0.3835 | 0.5821 |
| Test precision / recall | 0.2805 / 0.6060 | 0.5210 / 0.6596 |
| Role | initial engineering baseline | controlled row 1 |

The initial E1 is a valid engineering baseline, but it is not a suitable common reference for the later comparisons, for four reasons. First, its training recipe differs from the later unified recipe: it used about 4,854 steps per epoch (a full pass over the training data), intra-case 50% positive sampling and 26 thresholds with a low-threshold tie-break, while the unified recipe uses 512 steps per epoch, cross-case one positive plus one background slice and 29 thresholds with a high-threshold tie-break. The old E2 used yet another recipe: 6,142 steps per epoch and 139 thresholds. Comparing 0.3835 with 0.6650 would mix sampling, step count, threshold search and architecture, so the difference cannot be attributed to the model. Second, its operating point is very low: the test threshold is 0.0005, precision is 0.2805 and FP is 668,988. The score is dominated by false positives, which makes it a poor referee for architecture quality. Third, the checkpoint metric and the final metric differ: checkpoints were ranked by positive-slice soft Dice but the final score is binary pooled Dice, and the best soft-Dice epoch of 31 differs from the selected epoch of 41. Fourth, it is a single run with a single seed, with no estimate of seed variance; differences of 1-2 Dice points may be within random variation, so it is better treated as an engineering baseline than as a statistical control.

The most important point is that the initial E1 and E1-repro have almost the same network structure. If the same structure can move from 0.3835 to 0.5821 under a different training and selection protocol, the difference of about 19.9 Dice points must come from the recipe, the selection and threshold rules, and the operating point, not from the network architecture. The project has not run a single-factor ablation, so this report does not assign the 19.9 points to any one factor.

E1-repro puts the same U-Net into the same experimental framework as E3/E4. It uses the same split_seed42 (139/30/30), the same preprocessing v1, the same 256 x 256 geometry, and the same recipe: 512 steps per epoch, batch size 2, AdamW with learning rate 1e-3 and weight decay 1e-4, FP16, horizontal flip 0.5, seed 42, and 29-threshold validation-only selection with one test evaluation. The network is still a four-level U-Net with 16-256 channels. Its convolution layers have bias, so it has 1,943,761 parameters, 1,472 more than the initial E1. The selected checkpoint is epoch 35 and the selected threshold is 0.20. Validation pooled Dice is 0.6418 and test pooled Dice is 0.5821.

The phrase "same recipe" means the same unified recipe as the E3/E4 controlled experiments, not the same recipe as the initial E1. E1-repro and the initial E1 are two different experiment records, and 0.3835 and 0.5821 must not be treated as two evaluations of one model.

One record needs correction. Section 3.1 of E1_E5_REPORT_CN.md says the low initial-E1 score was caused by "a threshold that was too low and an insufficient update budget". This conflicts with Section 5 of the same report and with STORY_CN.md: the initial E1 used about 4,854 steps per epoch times 41 epochs, or about 199,000 updates, while E1-repro used 512 times 35, or about 17,900 updates. The initial E1 therefore had about 11 times more updates, not fewer. "Insufficient update budget" cannot explain its low score. A safer statement is "different sampling, threshold and selection rules, and operating point", with the exact attribution pending verification.

## 5. Results and Handoff

Table 6 defines the metrics. TP (true positive) is a predicted lesion pixel that is also lesion in the ground truth; FP (false positive) is a predicted lesion pixel that is background; FN (false negative) is a ground-truth lesion pixel that is predicted as background.

**Table 6. Metric definitions.**

| Metric | Formula | Meaning |
|---|---|---|
| Dice | 2 x TP / (2 x TP + FP + FN) | overlap; 1 is perfect |
| IoU | TP / (TP + FP + FN) | stricter overlap |
| Precision | TP / (TP + FP) | false positives |
| Recall | TP / (TP + FN) | missed lesions |
| Macro Dice | mean of per-case Dice | equal case weight |
| Small-lesion coverage | mean per-lesion coverage | not a detection rate |

The main comparison uses pooled metrics: TP, FP and FN are summed over every pixel of every slice of every case in the split, and the formulas are applied once. This gives more weight to large lesions and to cases with many slices, and it is close to the common reporting convention in segmentation challenges. Pooled and macro are different: E1-repro has pooled test Dice 0.5821 but 30-case macro Dice 0.4950. Both are valid, but they must not be treated as the same metric.

The small-lesion definition uses the native 3D grid. Connected lesion components are extracted with 26-connectivity, and the cutoff is the lower quartile of the 1,115 training lesion volumes, Q1 = 505.464 mm3. The test set contains 56 small lesions in 18 cases. The reported small-lesion coverage of 15.96% is the equal-weight mean coverage of these 56 lesions; "47/56 missed" means 47 lesions have zero coverage. This is not a detection rate, and a high Dice does not imply that small lesions were found.

Table 7 reports the E1-repro results at threshold 0.20, selected on validation and frozen before test.

**Table 7. E1-repro validation and test results.**

| Split | Cases / slices | Threshold | Dice | IoU | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 30 / 2,115 | 0.20 | 0.6418 | 0.4725 | 0.6564 | 0.6278 |
| **Test** | **30 / 1,947** | **0.20** | **0.5821** | **0.4106** | **0.5210** | **0.6596** |

The test pooled confusion matrix is TP = 283,922, FP = 261,051 and FN = 146,547. Substituting these counts gives Dice = 2 x 283,922 / (2 x 283,922 + 261,051 + 146,547) = 0.5821, IoU = 283,922 / (283,922 + 261,051 + 146,547) = 0.4106, precision = 283,922 / (283,922 + 261,051) = 0.5210, and recall = 283,922 / (283,922 + 146,547) = 0.6596.

The validation Dice is about 6 points higher than the test Dice (0.6418 versus 0.5821), which suggests that the test cases are somewhat harder or differently distributed than the validation cases. The main comparison uses the test result; validation is used only for model and threshold selection. The 30-case macro Dice is 0.4950, lower than the pooled 0.5821, which shows that the pixel mass differs across cases and that cases with more pixels have more weight in the pooled metric. The small-lesion coverage is 15.96%, with 47 of 56 test small lesions completely missed; this is one of the main limitations of the 256 x 256 single-slice input.

As a check on the operating point, the same checkpoint evaluated at a fixed 0.5 threshold gives test Dice 0.5851 (IoU 0.4136, precision 0.5412, recall 0.6368), almost the same as the validation-selected 0.20 threshold. The main result is therefore not produced by choosing an unusually favorable threshold. The main comparison still follows the validation-locked threshold convention, and the 0.5 result is reported only as a supplementary check.

Compared with the initial E1, E1-repro reduces false positives strongly: FP falls from 668,988 to 261,051, FN falls from 169,613 to 146,547, and TP rises from 260,856 to 283,922. The improvement is therefore mainly a reduction of false positives rather than a large increase in recall; recall rises only from 0.6060 to 0.6596, while precision rises from 0.2805 to 0.5210.

Table 8 places E1-repro in the team's controlled comparison. This is team context, not the author's personal work.

**Table 8. Team controlled comparison (context only).**

| Model | Test Dice | Difference vs E1-repro | Note |
|---|---:|---:|---|
| E1-repro | 0.5821 | - | U-Net baseline |
| E2-shared | 0.5105 | -0.0717 | UNet++ on the shared recipe |
| E3 | 0.4889 | -0.0932 | Attention U-Net, BCE + Dice |
| E4-fn07 | 0.5716 | -0.0105 | Attention + Focal Tversky 0.7/0.3 |
| E4-symmetric | 0.4846 | -0.0975 | symmetric control |

All controlled variants are below E1-repro. E4-fn07 is the closest (1.05 Dice points below), E2-shared is 7.17 points below, and E3 is 9.32 points below. E5-wide's 0.6941 comes from a lung ROI, 3-channel input and a different training pipeline; it is a separate route and cannot be placed in the 256 x 256 single-slice comparison. The design, training and results of E2, E3, E4 and E5 belong to Luolin Liu and Chen Shaopeng, not to this part. This report does not claim their gains or conclusions as the author's personal work.

For the later comparison, E1-repro fixes the common starting point: the same 199 patients and 139/30/30 patient-level split, the same preprocessing configuration (HU window, normalization, all slices, 256 x 256, bilinear CT, nearest mask, no spacing resampling), the same 512-step recipe, the same validation-only checkpoint and threshold selection, the same pooled metrics, and one test evaluation per model. The limitations should be stated. The baseline is a single run with a single seed, without variance estimates, so differences of 1-2 Dice points may be within random variation. It is a 2D slice model with no inter-slice context. The 256 x 256 input is a 2x in-plane downsample and small lesions are easily lost. The threshold is an operating point, not a calibrated probability. The test set has only 30 cases and is evaluated once per model, so the test score has sampling uncertainty. Finally, cross-machine cache identity has not been verified.

## 6. Personal Scope

My assigned scope is data and preprocessing, the initial E1 baseline, and the reproducible setup of the E1 baseline. The concrete work includes the following.

1. Data organization and quality control: assembling the 199 CT-mask pairs, executing and checking the 139/30/30 patient-level split in split_seed42.csv, confirming 199/199 pairs and 0 case-ID overlaps, and generating and checking the 199 NPZ caches with 13,705 slices.

2. Preprocessing v1: implementing and documenting the RAS orientation, HU window [-1000, 400], normalization to [0, 1], retention of all slices, 256 x 256 resizing with bilinear CT and nearest-neighbour mask, no spacing resampling, and no in-cache augmentation in preprocess_config.json.

3. The initial E1 baseline: implementing and maintaining the standard 2D U-Net training, validation and test code; running and documenting E1 round 1 (0.2893) and round 2 (0.3835); and recording checkpoints, thresholds, per-case results and failure cases.

4. E1 evaluation and selection rules: fixing the definitions of pooled Dice, IoU, precision and recall; distinguishing pooled from macro; implementing validation-only checkpoint and threshold selection with one test evaluation; and recording these rules in the E1 metric and experiment protocol documents.

5. Baseline reproducibility and handoff: fixing the seed, split, cache version, training configuration and result tables; handing E1-repro to the later E2/E3/E4 comparison as the first row of the controlled comparison; and stating which numbers can and cannot be compared.

The following work is not mine. The rerun of E1-repro is recorded under Chen Shaopeng in the division table in Section 2 of E1_E5_REPORT_CN.md. I am responsible for the data and preprocessing it uses, the initial E1, and the E1 metric and selection rules; the baseline setup and result reporting belong to this part, but the rerun execution itself is not my independent model work. If the actual division differs from the table, the group record should be followed; this point is pending verification. E2 (UNet++) is Luolin Liu's work; its architecture, training recipe, threshold search and 0.6650 result are not mine. E3 (Attention U-Net), E4 (Focal Tversky) and E5 (Route B) are Chen Shaopeng's work; their design, training, fusion and results are not mine, and this report cites them only as handoff context. The unified recipe shared.json and the E3-E5 training framework are team assets; I use the E1-repro baseline row they record but do not claim authorship of that code. The later comparison conclusions, such as "structure gives no gain" and "E5 is a separate route", are team conclusions; this part only explains where the baseline comes from and how the comparison starts.

In one sentence: I am responsible for turning the 199 raw CT cases into a shared data foundation and for bringing the plain 2D U-Net to a reproducible, handoff-ready baseline. E1-repro's 0.5821 is the starting point for the team's later comparison, not a personal contribution to E2-E5.

## 7. Notes on Records and Items to Verify

Table 9 records the current status of the few items where the project files are not fully consistent.

**Table 9. Record status and ownership.**

| Item | Current status | Owner / next step |
|---|---|---|
| E1-repro parameters | 1,943,761; PPT corrected on 2026-12-13 | Part 1; no action |
| Small-lesion cutoff | 505.464 mm3; PPT notes corrected on 2026-12-13 | Part 1; no action |
| "Insufficient update budget" | not used; initial E1 about 199k updates, E1-repro about 17.9k | team; exact attribution pending |
| "Byte-identical inputs" | not claimed; same configuration and geometry only | team; byte-level check pending |
| "Same recipe" | means the E3/E4 unified recipe, not the initial E1 recipe | clarified; no action |
| E1-repro execution | recorded under Chen Shaopeng in the division table | team; verify if needed |
| E5 input size | main now uses 256 x 256 ROI (PR #4 merged as bc52550); PPT still has old 384 x 384 | E5 owner; update PPT wording |
| Naming | old PPT footer said E1 0.5821; corrected to E1-repro | Part 1; no action |

The E5 input-size item is now resolved in the repository: PR #4 was merged as bc52550 on 2026-12-13, and main uses the 256 x 256 pure-CT lung ROI + 3 adjacent slices wording. The only remaining E5 item is the PPT, which still has 384 x 384 in a few places; the E5 owner can update it when writing the E5 report. This part does not quote the E5 input size. The PPT values for E1-repro parameters and the small-lesion cutoff were corrected on 2026-12-13. All other numbers in this report come from the frozen result files.

## 8. Sources

Table 10 lists the project files used to check the numbers, definitions and statements in this report. Paths are relative to the project root.

**Table 10. Project files used for verification.**

| Purpose | File |
|---|---|
| Part 1 slides and speaker notes | NNDL.pptx |
| Project conclusions, E1/E1-repro division and results | E1_E5_REPORT_CN.md |
| Timeline, update counts and comparison boundaries | STORY_CN.md |
| Fixed split, preprocessing v1, cache rules | _repo_work/DATA_AND_PREPROCESSING.md |
| E1 training and selection protocol | _repo_work/MODEL_EXPERIMENT_PROTOCOL_CN.md |
| E1 two-round results and checkpoint provenance | _repo_work/e1_unet/docs/E1_RESULTS_EN.md |
| Metric definitions and pooled/macro distinction | _repo_work/e1_unet/docs/METRICS_AND_EVAL_PROTOCOL.md |
| E1 result table and caveats | _repo_work/e1_unet/README.md |
| E1 initial test metrics | _repo_work/e1_unet/results/E1_balanced_softdice/test_summary.json |
| E1 initial validation sweep | _repo_work/e1_unet/results/E1_balanced_softdice/validation_threshold_sweep.json |
| E1/E1-repro recipe differences and comparability | _repo_work/COMPARABILITY_CN.md |
| Shared 512-step recipe | _repo_work/e3_e5_attention_loss/configs/shared.json |
| E1-repro configuration | _repo_work/e3_e5_attention_loss/configs/E1-repro.json |
| E1-repro selected checkpoint and validation metrics | _repo_work/e3_e5_attention_loss/results/e3_e4_controlled/locked_selection.json |
| E1-repro test metrics, TP/FP/FN, macro and small lesions | _repo_work/e3_e5_attention_loss/results/e3_e4_controlled/summary.json |
| E1-repro result row and E1-E5 comparison | _repo_work/e3_e5_attention_loss/docs/E3_E5_RESULTS_CN.md |
| E1-repro parameter count | _repo_work/e3_e5_attention_loss/README.md |
| 199 pairs, split and cache notes | shared data package README (local data package) |
| Preprocessing v1 configuration | preprocess_config.json (local cache) |
| Cache index for split and slice counts | index.csv (local cache) |
| Data quality report | reports/sources/data_quality_report.json |
| Split slice counts | _repo_work/e2_unetpp/DATA_PROCESSING_REPORT_CN.md |
| Per-case lesion volume | reports/sources/case_volumes.json |
| Project division and E1 rules | _repo_work/PROJECT_HANDOFF_FOR_AI_CN.md |
| Cross-machine cache note | _repo_work/e3_e5_attention_loss/results/e2_shared/run_report.json |

Data, caches and weights are not stored in the repository.
