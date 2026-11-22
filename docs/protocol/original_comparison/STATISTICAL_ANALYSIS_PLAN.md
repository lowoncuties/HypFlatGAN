# Statistical analysis plan

**Record version:** `1.0.0-post-m4-reconciled`  
**Reconciled:** 2026-10-23, before locked-test access or evaluation  
**Scope:** post-M4 Study 1 generator confirmation  
**Governing amendment:** `0022-post-m4-generator-focused-confirmation`  
**Frozen machine-readable plan:**
`protocols/frozen/post_m4_generator_evaluation_plan_v1.yaml`

This document describes the already frozen analysis in readable form. The
2026-10-23 reconciliation removed language inherited from the superseded
multi-geometry and out-of-fold plans; it did not change a dataset, model,
seed, endpoint, margin, aggregation, bootstrap, checkpoint, or decision rule.
If prose here and the frozen machine-readable plan differ, the frozen plan and
its provenance-bound implementation govern. Locked outcomes cannot be used to
revise this plan.

## Study design

Study 1 compares one reference and one candidate:

- reference `E/E`: Euclidean generator and Euclidean discriminator;
- candidate `H/E`: generator-side Poincare/HyperJAX components and the same
  Euclidean discriminator design; and
- terminal exponential-moving-average checkpoint at update 100,000 for every
  run.

The complete confirmatory grid contains 28 fresh trainings:

| Dataset | Seeds per arm | Independent unit | Primary corruption |
| --- | ---: | --- | --- |
| DIV2K | 3 (`1001`--`1003`) | original image | Gaussian noise |
| JSRT/BSE-JSRT | 3 (`1001`--`1003`) | original radiograph | Gaussian noise |
| LoDoPaB-CT | 3 (`1001`--`1003`) | patient | Gaussian noise |
| fastMRI knee | 5 (`2001`--`2005`) | acquisition volume | Rician magnitude noise |

The datasets are analyzed separately. There is no pooled primary effect or
single cross-dataset success declaration. LoDoPaB-CT is an exploratory medical
benchmark. fastMRI inference is volume-level and supports no patient-disjoint
claim.

## Locked evaluation

All held-out evaluations use `256 x 256` overlap-add tiles with 128-pixel
overlap and data range 1.0. The nominal condition has one deterministic
replicate. Every nonzero stochastic severity has five deterministic
replicates. Predictions are retained for reproducible quantitative and
qualitative analysis.

The primary severity grids are:

- DIV2K, JSRT, and LoDoPaB: Gaussian sigma in 8-bit units
  `[0, 5, 10, 15, 25, 35, 50, 75]`;
- fastMRI: synthetic Rician magnitude-noise sigma in 8-bit units
  `[0, 5, 10, 15, 25, 35, 50]`.

Poisson, speckle, brightness, and contrast profiles on the three core
benchmarks are secondary robustness analyses. The fastMRI Rician experiment is
a synthetic image-domain stress test, not prospective acceleration evidence.

The primary metric is PSNR. Required secondary metrics are SSIM, MS-SSIM, MAE,
and Sobel-magnitude MAE. LPIPS is a qualified secondary metric produced in its
separately frozen environment. Secondary metrics cannot replace a failed
primary decision.

## Aggregation and inferential units

Corruption replicates are first averaged within source image or slice, training
seed, and severity. For DIV2K and JSRT, the resulting original image or
radiograph is the independent unit. LoDoPaB slice metrics are averaged within
patient before inference; the within-patient median is reported only as a
sensitivity analysis. fastMRI slice metrics are averaged within acquisition
volume before inference. Each patient or volume therefore receives one weight
regardless of its slice count.

The final JSRT design is a fixed grouped holdout, not five-fold out-of-fold
inference: models train on the 191 non-test radiographs and are evaluated once
on the 50 sealed fold-0 test radiographs. Each independent unit occurs once per
training seed and model arm in the paired analysis.

## Primary effects and decisions

Each dataset has two separate predeclared primary decisions.

### Clean PSNR non-inferiority

For each seed and independent unit, the paired oriented effect is

`PSNR(H/E) - PSNR(E/E)`.

The dataset-level point estimate is the complete paired
seed-by-independent-unit mean. Clean non-inferiority is supported only when the
lower bound of its percentile 95% bootstrap interval is greater than the fixed
margin of `-0.20 dB`.

### Clean-relative degradation-AUC superiority

For each model, seed, and independent unit, direction-aware degradation is
measured relative to that model's own nominal value. For PSNR this is

`PSNR(clean) - PSNR(severity)`.

The degradation curve is integrated by the trapezoidal rule over severity
divided by maximum severity, so the coordinate runs from zero to one. The
paired robustness effect is

`degradation AUC(E/E) - degradation AUC(H/E)`.

Positive values favor H/E. Robustness superiority is supported only when the
lower bound of the percentile 95% bootstrap interval is greater than zero on
the dataset's primary corruption axis.

Clean performance and robustness are separate decisions. A favorable
robustness interval does not override failed clean non-inferiority, and a
favorable clean result does not establish robustness superiority.

## Paired crossed bootstrap

All confirmatory intervals use 10,000 paired crossed bootstrap replicates with
root seed `314159`. The implementation derives a deterministic seed from the
root seed and endpoint namespace. Within each replicate it:

1. samples the frozen set of training seeds with replacement;
2. samples the full set of independent units with replacement;
3. applies the same independent-unit draw across every sampled seed; and
4. resamples paired H/E-minus-E/E effects, preserving model pairing.

The point estimate is the mean of the complete paired matrix and the interval
uses the 2.5th and 97.5th percentiles. The analysis also records a two-sided
bootstrap p-value, standardized paired effect, positive-pair fraction, seed
count, independent-unit count, paired-observation count, and derived bootstrap
seed. Primary decisions are made from the predeclared confidence-bound rules,
not from the p-value.

No multiplicity adjustment is applied to candidate comparisons within a
dataset because the frozen Study 1 family contains exactly one candidate,
H/E. The two primary decisions remain separately labeled, and datasets are not
pooled. Secondary endpoints and sensitivity analyses are explicitly labeled
and cannot rescue a failed primary endpoint.

## JSRT image-derived anatomy and failure analysis

The JSRT secondary anatomy analysis includes the 31 annotated nodules in the
fixed 50-radiograph test set. It uses the published `2048 x 2048` coordinate
system with upper-left origin and 0.175 mm pixels. For each annotated nodule,
the native-resolution circular region has radius
`diameter_mm / (2 * 0.175)` and the perinodular annulus covers `(r, 2r]`.

The four error metrics are nodule-region MAE, perinodular-annulus MAE, absolute
nodule-to-annulus contrast error, and absolute mean Sobel-edge-energy error.
Lower is better; paired effects are `error(E/E) - error(H/E)`, so positive
values favor H/E. Nodule contrast error is the designated leading anatomical
metric, but all anatomy metrics remain secondary. Each uses the same
10,000-replicate crossed seed/radiograph bootstrap. No Holm correction is
needed because this post-M4 analysis contains only the single H/E candidate.

Qualitative cases are selected deterministically, without visual preference:

- H/E clean PSNR nearest the median;
- the lowest H/E clean PSNR, rank 1 within the prespecified worst tail;
- the largest absolute clean-PSNR disagreement between E/E and H/E;
- the largest H/E degradation in nodule contrast error; and
- the H/E seed with the largest frozen boundary-radius diagnostic, followed by
  its lowest-clean-PSNR case.

The sheet shows input, target, E/E and H/E predictions, and H/E absolute,
signed, edge, and spectrum residuals. These are image-derived preservation and
failure-analysis measurements; they do not establish anatomical or clinical
safety.

## Failure, exclusion, and reporting policy

Every launched seed is reported, including unfavorable, null, failed, or
non-finite runs. No seed is replaced after outcome observation. No dataset,
unit, severity, replicate, or metric outlier is removed because of its result.
Only a predeclared and provenance-supported technical exclusion is permitted,
and the failed identity remains in the record.

All dataset estimates, confidence intervals, sample counts, decision outcomes,
and adverse results are retained. Cross-dataset ranks, sign patterns, or
standardized summaries may be descriptive supporting evidence only. Claims
are limited to the evaluated generator-side placement, datasets, corruption
profiles, and terminal checkpoints. Study 1 does not support a general claim
for hyperbolic discriminators, clinical utility, prospective MRI acceleration,
patient-level fastMRI generalization, or universal superiority.

Synthetic Milestone 1 outputs are deterministic engineering checks and receive
no inferential or efficacy interpretation. Development results are reported as
development evidence and never substituted for the unresolved locked Study 1
result.
