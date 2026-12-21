# History of the follow-up study

This record holds the account of how the follow-up study was run: how its blocks were added, the deviations from the written plans, the acceptance of the faster trainer, and the reasoning behind controls that the paper reports only briefly. The paper's supplement keeps the disclosures its claims depend on; the longer account is here. The dated protocol of every block is in `followup/`, and `../reproducibility.md` maps those records to the blocks.

All intervals are 95%. Square brackets give the paired crossed bootstrap interval and parentheses the random-effects interval. Positive contrasts favor the first-named arm. δ = 1.9 dB is the margin on bone suppression (JSRT).

---

## 1. How the blocks were added

The follow-up study ran in blocks. Each block's arms, seeds and readings were written down before its runs. All blocks reuse the test sets of the 28-model comparison, which had already been evaluated. The rules therefore guard against flexible analysis within a block, not against the choice of blocks.

- Only the first three blocks were fixed before any follow-up result was known. The other 20 were added after interim results, including the four of the Euclidean block, and seven of them responded directly to a result:
  - more LoDoPaB-CT seeds were added after a flat seed collapsed;
  - the LoDoPaB-CT comparison of C0 with C1 in the same implementation was added after the first two valid C1 seeds had degraded less than every flat seed;
  - a later block (R = 2, affine normalization, more A12 and A23 seeds) was added after the authors reviewed a draft of the results;
  - the Euclidean arms of Section 10 were added after all main results were known;
  - a paired replication of the LoDoPaB-CT comparison of C0 with C1 on five new seeds was added because that comparison was unpaired, came from seeds added after interim results and had an interval that barely excluded zero. It was the first LoDoPaB-CT block whose seeds, pairing, readings and analysis script were all fixed before its runs; it is analysed on its own and reuses the LoDoPaB-CT test set (`followup/r1c_confirmatory_ct.md`);
  - a replication of C0, C1, E/E and E/E+scal. on bone suppression on five new seeds, the same in all four arms, was added because the follow-up study had grown after interim results. It was fixed when all results but those of the LoDoPaB-CT replication were known. It is the only JSRT block whose seeds, pairing, readings and analysis script were all fixed before its runs; it is analysed on its own and reuses the JSRT test set (`followup/r1c_replication_jsrt.md`);
  - the last block, a test of the feature down-scaling on LoDoPaB-CT, was added because E/E+scal. had been trained on bone suppression only, so the paper had to state that the down-scaling was untested on low-dose CT. It trains E/E and E/E+scal. on the five seeds of the paired replication, whose C0 and C1 runs serve as reference arms. It was fixed when all earlier results were known, including those of the reference arms on these seeds; its record lists what had been seen. Its arms, seeds, readings and analysis script were all fixed before its runs; it is analysed on its own and reuses the LoDoPaB-CT test set (`followup/r1c_downscaling_ct.md`).
- Interim looks did not change any rule.
- The follow-up study asked about bone suppression, where E/E had collapsed in every seed of the comparison and H/E in none, and later about low-dose CT. DIV2K, where H/E degraded more than E/E, served as a negative-control task for the flat network. fastMRI, where both arms mostly collapsed, was not followed up.

---

## 2. Deviations from the written plans

| # | Deviation | When | Reason |
|---|---|---|---|
| 1 | AUC levels at equal spacing j/L; the written plan described σ/σ_max | evaluation code fixed before testing | The evaluation code recorded the level index, and all verdicts use it. With levels at σ/75 no verdict changes and three secondary estimates near zero change sign. |
| 2 | The reduced-form trainer was accepted on the forward and gradient checks although two criteria on short test trainings failed | before any run with R > 0 | The original trainer misses the same criteria against itself under a change of matrix-multiplication precision. The training-level check (arm C1) was kept binding and passed (Section 3). |
| 3 | One block was declared the final training block; later blocks were added | after interim results | To address open design questions. Every later block is marked in Section 11 below, and the paper's Table II marks the runs added after interim results. |
| 4 | Three planned arms were not run: intermediate curvatures (R = 0.25 and 0.5), a squashing control (E/E with a matched radial squashing of its normalized features) and E/E retrained in the reduced-form trainer | before their runs | The intermediate curvatures required at most 4 h per run, which the reduced-form runs at R > 0 exceeded (4.4 h for C1); R = 0.5 was later run in its own block. The squashing control was to run only if the flat network lost the robustness, which it did not. E/E was not retrained because the two trainers share the optimizer step, so A4 already differs from E/E only in its forward computation. |
| 5 | One replacement seed (1006) for C1 seed 1005 on LoDoPaB-CT | after seed 1005 failed validity, before seed 1006 ran | Seed 1005 never trained (Section 8). The replacement was declared without inspecting its initialization, and no further replacement was allowed. |
| 6 | Unpaired bootstrap for C0 vs C1 over all LoDoPaB-CT seeds; pairing over shared seeds for the eight JSRT seeds | after the per-seed values, before any contrast was computed | The arms share at most one seed on LoDoPaB-CT. Conclusions are unqualified only where the random-effects interval agrees. |
| 7 | Half-knob block moved: R = 0.5 added on LoDoPaB-CT, R = 0.25 withdrawn | after the LoDoPaB-CT C0 vs C1 result, before any of its runs | The endpoints differed on LoDoPaB-CT. The reading is descriptive, with no verdict. |
| 8 | Zero-bias control reported as failed | after its results | Its rules had no validity criterion, and all seeds fall below the identity map. No conclusion is drawn from it. |

Runs interrupted by infrastructure failures were restarted from scratch with unchanged settings. Ablation A2 was dropped to keep a block's size and reinstated with its original definition and readings before its runs (authors' decision); it is evaluated on its two valid seeds.

The dated entries are in `followup/r1c_deviations.md`.

In the down-scaling test on LoDoPaB-CT (Section 11, block 23), two events fell under the rule on interrupted runs that its protocol had fixed before the runs. Neither changed a scientific setting, and no result of the block had been opened at either time:
- the evaluation of E/E seed 3001 was cut off when the queue's session on the server ended (cause not established; no error of the run) and was repeated from the same final checkpoint;
- the five E/E+scal. runs stopped at start, before any data were loaded, because the trainer's check of the CT environment did not accept their source tree. They were repeated with the same configurations and seeds in an environment built for that tree with the same package versions. The dated entry is in `followup/r1c_downscaling_ct_deviations.md`.

---

## 3. Acceptance of the reduced-form trainer

Before any run with R > 0, the reduced-form trainer at R = 1 was compared with the original trainer on one JSRT batch, at the calibrated initialization and at a trained checkpoint. Outputs and gradients agreed to float64 rounding, and at the training precision the reduced form was closer to the float64 reference than the original trainer's own float32 run.

Two planned criteria based on short test trainings could not be met: the training curves of these generators diverge under rounding-level changes, even for the original trainer. The new trainer was therefore accepted on the forward and gradient checks (deviation 2).

A training-level check was binding instead. The reduced form was trained at R = 1 (arm C1) with the original data, losses and budget; the check passed if its AUC was within ±δ of that of H/E and it did not collapse.
- For seed 1001, C1 degraded 0.62 dB less than H/E and did not collapse, so the check passed.
- Over three seeds, C1 degraded 0.27 dB less than H/E (−0.11 to 0.61; random effects −0.64 to 1.18), with a clean-PSNR difference of +0.05 dB.

On one CPU (16 cores, one 256 × 256 crop, batch 1), the reduced form took 0.20 s against 1.8 s for the original implementation in float32, and 1.4 s against 33 s in float64.

---

## 4. Test-set access while the analysis code was prepared

The tasks, models, seeds, measures, margin and analysis of the 28-model comparison were fixed in a written plan before the test sets were evaluated. While the analysis code was prepared, one status summary of a completed DIV2K E/E evaluation was displayed. It contained no H/E result or paired effect, and nothing was changed afterwards.

---

## 5. Quality of the Euclidean baseline

E/E was not tuned separately; it is a matched control for the attribution. A standard, tuned Euclidean U-Net is reported in Section 10.

On clean JSRT images the three original E/E seeds score 32.88 dB, 0.29 dB above the identity map (32.58 dB). One E/E seed lies below it (32.25 dB) and is kept. Above the identity map, H/E scores +1.46 dB, C0 +1.26, C1 +1.95 (seven valid seeds), E/E (L1) +1.65, E/E+aug +0.96 and C0 (L1) +2.75 dB. Without the adversarial term, E/E gains 1.35 dB of clean PSNR but still collapses.

---

## 6. Zero-bias control: why it does not test the bias-free mechanism

Mohan et al. (cited in the paper) found that convolutional denoisers without additive constants generalize beyond the noise levels seen in training. To ask whether the Euclidean collapse on JSRT depends on biases, the control trains the E/E generator of the original JSRT runs (seeds 1001–1003, no noise augmentation) with every generator bias, including the 1 × 1 head, fixed at zero. Its readings were fixed before it ran.

**Result.** The control trained poorly. Its clean PSNR was 26.9–27.9 dB, below the identity map (32.58 dB), and with any added noise its output fell to about 10–12 dB. All three seeds met the collapse criterion, but all three fail the validity criterion, which its rules did not include. It is reported as a failed control, and no conclusion is drawn from its comparisons.

**Why it does not test the bias-free mechanism.** A convolution without bias is linear, and a non-affine layer normalization LN with stabilizing constant ε satisfies LN_ε(aT) = LN_{ε/a²}(T). When every convolution is followed by such a normalization and no layer adds a constant, scaling the input by a > 0 leaves the output unchanged except through ε: the network cannot represent the intensity of its input, which image-to-image translation needs.

In the untrained networks, the relative L2 difference between the pre-sigmoid outputs for an input x and for 0.5x was:
- 1.0 × 10⁻⁵ for the E/E generator, whose biases are zero at initialization;
- 8.5 × 10⁻⁵ for A4;
- 5.2% for C0, whose input scale of 0.1 places the first normalization in the regime where ε matters;
- 0.75% for A3.

The layer normalization keeps its mean subtraction and the sigmoid output remains, so the network is not positively homogeneous, and the guarantee of Mohan et al. does not transfer. Constraining all biases to zero therefore removes intensity information rather than the mechanism studied there.

---

## 7. Noise-transfer analysis: design and reading

This analysis was designed after the LoDoPaB-CT curvature result. Its hypotheses and measures were written down before anything was computed.

**Reading.** The advantage of curvature on LoDoPaB-CT is not explained by noise driving the features into a more nonlinear regime. It is consistent with a property of the task: curvature helps where the noise is large relative to the intensity range and mixes with real structure at its own scale. This is a hypothesis from three to five checkpoints per arm and a subset of the test images; testing it needs controlled changes of these image properties.

The paired replication (Section 11, block 21) did not confirm the LoDoPaB-CT difference between C0 and C1. The analysis therefore describes the earlier runs and is not read as a mechanism.

---

## 8. Stalled starts

The training logs of the 115 runs of the original comparison and the follow-up study were scanned for a large error without a learning signal during the reconstruction-only warm-up. The criterion was set after the logs of the first 66 runs had been seen and applied unchanged to the 49 later runs.

- Stalled starts occurred in 12 of the 74 runs from the calibrated hyperbolic initialization and in all three zero-bias controls, which cannot encode intensity (Section 6).
- They occurred in none of the 23 Euclidean runs with biases or the 15 runs from Kaiming initialization.
- Of the twelve stalled hyperbolic runs, ten recovered, seven of them only after the adversarial term began, and two never did. Four recovered runs and both unrecovered runs failed the validity criterion.

For C1 seed 1005 on LoDoPaB-CT, which never trained, both implementations reproduce the failure. At initialization the output was too bright almost everywhere, so Adam's first update, about −η sign(g) per entry for learning rate η, lowered the pre-sigmoid output of all pixels at once. The calibrated output-head scale of this seed (10.1, against 0.9–6.3 for the other LoDoPaB-CT seeds) multiplied the shift until 99% of the pixels saturated. Rescaling the head to a scale of 1 avoids the saturation, and giving another seed a head scale of 10.1 reproduces it. A learning-rate warm-up would shrink the first update, but no run was trained with one.

---

## 9. Bone-region measure

The measure was defined before any test image or prediction was read. Its sign was corrected from the training histogram before any test result was seen.

---

## 10. Euclidean generators added after the main results

These arms were added after all main results were known and test two questions: does a standard, tuned Euclidean U-Net also collapse, and does a single property of the flat network make the Euclidean generator robust? The designs, the learning-rate selection and the readings below were fixed before any of the runs (`followup/r1c_amendment10_euclidean_baselines.md`). The arms are exploratory, like the follow-up study, and every earlier reading is unchanged. All three use the original trainer and configuration of E/E (data, update budget, optimizer, losses, discriminator, moving average and evaluator), with only the stated changes. The validity rule applies to every run.

### Arms

- **Standard Euclidean U-Net, E/E (std.).** E/E with affine layer normalization (learnable per-channel scale and shift, initialized to the identity) and a global residual output: the generator returns its input plus the output of the head, clipped to [0, 1], instead of a sigmoid of the head. The head kernel and bias start at zero, so the generator is the identity map at initialization. Everything else (Kaiming initialization, zero biases, ReLU, average pooling, bilinear upsampling, skip concatenation) is as in E/E.
- **E/E with the feature down-scaling, E/E+scal.** The input is multiplied by 0.1 and the output of every layer normalization with C channels by min(1, m/(√c √C)) with c = 0.1 and m = 1, the constants by which the flat network scales its input and normalized features (Proposition 3; 0.559, 0.395, 0.280, 0.198 and 0.140 for C = 32, 64, 128, 256 and 512). These are exactly the two factors that ablation A2 removes from the flat network. Before training, the scaled layer normalization was checked to equal the capped tangent normalization of the hyperbolic code for every width (maximum difference 0.0).
- **E/E with the calibrated initialization, E/E+calib.** The Euclidean counterpart of the calibrated initialization of the hyperbolic generator: each convolution kernel and the head kernel are multiplied by the factor that makes the mean squared per-pixel norm of the layer's output equal that of its input, on the calibration batch of the hyperbolic generator (eight training crops, the same calibration seed). With zero biases a Euclidean convolution is linear in this factor, which therefore has a closed form; a bisection gave the same factors (relative difference below 5 × 10⁻⁷).

### Learning-rate selection for the standard U-Net

The learning rate was chosen on training data only. Within each stratum of the training set, the radiographs were sorted by identifier, shuffled with a fixed seed, and the first 20% held out: 38 validation and 153 training radiographs. The test set was not used.

Three candidates, 0.3, 1 and 3 times the E/E learning rate (generator and discriminator together: 6 × 10⁻⁵, 2 × 10⁻⁴ and 6 × 10⁻⁴), were trained with one seed each on the 153 radiographs for the full schedule and evaluated on clean validation images.

The rule, fixed in advance: take the highest mean validation PSNR; exclude a candidate at or below the identity map on the validation images; treat differences below 0.05 dB as ties, broken in favor of ×1, then of the smaller rate.

The candidates reached 34.97, 34.31 and 33.19 dB (identity map 32.46 dB), so ×0.3 (6 × 10⁻⁵) was selected. The five main runs used it on the full training set of 191 radiographs. The record and the scripts are in `results/euclidean_baselines/` and `analysis/euclidean_baselines/`.

### Readings fixed before the runs

- **E/E (std.):** collapse in at least two of five valid seeds reads "also collapses", in none "does not collapse", otherwise inconclusive.
- **E/E+scal. and E/E+calib.:** no collapse in five valid seeds and a bootstrap interval against E/E entirely above +δ (so the arm keeps at least half of the hyperbolic advantage over E/E) read "the property gives the Euclidean generator the robustness"; collapse in at least two of five reads "it does not"; otherwise inconclusive. Invalid runs are not replaced.
- Comparisons with E/E pair the shared seeds (1001–1005 for E/E (std.) and E/E+scal.), with and without the original E/E seed below the identity map.

### Results

**The standard U-Net did not collapse but was far less robust than the flat network.**
- No seed collapsed (0 of 5), so the reading is *does not collapse*.
- It fit clean images better than any other Euclidean arm (34.60 to 35.18 dB, 1.96 dB above E/E).
- On the primary measure it lost more PSNR to noise than E/E: −2.26 dB [−3.13, −1.41] (−3.44, −1.08). In absolute PSNR under noise it was not shown to differ from E/E: mean PSNR +0.09 dB [−0.79, 1.03] (−1.37, 1.54). Its larger loss therefore partly reflects its higher clean PSNR.
- Against the flat network it was far less robust on every measure: AUC −6.28 dB [−7.29, −5.28] (−7.69, −4.87); mean PSNR 21.5 dB against 27.3 dB, a difference of −5.83 dB [−6.29, −5.38] (−6.40, −5.26).
- At σ = 75 its output scored 12.7 dB, just above the noisy input (12.5 dB): the residual path keeps the output close to the input, so at σ = 75 no output fell below it, but little of the strong noise was removed.
- The collapse as defined in the paper is thus tied to the non-residual Euclidean design. The learning rate also differs from that of E/E with affine normalization, so their roles are not separated.
- The robustness advantage of the flat and hyperbolic networks held against this standard, tuned U-Net.

**The down-scaling alone made the Euclidean generator robust.**
- No valid seed of E/E+scal. collapsed (0 of 5), and it degraded less than E/E: +4.34 dB [3.39, 5.34] (2.81, 5.88). The bootstrap interval lies above +δ, so the reading fixed in advance applies: *the down-scaling gives the Euclidean generator the robustness*. The random-effects interval agrees. Against the three original E/E seeds: +5.02 dB [3.73, 5.85] (2.21, 7.84).
- Against the flat network C0 it stayed within the margin under both intervals and was not shown to differ: AUC +0.33 dB [−0.60, 1.43] (−1.30, 1.96); mean PSNR −0.45 dB [−1.14, 0.24] (−1.55, 0.65).
- Its clean PSNR was 0.62 dB lower than C0's in point estimate (bootstrap [−1.44, 0.13]), and its mean PSNR at σ = 75 was 16.9 dB against 19.7 dB for C0 (means over seeds).
- The replication on new seeds (Section 11, block 22) left this reading *not resolved*: no valid E/E+scal. seed collapsed (0 of 3; two of its five seeds were invalid), but the interval against E/E did not lie above +δ.
- On low-dose CT (Section 11, block 23) the down-scaling gave part of the protection. One of five E/E+scal. seeds collapsed, against two of five E/E seeds and no seed of C0 or C1 on the same seeds. E/E+scal. degraded less than E/E, +2.17 dB [0.83, 3.54] (−0.04, 4.39), and more than C0, −1.77 dB [−2.86, −0.55] (−3.60, 0.06), with the margin δ_L = 2.0 dB. Both readings fixed in advance are *undecided* under both intervals. On these seeds C0 degraded 3.94 dB less than E/E, [3.42, 4.53] (3.07, 4.82).

**The calibrated initialization: inconclusive.**
- Three of five seeds are valid. Seed 1003 did not train, with 10.21 dB at every level; seed 1004 fit clean images below the identity map.
- None of the valid seeds collapsed. E/E+calib. degraded less than E/E, +4.45 dB [3.45, 5.51] (1.88, 7.03), and was not shown to differ from C0, +0.31 dB [−0.69, 2.08] (−3.73, 4.34).
- With fewer than five valid seeds the reading is *inconclusive*.

### More seeds for the original Euclidean arms

Five seeds each were added to E/E and E/E+aug (JSRT) and to E/E (LoDoPaB-CT) with the original configurations. They were pooled with the original seeds because the re-evaluated seed-1001 checkpoints reproduced the stored per-image PSNR (largest difference 0.0 dB), the condition fixed for pooling.

- E/E collapsed in 6 of 7 seeds on bone suppression (exact 95% interval 0.42 to 1.00; 5 of 6 without seed 1001) and in 4 of 8 seeds on low-dose CT (0.16 to 0.84).
- E/E+aug collapsed in 0 of 8.
- Pooled over both tasks, E/E collapsed in 10 of 15 seeds and H/E in 0 of 6 (Fisher exact p = 0.012; 0.014 without seed 1001; descriptive).

---

## 11. Planned analyses: reading fixed before the runs, and outcome

The 23 blocks in the order their readings were fixed. This is the complete list that the paper's supplement refers to. The supplement states the general rules and tabulates only the sets that a specific result or a review of the results prompted.

Each rule is read on the bootstrap interval of the degradation AUC. Seeds are per arm and new in that block.
- *Retained*: lower bound above −δ and no seed collapses. *Lost*: upper bound below −δ or at least two seeds collapse. Otherwise *inconclusive*; the paper calls this verdict *undecided*.
- *Not necessary / necessary* and *suffices / does not suffice* use the same thresholds.
- On LoDoPaB-CT the curvature rule applies to the three seeds shared with H/E and to all seeds against C1, with the margin δ_L.
- The two augmentation readings overlap for an interval between 0 and +δ; this did not occur.
- "After interim results": the block was added after the results of earlier blocks were known.

| # | Question: arms (task, seeds) | Reading fixed before the runs | Outcome | After interim results |
|---|---|---|---|---|
| 1 | Noise augmentation: E/E+aug (JSRT, 3) | *training-noise coverage explains the advantage* if E/E+aug does not collapse and matches or exceeds H/E; *not explained by augmentation alone* if it collapses above σ = 25 | no collapse; degraded less than H/E (bootstrap; the random-effects interval includes zero) | no |
| 2 | Zero-bias control: E/E without biases (JSRT, 3) | *biases explain the collapse* if it does not collapse; *not alone* if it does | failed control: all seeds below the identity map; no conclusion | no |
| 3 | Flat network: C0, and C1 seed 1001 as implementation check (JSRT, 3); C0 (DIV2K, 3) | C1 *passes* if within ±δ of H/E and no collapse; C0 vs H/E *retained / lost / inconclusive*; DIV2K descriptive | C1 passed; C0 vs H/E retained | no |
| 4 | Augmented retrained generator: C1+aug vs E/E+aug (JSRT, 3) | *complementary*: above 0, clean cost ≤ 0.20 dB; *subsumed*: within ±δ or below 0 | subsumed | yes |
| 5 | Ablations A1, A2 vs C0 (JSRT, 3 each) | *not necessary / necessary / inconclusive* | not necessary, A2 on two valid seeds (bootstrap); the random-effects intervals extend below −δ | yes |
| 6 | Flat network on CT: C0 vs H/E (LoDoPaB-CT, 3) | *retained / lost / inconclusive* with δ_L | inconclusive (1 of 3 seeds collapses) | yes |
| 7 | More CT seeds: C0 and C1 (LoDoPaB-CT, 2 each) | collapse counts: *specific to the flat network* (≥ 2 flat seeds, none with curvature) / *rare, not attributed* (1 flat seed) / other | rare, not attributed (C0 1 of 5; with curvature 0 of 8 valid) | yes |
| 8 | Trainer and initialization: C1 vs C0 (JSRT, 2 more C1 seeds); A3, A4 vs C0 (JSRT, 3 each) | curvature *not necessary* only if C0 vs H/E and C0 vs C1 both read retained; A3 as A1; A4 *reproduces E/E* if below −δ and ≥ 2 seeds collapse | C0 vs C1 retained, so curvature not necessary; A3 not necessary; A4 necessary (3 of 3 collapse), reproduction of E/E inconclusive | yes |
| 9 | Curvature on CT in the same implementation: C0 vs C1, all seeds (LoDoPaB-CT, 3 more C1) | curvature rule with δ_L; *C1 more robust* if the interval lies below zero | inconclusive by the curvature rule; C1 more robust (both intervals below zero) | yes |
| 10 | More JSRT seeds: C0 vs C1 (JSRT, 5 each) | curvature rule; sensitivity at δ = 1.1 dB | retained under both intervals and at δ = 1.1 dB (C0 0 of 8, C1 1 of 7 collapse) | yes |
| 11 | No adversarial term: C0 (L1), E/E (L1) (JSRT, 3 each) | *GAN loss not needed for the collapse* if ≥ 2 E/E (L1) seeds collapse; *needed* if none | not needed (3 of 3; C0 (L1) 0 of 3) | yes |
| 12 | One property kept: A12, A13, A23 vs C0 (JSRT, 3 each) | *suffices / does not suffice / inconclusive* | A13 suffices (both intervals); A23 does not (both valid seeds collapse); A12 inconclusive (two valid seeds) | yes |
| 13 | Half knob: C0.5 (JSRT and LoDoPaB-CT, 3 each) | descriptive: *graded* if its mean AUC lies between those of C0 and C1 | not graded on either task; on LoDoPaB-CT C0.5 matched C1 | yes |
| 14 | Higher curvature: C2, R = 2 (JSRT and LoDoPaB-CT, 3 each) | descriptive: more or less robust than C1 only if both intervals agree | no difference shown (LoDoPaB-CT +0.01 dB; JSRT on two valid seeds) | yes |
| 15 | Affine normalization: E/E (aff.) (JSRT, 3) | collapse *does not depend* on the non-affine normalization if ≥ 2 seeds collapse; *depends* if none | does not depend (3 of 3 collapse) | yes |
| 16 | Property rule: A12, A23 (JSRT, 3 more each) | the post hoc collapse rule is supported only if no new seed contradicts it | not supported as "if and only if" (two new A23 seeds did not collapse); no seed with the down-scaling or the calibration collapsed (0 of 18) | yes |
| 17 | Standard Euclidean U-Net: E/E (std.), learning rate chosen on a validation split of the training set (JSRT, 5) | *also collapses* if ≥ 2 seeds collapse; *does not collapse* if none | does not collapse (0 of 5) | yes |
| 18 | One property in E/E: E/E+scal., E/E+calib. (JSRT, 5 each) | *gives the robustness* if no seed collapses and the interval against E/E lies above +δ; *does not* if ≥ 2 collapse; read with all five seeds | E/E+scal.: gives the robustness (0 of 5; interval above +δ); E/E+calib.: inconclusive (three valid of five; no collapse) | yes |
| 19 | More seeds: E/E and E/E+aug (JSRT, 5 more each), with an evaluator check on the original seed 1001 | pool only if the re-evaluated seed-1001 checkpoints reproduce the stored per-image PSNR to 10⁻⁴ dB; then descriptive: collapse counts, C0 vs E/E, pooled test | check passed (difference 0.0 dB); E/E 6 of 7 collapse, E/E+aug 0 of 8 | yes |
| 20 | More seeds: E/E (LoDoPaB-CT, 5 more) | descriptive: collapse counts, C0 vs E/E, pooled test | E/E 4 of 8 collapse; pooled with bone suppression 10 of 15 | yes |
| 21 | Paired replication of the CT comparison: C0 vs C1 on the same new seeds, analysed apart from the earlier runs (LoDoPaB-CT, 5 each) | the earlier difference is *confirmed* if both intervals lie below zero, *supported by the bootstrap only* if only that interval does, *not confirmed* if it includes zero, *reversed* if it lies above zero; also *retained / lost / inconclusive* with δ_L | not confirmed: C0 degraded 0.43 dB less than C1, [−0.28, 1.34] (−0.86, 1.72); retained under both intervals; no seed of either arm collapsed (0 of 5 each); all ten runs valid | yes |
| 22 | Replication on bone suppression: C0, C1, E/E and E/E+scal. on the same new seeds, analysed apart from the earlier runs (JSRT, 5 each) | read on both intervals, with δ. C0 vs C1: *replicated* if the lower bound lies above −δ under both intervals and no valid C0 seed collapses; *not replicated* if the bootstrap lower bound lies at or below −δ or at least two valid C0 seeds collapse. E/E: *replicated* if at least four valid seeds collapse; *not replicated* if at most two collapse and at least four are valid. E/E+scal. vs E/E: *replicated* if no valid E/E+scal. seed collapses and the lower bound lies above +δ under both intervals; *not replicated* if at least two valid E/E+scal. seeds collapse. Otherwise *not resolved*. C0 vs C1 also *retained / lost / inconclusive* under each interval | not resolved in all three. C0 vs C1: −0.42 dB [−1.81, 1.46] (−3.09, 2.25), retained on the bootstrap interval and inconclusive on the random-effects interval; no seed of either arm collapsed (0 of 5 each). E/E: 3 of 4 valid seeds collapsed. E/E+scal.: 0 of 3 valid seeds collapsed; against E/E, on the three seeds valid in both arms, +2.34 dB [−0.62, 4.11] (−4.15, 8.82), not above +δ. Three runs are invalid (E/E seed 3001; E/E+scal. seeds 3001 and 3003); with them counted, E/E collapsed in 4 of 5 and E/E+scal. in 1 of 5 | yes |
| 23 | Down-scaling test on CT: E/E and E/E+scal. on the seeds of the paired replication (block 21), whose C0 and C1 runs serve as references, analysed apart from the earlier runs (LoDoPaB-CT, 5 each) | read on both intervals, with δ_L. E/E+scal. vs E/E: *robust* if the lower bound lies above +δ_L and no valid E/E+scal. seed collapses; *not robust* if the upper bound lies below +δ_L or at least two valid E/E+scal. seeds collapse. E/E+scal. vs C0: *retained* if the lower bound lies above −δ_L and no valid E/E+scal. seed collapses; *lost* if the upper bound lies below −δ_L or at least two valid E/E+scal. seeds collapse. Otherwise *undecided* | undecided in both, under both intervals. E/E+scal. vs E/E: +2.17 dB [0.83, 3.54] (−0.04, 4.39). E/E+scal. vs C0: −1.77 dB [−2.86, −0.55] (−3.60, 0.06). Collapsed: E/E+scal. 1 of 5, E/E 2 of 5, C0 and C1 0 of 5. On the same seeds, C0 vs E/E: +3.94 dB [3.42, 4.53] (3.07, 4.82). All ten runs valid | yes |
