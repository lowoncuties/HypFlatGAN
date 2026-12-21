# Pilot protocol, version 1 (fixed on 25 Nov 2026)

This file and the analysis script `pilot/analyse_pilot.py` were fixed together on 25 Nov 2026. Their SHA-256
values are logged with date and time at the end of `WORKPLAN_pilot.md`, and neither file is edited afterwards.
At fixing no pilot run, no tuning run and no verdict of the reproduction gate existed
(`code/validation/GATE_verdict.txt` absent). A later change is made only by a dated, hashed addendum that
states what changed and whether any outcome was known (section 11).

**Framework.** PyTorch only (HypTorch). Models, trainer and evaluator: `code/models`, `code/train`,
`code/validation` (port track). Data, degradations and properties: `code/data` (tested). The feature scaling
inside public reference implementations is a separate track (`hook_pytorch/`) with its own plan; it uses the
same prepared data, test manifests and the 0.20 dB margin of section 7.

**Two facts behind the design.** Neither involves pilot data.

1. *Absorption* (reference-network track, 24 Nov 2026; `hook_pytorch/EXPERIMENT_DRAFT.md`, section 2, verified
   to 10⁻⁹ on three reference networks). A fixed scaling after a normalization layer is absorbed when the next
   layer is a convolution followed by a normalization that removes scale and per-channel offsets (instance or
   batch normalization). The scaled model is then the unscaled one with a few re-scaled kernels. The scaling
   acts only where additive terms survive the normalization, as with normalization over the channels at each
   pixel (the first paper's generator, NAFNet).
2. *Curvature on low-dose CT was not confirmed* (the first paper's confirmatory block, 25 Nov 2026; output in
   `bone-suppression/hyperbolic-gan-experiments/article/manuscript_v2/supplementary_analysis/r1_controls/ct_confirm_output.txt`).
   In a paired replication with rules fixed in advance (flat against hyperbolic network, five new seeds,
   60 patients), the degradation AUC differed by 0.43 dB in favour of the flat network (bootstrap interval −0.28
   to 1.34, random-effects interval −0.86 to 1.72). No run collapsed in either arm, and the flat network retained
   the robustness under both intervals. The first paper's earlier result, that curvature carried part of the
   robustness on low-dose CT, did not replicate.

**Consequences.** The primary question of the pilot is the parameterization. The scaling is tested in two
networks where it is predicted to act, and in one where it is predicted to do nothing. The mechanism is tested
inside one U-Net body, in which only the normalization changes. Curvature stays as a secondary contrast whose
stated expectation is no difference beyond the margin. The candidate explanations of a curvature benefit
(intensity range, noise-scale texture, input noise, hierarchy) no longer have an observed effect to explain;
section 8 keeps them only as the patterns that would have to be seen for an explanation to be revived.

**Known at fixing.** Every result of the first study, among them the JSRT result of the pair that is arms 5 and
6 here: with only the feature down-scaling, the degradation AUC of the Euclidean generator was 5.0 dB lower
than without it (seeds 1001 to 1003, as quoted in `code/validation/GATE_reproduction.md`). No PyTorch training
beyond smoke tests of at most 40 updates existed (same file), and the work plan records no training on any
pilot dataset.

## 1. Questions

**Primary: the parameterization.** *A fixed feature scaling gives a restoration network robustness to
degradation levels it was not trained for where additive terms survive the normalization (normalization over
the channels at each pixel), and not where they do not (instance normalization); it does so also on top of
standard augmentation, and at no added cost.* Every dataset is tested the same way: trained at the standard
level, tested at unseen levels. The question has five contrasts:

- **Q1 (a current network).** Does the down-scaling make NAFNet, a conventional network with channel-wise layer
  normalization, lose less at unseen levels?
- **Q2 (on top of augmentation).** Does it still help when NAFNet is trained with a standard noise
  augmentation?
- **QU (where the scaling acts).** Does it make a U-Net with channel-wise layer normalization lose less at
  unseen levels?
- **N (predicted null).** In the same U-Net body with instance normalization the scaling makes no difference.
- **M (primary mechanism test).** The effect of the scaling under channel-wise layer normalization minus its
  effect under instance normalization, inside one U-Net body: QU minus N. The two pairs differ in the
  normalization only.

**Supporting.** MN: the effect of the scaling in NAFNet minus its effect in the instance-normalization U-Net
(Q1 minus N). The two networks differ in more than the normalization, so MN is supporting evidence and enters
no primary outcome.

**Secondary: curvature.**

- **Q3.** Does the hyperbolic network (R = 1) lose less at unseen levels than the flat network (R = 0), which
  has the same parameterization and initialization but no curvature? Stated expectation: no difference beyond
  the margin.
- **Q4.** If Q3 shows a benefit on some dataset, does its pattern over the datasets match one of the first
  paper's candidate explanations (section 8)?

## 2. Datasets, splits and external tests

All images are 8-bit with one channel. Training uses random 256 × 256 crops with flips. Splits are by
independent unit (patient, subject), from a recorded hash order (`data.prep_common.two_disjoint_splits`,
seed 20261124; M4Raw uses its official archives). The pilot trains on split A only; split B (disjoint test
units) is kept for the full study. Every prepared file has a SHA-256 in its manifest, and the trainer and the
evaluator verify them.

### 2.1 Training datasets

| Dataset (configuration name) | Task, trained level | Unit | Split A: train / validation / test | Fixed 8-bit view | State |
|---|---|---|---|---|---|
| `mayo_ldct_abdomen` | low-dose image (25% dose) → full-dose image | patient | 38 / 4 / 8 patients; 6,221 / 702 / 3,443 rows | HU window −160 to 240 | prepared |
| `mayo_ldct_chest` | low-dose image (10% dose) → full-dose image | patient | 38 / 4 / 8 patients by the same rule (50 patients) | HU window −1350 to 150 | **prepared after fixing:** its predictions follow the stated rule from its property file, which is produced by the script fixed here (section 2.3) |
| `m4raw_denoise` | one repetition → mean of the repetitions | subject | 128 / 30 / 25 subjects; 18,432 / 4,320 / 13,500 rows | one scale: 99.5th percentile of the training targets (85.62) | prepared |
| `ct2xr_bone` | radiograph → soft-tissue component | patient | 14,038 / 250 / 250 patients; 2,750 test rows | as provided | prepared |

Sources, as read at the source on 24 Nov 2026:

| Dataset | Source and version | Licence stated by the source | Taken |
|---|---|---|---|
| Mayo low-dose CT | TCIA collection *LDCT-and-Projection-data*, version 8 (9 Nov 2026), doi 10.7937/9npb-2637 | CC BY 4.0 for the chest and abdomen images | image series of the 100 Siemens cases (50 abdomen, 50 chest), 26.8 GB; no projections |
| M4Raw | Zenodo record 8056074, version 1.6 | CC BY 4.0 | training, validation and test archives, 20.7 GB |
| ct2xr-projections | Hugging Face `qureaiorg/ct2xr-projections`, revision `547d9f9e…` | CC BY-NC-SA 4.0 | 18 data files, 8.4 GB |

**Two facts checked at the source.**

1. *Dose of the Mayo low-dose images.* The collection page states: "Head and abdomen cases are provided at 25%
   of the routine dose and chest cases are provided at 10% of the routine dose." The data descriptor (Moen
   et al., *Med. Phys.* 48(2):902–911, 2021, doi 10.1002/mp.14594) states: "Head and abdomen projection data were
   modified to simulate an exam acquired at 25% of the full dose; the low-dose chest projection data simulated
   an exam acquired at 10% of the full dose." The values 0.25 and 0.10 in `prepare_mayo.py` are confirmed.
   Two points of the descriptor limit how the dose labels of section 4 may be read: the chest exams are
   low-dose screening scans already, and the inserted noise includes electronic noise ("the noise insertion
   algorithm took into account the increased contribution of electronic noise"). The pilot's CT levels are
   therefore defined and analysed by the residual scale α, which is exact; the dose fractions next to them are
   quantum-noise equivalents and are labelled as such.
2. *Reference image of M4Raw.* The data descriptor (Lyu et al., *Sci. Data* 10:264, 2023,
   doi 10.1038/s41597-023-02181-4) states: "Single-repetition images were generated by applying the inverse
   Fourier transform to the k-space data and combining the coil signals using the root sum of squares.
   Multi-repetition averaged images were then obtained by calculating the magnitude average of individual
   repetitions for each contrast." It applies no motion correction ("we only estimated the motion without
   performing actual correction"). The prepared targets follow this definition (mean over repetitions of the
   root-sum-of-squares images, no registration). The test archive was added in version 1.6 with 25 new subjects
   and twice the repetitions (six for T1w and T2w, four for FLAIR), so the test targets are cleaner than the
   training targets; the record asks that the test references are not used for tuning, and they are not
   (section 6).

### 2.2 External tests (no network is trained on them)

| Modality | Networks trained on | Tested only on | Source, licence and size checked on 24 Nov 2026 | State |
|---|---|---|---|---|
| Radiographs | `ct2xr_bone` | **JSRT** with the bone-suppressed release: the 50 locked test radiographs of the first study under the radiograph noise ladder (`jsrt_bone_anchor`) | local archive of the Kaggle release, CC0 as stated by its page; both public pages were unreachable | prepared: 550 rows |
| Radiographs | `ct2xr_bone` | **SZCH-X-Rays**: 75 real dual-energy chest pairs (`szch_des`) | Hugging Face `diaoquesang/SZCH-X-Rays`, revision `f48b9a25…`, CC BY-NC 4.0, not gated, 57.5 MB; 8-bit, 1024 × 1024 | to prepare |
| CT | `mayo_ldct_chest` | **LoDoPaB-CT**, test part (`lodopab_ct_external`) | Zenodo record 3384092, CC BY 4.0; whole record 55.0 GB; test part 4.6 GB (3,553 slices, patient numbers 692–751); already on the server, checksums equal to the record's | to prepare |
| MRI | `m4raw_denoise` | **fastMRI knee**, single-coil validation archive (`fastmri_knee_external`) | already on the server (16.1 GB) under the fastMRI agreement accepted earlier; no redistribution of the data or of files derived from them | to prepare |

**Why these.**

- *CT: LoDoPaB-CT, not the 2016 Mayo challenge cases.* The 2016 cases come from the same institution, scanner
  family and noise-insertion tool as the training data, so they would test another cohort and not another
  source; and the challenge page states no licence or terms for the data (a Box folder is linked), so they are
  not used. LoDoPaB-CT is from another source (slices of the LIDC-IDRI collection, mixed scanners) with another
  noise model (Poisson noise in simulated parallel-beam projections, 4096 photons per detector bin), is openly
  licensed, needs no download and links the pilot to the first study. It shows the chest, so it is paired with
  the chest network. Its limits: the low dose is simulated from reconstructed images, and the reference images
  contain the noise of the clinical scans.
- *MRI: fastMRI knee, not a second low-field set.* The only open low-field set with raw k-space found by the
  repository search (Zenodo record 19661402, 47 mT, CC BY 4.0, 2.0 GB; its repeatability archive was downloaded
  and listed) holds five volunteers with one acquisition per contrast and session, in five sessions on
  different days and places. Without a repetition inside a session, a reference image would need registration
  across sessions, and five units carry no test. fastMRI knee gives measured k-space, a high-SNR reference,
  many volumes and the degradation model of the internal test. Its limits: another organ, 1.5 T and 3 T, and
  noise that is added, not acquired. fastMRI brain is not part of the pilot.

**How the three sets still to prepare are built** (by `code/data`, with two independent checks per new function,
before any pilot run is read; each preparation report is hashed in an addendum):

- `lodopab_ct_external`: reference = ground-truth slice converted to HU by the linear relation of the dataset
  paper (under which the normalized range [0, 0.45] is about −1001 to 831 HU), then the chest window; input =
  filtered back-projection of the provided observation with the first study's settings (Hann filter, frequency
  scaling 0.641), same conversion. Levels by residual scaling as for Mayo (section 4), with α = 1 the provided
  observation.
- `fastmri_knee_external`: volumes of acquisition type `CORPD_FBK` (the type kept in the first study);
  reference = magnitude of the inverse Fourier transform of the fully sampled k-space, central 320 × 320 crop,
  scaled by the 99.5th percentile of the volume; inputs = complex white noise added to the k-space with
  `data.degradations.add_complex_noise`. Level ×1 has the image-domain noise that a single M4Raw repetition has
  relative to the intensity scale (median over the M4Raw training volumes, noise from
  `sigma_from_repetitions`); the harder levels are 1.25, 1.5, 2 and 3 times that standard deviation; two
  realizations. The unit is the volume (patient identity is not provided). The noise of the measured data
  stays in and is not counted.
- `szch_des`: input = radiograph under the radiograph noise ladder of section 4 with the same constants;
  reference = the dual-energy soft-tissue image. The unit is the pair (one pair per patient is not verified).

A set that fails its checks is recorded as not available in the evaluation registry, with the reason, before
the analysis (section 10). The JSRT references are the first study's 16-bit files and are read with the first
study's 8-bit rule, (v + 128) div 257.

### 2.3 Mayo chest: prepared after fixing

One of the 200 Mayo image series failed to download on 24 Nov 2026 (chest patient C162, full-dose series,
0 of 343 images). When this protocol was fixed, neither the preparation report nor the property file of
`mayo_ldct_chest` was in `pilot/`. The series is downloaded again, and the set is prepared by the unchanged
`data/prepare_mayo.py` and measured by the unchanged `data/properties.py`
(`code/data/server/download_pilot.sh`, then `prepare_pilot.sh`; both skip what is complete). Both scripts are
fixed here by their hashes (section 10).

**The predictions of the chest dataset follow the stated rule (section 8) from its property file, which is
produced by the script fixed here.** The rule leaves no choice. The expectations for Q1, QU, N, M, MN and Q3 are
the same on every dataset and are fixed here (+, +, 0, +, +, 0), and so is the input-noise cell of the Q3
patterns (+, because the training inputs are noisy). The expectation for Q2 and the other three pattern cells
of Q3 follow from the property file by the thresholds of section 8, which are fixed here.

**Addendum 1** supplies, before any pilot run of any dataset starts:

1. the preparation report (`pilot/prepare_report_mayo_ldct_chest.json`: split counts and manifest hashes);
2. the property file (`pilot/properties/mayo_ldct_chest.json`) and the property table rebuilt from all
   property files (`python -m data.make_predictions --properties ../pilot/properties --out ../pilot`, run
   from `code/`; the five rows fixed here are reproduced unchanged);
3. the predictions `pilot/predictions_v1_addendum1.csv`, written by
   `python pilot/analyse_pilot.py predict --properties pilot/dataset_properties.csv --datasets mayo_ldct_chest --out pilot/predictions_v1_addendum1.csv`.

The SHA-256 of each file is appended to `WORKPLAN_pilot.md`. The analysis script refuses addendum rows that do
not follow the rule or that restate a fixed prediction, and it refuses to analyse a dataset that was run
without predictions.

If the chest set cannot be prepared, it is dropped by a dated addendum before the start; its runs are then
recorded as invalid with that reason, the families of section 7 shrink to the remaining datasets (20 to 15 and
4 to 3), and CT rests on the abdomen set.

**fastMRI knee as a fifth training dataset.** Its degraded test set does not exist, so it is not in this
protocol's families. It may be added before its first run by an addendum with its own predictions; its results
are then reported next to the pilot's and do not enter the rules of section 7.

## 3. Arms

Per dataset, ten arms, all trained by the pilot's trainer with the losses, optimizer and update budget of the
first study as ported to PyTorch: hinge adversarial loss with weight 1 and reconstruction loss with weight 100,
Adam (β₁ = 0.5, β₂ = 0.999), batch 8, 100,000 updates (5,000 reconstruction updates, then 95,000 joint
updates), exponential moving average of the generator with decay 0.999, the first study's discriminator.

| # | Tag | Network (name in `models.ARMS`) | Role | Differs from its reference arm in |
|---|---|---|---|---|
| 1 | `nafnet` | NAFNet at width 32: channel-wise layer normalization with gain and shift (29.2 M parameters with one channel) | a current network in which the scaling is **predicted to act** | – |
| 2 | `nafnetscal` | arm 1 with the fixed feature down-scaling | | the down-scaling only |
| 3 | `nafnetaug` | arm 1 trained with Gaussian input noise, σ up to 25 on the 8-bit scale | | the augmentation only (against arm 1) |
| 4 | `nafnetscalaug` | arm 3 with the down-scaling | | the down-scaling only (against arm 3) |
| 5 | `lnunet` | U-Net with channel-wise layer normalization: the first paper's Euclidean generator, features 32–64–128–256–256, 4.9 M parameters (`ee`) | the scaling is **predicted to act**; primary mechanism test | – |
| 6 | `lnunetscal` | arm 5 with the down-scaling (`ee_scal`) | | the down-scaling only |
| 7 | `innorm` | the U-Net body of arm 5 with instance normalization (`conv`) | **predicted-null control** | the normalization only (against arm 5) |
| 8 | `innormscal` | arm 7 with the down-scaling (`conv_scal`) | | the down-scaling only: no difference expected |
| 9 | `r0` | flat network (R = 0), reduced form (`c0`) | curvature (secondary) | – |
| 10 | `r1reduced` | hyperbolic network (R = 1), reduced form (`c1`) | | the curvature knob only (against arm 9) |

Seeds 4001 to 4005, the same in every arm. Planned runs: 4 datasets × 10 arms × 5 seeds = 200.

NAFNet is taken from the repository `megvii-research/NAFNet` (MIT licence, commit `2b4af71e…`, as read by the
reference-network track) and runs inside the pilot's trainer, so that the arms differ in the network and the
scaling only. Arms 5 to 10 have 4,896,449 generator parameters each (`code/validation/smoke_rtx4090.json`).
Arms 5 to 8 share the body, the initialization (Kaiming-normal kernels, zero biases), the trainer and the
seeds.

**The down-scaling** is the first paper's: the input is multiplied by 0.1 and the output of every normalization
layer with C channels by f(C) = min(1, 1/(√0.1·√C)). It adds no parameter.

- *Arms 2 and 4 (NAFNet).* NAFNet normalizes over the channels at each pixel, with a learnable gain and shift,
  at 72 sites, and has convolutions with biases after them. The factor is applied before the gain and shift,
  γ·(f·n) + β, the order of the first study's code. The input is multiplied at the first layer only, because
  the network adds its input to its output. The shifts and the biases survive, so the scaling lowers the
  feature scale relative to them; no later layer absorbs it. Because the gain is learnable, the factor at a
  normalization equals a gain that starts at f(C) instead of 1 and moves in steps f(C) times smaller under
  Adam (`hook_pytorch/EXPERIMENT_DRAFT.md`, section 2). The pilot has no arm that changes only the
  initialization of a gain, so Q1 and Q2 do not separate the starting value from the step size.
- *Arms 5 and 6 (U-Net, channel-wise layer normalization).* The U-Net normalizes over the channels at each
  pixel, without learnable parameters, after each of its 18 block convolutions, and every convolution has a
  bias. A bias differs from channel to channel, so the normalization over the channels does not remove it. No
  gain exists that could absorb the factor. The scaling therefore lowers the features that enter a convolution
  relative to its bias, by f(C) and at the first layer by 0.1.
- *Arms 7 and 8 (the same U-Net, instance normalization).* The U-Net normalizes per channel over the image,
  without learnable parameters. The next normalization removes a constant factor and a per-channel offset. The
  scaled network is therefore the unscaled network with five re-scaled kernels: the first convolution of each
  of the four decoder blocks, where the up-sampled map and the skip are concatenated, and the head. Inside the
  blocks nothing changes. What remains is a different initialization scale and, under Adam, step size of those
  kernels.

**The identities behind the mechanism test, checked on the pilot's own network class**
(`pilot/check_innorm_absorption.py`, CPU, double precision, random kernels and biases; record in
`pilot/check_innorm_absorption.json`; repeated on 25 Nov 2026 with identical output). The scaled network is
compared with the unscaled network that has the five re-scaled kernels, and with the unscaled network that has
the same kernels; the values are the largest output difference relative to the largest output.

| Normalization | Setting | Against the unscaled network with the five re-scaled kernels | Against the unscaled network with the same kernels |
|---|---|---|---|
| instance (arms 7, 8) | ε = 0 | 1·10⁻¹⁴ | 90% |
| instance (arms 7, 8) | default ε = 10⁻⁵ | 3% | 93% |
| channel-wise layer (arms 5, 6) | ε = 0, biases as drawn | 125% | 198% |
| channel-wise layer (arms 5, 6) | ε = 0, all biases zero | 2·10⁻¹⁵ | 110% |

Under instance normalization the scaling is absorbed. Under channel-wise layer normalization it is not, and it
is absorbed once all biases are zero: the biases are what the scaling acts on. The study's initialization sets
every bias to zero (`code/models/init.py`), so at initialization arm 6 equals arm 5 with the five re-scaled
kernels, up to ε; the two can separate only as the biases leave zero. The predicted null of arm 8 against arm 7
is exact up to ε and up to the initialization scale and step size of five kernels. With the default ε and
random parameters, ε alone moved the output by 3%, because it weighs more against the smaller scaled features;
its size on real crops is not measured.

## 4. Test levels

Each test image appears once per level and realization in the test manifest as a file, so every arm sees
identical inputs. The functions are in `code/data/degradations.py` (two independent checks each).

| Dataset | Trained level | Unseen harder levels (primary) | Easier levels (reported) | Realizations per harder level |
|---|---|---|---|---|
| Mayo abdomen | α = 1 (25% dose) | α = 1.5, 2, 3 (quantum-noise equivalent: about 13%, 7.7%, 3.6% dose) | α = 0.5 (about 57%), α = 0 (full dose) | 2: the residual and its sign-reversed copy |
| Mayo chest | α = 1 (10% dose) | α = 1.5, 2, 3 (about 4.7%, 2.7%, 1.2%) | α = 0.5 (about 31%), α = 0 | 2, same |
| M4Raw | one repetition | k-space noise at 1.25, 1.5, 2 and 3 times the native level | mean of two repetitions | 2 |
| ct2xr, JSRT, SZCH | dose as provided | quantum noise at 30%, 10%, 3%, 1% and 0.3% dose | – | 2 |
| LoDoPaB-CT (external) | α = 1 (as provided) | α = 1.5, 2, 3 | α = 0.5, α = 0 | 2 |
| fastMRI knee (external) | ×1 (M4Raw-equivalent noise) | ×1.25, ×1.5, ×2, ×3 | – | 2 |

- CT: the test input is full dose + α · (low dose − full dose). With d₀ the provided fraction, the
  quantum-noise equivalent d follows from 1/d − 1 = α²(1/d₀ − 1). The ladder keeps the texture of the validated
  inserted noise; beyond α = 1 it ignores the growth of electronic noise and photon starvation. The pilot
  contains no projection-domain dose test; this is decided again for the journal version.
- MRI: the native noise level is estimated per coil from two repetitions on measured k-space positions. The
  M4Raw reference is itself an average of noisy repetitions and contains the input repetition (one of six for
  T1w and T2w, one of four for FLAIR in the test archive).
- Radiographs: Poisson noise before the logarithm with a fixed detector model, 10⁵ photons per pixel without
  attenuation at full dose and a largest line integral of 4, applied to 8-bit images. The ct2xr radiographs are
  synthetic.
- CT windows: abdomen −160 to 240 HU, chest −1350 to 150 HU.

None of these degradations is the Gaussian noise of arms 3 and 4.

## 5. Measures

All image measures come from one evaluator, the first study's NumPy code ported with exact parity
(`code/validation`): tiled inference with 256-pixel tiles and an overlap of 128, on whole test images; PSNR
with data range 1; SSIM with a Gaussian window of 11 pixels (σ = 1.5), K₁ = 0.01, K₂ = 0.03, reflecting
borders; MS-SSIM with five scales and the standard weights. The evaluated network is the averaged generator
after the last update. No checkpoint is selected on any data. Each measure is also computed for the identity
map (the degraded input against the reference).

Per run, unit and level, a measure is the mean over the unit's images and realizations. From these:

| Name in the tables | Definition | Role |
|---|---|---|
| `loss_psnr` | PSNR at the trained level minus the mean PSNR over the unseen harder levels, equal weight per level (the degradation AUC of the first study with the trained level as reference). Lower is better | **primary** |
| `abs_psnr_harder` | mean PSNR over the unseen harder levels (absolute mean under degradation) | secondary; guards a "yes" of Q1, Q2 and QU (section 7) |
| `loss_ssim`, `loss_ms_ssim` | the same loss for SSIM and MS-SSIM | secondary |
| `psnr_trained`, `ssim_trained`, `ms_ssim_trained` | the standard test: clean, as-trained inputs | no-loss condition (section 7); validity |
| `psnr_hardest`, `ssim_hardest` | at the hardest level | reported |
| per-level curves | PSNR, SSIM and MS-SSIM at every level, easier levels included, with the identity map | reported |
| `task_harder`, `task_trained` | the task-relevant measure (below), mean over the harder levels and at the trained level | secondary |

- **Valid run:** its mean PSNR at the trained level exceeds that of the identity map. Runs that are not valid,
  and runs recorded as invalid in the registry (divergence, crash), are not replaced; their pairs drop out;
  every run is listed with its reason.
- **Collapse:** a unit has collapsed if more than half of its test images at the hardest level are worse than
  their degraded inputs. The share of collapsed units is reported per run and arm.

**Task-relevant measure, one per modality, with no new annotation.** Every value is oriented so that higher is
better.

| Modality | Measure | Reference | Tool and licence |
|---|---|---|---|
| CT | Dice of organ masks segmented on the restored volume: liver, spleen, both kidneys, pancreas and aorta (abdomen); the five lung lobes, heart, aorta and trachea (chest) | masks of the same model on the full-dose volume | TotalSegmentator, task `total`: Apache-2.0 (repository page, 24 Nov 2026) |
| MRI | Dice of brain-structure masks on the restored volume: cerebral white matter, cerebral cortex, lateral ventricles, thalamus, caudate and putamen | masks of the same model on the reference volume | SynthSeg: Apache-2.0 (repository page) |
| Radiographs | one minus the absolute least-squares coefficient of the error (output − reference) on the bone image, both with their image means removed. The bone image is the dataset's own bone component for ct2xr, and the clean radiograph minus the reference for JSRT and SZCH | – | – |

For CT the evaluator restores every slice of the test patients at the trained level and at each harder level
(first realization), with inputs computed by the function that made the manifest files, and maps the 8-bit
output back to HU inside the window. **Feasibility comes first and uses reference and input images only:** a
measure is used on a test set only if the model runs on all reference volumes and finds every listed structure
in at least three quarters of the units (a structure that fails is removed from the list), and if the degraded
inputs at the hardest level score lower than at the trained level. The tool versions, the final structure lists
and the outcome are recorded in the evaluation registry before any restored image is segmented. A measure that
fails is recorded as not available. No task measure is planned on LoDoPaB-CT and fastMRI knee.

## 6. Fair comparison

**Equal across the ten arms of a dataset.**

| Item | Rule |
|---|---|
| Data | the same training, validation and test manifests (hashes in section 10); the same 8-bit view; the same crop and flip rule |
| Seeds | 4001 to 4005; a seed fixes the initialization draws, the data order, the crops and flips, and the augmentation noise |
| Update budget | 100,000 updates at batch 8 for every arm; no early stopping; the last update is evaluated |
| Trainer, losses, optimizer, discriminator | identical; the arms of a tested pair differ only in the property named in section 3 |
| Learning-rate selection | the same candidates, procedure and number of tuning runs for every arm (below) |
| Test inputs | identical files per level and realization |
| Evaluator and measures | one code path for all arms |
| Analysis | one script, frozen with the protocol; the same contrasts and rules on every dataset |

Arms 1 to 4 and arms 5 to 10 are different networks with different parameter counts (29.2 M against 4.9 M).
Every tested pair compares two arms of one network. M compares two such differences inside one U-Net body; MN
compares a difference in NAFNet with a difference in the U-Net and is supporting only. No statement rests on
the level of one network against the other.

**Learning-rate selection.** The first study's rate is 2·10⁻⁴ for generator and discriminator. Candidates are
the multipliers 0.3, 1 and 3, applied to both rates. The arms form five families, each holding one tested
pair: F (arms 1, 2), FA (arms 3, 4), L (arms 5, 6), U (arms 7, 8) and H (arms 9, 10).

1. For every dataset, arm and candidate, one tuning run: seed 4000, 20,000 updates (1,000 reconstruction
   updates, then 19,000 joint updates), everything else as in section 3.
2. Score: PSNR of the averaged generator on the validation partition of split A at the trained level. No test
   image and no degraded input is read.
3. For each dataset and family, the candidate with the highest mean score over the family's two arms is
   selected (a tie goes to the smaller rate). Both arms of the family train at this rate, so each tested pair
   compares two networks at one rate, chosen without favouring either.
4. If the selected candidate is 0.3 or 3, one further candidate (0.1 or 10) is run for both arms and the rule
   is applied once more. There is no further step.

Cost per arm: three tuning runs of one fifth of the budget for every dataset, 0.6 of a full run, equal for all
arms. In total 4 datasets × 10 arms × 3 candidates = 120 tuning runs, the updates of 24 full runs. Step 4 adds
at most 4 datasets × 5 families × 2 arms = 40 tuning runs. The tuning table, each arm's own best candidate,
whether the arms of a family agree, whether the tuning followed this plan and whether the runs used the
selected rate are reported (`T9_lr_selection`), and the GPU-hours of tuning are listed per arm. The scaling has
no tunable constant.

**Reported for every dataset and arm** (tables of section 10):

- PSNR, SSIM and MS-SSIM on clean inputs (trained level) and on degraded inputs (every harder level, their
  mean, the hardest level), with the identity map next to them;
- the degradation AUC (`loss_psnr`, and its SSIM and MS-SSIM forms) and the absolute mean under degradation;
- the task-relevant measure of the modality;
- the number of generator parameters;
- training GPU-hours per run and in total, with the card type; evaluation GPU-hours; peak memory;
- inference time per test image;
- the selected learning rate, the tuning runs behind it and their GPU-hours;
- valid seeds, invalid runs with reasons, and the share of collapsed units.

Per-dataset results are shown, not only averages.

**Cost.** Run logs come from shared servers, so the comparison of time uses a benchmark: for every dataset and
arm, three repeats of 1,000 training updates and of the inference on a fixed list of test images, on an
otherwise idle GPU of each card type (RTX A6000, RTX 4090). The factor is applied inside the normalization
layer for training and folded into the gain for inference; forward hooks, which cost 3 to 4% per update in the
reference-network track's measurement, are not used. "No added cost" means equal parameter counts and, for
arm 2 against arm 1 and arm 4 against arm 3, median training and inference times within 2% of each other.

## 7. Statistics and decision rules

**Unit of analysis:** the patient, subject or volume. Every contrast is paired over units and over seeds that
are valid in all of its arms. A positive value always means that the first arm is better.

| Contrast | Arms | Question | Role |
|---|---|---|---|
| Q1 | 2 against 1 | the scaling in NAFNet | **primary** |
| Q2 | 4 against 3 | the same on top of augmentation | **primary** |
| QU | 6 against 5 | the scaling in the U-Net with channel-wise layer normalization | **primary** |
| N | 8 against 7 | predicted null: the same U-Net with instance normalization | **primary** |
| M | (6 against 5) minus (8 against 7) | **primary mechanism test:** the two effects differ inside one U-Net body | **primary** |
| MN | (2 against 1) minus (8 against 7) | the effect in NAFNet against the effect in the instance-normalization U-Net | supporting, tested |
| Q3 | 10 against 9 | curvature; expected null | secondary, tested |
| D1 | 3 against 2 | which remedy protects more | descriptive |
| D2 | 3 against 1 | effect of the augmentation; reference for the margin of Q1 and Q2 | descriptive |
| D3 | 10 against 5 | hyperbolic network against the first paper's Euclidean generator; reference for the margin of QU and Q3 | descriptive |
| D4 | 9 against 6 | flat network against the scaled U-Net: what the bias tie and the calibrated initialization add | descriptive |
| D5 | 5 against 7 | the two unscaled U-Nets | descriptive |

**For every contrast, dataset and measure:**

- the estimate: the mean difference over units and seeds, in the units of the measure (dB for PSNR);
- the **patient-level bootstrap 95% interval:** percentile interval of the crossed bootstrap, 10,000 resamples
  of units and of seeds, both with replacement (the first study's interval); resamples are shared by all
  contrasts of a test set and their generator is seeded from fixed text;
- the **seed-level 95% interval:** t interval of the seed means, which treats the seeds as a sample of training
  runs; it needs at least three paired seeds;
- **effect sizes:** the difference in dB, the standardized paired difference over units (mean divided by the
  standard deviation of the unit differences), the rank-biserial correlation and the share of units with a
  positive difference;
- for tested contrasts, the **exact two-sided Wilcoxon signed-rank test** on the unit differences averaged over
  seeds, and its **Benjamini–Hochberg** adjusted value at 5% within its family.

**Families.**

| Family | Members | Size |
|---|---|---|
| **Primary** | Q1, Q2, QU, N and M on `loss_psnr`, internal test of each training dataset | 5 contrasts × 4 datasets = **20** |
| Curvature (secondary) | Q3 on `loss_psnr`, internal test of each training dataset | 1 contrast × 4 datasets = 4 |
| Other secondary | the seven tested contrasts (Q1, Q2, QU, N, M, MN, Q3) on `abs_psnr_harder`, `loss_ssim`, `loss_ms_ssim` and `task_harder`, internal tests: 7 × 4 measures × 4 datasets = 112; MN on `loss_psnr`, internal tests: 4; the seven tested contrasts on `loss_psnr` of each of the four external tests: 7 × 4 = 28 | up to 112 + 4 + 28 = 144; the table prints the number tested |

Descriptive contrasts and all other measures are reported with estimates and both intervals, without tests.
With eight test patients the smallest attainable two-sided p-value on a Mayo set is 2/256 ≈ 0.008. In the
primary family of 20, three such results do not pass the correction by themselves (20 × 0.0078 / 3 = 0.052);
four do (0.039). In the curvature family of 4 one such result passes (4 × 0.0078 = 0.031).

**Margin.** A difference in `loss_psnr` below the margin δ counts as none. δ = max(0.20 dB, half the reference
effect on the same test set), where the reference effect counts only if its bootstrap interval lies above 0.
The reference is:

- for Q1 and Q2, the effect of the augmentation (D2);
- for QU and Q3, the gain of the hyperbolic network over the first paper's Euclidean generator (D3), which is
  the first study's rule for "the flat network retains the robustness";
- for N, the effect of the scaling in the layer-normalized U-Net (QU).

M, MN and the other measures have no margin.

**Verdicts on a dataset.**

- **yes:** both intervals lie above 0 and the adjusted p-value is below 0.05;
- **no:** both intervals lie below +δ and include 0 or lie below it;
- **undecided:** everything else, reported with its numbers.

For the three robustness contrasts Q1, Q2 and QU a "yes" counts only if the absolute PSNR under shift is also
higher (bootstrap interval of `abs_psnr_harder` above 0); otherwise it counts as undecided. M and MN have no
margin, so their verdict is "yes" or undecided.

For the two contrasts with a predicted null, N and Q3, the verdict is two-sided: **null** if both intervals lie
inside ±δ; **effect** (a **benefit** or a **harm**, by its sign) if both intervals lie on one side of 0, the
adjusted p-value is below 0.05 and they are not inside ±δ; otherwise undecided.

**The primary question in the pilot** has two outcomes, reported separately. One can hold while the other
fails.

*(a) Robustness at no cost, in NAFNet.* It rests on Q1 and Q2 as counted above. A modality is "yes" if at least
one of its datasets is "yes" and none is "no"; it is "no" if at least one is "no" and none is "yes"; otherwise
undecided. CT has two datasets, MRI and radiographs one each. This outcome **holds** if all of:

1. Q1 is "yes" in at least two of the three modalities, and Q2 is "yes" in at least two;
2. no loss on the standard test: on every dataset, for Q1 and for Q2, both intervals of the difference in
   `psnr_trained` lie above −0.20 dB;
3. no added cost (section 6).

It **fails** if any of: Q1 is "no" in at least two modalities; Q2 is "no" in at least two modalities; on some
dataset the scaled arm loses on the standard test (estimate below −0.20 dB with both intervals below 0).
Everything else is **partly**, with the modalities named.

*(b) The mechanism, inside one U-Net body: an effect where additive terms survive the normalization, and none
where they do not.* On a dataset it is **supported** if QU is "yes" (as counted above), N is "null" and M is
"yes"; it is **contradicted** if N is an "effect" or QU is "no". Modalities are formed as above. This outcome
**holds** if it is supported in at least two of the three modalities, **fails** if it is contradicted in at
least two, and is **partly** shown otherwise. MN is reported next to it (`T4b_mechanism`) and does not enter
it: a "yes" for MN where M is not "yes" is a difference between the two networks, not support for the
mechanism.

**Curvature in the pilot.** On each dataset Q3 is null, a benefit, a harm or undecided. The stated expectation
is confirmed on a dataset where Q3 is null. Curvature enters neither primary outcome.

The external tests and the task-relevant measures do not enter these rules; they are reported next to them and
a disagreement is stated. A dataset all of whose runs are recorded as invalid before the start was not run and
leaves the rules. A dataset that was run but has no valid pair for Q1 or Q2 cannot meet condition 2 and blocks
"holds" in outcome (a); in outcome (b) a dataset without a valid pair is undecided.

[One paragraph of this section is omitted from the public copy of this record. The SHA-256 quoted for this record,
`279bef23d7109724123b37fc903e706dc1148370f6f0ff4380d31f07ebb37301`, is that of the complete file.]

## 8. Predictions

"+" means that the first arm of the contrast loses less; "0" means no difference beyond the margin. The
predictions are written by the rule in `analyse_pilot.py`, command `predict`, into `pilot/predictions_v1.csv`
(33 rows: 11 for each of the three prepared datasets); the hash of this file is inside the script and in
section 10.

### 8.1 Expectations for the tested contrasts

| Contrast | Expected | Reason |
|---|---|---|
| Q1 | + on every dataset | shifts and biases survive the channel-wise normalization of NAFNet; the scaling lowers the feature scale relative to them |
| QU | + on every dataset | the convolution biases survive the channel-wise normalization of the U-Net, and no gain can absorb the factor |
| N | 0 on every dataset | the next normalization removes the factor and the offsets; the scaled network is the unscaled one with five re-scaled kernels (section 3) |
| M | + on every dataset | follows from QU and N |
| MN | + on every dataset | follows from Q1 and N |
| Q2 | 0 where the Gaussian augmentation covers the unseen levels, + elsewhere | rule below |
| Q3 | 0 on every dataset | the curvature benefit on low-dose CT was not confirmed in the first paper's paired replication, and the flat network kept the robustness on both of its tasks |

Q2: covered means all of: the test noise has zero mean (true for the CT residual and for radiograph quantum
noise, not for magnitude MRI, whose root-sum-of-squares noise has a floor); it is near-white (noise datasets:
`residual_share_1_4_1_2` ≥ 0.5, white noise giving 0.75; radiographs: white by construction); and its mean
standard deviation over the harder levels is at most 25 grey levels (noise datasets: mean level factor ×
`input_residual_std`; radiographs: the first-order standard deviation of the detector model at the median
target grey level `target_p50`).

| Dataset | Zero mean | Near-white (share above 1/4 cycles per pixel) | Mean standard deviation | Covered | Q2 |
|---|---|---|---|---|---|
| `mayo_ldct_abdomen` | yes | no (0.42) | 21.5 | no | + |
| `m4raw_denoise` | no | yes (0.63) | 14.8 | no | + |
| `ct2xr_bone` | yes | yes (by construction) | 5.1 | yes | 0 |
| `mayo_ldct_chest` | yes | from its property file | from its property file | by the rule | by the rule (Addendum 1) |

### 8.2 Curvature: what would revive an explanation

The first paper proposed four explanations for a curvature benefit on low-dose CT and none on radiographs.
That benefit did not replicate, so none of them has an effect to explain, and none is a prediction of this
protocol. Each is recorded here as a pattern over the pilot's datasets: where Q3 would have to show a benefit,
and where not, for the explanation to be taken up again. The patterns are fixed with the protocol so that a
benefit, if one appears, cannot be fitted to an explanation afterwards.

Properties are measured on the training partition by `data.properties` (300 images per dataset, selected by
hash order), before any training. The two tasks of the first paper were measured with the same script
(`pilot/measure_anchor_properties.py`, which builds an 8-bit view of their training pairs and calls the
property script unchanged). All values are in `pilot/dataset_properties.csv`.

| Dataset | Images | Range p1–p99 | Residual s.d. | Residual / range | Target power 1/8–1/4 | Residual power above 1/4 | Target median | δ-hyperbolicity (relative) | Spectral overlap |
|---|---|---|---|---|---|---|---|---|---|
| `mayo_ldct_abdomen` | 300 | 255 | 9.93 | 0.0389 | 0.04108 | 0.422 | 0 | 0.407 | 0.358 |
| `m4raw_denoise` | 300 | 207 | 7.64 | 0.0369 | 0.05922 | 0.634 | 30 | 0.441 | 0.344 |
| `ct2xr_bone` | 300 | 240 | 15.38 | 0.0641 | 0.00792 | 0.003 | 149 | 0.235 | 0.968 |
| `jsrt_bone` (first paper, radiographs) | 191 | 249 | 6.70 | 0.0269 | 0.00344 | 0.024 | 53 | 0.158 | 0.932 |
| `lodopab_ct_exploratory` (first paper, low-dose CT) | 300 | 98 | 5.12 | 0.0523 | 0.02563 | 0.214 | 56 | 0.314 | 0.453 |

Each explanation names a property and the side on which curvature should help. The threshold of a property is
the geometric mean of its values on the first paper's two tasks, which are the reference points of the scale.
A value within 10% of its threshold is marked borderline; its sign stands.

| Explanation | Property | Curvature would help when | JSRT | LoDoPaB-CT | Threshold |
|---|---|---|---|---|---|
| Intensity range | `input_residual_over_range` | above the threshold | 0.0269 | 0.0523 | 0.0375 |
| Noise-scale texture | `target_share_1_8_1_4` | above | 0.00344 | 0.0256 | 0.00939 |
| Input noise | type of task | the training inputs are noisy versions of the reference | no | yes | – |
| Hierarchy (the standard view) | `delta_rel_patches_mean` | below (more tree-like) | 0.158 | 0.314 | 0.223 |

**Pattern each explanation would need on Q3.**

| Dataset | Expectation of this protocol | Intensity range | Noise-scale texture | Input noise | Hierarchy | The four patterns |
|---|---|---|---|---|---|---|
| `mayo_ldct_abdomen` | 0 | + (borderline) | + | + | 0 | **differ** |
| `m4raw_denoise` | 0 | 0 (borderline) | + | + | 0 | **differ** |
| `ct2xr_bone` | 0 | + | 0 | 0 | 0 (borderline) | **differ** |
| `mayo_ldct_chest` | 0 | by the rule, from its property file | by the rule | + | by the rule | (Addendum 1) |

**Where the patterns differ.** The three prepared datasets have 21 cells (7 tested contrasts each). On Q1, Q2,
QU, N, M and MN there is one expectation and no competing account. The four patterns differ in 3 cells, the Q3
cell of every prepared dataset:

- intensity range differs from texture and from input noise on M4Raw and ct2xr, and from hierarchy on abdomen
  and ct2xr; two of its three cells are borderline;
- **noise-scale texture and input noise ask for the same pattern on every prepared dataset** (and on both
  tasks of the first paper): every dataset with noisy inputs has textured targets. The pilot cannot separate
  them;
- hierarchy asks for no benefit on any prepared dataset, which is also the expectation of this protocol; the
  pilot cannot revive it. It is the more tree-like task, JSRT, on which the first paper found no benefit.

An explanation counts as revived only if Q3 shows a benefit on every dataset where its pattern has "+", and
none where it has "0". With the expectation confirmed, all four stay without an effect to explain.

**Notes.**

- On ct2xr, JSRT and SZCH the input residual is the removed bone image, not noise. `input_residual_over_range`
  then measures the size of the task signal. The rule is applied as written and the cell is read with this in
  mind. The overlap of the residual and target spectra (`residual_target_spectral_overlap`) is not used for a
  sign for the same reason; it is reported descriptively.
- Properties are confounded with dataset identity (scanner, anatomy, size). A pattern that is met would be a
  reason to run the manipulations of section 9, not evidence for the explanation.

### 8.3 Scoring

An expectation of 8.1 is *confirmed* if the sign is "+" and the verdict "yes" (for Q1, Q2 and QU as counted in
section 7), or "0" and "no" (for N and Q3: "null"); *not confirmed* if the verdict is the opposite (for N and
Q3: an effect); *undecided* otherwise. The expectations for M and MN can be confirmed or stay undecided. A
cell of a pattern of 8.2 is *met* if it has "+" and Q3 shows a benefit, or "0" and Q3 is null or a harm; *not
met* in the opposite case; *undecided* otherwise. Every row is reported with its estimate, both intervals and
the margin (`T5_predictions`), and each explanation with the count of its cells and whether its whole pattern
is met (`T5b_predictions_by_explanation`). The external tests take no predictions of their own; whether they
repeat the result of their training dataset is reported. No prediction is edited after fixing.

## 9. Explanation

The pilot stores what is needed to say why an arm loses less, and separates what is planned from what is
descriptive.

**Stored per run** (table `diagnostics.csv`, section 10) at the fixed updates 0 (after initialization and
calibration), 5,000, 10,000, 25,000, 50,000, 75,000 and 100,000, on a fixed probe set: the central 256 × 256
crops of the first 16 validation images of the dataset in manifest order, trained-level inputs.

| Quantity | Definition | Answers |
|---|---|---|
| `activation_rms`, per layer | root mean square of the feature map after each normalization (and after the scaling where there is one) | at what scale each arm's features live, and how training moves it |
| `gain`, `shift`, per normalization, arms 1 to 4 | root mean square of the learnable gain (with the factor: f·γ) and of the shift | whether training undoes the scaling through the gains |
| `bias_to_kernel`, per convolution | ‖bias‖₂ / ‖kernel‖_F | the parameter side of the bias scale |
| `bias_share`, per convolution and normalization | root mean square of the additive term (bias, shift) divided by that of the term it is added to | **the mechanism itself:** how large the surviving additive terms are relative to the features |
| `feature_radius`, per layer, arms 9 and 10 | mean and 95th percentile over pixels of the norm of the feature vector that enters the curvature nonlinearity | whether the curved arm leaves the range in which it equals the flat one |
| `noise_gain`, end to end, per band | power of f(x + n) − f(x) divided by the power of n, in the bands 1/32–1/16, 1/16–1/8, 1/8–1/4 and 1/4–1/2 cycles per pixel and in total; n is white Gaussian noise with σ = 2 grey levels from a fixed generator | how much input noise each arm passes, and at which frequencies |
| `ladder_gain`, end to end, per band and level (last update only) | the same ratio for the real test degradation: outputs and inputs at a harder level minus those at the trained level, first 16 test images; no reference image is used | the same for the unseen degradation itself |
| checkpoints | generator, averaged generator and optimizer state at the seven updates above | later analyses without retraining |

Also kept: training losses every 200 updates and the tuning table of section 6.

**Planned in advance:**

- E0. The mechanism outcome of section 7 (contrasts QU, N and M, with MN next to them), with the identity
  checks of section 3 as its structural part.
- E1. At the last update, the scaled arm passes less noise than its reference where the scaling acts, and the
  same amount where it is absorbed: `noise_gain` in total and per band, arm 1 minus arm 2, arm 3 minus arm 4,
  arm 5 minus arm 6, arm 7 minus arm 8 and arm 9 minus arm 10, per dataset, with seed-level intervals
  (`T8b_noise_gain_contrasts`).
- E2. Runs that pass more noise lose more under shift: Spearman correlation between total `noise_gain` and
  `loss_psnr` over the valid runs of a dataset, once over all runs and once within arms (arm means removed), so
  that an association carried only by the arm differences is visible (`T8c_noise_gain_and_loss`).
- E3. The expectations of section 8.1 and the patterns of section 8.2, scored as stated in 8.3.

**Descriptive, labelled as such in every table and figure:** the per-layer profiles and their course over
training; `gain`, `shift`, `bias_share` and `feature_radius`; `ladder_gain`; the per-level curves; collapse
counts; the tuning sensitivity; the relation between each measured property and the size of each contrast
across datasets (four points); `residual_target_spectral_overlap`; contrasts D1 to D5; the level of NAFNet
against the U-Nets. Nothing descriptive enters a verdict.

**Planned for the full study, not run in the pilot,** each fixed in its own protocol:

- *for the mechanism:* the additive terms removed from the layer-normalized networks (no biases, no shifts),
  where the effect should vanish; the scaling in further networks of both kinds (reference-network track);
  noise-transfer spectra per layer;
- *for curvature, only if Q3 shows a benefit on some dataset:* the manipulations of one image property at a
  time inside one CT and one radiograph dataset (intensity range compressed or expanded; band-limited texture
  at 1/8–1/4 cycles per pixel added or removed; training inputs made noisy), with the flat and the curved arm
  in each cell and the interaction as the contrast; the dose point R = 0.5.

## 10. Reproducibility

**Hashes.**

| What | Where recorded | Checked by |
|---|---|---|
| Every prepared file | manifests (SHA-256 per file) | trainer and evaluator on load |
| Training and test manifests | preparation reports; `run.json` of every run; table below | the analysis script, which refuses other manifests and other row counts |
| Resolved configuration of every run | `config_sha256` in the run registry, written before the queue starts | the queue: a run starts only from its registered configuration |
| Environment | SHA-256 of the lock file, with Python, PyTorch build, CUDA runtime, driver and card type, in `run.json` | reported; one environment on the shared storage for all servers |
| Code | source hash of `when-curvature-helps/code` and of the pinned HypTorch (`code/validation/HYPTORCH_PIN.md`), and the commit of the NAFNet source, in `run.json` | reported |
| This protocol and the analysis script | `WORKPLAN_pilot.md`, dated entry at fixing; the script also in the table below | `analysis_manifest.json` records the hash of the script that ran |
| The predictions | table below; also inside the script | the analysis script |

Fixed with this protocol (SHA-256, first 16 hexadecimal digits unless stated). The manifest values are those
of the preparation reports in `pilot/`; the values of scripts and tables were recomputed on 25 Nov 2026:

| File | SHA-256 |
|---|---|
| `mayo_ldct_abdomen_splitA_train.parquet` / `_test.parquet` (3,443 rows) | `6617d52cb0673258` / `c3fd9b352246042c` |
| `m4raw_denoise_splitA_train.parquet` / `_test.parquet` (13,500 rows) | `b4de587b64f12f15` / `2cea132ab11e0350` |
| `ct2xr_bone_splitA_train.parquet` / `_test.parquet` (2,750 rows) | `b7234fdc399c857a` / `291c746f7edd2c1f` |
| `jsrt_bone_anchor_test.parquet` (550 rows) | `775239d9a0718fc5` |
| `code/data/degradations.py` | `b22df29c29408e7b` |
| `code/data/prep_common.py` | `6435f41fbcfb0aba` |
| `code/data/prepare_mayo.py`, `prepare_m4raw.py` | `74f027c395621509`, `9caf74c57f42f2f8` |
| `code/data/prepare_ct2xr.py`, `prepare_jsrt_anchor.py` | `5bdc6606c70bde65`, `f031241a8dd4fb9f` |
| `code/data/properties.py` | `aa43bdbe5b901a3f` |
| `code/data/make_predictions.py` | `74b4ae141824526b` |
| `pilot/measure_anchor_properties.py` | `23dc86759325024f` |
| `pilot/dataset_properties.csv` (five rows) | `964f06a107e5621d` |
| `pilot/predictions_v1.csv` (33 rows) | `9cc95f5432038a84` |
| `pilot/check_innorm_absorption.py` / `.json` | `d07cb40f9d818530` / `5754ba98e282dfb3` |
| `pilot/analyse_pilot.py` (full value) | `dfeb3399561c1d6dfdb536de3249cc567a589555982b38fa31e91284b796e254` |

Supplied by addendum: the hashes of the chest manifests, of its property file and predictions (Addendum 1,
section 2.3), and of the three external test sets still to prepare.

**Run registry** (`run_registry.csv` in the run root): one row per planned run with `train_dataset`, `arm`,
`seed`, `config_sha256`, `status` and `reason`. It is written by `python analyse_pilot.py plan` (200 rows,
status `planned`); the queue adds `config_sha256` before it starts and is the only writer afterwards. At
analysis every row must be `completed` or `invalid` with a reason. The **evaluation registry**
(`evaluation_registry.csv`) lists every external test set, every task measure, the tuning table, the timing
benchmark and the diagnostics as `available` or `not_available` with a reason.

**Files per run** (`<train_dataset>/<arm>/seed<seed>/`, with the dataset names of section 2 and the arm tags of
section 3):

| File | Content |
|---|---|
| `run.json` | `train_dataset`, `arm`, `seed`, `updates_done`, `learning_rate_multiplier`, `config_sha256`, `train_manifest_sha256`, `test_manifest_sha256` (per test set), `environment_sha256`, code commits, `n_parameters_generator`, `train_gpu_hours`, `evaluation_gpu_hours`, `inference_seconds_per_image`, `peak_memory_gb`, `gpu_model` |
| `metrics__<test_set>.csv` | one row per test row of the manifest: `source_unit_id`, `patient_id`, `level`, `replicate`, `psnr_db`, `ssim`, `ms_ssim`, and the same three for the identity map with the suffix `_input` |
| `task__<test_set>.csv` | `patient_id`, `level`, `value` of the task-relevant measure |
| `diagnostics.csv` | `checkpoint`, `quantity`, `site` (layer name, or `end_to_end`; `end_to_end:<level>` for `ladder_gain`), `band` (`total` or a band of section 9), `value` |

In the run root: `lr_selection.csv` (`train_dataset`, `arm`, `multiplier`, `validation_psnr_db`, `gpu_hours`)
and `timing_benchmark.csv` (`train_dataset`, `gpu_model`, `arm`, `repeat`, `train_seconds_per_1000_updates`,
`inference_seconds_per_image`).

**Analysis script.** `pilot/analyse_pilot.py` (NumPy and pandas only), frozen with the protocol. Its self-test
(`python analyse_pilot.py selftest`, 151 checks) tests every statistic against closed forms or
brute force and runs the whole chain on synthetic metric tables of the ten arms with known effects. It covers
every refusal, the predicted nulls, both primary outcomes, the mechanism read inside the U-Net body with a
supporting contrast that does not replace it, the family sizes 20, 4 and 144, every optional item (task
measures, stored quantities, the 120 tuning runs) and a curvature benefit that revives a pattern. **One command
regenerates every table:**

```
python pilot/analyse_pilot.py analyse --runs <run root> --out <tables> --predictions pilot/predictions_v1.csv --predictions-addendum pilot/predictions_v1_addendum1.csv
```

| Table | Content |
|---|---|
| `T1_runs` | every planned run: status, validity, reason, trained-level PSNR against the identity map, collapse share |
| `T2_measures_by_arm` | every measure of section 5 per test set and arm: mean and standard deviation over seeds |
| `T3_contrasts` | every contrast × test set × measure: estimate, both intervals, effect sizes, test, adjusted value, family and its size, margin, verdict |
| `T4_claim`, `T4b_mechanism` | the two primary outcomes of section 7, per dataset, with MN next to the mechanism; the outcomes and the curvature result per dataset are in `analysis_manifest.json` |
| `T5_predictions`, `T5b_predictions_by_explanation` | every expectation and every pattern cell with its verdict and result; counts per explanation, and whether a pattern is met in full |
| `T6_compute` | parameters, GPU-hours, inference time, memory, card types, learning rate, tuning cost per dataset and arm |
| `T7_levels` | per-level curves of every measure and of the identity map |
| `T8_diagnostics`, `T8b_noise_gain_contrasts`, `T8c_noise_gain_and_loss` | stored quantities per arm and update; the planned analyses E1 and E2 |
| `T9_lr_selection` | the selection of section 6, recomputed; whether the tuning followed the plan and the runs used the selected rate |
| `analysis_manifest.json` | hashes of the script, the predictions and every table; manifest hashes seen; versions; both outcomes |

The same inputs give byte-identical tables. Figures are drawn from these tables only.

**Released with the paper** (code and tables in a public repository with a DOI, linked at submission): the code
of `code/data`, the models, trainer and evaluator, and the analysis script; all run configurations; manifests
and split lists with their hashes; the run registry and the evaluation registry; the per-image metric tables,
task tables and diagnostics of every run, invalid runs included; the tuning table and the timing benchmark;
`dataset_properties.csv` and the prediction files; this protocol and its addenda with their hashes; the
averaged generators of all runs at the last update. Raw data are not re-hosted: scripts rebuild every prepared
set from its source. Derived test images are released only where the licence allows it: Mayo, M4Raw and
LoDoPaB-CT under CC BY 4.0 with attribution; ct2xr under its CC BY-NC-SA 4.0; SZCH under its CC BY-NC 4.0; not
for fastMRI (agreement) and not for JSRT, whose source pages could not be re-read (scripts and hashes only).

## 11. Conduct

1. **Fixed.** This protocol and the analysis script are fixed (hashes in `WORKPLAN_pilot.md`). A change is
   made by addendum only (point 5).
2. **Reproduction gate first.** No run of this protocol, tuning runs included, starts before the reproduction
   gate on JSRT bone suppression has its verdict. The gate's design, conditions, verdict rule and analysis
   script are fixed by the port track in `code/validation/GATE_reproduction.md`, with its own hash; its verdict
   is `code/validation/GATE_verdict.txt`. The verdict REPRODUCED allows the pilot queue to be started. With any
   other verdict the start is the project owner's decision, recorded in a dated addendum before the first run.
   The networks trained for the gate also serve as the JSRT link to the first study.
3. **Smoke.** For every dataset and arm, a short training with the trainer's own steps (reconstruction updates,
   then joint updates, batch 8, seed 4001; arms 9 and 10 after the calibrated initialization) must give finite
   losses and parameters at every update, and a mean reconstruction loss over the last 20 reconstruction
   updates below that over the first 20. An arm that fails on a dataset is not run there; its five runs are
   recorded as invalid with that reason.
4. **Order.** Addendum 1, smoke, feasibility of the task measures, timing benchmark, tuning runs, then the
   200 runs in an order fixed by the queue before it starts. Evaluation follows each run and writes files only.
5. **Addenda.** Any later change (a dataset added, a set dropped, a fix of a preparation error) is a dated file
   `pilot/addendum_<n>_<date>.md` with its SHA-256 appended to `WORKPLAN_pilot.md`. It states whether any pilot
   outcome was known when it was written. Results are reported whichever way they fall, with every deviation
   listed.

## 12. Compute and servers

Planning numbers, not commitments. The benchmark of section 6 replaces them before the queue is planned.

**Time per run of 100,000 updates.**

| Arms | GPU-hours per run | Source |
|---|---|---|
| 1 and 3 (NAFNet) | 8.0 | 0.287 s per update at batch 8 and 256 × 256, 9.9 GB, Tesla V100, generator alone (forward, backward, optimizer step; no discriminator, data loading or evaluation): `hook_pytorch/smoke/nafnet_timing.json` |
| 2 and 4 (NAFNet with the scaling) | 8.3 | 0.299 s per update, same measurement, with forward hooks, which the pilot does not use |
| 5 and 6 | 7.84 and 7.93 | the pilot's trainer with generator and discriminator on an RTX 4090 in deterministic mode, 5,000 reconstruction updates and 95,000 joint updates at the median of 9 timed updates each: `code/validation/smoke_rtx4090.json` of the port track (SHA-256 `ae565e833976d55e…`) |
| 7 and 8 | 7.94 and 7.98 | same |
| 9 | 7.38 | same |
| 10 | 14.78 | same |

The first study's JAX times on an RTX A6000 (2.6 h for the flat and Euclidean networks, 4.4 h for the
hyperbolic network) are not used: the PyTorch trainer measured about three times as long. The medians of the
U-Net arms were noisy (a joint update of arm 5 took 0.18 s at the least and 0.29 s at the median), so their
times are on the high side.

**Runs.**

| Part | Runs | Arithmetic | GPU-hours |
|---|---|---|---|
| Arms 1 to 4 (NAFNet) | 80 | 40 × 8.0 + 40 × 8.3 | 652 |
| Arms 5 and 6 (U-Net, channel-wise layer normalization) | 40 | 20 × 7.84 + 20 × 7.93 | 315 |
| Arms 7 and 8 (U-Net, instance normalization) | 40 | 20 × 7.94 + 20 × 7.98 | 318 |
| Arm 9 (flat) | 20 | 20 × 7.38 | 148 |
| Arm 10 (hyperbolic) | 20 | 20 × 14.78 | 296 |
| **All runs: 4 datasets × 10 arms × 5 seeds** | **200** | 20 × 86.45, where 86.45 h is one run of each arm | **about 1,730** |
| Learning-rate tuning | 120 runs of one fifth of the budget | 4 datasets × 3 candidates × 0.2 × 86.45 | about 210 |
| **Total** | | | **about 1,940** |

Not included:

- the evaluation of the 200 runs (the first study's estimate of 0.3 h per run gives 60 GPU-hours; the pilot's
  test sets are larger);
- the discriminator in the NAFNet arms. If a joint update adds to NAFNet what it adds to the U-Net of arm 5 on
  the RTX 4090 (0.289 − 0.143 = 0.147 s), the 80 runs take 80 × 3.9 = 310 GPU-hours more and their 48 tuning
  runs 37 more;
- the further tuning candidate of step 4 of section 6: at most 40 runs of one fifth of the budget, at most
  4 × 0.2 × 86.45 = 69 GPU-hours;
- the timing benchmark, the smoke runs, restoring every CT test slice for the task measure, and the
  reproduction gate, which has its own plan.

With the quantified items (60 + 310 + 37 + 69) the pilot needs up to about 2,400 GPU-hours. NAFNet is not
timed on the A6000 and 4090 cards; its V100 time is used for them. Peak memory in the same records: at most
3.5 GiB reserved for arms 5 to 9 and 8.9 GiB for arm 10 on the RTX 4090, and 9.9 GB for the NAFNet generator
alone on the V100.

**Servers and the rule.** Two A6000 servers (2 × RTX A6000, 48 GB) and three 4090 servers (4090 server 1, 4090 server 2,
4090 server 3; 2 × RTX 4090, 24 GB); all share storage. On weekdays at most one GPU per server, and only a GPU
with no process on it; from Friday 20:00 to Monday 08:00 all free GPUs; one process per GPU; other users'
processes are never touched. **On 4090 server 3 both GPUs may be used at any time if they are free.** A worker exits
when its run ends or nothing fits. One queue with claims on the shared storage serves all servers.

If every permitted card is free, the 4090 servers give 2 × (108 × 1 + 60 × 2) + 2 × 168 = 792 GPU-hours a week
(4090 server 1 and 4090 server 2 with one card in the 108 weekday hours and two in the 60 weekend hours; 4090 server 3 with two
cards throughout). The A6000 servers, with one card each held by another service, give 2 × 168 = 336. For
1,940 GPU-hours this is about 12 days on all five servers and about 17 days on the 4090 servers alone; for
2,400 GPU-hours about 15 and 21 days. These durations are lower bounds, because cards in use by others are not
counted.

**Environment.** One environment on shared storage for all five servers: its own Python, a pinned PyTorch build
with its own CUDA runtime, the pinned HypTorch and the pinned NAFNet source. It is validated on an A6000 and a
4090 server by the same test suite before the gate, and its lock file is hashed (section 10). Arms 5 to 10 fit
into 24 GB as measured; NAFNet with the discriminator is not measured. An arm that does not fit runs on the
A6000 servers only; smaller tile batches in evaluation do not change results.

## 13. Radiographs in the full study (decided on 24 Nov 2026)

Five radiograph datasets, three with real radiographs and two simulated, listed and counted separately in
every table and summary; headline radiograph claims must hold on the real-input sets.

| # | Dataset | Kind | Role |
|---|---|---|---|
| 1 | JSRT with the bone-suppressed release | real input, algorithm-made reference | train and test |
| 2 | SZCH-X-Rays (75 public pairs) | real dual-energy pairs | external test |
| 3 | CDD-CESM | real pairs from one examination | its own task |
| 4 | ct2xr-projections | simulated (rendered from CT) | training at scale |
| 5 | one dose series (M-SYNTH or own renderings) | simulated (physics) | controlled dose ladder |

The pilot uses 4 for training and 1 and 2 as external tests.

## 14. Remaining before the start

Every point blocks the first tuning run.

1. **Mayo chest:** download the failed series again, prepare and measure the set, and log Addendum 1 with the
   preparation report, the property file and the predictions written by the rule (section 2.3).
2. **External test sets:** prepare `szch_des`, `lodopab_ct_external` and `fastmri_knee_external` (section 2.2),
   each with two independent checks and a hashed preparation report.
3. **JSRT references:** the reader for the 16-bit files in the dataset wrapper.
4. **Task measures:** the feasibility check of section 5.
5. **Arms:** NAFNet inside the pilot's trainer with the factor inside the normalization layer; the Gaussian
   augmentation of arms 3 and 4; the run configurations of the ten arms under the tags of section 3.
6. **Trainer, evaluator and queue:** the evaluator's outputs in the formats of section 10, the stored
   quantities of section 9, the run registry and the evaluation registry, the queue for all five servers.
7. **Environment:** validated on an A6000 and a 4090 server.
8. **Reproduction gate:** its verdict (section 11).
9. **Start:** approved by the user (work plan, point Q5).

The smoke, the timing benchmark, the tuning runs and the 200 runs then follow in the order of section 11.

Not used in the pilot: fastMRI brain, which needs its own data-use agreement, and the 2016 Mayo challenge
cases, for which the source states no licence.

## Decisions folded in

Confirmed by the user on 25 Nov 2026:

| # | Decision | Section |
|---|---|---|
| 1 | the eight arms of draft 2, as described there: NAFNet at width 32 inside the pilot's trainer, the factor before the gain and shift, the input multiplied at the first layer | 3 |
| 2 | a U-Net pair with channel-wise layer normalization, without and with the scaling, in the U-Net body of the instance-normalization pair: ten arms. The primary mechanism test is the contrast inside the U-Net (M); NAFNet against the U-Net is supporting (MN) | 1, 3, 7 |
| 3 | no arm that changes only the initialization of a normalization gain | 3 |
| 4 | margin: the larger of 0.20 dB and half the reference effect; a "yes" for the robustness contrasts also needs a higher absolute PSNR under shift | 7 |
| 5 | fastMRI brain is not part of the pilot | 2.2, 14 |
| 6 | five seeds per arm; the learning rate selected per dataset on its validation split, with the same procedure for every arm family | 3, 6 |
| 7 | flat against hyperbolic network: secondary, with the stated expectation of no difference beyond the margin | 1, 7, 8 |

Decided on 24 Nov 2026 (`pilot/DECISIONS_2026-11-24.md`):

| Point | Decision | Section |
|---|---|---|
| 4 | one task-relevant measure per modality, feasibility first | 5 |
| 5 | external tests: LoDoPaB-CT (CT), fastMRI knee (MRI), JSRT and SZCH (radiographs) | 2.2 |
| 6, 7, 13 | CT windows, detector constants and the 0.20 dB margin kept | 4, 7 |
| 8 | no projection-domain dose test in the pilot | 4 |
| 9 | M4Raw reference follows the dataset paper; confirmed at the source | 2.1 |
| 10 | the 75 real dual-energy pairs are a second external test | 2.2 |
| 11 | fastMRI knee as a training dataset only by addendum | 2.3 |
| 12 | split A only | 2 |
| 14 | environment on the shared storage; both GPUs of 4090 server 3 whenever free | 12 |
| 15 | reproduction gate fixed by the port track in `code/validation/` | 11 |
