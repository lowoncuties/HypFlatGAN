# R1-C Amendment 7: second-round runs (CT curvature contrast, JSRT seed extension, L1-only training, one-ingredient arms, intermediate R)

Fixed 2026-11-12 22:34 CET, before any run below existed (first copy on the server, sha256
0e8fc5c6…). Only the Scheduling section was revised afterwards, at 22:38 CET, before the first run
started at 22:39 CET; the runs and readings did not change. No initialization is computed or
screened before training.

**Why it was added.** Two internal pre-submission reviews of 12 November, a blind mock review and
a colleague's review requested by the owner, named five open points:
1. the curvature claim rests on JSRT with three seeds per arm;
2. on LoDoPaB-CT the same-trainer contrast C0 − C1 is open;
3. whether the Euclidean collapse needs the adversarial term;
4. whether one ingredient alone suffices;
5. how robustness depends on the geometry strength R between 0 and 1.

**Results seen when this was fixed.** Everything up to Amendment 6 and Deviation 3:
- JSRT: C0 and C1 (three seeds each), A1–A4, the noise-augmentation arms and the zero-bias
  control;
- LoDoPaB-CT: C0 seeds 1001–1005, and C1 seeds 1004, 1005 (invalid) and 1006;
- DIV2K: C0.

In particular, on LoDoPaB-CT both valid C1 seeds degraded less than all five C0 seeds (seed-mean
AUC 5.94 and 6.72 dB, against 7.51 to 11.02 dB). Block 7a was added because of this
observation.

**Status.** Post hoc and exploratory.
- Every earlier reading is unchanged and is reported first.
- The blocks are independent: the result of one block does not change the reading of another.
- New results are reported whatever they show.

## Common to all blocks

- **Data, model and evaluation.** Same data, update budget (100,000 generator updates), optimizer,
  EMA, evaluator (`followup_evaluate_a2.py`, locked test sets, all corruption families) and
  hardware as the existing follow-up runs, unless stated.
- **Validity.** §5.1 applies per run: clean PSNR must exceed the identity map. An invalid run is
  reported as a run that did not train; it is neither collapsed nor non-collapsed.
- **Collapse indicator.** As in the protocol: below-identity rate > 0.5 at σ = 75.
- **Intervals.**
  - The paired crossed bootstrap (10,000 replicates) decides each rule.
  - The crossed random-effects interval is reported alongside. Where it disagrees with the
    bootstrap, the text says so.
  - "Equivalent within δ" is stated only where both intervals lie within ±δ.
  - Counts are given as k of n with exact (Clopper–Pearson) 95% bounds.

## Runs and readings

### 7a. LoDoPaB-CT curvature contrast (first in the queue)

- **Runs.** C1 (R = 1, reduced-form trainer), seeds 1007, 1008 and 1009.
  - Configs equal the seed-1006 config with only the run id and the seed changed.
  - They use the same code tree as C1 1004–1006 (`code_a2`), the same CT environment and the
    same CT training entry point.
- **Replacement.** An invalid run is reported and replaced by the next unused seed (1010, then
  1011), at most two replacements. The target is five valid C1 seeds together with 1004 and
  1006. Replacement configs are written now; a replacement is queued only after the validity
  check of the run it replaces.
- **Primary analysis.** C0 (seeds 1001–1005) − C1 (valid seeds), for degradation AUC and clean
  PSNR; δ_L = 2.0 dB.
- **Readings.**
  - **Curvature rule, unchanged.**
    - Retained: the interval lies above −δ_L and no C0 seed collapses.
    - Lost: the interval lies below −δ_L, or at least two C0 seeds collapse.
    - Inconclusive: otherwise.
    - C0 already collapsed in 1 of 5 seeds, so "retained" cannot be reached. The AUC interval
      is therefore also reported on its own.
  - **"C1 more robust than C0 on LoDoPaB-CT"** if the bootstrap AUC interval of C0 − C1 lies
    wholly below 0. The text states whether the random-effects interval agrees.
  - **Collapse categories.** The Amendment 4 categories are updated with the new counts, with
    k_H over H/E 1001–1003 and the valid C1 seeds.

### 7b. JSRT seed extension

- **Runs.** C0 (R = 0) and C1 (R = 1, reduced-form trainer), seeds 1004–1008, in the `code_a3`
  tree. Amendment 6 checked that every existing follow-up config resolves identically in
  `code_a2` and `code_a3`. Each arm then has eight seeds.
- **Invalid runs.** Reported and excluded, with no replacement.
- **Primary analysis.** C0 − C1 (eight against eight seeds). Also C0 − H/E and C0 − E/E, with the
  existing three H/E and three E/E seeds of the original comparison.
- **Readings.**
  - The curvature rule at δ = 1.9 dB, with the collapse condition over all C0 seeds.
  - A sensitivity reading at δ = 1.1 dB, half the lower bootstrap bound of the H/E − E/E AUC
    difference, is reported next to it and does not change the verdict.
  - Collapse counts with exact bounds.
  - The three-seed readings stay reported. If the eight-seed reading differs, the paper states
    both.

### 7c. No adversarial term

- **Runs.** JSRT fold 0, seeds 1001–1003 each:
  - **C0-L1:** reduced-form trainer, R = 0, `code_a3`;
  - **E/E-L1:** the original E/E generator, `code_a3`. On every E/E path this tree equals the
    snapshot that trained the original E/E runs (`hypergan-post-m4-generator-v2`), with the same
    HyperJAX source (332c5f48…) and environment.
- **Knob.** `training.reconstruction_warmup_updates: 100000` and `training.adversarial_updates: 0`.
  - The trainer then runs its reconstruction step for all 100,000 updates: generator loss
    λ_rec·L1, the same optimizer and EMA update, and a discriminator that is never updated or
    used.
  - An adversarial weight of zero cannot be set (`lambda_adversarial` must be positive). The
    warm-up route gives the same generator objective.
  - Everything else is unchanged. The E/E-L1 configs are the original E/E configs with
    `protocol.mode: posthoc`, the run id and these two counts changed.
- **Readings.**
  - **"The E/E collapse does not need the adversarial term"** if E/E-L1 collapses in at least
    2 of 3 seeds.
  - **"It needs it"** if E/E-L1 collapses in 0 of 3.
  - **Inconclusive** otherwise.
  - **Descriptive.** C0-L1 − C0 and E/E-L1 − C0-L1 (degradation AUC and clean PSNR, bootstrap and
    random-effects intervals) and the collapse counts of both arms.

### 7d. One-ingredient arms

- **Runs.** Reduced-form trainer, R = 0, JSRT fold 0, seeds 1001–1003, using the flags that build
  A1–A4:
  - **A12:** `flat_ablation: free_bias_standard_scaling` with the calibrated initialization. It
    removes the bias tie and the down-scaling and keeps the calibrated initialization.
  - **A13:** `flat_ablation: free_bias` with `initialization: poincare_kaiming` and no
    calibration. It removes the bias tie and the calibrated initialization and keeps the
    down-scaling.
  - **A23:** `flat_ablation: standard_scaling` with `initialization: poincare_kaiming` and no
    calibration. It removes the down-scaling and the calibrated initialization and keeps the
    bias tie.
- **Combination check.** The flags combine independently. A12 with the initialization of A3 is
  the A4 config; A13 is A1 with the initialization of A3; A23 is A2 with the initialization of
  A3.
- **Reading per arm (X − C0), with the Amendment 2 ingredient rule.**
  - **"The kept ingredient alone suffices":** the interval lies above −δ and no seed collapses.
  - **"It does not suffice":** the interval lies below −δ, or at least 2 of 3 seeds collapse.
  - **Inconclusive:** otherwise.
  - X − A4 is reported descriptively.

### 7e. E/E in the reduced-form trainer: not run

The block was meant to separate the trainer from the parameterization in the A4 − E/E
difference. That check found no trainer difference to test:
- The original E/E runs already used the same code snapshot, the same HyperJAX source, the same
  environment (package lock e6aac510…) and the same monolithic jitted training step as the
  reduced-form generator. The reduced-form trainer was built to reuse the E/E step.
- A rerun of E/E in `code_a3` would therefore replicate E/E, not change its trainer.
- The remaining difference between A4 and E/E is the forward implementation: the reduced-form
  module, with constant kernel and concatenation scales, against the HyperJAX Euclidean U-Net.
- Expressing E/E inside the reduced-form module needs a new code path and a parameter-tree
  mapping with its own parity check. That is more than a small, checkable change, so 7e is not
  run.

Consequence for the text: "A4 differs from E/E by the trainer" should read "by the forward
implementation and its constant scales".

### 7f. Intermediate geometry strength (last in the queue)

- **Runs.** R ∈ {0.25, 0.5}, reduced-form trainer, JSRT fold 0, seeds 1001–1003.
  - They use the configs already written for arm C3 of the original sweep protocol
    (`r1c_flat_endpoint_radial_sweep_v1.md`), which differ from C0 only in `radial_scale_R`.
  - C3 was not run under that protocol: its condition of at most 4 h per run was not met by the
    reduced-form runs at R > 0 (about 4.6 h of training at R = 1).
- **Reading.** Descriptive only, with no verdict: degradation AUC, clean PSNR and collapse count
  per R over R ∈ {0, 0.25, 0.5, 1} (C0, the two new arms, C1), each against C0 with bootstrap and
  random-effects intervals.

## Pre-launch checks (CPU; results in `checks/a7/validation.json`)

- Every new config loads and passes the config validation of its code tree.
- Each new config differs from its template only in the intended lines: id, seed and the block's
  knob. For 7f this applies to the existing configs against C0.
- A12 with A3's initialization equals A4, A13 equals A1 with A3's initialization, and A23 equals
  A2 with A3's initialization.
- One config per new arm builds its models with the run's seeded initialization, and an
  untrained generator forward pass on a random 256×256 batch is finite and in (0, 1).

## Scheduling

- **Pool.** A sixth pool runs the blocks: `pool6_worker.sh`, `claims6`, `pool6.log`.
  - LoDoPaB-CT runs use `code_a2` and the CT environment; JSRT runs use `code_a3`.
  - The evaluator records this amendment as the protocol of every pool6 run.
- **Order.** 7a (1007, 1008, 1009), then 7b (by seed: C0 then C1 for 1004, …, 1008), then 7c
  (C0-L1 then E/E-L1 for each seed), then 7d (A12, A13, A23 for each seed), then 7f (R = 0.25
  then 0.5 for each seed).
- **GPUs.** Exactly one process per GPU.
  - **Regular workers.** One regular worker runs on GPU1 of each server, under the GPU rule of
    `gpu_rule.sh`.
  - **Temporary workers (owner's request).** Any other A6000 with no compute process may get a
    temporary worker in two windows:
    - until Fri 2026-11-13 07:00 CET;
    - Fri 20:00 – Mon 08:00.
  - **How a temporary worker runs.**
    - It claims only runs whose estimated train-plus-evaluation time ends before the end of its
      window. Estimates come from the pool logs times 1.15: LoDoPaB-CT C1 12.5 h; JSRT R > 0
      7 h; other JSRT runs 4 h.
    - It never waits. It exits when nothing fits, when its GPU is not free, or when the pool is
      exhausted; its tmux session ends with it.
    - In these windows the regular workers do not count this pool's temporary processes against
      the one-GPU-per-server rule. Processes of other projects still count.
  - **GPU0 at present.** GPU0 on both hosts is held by another user's process and is never used
    while it is.
  - **Other queue.** The owner's separate launcher of another project waits for GPU0. A temporary worker
    therefore starts on a GPU only after it has been free for at least 30 minutes, which gives
    that launcher its turn first.
- **Relaunch.** A local watcher restarts a host's regular session if it ends before the pool is
  finished, for example after a reboot. It also starts the temporary workers.
- **Wall times.** All runs share the same GPU model and run one per GPU. Wall times are logged,
  but none is used for a cost or speed claim unless the run was alone on its GPU.
