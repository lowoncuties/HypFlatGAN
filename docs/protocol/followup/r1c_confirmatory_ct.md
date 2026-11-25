# R1-C confirmatory LoDoPaB-CT block: C0 vs C1 on new paired seeds

Fixed 2026-11-22, before any run of this block existed. The design, the readings and the analysis script are fixed
here. Only the "Scheduling" section records the launch state.

**Why it was added.** An anonymous mock review of the submission version (reviewer C, 2026-11-20, issue M1) noted
that the only evidence that curvature matters, the LoDoPaB-CT comparison of the flat network C0 with the retrained
hyperbolic generator C1, comes from seeds added after interim results, is unpaired, and has an interval that barely
excludes zero. The reviewer asked for a fresh block, fixed in advance, paired, and analysed separately. The owner
approved the block on 2026-11-22 for the revision. It is not added to the submitted manuscript.

**Results seen when this was fixed.** Every earlier CT result:
- C0 seeds 1001–1005 (one collapses: seed 1001);
- C1 seeds 1004–1009, with seed 1005 invalid;
- the unpaired C0 vs C1 AUC contrast −1.88 dB (bootstrap −3.26 to −0.56; RE −3.67 to −0.09);
- the single matched pair, seed 1004: −2.13 dB;
- C0.5, R = 2 and E/E on CT.

**Status.** This is the first CT block whose design, seeds, readings and analysis code are all fixed before its runs.
It is analysed on its own and pooled with no earlier run. Its result is reported whatever it shows.

**Limitation, stated in advance.** The LoDoPaB-CT test set is the one used by every earlier CT block, because no
unused patients with ground truth exist. Only the training seeds, the pairing and the analysis are new. The block
therefore guards against seed selection and flexible analysis, not against adaptation to the test set.

## Arms and runs

Both arms use the reduced-form trainer and the code tree, environment and evaluator of the earlier CT C0 and C1 runs.
- **C0** (`radial_scale_R: 0.0`): the configuration of `lodopab_ct_exploratory_he_followup_r1c_r0_seed1005`.
- **C1** (`radial_scale_R: 1.0`): the configuration of `lodopab_ct_exploratory_he_followup_r1c_r1reduced_seed1005`.

Each new configuration differs from its seed-1005 template only in `experiment.id` and `experiment.seed`.

**Seeds 3001–3005, shared by both arms.**
- C0 and C1 with the same seed share the initialization seed and the data order, so they form matched pairs.
- These seeds have not been used by any run of the project.
- Seeds 2001–2005 were avoided because they are the fastMRI seeds of the original comparison.

Run IDs: `lodopab_ct_exploratory_he_followup_r1c_r0_seed300k` and
`lodopab_ct_exploratory_he_followup_r1c_r1reduced_seed300k`, for k = 1, …, 5.

**Pinned code** (server tree `followup_r1/flat_v1`):

| Component | Pin |
|---|---|
| Training tree `code_a2/train`, `src/*.py` | manifest sha256 `619db3e55011f5786f2323b35fe06e40ef8d3fbfc825a9f628cac863b720ebb2` |
| Evaluation tree `code_a2/eval`, `src/*.py` | manifest sha256 `4bfe94e8dc921e3d962485c99068c569f640aecf04e4fddcef75b807a2e1d1b1` |
| Evaluator `followup_evaluate_a2.py` | sha256 `38800f75a58c85bf13cb858325c20a3bf069485d41a31145d4e28db7a852affc` |
| Template C0 config (seed 1005) | sha256 `f3250e0977fb65f32c30e006a88edccc9946e369b0f0c01ae6c881760ee38e7e` |
| Template C1 config (seed 1005) | sha256 `b014621695ea60c26f72718913f964fb625688a0fcf99e8bb014a5cf7c1edd1f` |
| Trainer | `hypergan_exp.training.lodopab_phase1` |
| Environment | `a6000-cuda12-ct-py311-r1c-flat-v1`, audited for `code_a2/train` on 2026-11-10 |
| HyperJAX | commit `e6bf3aa…`, as recorded in the configurations |

No source file in either tree is newer than the first CT configuration. This is the same code that trained C0
1001–1005 and C1 1004–1009.

**Unchanged from the earlier runs:**
- data, splits and preprocessing;
- the update budget: 5,000 reconstruction warm-up and 95,000 adversarial updates;
- optimizer, EMA, loss and batch;
- the evaluator: locked test set, paper corruption profile, 5 replicates.

## Validity

A run is valid if its mean clean PSNR exceeds the identity map on the fixed failure-mode slice sample, as in the
earlier CT blocks.
- An invalid run is reported. Its pair is dropped from the paired contrast, and no seed is replaced.
- With fewer than three valid pairs, the primary reading is "inconclusive (fewer than three valid pairs)".

## Endpoints and analysis

**Endpoints** are those of the paper:
- PSNR averaged within patient (60 units);
- clean = Gaussian level 0;
- degradation AUC = trapezoid area of (clean − PSNR) over normalized severity.

**Intervals:**
- the paired crossed bootstrap over the valid shared seeds: official seeds, 10,000 replicates, namespace
  `lodopab_ct_exploratory|…|c0_vs_c1_confirmatory_ct`;
- the crossed random-effects interval.

**Orientation.** As in the paper, positive favours the first-named arm (C0). For the AUC, the estimate is
AUC(C1) − AUC(C0), so a negative value means that C0 degraded more and curvature carried robustness.

**Analysis script, frozen now:** `article/manuscript_v2/supplementary_analysis/r1_controls/analyse_ct_confirm.py`,
sha256 `fad957bc945040f66a76eb02d2deb2568e398925fa52d712df6cadedfa41c539`.
- Its `--selftest` reproduces the earlier matched pair, C0/C1 seed 1004: AUC −2.1330, bootstrap −2.2180 to −2.0541.
- A dry run on the earlier seeds 1004–1005, with outputs written outside the project, checked the full code path.
- The script stops before reading any input unless all ten evaluation outputs are present.

## Readings (fixed now)

**Primary: degradation AUC, C0 vs C1.**

| Bootstrap interval | Random-effects interval | Reading |
|---|---|---|
| Upper bound < 0 | Upper bound < 0 | **Confirmed:** curvature carried part of the robustness on LoDoPaB-CT |
| Upper bound < 0 | Includes 0 | **Supported by the bootstrap only**, not confirmed |
| Includes 0 | – | **Not confirmed** |
| Lower bound > 0 | reported | **Reversed:** the flat network degraded less (RE agreement reported) |

**Secondary: the δ_L = 2.0 dB curvature rule, read under each interval.**
- **Retained:** the lower bound is above −δ_L and no valid C0 seed collapses.
- **Lost:** the upper bound is below −δ_L, or at least two valid C0 seeds collapse.
- **Inconclusive:** otherwise.

**Descriptive:**
- collapse counts per arm (below-identity rate > 0.5 at σ = 75, replicate 0), with Clopper–Pearson bounds;
- the clean-PSNR contrast;
- absolute mean PSNR over σ > 0.

**Consequence for the paper,** fixed now. If the primary reading is not "Confirmed", the revision states this and
revises the CT claims in the abstract, the contributions, the results and the conclusion. It does not keep the
earlier wording.

## No interim looks

- Nothing is analysed until all ten runs are evaluated or have failed.
- The queue log records only claims and exit codes.
- No per-run metric of this block is opened before the frozen script runs.

## Scheduling

- **Queue `pool9`,** in pair order: C0 3001, C1 3001, C0 3002, C1 3002, …, C1 3005. It reuses the pool8 worker logic
  (claims, heartbeat, stale-claim release, set-aside of interrupted runs).
- **GPU rule of the owner:**
  - Mon 08:00 – Fri 20:00 (local time): at most one GPU per server;
  - Fri 20:00 – Mon 08:00: any GPU with no compute process.
- **Exactly one process per GPU.** A GPU that holds any other process (a system service, other users' jobs) is not
  free, and a worker claims a run only when its GPU is free under the rule.
- **Workers exit when nothing is left to claim.** A local watcher, in tmux session `hypergan_pool9_watcher`, relaunches
  them under the rule and stops when all ten runs are done, or at Fri 27 Nov 2026 20:00 CET.
- **Expected run times, from the logs of the earlier CT runs:**
  - C0: about 4–5 h training + 3.2 h evaluation;
  - C1: about 4.7 h training + 6.0 h evaluation;
  - about 90 GPU-hours in total.
- **Launch state:** recorded in the study log.
