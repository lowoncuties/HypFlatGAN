# R1-C replication block on bone suppression (JSRT): C0, C1, E/E and E/E + down-scaling on new paired seeds

Fixed 2026-11-23, before any run of this block existed. The design, the readings and the analysis script are fixed
here. Only the sections "Pinned code and pre-launch checks" and "Scheduling" are completed after the checks and
before the first run starts.

**Why it was added.** Two anonymous mock reviews of the submission version (2026-11-22 and 2026-11-23) asked for a
replication on new seeds under a plan fixed in advance, because the follow-up study grew after interim results.
The owner approved the block on 2026-11-23 for the revision. It is not added to the submitted manuscript.

**Results seen when this was fixed.** Every result of the paper and of the Euclidean baselines, including:
- C0 vs C1 on JSRT over seeds 1001–1008: retained under both intervals; C0 0 of 8 collapse, C1 1 of 7 valid;
- E/E on JSRT: 6 of 7 valid seeds collapse;
- E/E + down-scaling (E/E+scal.), seeds 1001–1005: 0 of 5 collapse, +4.34 dB against the pooled E/E seeds.

**Status.** This is the first JSRT block whose arms, seeds, readings and analysis code are all fixed before its
runs. It is analysed on its own and pooled with no earlier run. Its result is reported whatever it shows.

**Limitations, stated in advance.**
- The JSRT test set (fold 0, 50 radiographs) is the one used by every earlier block. Only the training seeds, the
  pairing and the analysis are new. The block guards against seed selection and flexible analysis, not against
  adaptation to the test set or to this split.
- The block was added after the main results and after review-style comments on the manuscript.

## Arms and runs

Four arms, five seeds each, 20 runs. Every arm uses the code tree, environment, trainer and evaluator of its earlier
runs; each new configuration differs from its template only in `experiment.id` and `experiment.seed`.

| Arm | Template configuration | Code tree |
|---|---|---|
| C0 (flat network, R = 0) | `jsrt_bone_he_followup_r1c_r0_fold0_seed1008` | `code_a3` |
| C1 (reduced form, R = 1) | `jsrt_bone_he_followup_r1c_r1reduced_fold0_seed1008` | `code_a3` |
| E/E (Euclidean generator) | `jsrt_bone_ee_followup_r1c_ee_fold0_seed1008` | `code_a3` |
| E/E+scal. (E/E with only the feature down-scaling) | `jsrt_bone_ee_followup_r1c_eedownscale_fold0_seed1005` | `code_a5` |

**Seeds 3001–3005, the same in all four arms.** Runs with the same seed share the data order, so every contrast is
paired. No JSRT run has used these seeds (JSRT runs so far: seeds 1001–1008). The confirmatory LoDoPaB-CT block uses
the same seed numbers on a different dataset.

Run IDs: the template names with `seed300k`, k = 1, …, 5.

Unchanged from the earlier runs: data, split and preprocessing; 5,000 reconstruction warm-up and 95,000 adversarial
updates; optimizer, EMA, loss and batch; the evaluator (`followup_evaluate_a2.py`: locked test set, paper corruption
profile, 5 replicates, tiles 256/128).

## Validity

A run is valid if its mean clean test PSNR exceeds the identity map (32.58 dB), as in the follow-up study.
- An invalid run is reported and excluded; no seed is replaced. A run whose training or evaluation fails is
  treated as invalid.
- A paired contrast uses the seeds valid in both arms. With fewer than three such seeds, its reading is
  "not resolved (fewer than three valid pairs)".

## Endpoints and analysis

- PSNR averaged within radiograph (50 units); clean = Gaussian level 0; degradation AUC = trapezoid area of
  (clean − PSNR) over normalized severity; absolute mean PSNR over σ > 0.
- Collapse: below-identity rate > 0.5 at σ = 75, as in the paper. Counts with Clopper–Pearson bounds.
- Intervals: the paired crossed bootstrap (official seeds, 10,000 replicates) and the crossed random-effects
  interval, both from `analyse_r1_controls.compare`.
- Orientation: positive favours the first-named arm. For the AUC, "A vs B" is AUC(B) − AUC(A).
- Margin δ = 1.9 dB, as in the paper.

## Readings (fixed now)

**R1. Curvature is not needed (C0 vs C1).**
- **Replicated:** the lower bound of the AUC contrast lies above −δ under both intervals, and no valid C0 seed
  collapses.
- **Not replicated:** the bootstrap lower bound is at or below −δ, or at least two valid C0 seeds collapse.
- **Not resolved:** otherwise.
- The paper's rule (retained / lost / inconclusive) is also reported under each interval.

**R2. The Euclidean generator collapses (E/E).** Over the valid E/E seeds:
- **Replicated:** at least four collapse.
- **Not replicated:** at most two collapse and at least four seeds are valid.
- **Not resolved:** otherwise.

**R3. The down-scaling alone protects the Euclidean generator (E/E+scal. vs E/E).**
- **Replicated:** no valid E/E+scal. seed collapses, and the lower bound of the AUC contrast lies above +δ under
  both intervals.
- **Not replicated:** at least two valid E/E+scal. seeds collapse.
- **Not resolved:** otherwise.

**Descriptive:** E/E+scal. vs C0, C0 vs E/E and C1 vs E/E (AUC, clean PSNR, absolute mean PSNR, both intervals);
collapse counts of all four arms.

**Consequence for the paper,** fixed now. Each reading is reported as it falls. If R1 or R3 is "not replicated",
the revision revises the corresponding claim in the abstract, the contributions, the results and the conclusion.

## No interim looks

- Nothing is analysed until all 20 runs are evaluated or have failed.
- The queue log records only claims and exit codes.
- The analysis script stops before reading any input unless all 20 runs are accounted for: an evaluation output,
  or an explicit `--failed <run id>` for a run with a failure marker in the queue.

## Analysis script

`article/manuscript_v2/supplementary_analysis/r1_controls/analyse_replication_jsrt.py`, frozen before the runs.
Its sha256 and its self-test are recorded in the next section.

## Pinned code and pre-launch checks

Completed 2026-11-23, before the first run. Server tree `followup_r1/flat_v1`.

| Component | Pin |
|---|---|
| `code_a3/train`, `src/**/*.py` (C0, C1, E/E) | manifest sha256 `aa2e99036803c6a4f415e9d76b9c9fcc95af4149bee7088801c0bdf036059dad` |
| `code_a3/eval`, `src/**/*.py` | manifest sha256 `c509e1c67b1d3c8c461cf4122655631d020ebf60dd253726b3df5fcb14485d8c` |
| `code_a5/train`, `src/**/*.py` (E/E+scal.) | manifest sha256 `9c33348f0a048d7d50f8d7da5e8c8b83fab5c1093bd69304ba5e06729a35cd6b` |
| `code_a5/eval`, `src/**/*.py` | manifest sha256 `0d029ffd13b99b01bf6249d948eb4db0c90cb353fd9ec3bd590af268f1224506` |
| Evaluator `followup_evaluate_a2.py` | sha256 `38800f75a58c85bf13cb858325c20a3bf069485d41a31145d4e28db7a852affc` |
| Template configs | sha256 prefixes: C0 `52265dfe54ebf9bd`, C1 `05ad8b8e3531e853`, E/E `45fc598323c9ff79`, E/E+scal. `7aa536dad55afc14` |
| Trainer and environment | `hypergan_exp.training.phase1`; `.venv-a6000-cuda12-py311`, as the earlier JSRT runs of these arms |
| Analysis script `analyse_replication_jsrt.py` | sha256 `62fa0c93bddb391149bc2fea968eedd89252a11a4629055a71d714bc9ce0f877` |

A manifest is the sha256 of the sorted list of `sha256  path` lines of the tree's Python sources. No source file
of `code_a3` or `code_a5` was changed for this block; only the 20 configuration files were added.

- **Configurations** (`checks/a11/make_configs_a11.py`, checked by `checks/a11/validate_a11.py`): each of the 20 files
  differs from its template only in the `id` and `seed` lines, and loads.
- **Analysis script.**
  - `--selftest` reproduces a stored earlier contrast through the script's own code path (E/E+scal. vs C0, seeds
    1001–1005: +0.3277 dB, bootstrap −0.6002 to 1.4252) and checks the three reading rules on 13 fixed cases.
  - A dry run on the earlier seeds 1001–1005, with three E/E runs marked as failed and all outputs written outside
    the project, exercised every code path, including invalid runs and fewer than three valid pairs.
  - Without the 20 runs, the script stops before reading any input.

## Scheduling

- **Queue `pool10`,** shared with the standard-normalization block. Order: this block first, by seed across the four
  arms (C0, C1, E/E, E/E+scal. for seed 3001, then 3002, …), so complete seeds accumulate.
- **The confirmatory LoDoPaB-CT block (`pool9`) has priority.** A pool10 worker claims nothing while pool9 has a run
  that nobody has claimed.
- **GPU rule of the owner:** Mon 08:00 – Fri 20:00 (local time) at most one GPU per server; Fri 20:00 – Mon 08:00 any GPU
  with no compute process. Exactly one process per GPU: a GPU that holds any other process is not free, and a worker
  claims a run only on a free GPU. Workers exit when nothing is left to claim.
- **Watcher:** local tmux session `hypergan_pool10_watcher` (`r1_gpu_scheduling/pool10_watcher.sh`); deadline Fri 11
  Dec 2026 20:00 CET.
- **Expected run times** (pool logs): C0, E/E, E/E+scal. about 2.6 h training + 0.7 h evaluation; C1 about 4.4 h +
  evaluation. About 75–80 GPU-hours for the block.
- **Launch state:** recorded in the study log.
