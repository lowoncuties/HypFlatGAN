# R1-C down-scaling block on LoDoPaB-CT: E/E and E/E + down-scaling on the paired seeds 3001–3005

Fixed 2026-12-09, before any run of this block existed. The design, the readings and the analysis script are fixed
here. Only the sections "Pinned code and pre-launch checks" and "Scheduling" are completed after the checks and
before the first run starts.

**Why it was added.** The feature down-scaling that protects the Euclidean generator (E/E+scal.) was trained on
bone suppression (JSRT) only, so the paper had to state that it is untested on low-dose CT. The owner asked on
2026-12-09 to close this gap. The block trains E/E+scal. on LoDoPaB-CT in the original trainer, next to new E/E
runs on the same seeds.

**Results seen when this was fixed.** Every result of the paper and of its follow-up blocks, including:
- E/E on LoDoPaB-CT, seeds 1001–1008: 4 of 8 valid seeds collapse; seeds 1004–1008 have a mean degradation AUC of
  11.97 dB (2 of 5 collapse); C0 vs E/E on seeds 1001–1005: +2.89 dB (bootstrap 1.36 to 4.00);
- C0 and C1 on LoDoPaB-CT, seeds 3001–3005 (confirmatory block, `r1c_confirmatory_ct.md`): no collapse in either
  arm, mean AUC 7.30 and 7.73 dB, C0 vs C1 +0.43 dB (bootstrap −0.28 to 1.34; RE −0.86 to 1.72);
- E/E+scal. on JSRT: seeds 1001–1005, 0 of 5 collapse, +4.34 dB against the pooled E/E seeds; replication block on
  seeds 3001–3005 (`r1c_replication_jsrt.md`): 3 of 5 seeds valid, 0 of 3 collapse, +2.34 dB against E/E (bootstrap
  −0.62 to 4.11), reading "not resolved";
- [One item of this list is omitted from the public copy of this record. It concerns results of another study.
  The SHA-256 quoted for this record, `fd62bc2347ebef8a5654b9b4e4559b40616aa38be7a527379a3436a70dbeb605`, is that of the
  complete file.]

No E/E+scal. generator has been trained on LoDoPaB-CT. In the transfer study LoDoPaB-CT is an external test set
only, and no external-test result has been read.

**Status.** The arms, seeds, readings and analysis code are fixed before the runs. The block is analysed on its
own; its only reference arms are the existing C0 and C1 runs on the same seeds. Its result is reported whatever it
shows.

**Limitations, stated in advance.**
- The LoDoPaB-CT test set is the one used by every earlier CT block. Only the two new arms, their pairing and the
  analysis are new. The block guards against seed selection and flexible analysis, not against adaptation to the
  test set.
- The block was added after all results listed above. The results of the reference arms C0 and C1 on these seeds
  were known when the readings were fixed.
- One architecture and one CT dataset. The transfer study covers other architectures and datasets.

## Arms and runs

Two new arms, five seeds each, 10 runs. Both use the CT trainer, environment and evaluator of the earlier CT runs.

| Arm | Configuration | Code tree |
|---|---|---|
| E/E (Euclidean generator) | template `lodopab_ct_exploratory_ee_followup_r1c_ee_seed1008`; only `experiment.id` and `experiment.seed` differ | `code_a2` |
| E/E+scal. (E/E with only the feature down-scaling) | the same template with `feature_down_scaling: true`; `experiment.id` and `experiment.seed` differ | `code_a5` |

E/E+scal. is the arm of the JSRT blocks: the input is multiplied by the flat network's input scale (0.1), and every
layer normalization is followed by the fixed factor that the flat network applies to its normalized features. It
has no curvature, no calibration and no residual output. `code_a5` is `code_a2` with the later configuration keys;
with `feature_down_scaling` absent it builds the same E/E generator (checked below).

**Seeds 3001–3005, the same in both arms,** and the seeds of the existing C0 and C1 runs of the confirmatory block.
Runs with the same seed start from the same generator parameters (E/E and E/E+scal.; checked below) and use the
same seeding and data modules, which are identical files in both trees, so every contrast is paired. No E/E or
E/E+scal. run has used these seeds on LoDoPaB-CT.

Run IDs: `lodopab_ct_exploratory_ee_followup_r1c_ee_seed300k` and
`lodopab_ct_exploratory_ee_followup_r1c_eedownscale_seed300k`, k = 1, …, 5.

Reference arms (existing, not retrained): `lodopab_ct_exploratory_he_followup_r1c_r0_seed300k` (C0) and
`lodopab_ct_exploratory_he_followup_r1c_r1reduced_seed300k` (C1).

Unchanged from the earlier CT runs: data, splits and preprocessing; 5,000 reconstruction warm-up and 95,000
adversarial updates; optimizer, EMA, loss and batch; the evaluator (`followup_evaluate_a2.py`: locked test set,
paper corruption profile, 5 replicates).

## Validity

A run is valid if its mean clean PSNR exceeds the identity map on the fixed failure-mode slice sample (33.84 dB),
as in the earlier CT blocks.
- An invalid run is reported and excluded; no seed is replaced.
- A paired contrast uses the seeds valid in both arms. With fewer than three such seeds it has no interval.

**Failed and interrupted runs,** fixed now, decided from the exit code and the error output only, never from a
metric:
- *Failed, and thereby invalid:* the trainer stops on non-finite losses or parameters, or ends without the final
  checkpoint for a reason that lies in the training itself.
- *Interrupted, and repeated with the same configuration and seed:* a stop from outside (reboot, killed process,
  full disk) or an error of the software or the environment, such as an import or memory error or an error in the
  evaluator. A repeated training starts from scratch; a repeated evaluation reads the same final checkpoint. Each
  such event is recorded in `article/GOAL.md` with its error output.

## Endpoints and analysis

- PSNR averaged within patient (60 units); clean = Gaussian level 0; degradation AUC = trapezoid area of
  (clean − PSNR) over normalized severity; absolute mean PSNR over σ > 0; PSNR at σ = 75.
- Collapse: below-identity rate > 0.5 at σ = 75 on the fixed slice sample, replicate 0, as in the paper. Counts
  with Clopper–Pearson bounds.
- Intervals: the paired crossed bootstrap (official seeds, 10,000 replicates) and the crossed random-effects
  interval, both from `analyse_r1_controls.compare`.
- Orientation: positive favours the first-named arm. For the AUC, "A vs B" is AUC(B) − AUC(A).
- Margin δ_L = 2.0 dB, as for LoDoPaB-CT in the paper.

Five seeds are judged adequate: if E/E+scal. degrades as the flat network does, the AUC contrast against E/E is
about 3 to 4.7 dB (from the earlier E/E and C0 runs), against a margin of 2.0 dB. No formal power calculation was
made.

## Readings (fixed now)

Each reading is given under the bootstrap interval, which is the paper's rule, and under the random-effects
interval. "Collapse" counts valid E/E+scal. seeds.

**D1. The down-scaling alone protects the Euclidean generator on low-dose CT (AUC, E/E+scal. vs E/E).**
- **Robust:** the lower bound lies above +δ_L, and no E/E+scal. seed collapses.
- **Not robust:** the upper bound lies below +δ_L, or at least two E/E+scal. seeds collapse.
- **Undecided:** otherwise, also with fewer than three valid pairs (unless two seeds collapse).

**D2. The down-scaled Euclidean generator keeps the robustness of the flat network (AUC, E/E+scal. vs C0).**
- **Retained:** the lower bound lies above −δ_L, and no E/E+scal. seed collapses.
- **Lost:** the upper bound lies below −δ_L, or at least two E/E+scal. seeds collapse.
- **Undecided:** otherwise, also with fewer than three valid pairs (unless two seeds collapse).

**Descriptive:** collapse counts of the four arms; E/E+scal. vs C1, C0 vs E/E and C1 vs E/E; the clean-PSNR
contrasts; absolute mean PSNR; PSNR at σ = 75.

**Consequence for the paper,** fixed now. The statement that the down-scaling is untested on low-dose CT is
replaced by the result of D1 and D2, each reported as it falls with its estimate and both intervals. If D1 is "not
robust", the paper states that the down-scaling did not protect the Euclidean generator on LoDoPaB-CT and limits
the claim about the down-scaling to bone suppression in the summary, the results and the conclusion.

## No interim looks

- Nothing is analysed until all ten runs are evaluated or have failed.
- The queue log records only claims and exit codes. No per-run metric or training log of this block is opened
  before the frozen script runs; after a failure, only the error output of that run is read.
- The analysis script stops before reading any input unless all ten runs are accounted for: an evaluation output,
  or an explicit `--failed <run id>` for a run with a failure marker in the queue.

## Analysis script

`article/manuscript_v2/supplementary_analysis/r1_controls/analyse_downscaling_ct.py`, frozen before the runs,
sha256 `49e5652ee70bcf52953c300e6dd31fc22d1a64e623587c5968cfd8b7c9c404d5`.
- `--selftest` reproduces stored earlier results through the script's own code path: C0 vs C1 on seeds 3001–3005
  (+0.4309 dB, bootstrap −0.2812 to 1.3444, and the random-effects interval), the seed means of C0 vs E/E for seeds
  1004 and 1005, and the E/E collapse count on seeds 1004–1008 (2 of 5). It checks the two reading rules on 14
  fixed cases.
- Three dry runs on earlier runs as stand-ins, with all outputs written outside the project, exercised failed runs,
  an invalid seed, fewer than three valid pairs and a wrong `--failed` id.
- Without the ten runs, the script stops before reading any input.

## Pinned code and pre-launch checks

Completed 2026-12-09, before the first run. Server tree `followup_r1/flat_v1`.

| Component | Pin |
|---|---|
| `code_a2/train`, `src/**/*.py` (E/E) | manifest sha256 `619db3e55011f5786f2323b35fe06e40ef8d3fbfc825a9f628cac863b720ebb2` |
| `code_a2/eval`, `src/**/*.py` | manifest sha256 `4bfe94e8dc921e3d962485c99068c569f640aecf04e4fddcef75b807a2e1d1b1` |
| `code_a5/train`, `src/**/*.py` (E/E+scal.) | manifest sha256 `9c33348f0a048d7d50f8d7da5e8c8b83fab5c1093bd69304ba5e06729a35cd6b` |
| `code_a5/eval`, `src/**/*.py` | manifest sha256 `0d029ffd13b99b01bf6249d948eb4db0c90cb353fd9ec3bd590af268f1224506` |
| Evaluator `followup_evaluate_a2.py` | sha256 `38800f75a58c85bf13cb858325c20a3bf069485d41a31145d4e28db7a852affc` |
| Template config (E/E, seed 1008) | sha256 `1b8eb92ea06b31e3b5d2fc6a7eaa4d0a4341f249b5afd22993de253db9154377` |
| Trainer and environment | `hypergan_exp.training.lodopab_phase1`; `a6000-cuda12-ct-py311-r1c-flat-v1`, as the earlier CT runs, for both arms |
| Analysis script `analyse_downscaling_ct.py` | sha256 `49e5652ee70bcf52953c300e6dd31fc22d1a64e623587c5968cfd8b7c9c404d5` |
| Check scripts (`r1c_a12_scripts/`, on the server `checks/a12/`) | sha256 prefixes: `make_configs_a12.py` `526406957118ecf4`, `validate_a12.py` `f7de9e9b9deb718e`, `smoke_cpu_a12.py` `99e3ef67c5da65cd`, `run_validate_a12.sh` `555ddbd4858ed23f` |

A manifest is the sha256 of the sorted list (locale `en_US.UTF-8`) of `sha256  path` lines of the tree's Python
sources. The four manifests equal those recorded in `r1c_confirmatory_ct.md` and `r1c_replication_jsrt.md`: no
source file of `code_a2` or `code_a5` was changed for this block; only the configuration files were added.

- **Configurations** (`make_configs_a12.py`, checked by `validate_a12.py`): the five E/E files differ from the
  template only in the `id` and `seed` lines; the five E/E+scal. files differ from it only in `id`, `seed` and
  `feature_down_scaling`; all ten load in their tree.
- **The two trees build the same E/E generator.** For the template, `code_a2` and `code_a5` give the same
  configuration hash, the same resolved YAML and the same generator output on a fixed probe (maximum absolute
  difference 0.0). `code_a5` changes four files of `code_a2` and adds two model files (models, configuration, and
  a calibration branch of the trainer that this block does not use); the seeding and data modules are identical.
- **The down-scaling is the flat network's.** The factor after a normalization with C channels equals HyperJAX's
  tangent layer normalization with the radial cap for C = 32, 64, 128, 256 (0.559, 0.395, 0.280, 0.198; maximum
  absolute difference 0.0), and the input scale equals that of C0 (0.1). At seed 3001, E/E+scal. starts from the
  same parameters as E/E, and its output equals a written-out forward pass within 1.8e-7.
- **Training smoke on the CPU** (`smoke_cpu_a12.py`; seed 9001, which is no seed of the block; no test image is
  read). Criteria fixed before it ran: finite losses and parameters at every update, and a mean reconstruction loss
  over the last 20 reconstruction updates below that over the first 20. Result: passed. Over 200
  reconstruction and 100 adversarial updates all losses and parameters were finite; the mean reconstruction loss
  was 0.0877 over the first 20 updates and 0.0240 over the last 20 (`checks/a12/smoke_eedownscale_ct.json`).
- **Not checked before the launch:** the E/E+scal. tree on the GPU in the CT environment, and the evaluation of an
  E/E+scal. checkpoint on CT. Both are exercised first by the runs of seed 3001; an error there is handled by the
  rule on interrupted runs above.

## Scheduling

- **Queue `pool13`** (`r1_gpu_scheduling/pool13_worker.sh`, sha256 `138a810907b2ab8d2abe0516d708144bc086307db583276e5c2f5ac52210856e`), derived from the pool9 worker
  (claims, heartbeat, stale-claim release, set-aside of interrupted runs). Order by seed across the two arms:
  E/E 3001, E/E+scal. 3001, E/E 3002, …, so complete pairs accumulate. The worker claims nothing before
  `checks/a12/A12_READY` exists.
- **GPU rule of the owner since 2026-12-09:** at most one A6000 in use under the account at a time, over both
  A6000 servers, at all times. The configurations require an RTX A6000, so the block runs on one GPU, one run
  after the other.
  - The worker starts a process only when its GPU has no compute process, no other GPU of its server holds a
    process of the account, and the server has no worker session of the transfer study's queue or of its task
    stage.
  - The other A6000 server is checked when the worker is started. The local watcher of the transfer study
    (`when-curvature-helps/code/ops/pool12_watcher_one_a6000.sh`) counts the worker's session as the A6000 in use
    and starts nothing else on an A6000.
- **Handover.** The transfer study's queue (pool12) used the A6000 until 2026-12-09. Its worker on that GPU is
  ended after its current run, with no run interrupted, and pool12 continues on the RTX 4090 servers.
- **Hold.** While the file `pool13_HOLD` exists, the worker claims no further run. It is used to pass the GPU to
  the transfer study's task stage between two runs.
- **Expected run times** (pool8 log of the E/E runs on CT): about 2.7 h training + 3.0 h evaluation; about 57
  GPU-hours for the block.
- **Launch state:** recorded in `article/GOAL.md`.
