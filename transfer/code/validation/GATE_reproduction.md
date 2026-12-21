# Phase 0 reproduction gate: do the PyTorch arms reproduce the first study on bone suppression (JSRT)?

Fixed 2026-11-25, before any run of the gate existed. The design, the conditions, the verdict and the analysis
script are fixed here. The sections "Pinned code and pre-launch checks" and "Scheduling" were completed after the
checks and before the first run started. The SHA-256 of this file is in `when-curvature-helps/WORKPLAN_pilot.md`
and in the file that releases the queue (`GATE_READY`).

**Purpose.** The follow-up study runs in PyTorch on HypTorch; the first study ran in JAX. Before any new
experiment, the PyTorch code must show the first study's JSRT findings with the first study's data, split,
recipe and test noise. If it does not, that is reported as a finding about implementation dependence; nothing is
tuned.

**Results seen when this was fixed.** Every result of the first study, including on JSRT: the Euclidean generator
(E/E) collapses in 5 of 6 valid seeds (the first study counts 6 of 7: it did not screen seed 1001, whose clean
PSNR is 32.25 dB); the flat network (C0) in 0 of 8; the reduced form at R = 1 (C1) in 1 of 7
valid seeds; E/E with only the feature down-scaling (E/E+scal) in 0 of 5; C0 against C1 retained; E/E+scal
against E/E +5.0 dB (seeds 1001-1003). No PyTorch training run of any arm existed beyond smoke tests of at most
40 updates.

## Runs

Four arms, five seeds each, 20 runs. Seeds 1001-1005, the same in every arm; runs with the same seed see the
same training batches, so the contrasts are paired.

| Arm | Model (`models.ARMS`) | First-study counterpart |
|---|---|---|
| E/E | `ee`: matched Euclidean generator | `jsrt_bone_ee_*` |
| C0 | `c0`: flat network (R = 0) with the bias tie, the feature down-scaling and the calibrated initialization | `..._r1c_r0_...` |
| C1 | `c1`: hyperbolic generator in the reduced form (R = 1) | `..._r1c_r1reduced_...` |
| E/E+scal | `ee_scal`: E/E with only the feature down-scaling | `..._r1c_eedownscale_...` |

Run ids: `gate_jsrt_bone_<arm>_seed<seed>`; configurations in `configs/gate/`, written by
`validation/make_gate_configs.py`; each differs from the others only in run id, arm and seed.

Unchanged from the first study: the JSRT training set of fold 0 (191 radiographs) and the locked test set (50
radiographs); 8-bit conversion of the 16-bit files; crops of 256 with flips and quarter turns from the same
random streams; batch 8; 5,000 reconstruction updates and 95,000 joint updates; Adam 2e-4, betas (0.5, 0.999);
hinge loss plus 100 x L1; EMA 0.999; Euclidean conditional PatchGAN; evaluation of the EMA generator by 256-pixel
tiles with 128 overlap; Gaussian test noise sigma = 0, 5, 10, 15, 25, 35, 50, 75 with five realizations per
level from the first study's random streams. Only the Gaussian axis of the first study's test grid is evaluated.

**Differences from the first study's execution** (none changes the method; all are listed in
`validation/INVENTORY.md`, section 3):
- framework and random draws: PyTorch; the initial parameters of a seed are different numbers from the same
  distributions;
- the 8 crops of an update run in one pass instead of four microbatches of two: the same gradient (parity of
  the update with the JAX microbatched update in float64: 5e-12);
- beta constants accurate to double precision (the JAX constants carry a relative error of 4e-8);
- the calibrated initialization uses this code's Newton solver (same scales as the JAX solver to 7e-6 on
  identical parameters);
- hardware: RTX 4090 (first study: RTX A6000).

## Validity

As in the first study's replication protocol. A run is valid if its mean clean test PSNR exceeds the PSNR of
the identity map (test input against target, mean over the 50 radiographs; 32.58 dB). The rule applies to every
arm. An invalid run is reported, excluded and not replaced. A run whose training or evaluation fails is
invalid: training produced a non-finite value, or training or evaluation ended with an error twice (the second
attempt continues from the last saved state). A paired contrast uses the seeds valid in both arms.

## Endpoints and analysis

- PSNR averaged within radiograph (50 units); clean = level 0; degradation AUC = trapezoid area of
  (clean - PSNR) over the normalized severity j/7.
- Collapse: a run collapses if more than half of the radiographs have, at sigma = 75, a PSNR below that of
  their noisy input (noise realization 0).
- Intervals: paired crossed bootstrap over seeds and radiographs (10,000 replicates, root seed 314159), which
  decides; the crossed random-effects interval is printed next to it.
- Orientation: positive favours the first-named arm; for the AUC, "A vs B" is AUC(B) - AUC(A).
- Margin delta = 1.9 dB, as in the first study.

## Conditions (read on valid seeds)

Each condition HOLDS, FAILS, or is NOT RESOLVED when it cannot be read for lack of valid seeds or pairs.

- **(i)** E/E has at least three valid seeds, and at least two thirds of them collapse.
- **(ii)** No valid C0 seed collapses and at most one valid C1 seed collapses, with at least three valid seeds
  each. One collapse is allowed for C1 because in the first study the reduced form at R = 1 collapsed in 1 of 7
  valid seeds.
- **(iii)** C0 against C1 reads "retained" by the first study's rule: the bootstrap interval of the AUC contrast
  lies above -delta and no valid C0 seed collapses; on at least three valid pairs.
- **(iv)** No valid E/E+scal seed collapses, and the bootstrap interval of the AUC contrast E/E+scal against E/E
  lies above 0; on at least three valid pairs.

A condition that a collapse already decides FAILS even when seeds are missing.

## Verdict

| Verdict | When |
|---|---|
| NOT REPRODUCED | (i) or (ii) fails |
| NOT RESOLVED | otherwise, if (i) or (ii) cannot be read |
| PARTLY REPRODUCED | otherwise, if (iii) or (iv) fails |
| NOT RESOLVED | otherwise, if (iii) or (iv) cannot be read |
| REPRODUCED | all four hold |

**Consequences, fixed now.** No verdict starts anything. REPRODUCED allows the pilot queue to be started by the
coordinator. Every other verdict goes to the project owner with the counts and the JAX values side by side; a
PARTLY REPRODUCED or NOT REPRODUCED verdict is reported as a finding about implementation dependence, and
nothing is tuned.

**How often identical behaviour passes.** With the per-seed rates of the first study's JAX runs (E/E valid
6 of 8 and collapsing in 5 of 6 valid; C1 valid 7 of 8 and collapsing in 1 of 7 valid; C0 and E/E+scal always
valid and never collapsing) and five seeds:

| Condition | Probability that it holds | Cannot be read | Fails |
|---|---|---|---|
| (i) | 0.78 | 0.10 | 0.12 |
| (ii) | 0.86 | 0.02 | 0.12 |
| (iii) readable | 0.98 | 0.02 | - |
| (iv) readable | 0.90 | 0.10 | - |
| all four (the interval conditions taken to hold whenever readable) | 0.67 | | |

The rates come from 5 to 8 runs each and are themselves uncertain. A verdict other than REPRODUCED is therefore
expected in about one case in three even if the two implementations behave identically, and is read with the
printed counts.

**Also printed, not deciding:** the readings with E/E not screened for validity (as in the first study's
published contrast E/E+scal against E/E) and with no collapsed C1 seed allowed in (ii); every run's clean PSNR,
AUC, below-identity rate, collapse and validity next to the first study's JAX run of the same arm and seed.

## No interim looks

- Nothing is analysed until all 20 runs are evaluated or have failed.
- The queue log records only claims, stages and exit codes. The training logs hold losses; no test metric is
  read before the analysis.
- The analysis script stops before reading any metric unless all 20 runs are accounted for: a completed
  evaluation, or a `FAILED` marker written by the queue worker.

## Analysis script

`validation/gate_analysis.py`, frozen before the runs; it uses `train/endpoints.py`.
- `--selftest` (also run at the start of every analysis) reproduces two published contrasts of the first study
  from its stored JAX results through the script's own code path (C0 against C1, seeds 1001-1003: AUC +0.2123 dB,
  bootstrap -0.4622 to 0.8762; E/E+scal against E/E, seeds 1001-1003: +5.0246 dB, 3.7262 to 5.8511; both
  endpoints and both intervals to 1e-4), checks the conditions and the verdict on 34 fixed cases, and runs the
  whole analysis on the first study's JAX runs of seeds 1001-1005, with and without failed runs.
- Applied to the first study's own JAX runs of seeds 1001-1005 the rule gives REPRODUCED: E/E 4 of 4 valid seeds
  collapse (seed 1001 invalid), C0 0 of 5, C1 1 of 4 (seed 1005 invalid), E/E+scal 0 of 5.
- Without the 20 runs the script stops before reading any metric.

## Pinned code and pre-launch checks

Completed 2026-11-25, before the first run.

| Component | Pin |
|---|---|
| Study code (`models`, `train`, `validation`, `tests_torch`, `configs`, `queue`, `env`; documents excluded) | source SHA-256 `6532a85e6d09c12937e57a63e50831805aa1797cf542c51b05e1b7ce6b53af47`; snapshot `pool11/code/6532a85e6d09/`; no git commit (no git identity is configured on the development machine) |
| `validation/gate_analysis.py` | SHA-256 `32ddb9c8a6ad9049828b9a0459fcc7f45e52bcd5d0ebee39511c163add9add2a` |
| `train/endpoints.py` | SHA-256 `3b4c566464b5e67e9c54271de86e908f26f3024590d961ce6e4939f2aafe179f` |
| HypTorch | base commit `324eec1d17710de7dcddbc4c7bd1092af10f5b71` plus the uncommitted changes of `feature/curvature-knob`; source SHA-256 `40573d1cc56ed7ed99a73f9b5a39b5124ba9573b0e90a0e13ee5a11cd269f69b`; snapshot `pool11/hyptorch/40573d1cc56e/` (holds the patch) |
| Environment | `env/venv`, lock file SHA-256 `91d018ff858f2dfaa65db83d70bcfe5d6eeedbeaf9e832d75802b7ee400396bc` (torch 2.4.0+cu121, Python 3.11.11) |
| Training manifest | SHA-256 `241dd9f307ca5bdf6e397e774dac2b1b37fec3957a69898613b7286f023f50f7` (equal to the public copy of the first study) |
| Test manifest (locked test set) | SHA-256 `76bd2c5851e14dcfebfd66f78279ae52742f3c69e1f343ed9738d6c5f0b2c68c` |
| First-study reference tables (`validation/jax_reference/`) | `unit_tables.parquet` `4cee5159a17dc34a`, `input_psnr.csv` `dcbb1868e0f81f95`, `per_run.csv` `31a9edb9f5e4b945` (SHA-256 prefixes) |

Configuration hashes (first 16 hex digits; seeds 1001 to 1005):

| Arm | 1001 | 1002 | 1003 | 1004 | 1005 |
|---|---|---|---|---|---|
| `ee` | `52ec00d6ad44c43d` | `6804d709da36eb5c` | `15f24f767eccade6` | `1a91156cf8dfcb97` | `3a9de7502f586fd5` |
| `c0` | `b7ce32ae78089bc1` | `d27ac9acc2f6fede` | `0f7bb82ddd78c68b` | `92f63e86cffc471c` | `16b98c2bfff5b979` |
| `c1` | `98d66312b107e246` | `7f88ca4a1c735775` | `4d5a7218d8207050` | `99ed4835992b11cd` | `90435915e2e74e20` |
| `ee_scal` | `cb0381d7379fa0db` | `9dd47f9e3143b36f` | `b518e022a8399b37` | `07af9d8f1977399c` | `e9fcb73eea29f51d` |

Every run records these hashes, its seed and the GPU model in `run.json`.

Checks before the launch:
- **Port.** `tests_torch`: 119 tests passed on the pinned state (`validation/VALIDATION_REPORT.md`): parity with
  the JAX code in float64 (forward 4e-14, gradients 5e-13, updates 5e-12) and float32, a NumPy transcription of
  the equations (1e-14), the flat limit and negative controls.
- **Data path.** On the server, with the pinned environment: the 1800 test inputs of the gate have the SHA-256
  that the first study's JAX evaluator recorded (0 differ); the 382 training files match the manifest. The 16-bit
  files are converted by the first study's rule.
- **Determinism.** Two identical runs of 40 updates give identical parameter hashes (`ee`, `c1`); a run stopped and
  continued from its saved state gives the hashes of the uninterrupted run.
- **Analysis script.** `--selftest` passes on the development machine and in the server environment; called on
  the empty run directory, the script stops before reading any metric (exit code 2).
- **Environment.** Import and CPU tests pass on 4090 server 1 and A6000 server 1; GPU check on an RTX 4090.

## Scheduling

- **Queue `pool11`** on the shared storage (`pool11/`): run directories `runs/<run id>/`,
  claims `claims/<run id>/`, log `pool11.log`. Order: by seed across the four arms (E/E, C0, C1, E/E+scal for seed
  1001, then 1002, ...), so complete seeds accumulate.
- **Workers** (`queue/pool11_worker.sh`, one per GPU, in tmux sessions `wch_pool11_gpu<index>`): claim a run, train
  it, evaluate it, write the hashes of its outputs, take the next; they end when nothing is claimable or their GPU
  is not free. A worker that stops leaves a run that the next worker continues from its last saved state.
- **GPU rule** (`queue/gpu_rule11.sh`): only a GPU without any compute process; one process per GPU; Monday 08:00 to
  Friday 20:00 at most one GPU per server, except 4090 server 3, where both may be used when free; in the weekend
  window any free GPU, for runs expected to end before Monday 08:00. On the RTX A6000 servers the first study's
  queue has priority while it has an unclaimed run.
- **Watcher** (`queue/pool11_watcher.sh`, tmux session `wch_pool11_watcher` on the development machine, log
  `validation/logs/pool11_watcher.log`): every 15 minutes it starts workers where the rule allows and writes one
  line. When all 20 runs are evaluated or failed it runs this protocol's analysis once on a server, copies
  `GATE_verdict.txt`, `gate_runs.csv` and `gate_inference.csv` into `validation/`, and ends. It starts nothing else.
- **Duration.** Upper estimates per run including evaluation: 9 h for E/E, C0 and E/E+scal and 16 h for C1 on an
  RTX 4090 (from a timing that shared its GPU with another job), 215 GPU-hours in total: about three days on
  three GPUs, nine on one. When the protocol was fixed every GPU of the five servers was in use by other jobs,
  so the first run starts when a GPU becomes free.
