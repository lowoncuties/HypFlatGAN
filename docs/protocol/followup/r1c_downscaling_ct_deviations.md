# Deviations of the down-scaling block on LoDoPaB-CT

Protocol: `r1c_downscaling_ct.md` (SHA-256 `fd62bc2347ebef8a5654b9b4e4559b40616aa38be7a527379a3436a70dbeb605`,
fixed on 2026-12-09 before any run). The protocol file is not edited: the evaluator records its hash in every
evaluation. Deviations are recorded here.

## Deviation 1 (CT environment of the E/E+scal. arm, infrastructure only), 2026-12-12T21:55+0100

**What happened.** The five E/E+scal. runs (seeds 3001-3005) stopped at start, about 10 s after the launch each
(2026-12-11, 00:54, 06:37, 12:20, 18:03 and 23:47 UTC; exit code 1). The error output of all five ends with
`ValueError: LoDoPaB CT overlay belongs to a different source tree`
(`_record_lodopab_environment`, `training/phase1.py`). The stop is before the training data are loaded: no
model was built and no update was computed. The run folders hold only `run_started.json`,
`resolved_config.yaml`, `git_state.json` and `environment.json`.

**Cause.** The trainer accepts a CT environment only for the source tree named in the environment's audit record.
The environment `a6000-cuda12-ct-py311-r1c-flat-v1` is audited against `code_a2/train`. The E/E+scal. arm runs
from `code_a5/train`. The pins table of the protocol names this one environment for both arms, which cannot work
for `code_a5` while the guard is on. The same error is on record for 2026-11-10 (`deviations.md`, Deviation 2).
The CPU smoke before the launch called the trainer's step functions directly and did not run the start-up code
that holds the guard, so it did not find this.

**Classification.** Under the rule fixed in the protocol before the launch, an environment error is an
interruption, not a failed run: the five runs are repeated with the same configuration and seed.

**State of knowledge when this was decided.** No result of any run of the block had been opened: of the five
finished E/E runs only exit codes, file names, sizes and time stamps were read, and of the five stopped runs
only the error output.

**Remedy.** A CT environment `a6000-cuda12-ct-py311-r1c-a12` was created on both A6000 servers with the
project's own script (`code_a5/train/scripts/cuda/create_a6000_ct_env.sh`, SHA-256 `cfe49541d385ba75...`, the
same file as in `code_a2`). It passed its audit against `code_a5/train` (source-tree SHA-256
`d93f3f429c288604...`). Compared with the audit record of `...-r1c-flat-v1` on each server: same base
environment, same constraints file (SHA-256 `32db286b50d7960c...`), same package versions (astra-toolbox 2.5.0,
odl 0.8.1, h5py 3.11.0, jax and jaxlib 0.5.3 with the CUDA 12 plugin 0.5.3), same HyperJAX source hash. The
records differ only in the source tree they name and in file paths.

The E/E+scal. runs train in the new environment. Everything else is as launched: configurations, seeds, code
trees (pin of `code_a5/train` re-checked, `9c33348f...`), trainer, evaluator and its environment
(`...-r1c-flat-v1` for both arms; the evaluator has no such guard), protocol file, readings D1 and D2, and the
frozen analysis script. No scientific setting changed.

**Check added.** `r1c_a12_scripts/dryrun_startup_a12.py` (SHA-256 `5c05d36aac3bbb09...`) runs the trainer's
`execute_phase1` itself on the CPU, from `code_a5/train` in the new environment, with the smoke configuration
(seed 9001, no seed of the block). Only the CUDA requirement is replaced, and the run is stopped after the first
logged update. It passed on both servers (server 2 190 s, server 1 335 s): the guard accepted the
environment (`ct_environment.json` written), the 39,342 training images were decoded, the model was built and
initialized, and the first update gave finite losses.

Still not checked before the rerun, as stated in the protocol: the E/E+scal. tree on the GPU, and the evaluation
of an E/E+scal. checkpoint on CT.

**Queue.** `pool13_worker.sh` as launched on 2026-12-09 (SHA-256 `138a810907b2ab8d...`) is kept as
`pool13_worker_v1_2026-12-09.sh`. The new version (SHA-256 `a89689806db179da...`) differs in the training
interpreter of the `code_a5` runs and in a check that both interpreters exist before a claim. The five claim
folders with the failure marker are kept under `claims13/<run id>_envguard_<UTC time>`; the worker sets the
stopped training folders aside as `*_interrupted_*`. `pool13_FINISHED` (written on 2026-12-12 00:59 CET, when
every run was evaluated or marked) was removed and the watcher started again. The watcher now looks every 5
minutes instead of every 15 and its deadline is 2026-12-31, because every A6000 was held by other users when
the queue was restarted.
