# R1-C Amendment 5: reinstate ablation arm A2 (standard scaling) on JSRT

Fixed 2026-11-10 (~20:00 CET) at the project owner's request, before any A2 run.

**Results already seen when it was fixed:**
- C0, Retained;
- A1 seeds 1001 and 1002, preview only (A1-1003 was still training);
- L0 seeds 1001 and 1002 (A1-1003 still training).

**Status.** Arm A2 was defined in Amendment 2, which was fixed before any C0 result. Its
definition, endpoints, readings and validity checks were fixed there and are used unchanged.
Amendment 3 had replaced A2 by L0 to keep the training freeze. A2 is now reinstated post hoc,
to complete the ingredient ablation: A1 tests the norm-tied biases, and A2 tests the input and
post-normalization scaling. Its results are labelled post hoc.

## Runs

A2 runs on JSRT fold 0, seeds 1001–1003, with the reduced-form trainer at R = 0 and
`flat_ablation: standard_scaling`:
- the input scale is 1 instead of 0.1;
- the post-normalization factor is 1 instead of 1/(√0.1·√C);
- the biases stay norm-tied.

Everything else is as in C0. The implementation checks are in `checks/a2/`: initialization and
trained-checkpoint parity with the independent verifier, and a finite smoke run.

## Readings

As in Amendment 2, A2 is compared with C0, with δ = 1.9:
- **Ingredient necessary:** the interval for A2 − C0 lies below −δ, or at least 2 of 3 seeds
  collapse.
- **Ingredient not necessary:** the interval lies above −δ and no seed collapses.
- **Inconclusive:** otherwise.

## Scheduling

A2 is appended to `pool3_worker.sh` after the Amendment 4 runs, so it is claimed by pool3
workers relaunched by the watcher.
