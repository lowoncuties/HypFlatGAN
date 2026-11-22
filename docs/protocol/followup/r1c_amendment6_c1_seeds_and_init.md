# R1-C Amendment 6: matched-trainer R = 1 seeds (C1), the flat network from Kaiming initialization (A3) and the Euclidean end (A4)

Fixed 2026-11-10 (~20:30 CET), before any run below existed.

**Why it was added.** Both arms answer points raised in an external pre-submission review that the
owner requested.
1. C0 (reduced-form trainer, R = 0) is compared with the original H/E arm (original
   implementation), so the primary contrast changes the implementation as well as curvature. C1
   (reduced-form trainer, R = 1) is the bridge, but it has one seed.
2. A1 and A2 both keep the calibrated initialization. With a non-affine layer normalization
   after every convolution, kernel scale does not change the function but does change the
   effective step size under Adam, so the initialization is a candidate mechanism in its own right.

**Results seen when this was fixed.**
- C0 (3 seeds) and C1 seed 1001.
- A1 seeds 1001 and 1002.
- L0 seeds 1001 and 1002.
- The R1-A, R1-B, R1-D and C2 blocks.

**Status.** Post hoc. The protocol's primary reading (C0 − H/E, §5.3) and all earlier readings
stay unchanged and are reported first.

## Runs

All runs are JSRT fold 0, reduced-form trainer, no augmentation, with the same data, losses,
optimizer, update budget and evaluator as C0.

- **C1, seeds 1002 and 1003.** R = 1, configured exactly as C1 seed 1001.
- **A3, seeds 1001–1003.** R = 0, as C0, except
  `initialization: poincare_kaiming` with `calibration_batch_size: 0` and
  `calibration_max_steps: 0`. The HNN++ kernels are drawn from the same seeded Kaiming-normal
  draw as C0, offsets start at zero, and the Newton distance-preserving rescaling of each
  convolution is skipped.
- **Code.** A3 needs one guard relaxed: the reduced-form generator accepts `poincare_kaiming`
  at R = 0. To leave the audited `code_a2` tree of the LoDoPaB-CT runs untouched, the change is
  made in a copy, `code_a3`. All other configurations must resolve identically in `code_a2` and
  `code_a3`.

- **A4, seeds 1001–1003 (added before any run, at the reviewer's suggestion).** This is the
  Euclidean end inside the reduced-form trainer: free biases, standard scaling and Kaiming
  initialization together (`flat_ablation: free_bias_standard_scaling` with
  `initialization: poincare_kaiming`). Its function class equals that of E/E, and it differs
  from E/E only by constant kernel and concatenation scales, which fold into the parameters.

## Pre-launch checks (CPU, results in `checks/a6/validation.json`)

- Every existing follow-up configuration resolves identically in `code_a2` and `code_a3`.
- A3 and C0 share the seeded Kaiming draw, and the calibration rescales each kernel leaf by
  one scalar, so at initialization A3 equals C0 up to ε and the head scale. This is checked
  with one forward pass.
- A4 initializes and runs finite.
- Amplitude test: f(x) is compared with f(0.5x) for the untrained, zero-bias E/E generator and
  for the untrained flat generators. If a bias-free network with non-affine layer
  normalization cannot encode intensity, R1-B does not test the mechanism of Mohan et al.

## Readings (δ = 1.9 AUC, intervals as in protocol §4–5)

- **Same-trainer curvature contrast, C0 − C1, seeds 1001–1003, paired by seed.** It is read with
  the §5.3 rule: Retained, Lost or Inconclusive, with the collapse indicator. It is reported
  next to the primary C0 − H/E reading, as a same-implementation check of it. If the two
  readings differ, the paper states both and qualifies the curvature claim.
- **If the two curvature readings disagree.** "Curvature is not necessary" is stated only if
  C0 − H/E and C0 − C1 both read Retained. If either reads Lost, the claim is withdrawn. In any
  other combination it becomes "curvature was not shown to be necessary", with both readings
  reported.
- **Initialization, A3 − C0.** It is read with the Amendment 2 ingredient rule:
  - **Necessary:** the interval lies below −δ, or at least 2 of 3 seeds collapse.
  - **Not necessary:** the interval lies above −δ and no seed collapses.
  - **Inconclusive:** otherwise.

- **Euclidean end, A4.** A4 − E/E (original implementation) and A4 − C0 are read with the
  same rules:
  - **Reproduces E/E:** at least 2 of 3 seeds collapse and the A4 − C0 interval lies below
    −δ. The ingredients are then jointly necessary, and the fast trainer reproduces the
    Euclidean failure.
  - **Does not reproduce E/E:** no seed collapses and the A4 − C0 interval lies above −δ.
  - **Inconclusive:** otherwise.
- **Collapse claims are counts.** They are reported as k of n with exact (Clopper–Pearson)
  95% bounds. "Never" is not used; for example, 0 of 3 is compatible with a rate of up to
  71%.
- **Go or no-go for submission.** The submission on Monday 16 November goes ahead if A4
  reproduces E/E, or if A4 is inconclusive and the paper states this. If A4 does not reproduce
  E/E, part of the flat-versus-E/E gap may come from the trainer. Submission then waits until
  this is investigated: E/E retrained in the reduced-form trainer, or the change-of-variables
  check of a trained E/E checkpoint. Expected delay about one week. The owner makes the final
  call.

## Scheduling

A fourth pool runs these arms: `pool4_worker.sh`, `claims4`, `pool4.log`, code `code_a3`. The
order is C1-1002, C1-1003, A3-1001, A3-1002, A3-1003, A4-1001, A4-1002, A4-1003. A host starts pool4 only once every
pool3 run has been claimed and no pool3 worker is running on that host. The weekday GPU rule
applies.
