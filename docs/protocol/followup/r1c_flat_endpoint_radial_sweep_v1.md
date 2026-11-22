# R1-C: flat endpoint and radial-scale sweep (post hoc follow-up, protocol v1)

Fixed on 2026-11-08 (23:10 CET), before any R1-C model was trained or evaluated. This is a
post hoc study. It reuses the locked test sets, which have already been seen in the
confirmatory analysis, so it cannot be read as an independent confirmation.

## 1. Question

Is the noise robustness of the H/E generator on JSRT caused by its finite-curvature
nonlinearity? Equivalently: does robustness survive when the same network family is taken to
its exact flat member?

## 2. Model family

The family F_R is defined and verified in
`article/manuscript_v2/reduced_form/README.md` (§4, §6.7–6.8, §7).

- **Definition.** F_R is the H/E generator with curvature c = 0.1·R² and
  max_radial_argument m = R. Everything else stays fixed:
  - the parameterization and initialization;
  - the calibration, done once at R = 1 and reused at every R;
  - the layer norm (ε = 1e-5, no affine);
  - the 0.1 input scale, β-concatenation, average pooling, geodesic upsampling, ReLU and
    the sigmoid head;
  - the discriminator, losses, optimizer, steps, EMA, data, splits, augmentation and seeds.
- **R = 1** is the original H/E configuration.
- **R = 0** is the exact flat network F̃_0, implemented without division by R:
  - 3×3 convolutions with kernel 2(β_{9C}/β_C)Z and bias −2‖z_k‖r_k;
  - non-affine layer norm × 1/(√0.1·√C), ReLU, average pooling;
  - origin-aligned bilinear ×2 upsampling, concatenation with constant β-scales;
  - a 1×1 head with kernel 2Z_h and bias −2‖z_h‖r_h, then the sigmoid.
- **Geometric reading.** R is the dimensionless radius of the normalised features
  (√c‖n‖ = Rφ), so the sweep is a radial-scale (effective-nonlinearity) sweep. It is not a
  pure curvature sweep: at fixed m, c alone is a reparameterization.
- **F̃_0 is not the original E/E arm.** F̃_0 keeps the HNN++ parameterization, calibration,
  0.1 input scale and β-concatenation, and uses the flat limit of geodesic upsampling. It is
  reported against both H/E and E/E.

## 3. Runs (in priority order)

| ID | Task | R | Seeds | Purpose |
|---|---|---|---|---|
| C0 | JSRT fold 0 | 0 | 1001, 1002, 1003 | flat endpoint |
| C1 | JSRT fold 0 | 1 (reduced-form trainer) | 1001 | training-level implementation check |
| C2 | DIV2K | 0 | 1001, 1002, 1003 | negative-control task (H/E is worse than E/E there) |
| C3 | JSRT fold 0 | 0.25, 0.5 | 1001, 1002, 1003 | intermediate radial scales, only if §5 validity holds and a run takes ≤ 4 h |

- **Training.** The reduced-form trainer (post hoc snapshot), with parity to HyperJAX
  documented before launch. Its output is evaluated with the unchanged evaluator, the
  same corruption cases and the same paired crossed bootstrap (10,000 replicates, root seed
  314159). Comparators are the existing confirmatory H/E and E/E models with the same seeds.
- **Compute.** GPUs are used only under `r1_gpu_scheduling/gpu_rule.sh`.

## 4. Endpoints

- **Primary.** JSRT Gaussian normalized degradation AUC (`normalized_degradation_auc`, the
  evaluator's existing definition), as the difference F̃_0 − H/E.
- **Secondary.**
  - F̃_0 − E/E on the same AUC;
  - clean PSNR (non-inferiority margin −0.20 dB, as in the SAP);
  - failure indicators at each Gaussian level, defined as in
    `manuscript_v2/supplementary_analysis/failure_modes_extract.py`:
    - saturation fraction;
    - below-identity rate;
    - log₁₀ HF gain;
  - noise-response gain = HF energy (squared Laplacian) of (output_noisy − output_clean) /
    the same for (input_noisy − input_clean), per image.
- **Collapse indicator.** A model collapses if, at σ = 75, its below-identity rate exceeds
  0.5 of test images. For reference, the existing models give E/E 1.00 and H/E 0.00 in all
  seeds; saturation is 0.70 vs 0.001.

## 5. Decision rules

Here δ is the equivalence margin, fixed at **1.9 AUC units**. That is half of the observed
JSRT H/E − E/E AUC difference (3.84), so the margin asks whether the flat model keeps at
least half of the hyperbolic advantage. "Interval" means the paired crossed-bootstrap 95%
interval. The seed-level crossed random-effects interval is always reported alongside; if
the two disagree, the statement is qualified.

1. **Validity (gate for interpretation and for C3).** All three must hold:
   - parity of the reduced-form trainer with HyperJAX at R = 1 (forward and gradients,
     within the documented float32 tolerance);
   - all 100k updates finish without NaN or Inf;
   - clean test PSNR exceeds that of the identity map.

   Robustness parity with H/E is a result, not a gate.
2. **Implementation check (C1).** It passes if the C1 − H/E (seed 1001) AUC difference is
   within ±δ and C1 does not collapse. If it fails, stop and investigate. No R1-C
   conclusion is drawn until it passes.
3. **Flat endpoint (C0, 3 seeds).** There are three possible readings:
   - **Retained.** The interval for F̃_0 − H/E lies above −δ and no seed collapses. Then
     finite curvature is not necessary for the robustness, *within this family and
     protocol*. "Equivalent" is said only if the interval also lies below +δ.
   - **Lost.** The interval for F̃_0 − H/E lies below −δ, or at least 2 of 3 seeds
     collapse. Then the robustness depends on finite R. Run C3 (dose–response) and the
     conditional control below.
   - **Inconclusive.** Anything else; it is reported as such. With 3 seeds this is a
     likely outcome.
4. **Conditional control.** Run it only if the result is "Lost" and finite-R models stay
   stable: one Euclidean (E/E) generator with a matched radial squashing of the normalised
   features. It tests generic regularization.
5. **DIV2K (C2).** Descriptive, with intervals against both arms. No directional
   hypothesis is set.

## 6. What does not change

- The data, splits, preprocessing, augmentation, losses, loss reductions, RNG streams,
  evaluation protocol, metrics and aggregation.
- The original confirmatory results and their reporting. R1-C is reported as a post hoc
  follow-up, next to them.

## 7. Amendment 1: R1-D, geometry × augmentation

Fixed 2026-11-09 (~10:00 CET), after the R1-A/R1-B analysis and before any R1-C or R1-D run
existed. The R1-A result motivated it: E/E with noise augmentation no longer collapses and is
more robust than H/E without augmentation.

- **Runs.** R1-D: JSRT fold 0, H/E with the reduced-form trainer at R = 1. Its noise
  augmentation is identical to R1-A's (the same configuration keys and the same post hoc
  JSRT sigma relaxation). Seeds 1001–1003.
- **Design.** Together with the existing arms it forms a 2×2 on JSRT:
  - E/E vs H/E;
  - each with and without noise augmentation.
- **Primary comparison.** R1-D vs R1-A, with the same Gaussian degradation AUC and clean
  PSNR as in §4. Paired crossed bootstrap; the random-effects interval is reported alongside.
- **Secondary.**
  - All corruption axes, as mean PSNR per level: descriptive, with seed counts.
  - The collapse indicator.
  - The interaction contrast (R1-D − R1-A) − (H/E − E/E), descriptive.
- **Readings** (δ = 1.9 as in §5):
  - **Complementary:** the R1-D − R1-A AUC interval lies above 0, and clean PSNR is not
    worse than −0.20 dB.
  - **Subsumed:** the interval lies within ±δ, or entirely below 0.
  - **Inconclusive:** anything else.
- **Caveat.** The no-augmentation H/E arm was trained with HyperJAX, while R1-D uses the
  reduced-form trainer. C1 (R = 1, reduced, no augmentation) is the bridge, and R1-D is
  interpreted only if C1 passes §5.2.
- **Scheduling.** One shared, ordered work pool on two GPUs (one per server on weekdays):
  1. C0-1001
  2. C1-1001
  3. C0-1002
  4. D-1001
  5. C0-1003
  6. D-1002
  7. D-1003
  8. C2 (DIV2K R = 0) 1001–1003

  Runs with R > 0 become claimable only after the R = 1 parity checks pass.
