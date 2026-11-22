# R1-C Amendment 4: additional LoDoPaB-CT seeds, flat and matched R = 1

Fixed 2026-11-10 (~19:40 CET). At this point L0 seeds 1001 and 1002 had been evaluated: seed
1001 collapses and seed 1002 does not. L0-1003 was still training and had not been evaluated.
The project owner requested this amendment, because they consider the seed-1001 collapse a
chance event.

**Status.** Post hoc and exploratory. The amendment does not change the reading under
Amendment 3. L0 is read on seeds 1001–1003 exactly as fixed there (δ_L = 2.0; "Retained"
requires that no seed collapse), and that reading is reported first and unchanged. The runs
below do not redefine "Retained".

## Question

Is the flat model's collapse on LoDoPaB-CT a seed-level chance event that also occurs with
curvature under the same trainer, or is it specific to the flat model?

## Runs

All runs use the reduced-form trainer (`code_a2`), the L0 LoDoPaB-CT configuration (same
data, splits and preprocessing, no augmentation) and the same evaluator and corruption cases.

- **L0, seeds 1004 and 1005:** R = 0, the flat endpoint.
- **L1, seeds 1004 and 1005:** R = 1 (`radial_scale_R: 1.0`), i.e. the C1 configuration
  applied to LoDoPaB-CT.

L0 and L1 use the same seeds, so they share the initialization seed and the data order; they
form matched pairs.

**Order:** L0-1004, L0-1005, L1-1004, L1-1005, flat runs first. One GPU per server under the
weekday rule.

## Endpoints

As in Amendment 3:
- the collapse indicator: below-identity rate > 0.5 at σ = 75 on the fixed 5-slice-per-patient
  sample, replicate 0;
- the Gaussian degradation AUC and clean PSNR, with the patient as the unit.

## Readings

These readings are descriptive; no test has useful power at n = 5. Two counts are used:
- k_F, the number of collapsed flat seeds among L0 1001–1005 (5 seeds);
- k_H, the number of collapsed curvature seeds among H/E 1001–1003 (HyperJAX) and L1 1004–1005
  (5 seeds).

The reading is then:
- **Flat-specific:** k_H = 0 and k_F ≥ 2. Curvature makes the robustness more reliable on
  LoDoPaB-CT.
- **Rare, not attributed:** k_H = 0 and k_F = 1. The collapse is reported as a single
  occurrence in 5 seeds.
- **Not flat-specific:** k_H ≥ 1 and k_F ≤ k_H + 1. The collapse also occurs with curvature,
  so it is not attributed to geometry.
- **More frequent without curvature:** k_H ≥ 1 and k_F ≥ k_H + 2.

**Secondary analyses (descriptive):**
- L0 − L1 for seeds 1004–1005, as matched pairs: AUC and clean PSNR, with the paired crossed
  bootstrap over the 2 seeds;
- L1 against the original H/E arm, by mean.

## Scheduling

The runs go in a separate pool: `pool3_worker.sh`, claims directory `claims3`, log
`pool3.log`. It uses the same CT environment as `pool2b`.
