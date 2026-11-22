# R1-C Amendment 2: ingredient ablation of the flat endpoint (final training block)

Fixed 2026-11-09 (~13:40 CET). At that point only one flat seed had been seen (C0-1001,
preview); C0-1002 and C0-1003 were not yet evaluated. This is the last training block of the
revision. No further runs follow it.

## Condition

The ablation runs only if C0 reads "Retained" under protocol §5.3 with all three seeds. If
C0 is "Lost" or "Inconclusive", it is cancelled.

## Arms

All arms are JSRT fold 0, seeds 1001–1003, with the reduced-form trainer at R = 0. Each
starts from F̃_0 (protocol §2) and changes exactly one ingredient group toward a standard
Euclidean generator. Everything else stays as in C0: the calibrated initialization, kernel
parameterization, losses, optimizer, data, augmentation (none) and evaluation.

- **A1, free biases.** Each convolution bias b_k (and the head bias) becomes an independent
  trainable parameter. It is initialized to the value F̃_0 has at initialization,
  −2‖z_k‖r_k, so A1 equals C0 at step 0. The norm tie is removed: in F̃_0 the bias is
  −2‖z_k‖r_k with a learned offset r_k.
- **A2, standard scaling.** The input scale is 1 instead of 0.1, and the post-normalization
  factor is 1 instead of 1/(√0.1·√C). Biases stay norm-tied.

## Endpoints and readings

Endpoints are as in protocol §4: Gaussian degradation AUC (primary), clean PSNR, and the
collapse indicator (below-identity rate > 0.5 at σ = 75). Intervals are the paired crossed
bootstrap, with the random-effects interval reported alongside. δ = 1.9.

For each arm X, compared with C0:
- **Ingredient necessary:** the interval for X − C0 lies below −δ, or at least 2 of 3 seeds
  collapse.
- **Ingredient not necessary:** the interval lies above −δ and no seed collapses.
- **Inconclusive:** otherwise.

Validity is checked as in §5.1, plus forward identity of A1 and C0 at initialization.

## Scope

The calibrated initialization, β-concatenation constants and the upsampling operator are not
ablated. If neither arm is "necessary", the robustness is attributed to the untested
remainder, or to the combination of both ingredient groups, and is reported that way.

## Scheduling

A second ordered pool: A1-1001, A2-1001, A1-1002, A2-1002, A1-1003, A2-1003. One GPU per
server (weekday rule). A host starts the pool only after its R1-C pool worker has ended.
