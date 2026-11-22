# Follow-up R1-B: JSRT bias-constrained Euclidean control (post hoc)

Status: written before training or evaluation (2026-11-08). Authorized by the project owner
on 2026-11-08, under the GPU-use rule in r1_gpu_scheduling/gpu_rule.sh.
Label: post hoc follow-up. The test results of the original runs are already known.

## Question

Mohan et al. (ICLR 2020) showed that CNN denoisers fail beyond their training noise range
largely because of additive bias terms. Does the Euclidean generator's collapse under
strong unseen noise on JSRT persist when every convolution bias is constrained to zero
during training?

## Design (precise)

The arm E/E-bias0 is identical to the confirmatory JSRT E/E runs (seeds 1001–1003, no noise
augmentation) except:
- `model.generator.bias_free = true`. Every generator bias leaf (all convolutions and the
  1×1 output head) is zero at initialization, as in the original runs. Its update is masked
  to exactly zero before Adam (optax.masked + set_to_zero), so it stays 0 throughout
  training and in the EMA.
- `protocol.mode = posthoc`; new identifiers.

What is NOT removed:
- the layer normalization keeps its mean subtraction (it has no affine terms in either arm);
- the sigmoid output remains.

The network is therefore not positively homogeneous, and Mohan et al.'s theoretical
guarantee does not transfer to it. It is a "convolution-bias-free" control.

Code: a copy of the training snapshot hypergan-post-m4-generator-v2, plus these patches:
- an optional config field with default false;
- the optimizer mask;
- the same posthoc relaxation of the JSRT augmentation check as R1-A (unused here).

The evaluation snapshot gets the schema field only. Diffs are stored next to the runs.

Hardware: server 2, physical GPU 1. Seeds run sequentially in one tmux session that ends
itself.

## Evaluation and analysis

Identical to R1-A: locked JSRT test set, `paper` profile, 5 realizations, same paired
crossed bootstrap against the existing E/E and H/E arms. Endpoints are the same:
- clean PSNR;
- degradation areas in both coordinates, and absolute area;
- per-level differences;
- collapse indicators: saturated fraction and below-identity rate;
- secondary corruptions, reported descriptively.

All seeds and radiographs are reported.

## Interpretation (fixed now)

- If E/E-bias0 does not collapse, the Euclidean failure is attributable to bias terms, and
  the hyperbolic advantage on JSRT reflects an avoidable baseline failure.
- If it still collapses, convolution biases alone do not explain the failure.
