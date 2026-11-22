# Follow-up R1-A: JSRT noise-augmentation control, Euclidean arm (post hoc)

Status: written before any training or evaluation of these runs (2026-11-08).
Authorization: project owner, 2026-11-08 ("if there are free GPUs ... train on the servers, if
it doesn't take more than 14 hours").
Label: post hoc follow-up. The JSRT test results of the original 28 runs are already known,
so this experiment cannot give independent confirmation. It answers a question raised by
all three round-1 reviewers.

## Question

The hyperbolic generator's robustness advantage on JSRT coincides with the medical models
being trained without noise augmentation. Only DIV2K was trained with σ ~ U[0, 25] (8-bit),
and there the sign reverses. Does the Euclidean generator still collapse under strong
added noise when it is trained with the same augmentation? How does it then compare with
the existing hyperbolic generator, which was trained without augmentation?

## Design

- Arm E/E-aug: identical to the confirmatory JSRT E/E runs (`jsrt_bone_ee_m7_generator_confirmatory_fold0_seed100{1,2,3}`)
  except:
  - `data.gaussian_sigma_max_8bit = 25.0`, which applies the same per-example Gaussian
    condition augmentation as DIV2K, clipped to [0, 1];
  - `protocol.mode = posthoc`;
  - new experiment identifiers.
  Data, fold-0 split, crops, losses, optimizer, update budget, EMA and the evaluated
  checkpoint (EMA at update 100,000) are unchanged.
- Seeds 1001, 1002 and 1003, the same seeds as the original arms.
- The matching hyperbolic arm with augmentation (H/E-aug) is not part of this run. It takes
  about 34 h per run in the current implementation. It is planned separately and depends on
  verifying an exact reduced-form implementation.
- Code: a copy of the training snapshot `hypergan-post-m4-generator-v2`. The only change
  relaxes the configuration check that forbids JSRT augmentation, and it relaxes it only
  for `protocol.mode == posthoc`. The evaluation snapshot `hypergan-post-m4-evaluation-v15`
  gets the same one-line change. Diffs are saved next to the runs.
- Hardware: server 1, physical GPU 1, which is idle; GPU 0 runs another project's queue and is
  not touched. The three seeds run sequentially in one tmux session. The session ends when
  the queue finishes. A hard limit of 14 h applies to the whole queue.

## Evaluation

The locked JSRT fold-0 test set (50 radiographs) is evaluated with the evaluator code used
for the confirmatory runs and with the same settings:
- corruption profile `paper`;
- 5 noise realizations per stochastic level;
- 256×256 tiles with 128-pixel overlap;
- predictions saved.

Noise keys do not depend on the arm, so all arms receive identical corrupted inputs. LPIPS
is not computed.

## Analysis (fixed now)

The E/E-aug arm is paired by seed and radiograph with the existing E/E and H/E arms, using
the same paired crossed bootstrap (10,000 replicates):

1. Clean PSNR: E/E-aug minus E/E, and H/E minus E/E-aug.
2. Degradation area on the Gaussian axis, in both coordinates (planned σ/75 and the ordinal
   coordinate of the original analysis), plus the absolute-PSNR area.
3. Per-level PSNR differences at σ ∈ {5, 10, 15, 25, 35, 50, 75}.
4. Collapse indicators per level:
   - fraction of saturated output pixels (≤ 1/255 or ≥ 254/255);
   - fraction of radiographs whose output PSNR is below that of the noisy input.
5. Secondary corruptions (Poisson, speckle, brightness, contrast): degradation areas,
   reported descriptively.

All seeds and all radiographs are reported. Nothing is excluded on the basis of its
result.

## Interpretation rules (fixed now)

- If E/E-aug does not collapse and matches or exceeds H/E under noise, the hyperbolic
  robustness advantage on JSRT is better explained by training-distribution coverage than
  by the generator. The manuscript will say so.
- If E/E-aug still collapses beyond the training range (σ > 25) while H/E does not, the
  failure mode is not explained by the absence of augmentation alone.
- Either outcome is reported. This arm alone does not test whether H/E also benefits from
  augmentation (see H/E-aug above).
