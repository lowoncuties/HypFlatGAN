
## Later post hoc analyses

- `c1_vs_he_ct.py` → `results/c1_vs_he_ct.csv`: the retrained hyperbolic generator (C1; valid LoDoPaB-CT seeds
  1004, 1006–1009) against the original H/E (seeds 1001–1003), unpaired crossed bootstrap plus crossed
  random-effects interval; positive favours C1. The reduced-form trainer was checked against H/E on JSRT only.
- `supp_alt_measures.py` → `results/supp_alt_measures.csv`: the remaining contrasts of the all-comparisons table
  under the two alternative measures (mean PSNR over σ > 0; AUC with levels at σ/75), with the interval code of
  `v77_extras.py`. The script stops unless the primary AUC and the clean PSNR of every row reproduce the source
  estimates to 0.005 dB.
- `corr_all_valid.py` → `results/corr_all_valid.csv`, `results/two_mode_all_valid.csv`: the clean-fit correlations
  of `analyse_round2.py` recomputed on all valid seeds of the same families (A12 and A23 on seeds 1001–1006), plus
  the non-collapsed subset of the JSRT robust family. `correlations.csv` and `two_mode_split.csv` are left as they
  were.
