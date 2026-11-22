# Seed-robust sensitivity of the primary decisions (post hoc)

Intervals: official crossed bootstrap (reproduced exactly); seed-level t; crossed random effects (balanced ANOVA, Satterthwaite df). Holm across the four tasks within each endpoint family. Non-inferiority margin -0.20 dB.

| Task | Endpoint | Estimate | Bootstrap 95% | Seed-level t 95% | Crossed RE 95% (df) | p (boot) | Holm p |
| --- | --- | ---: | --- | --- | --- | ---: | ---: |
| DIV2K | clean | +0.395 | [-0.151, 0.833] | [-0.860, 1.651] | [-0.769, 1.559] (2.3) | 0.0326 | 0.0326 |
| DIV2K | normalized_degradation_auc | -1.282 | [-1.591, -0.971] | [-2.024, -0.540] | [-1.917, -0.647] (2.6) | 0.0000 | 0.0000 |
| JSRT | clean | +1.170 | [0.460, 1.709] | [-0.437, 2.777] | [-0.331, 2.671] (2.2) | 0.0000 | 0.0000 |
| JSRT | normalized_degradation_auc | +3.839 | [2.201, 4.926] | [0.175, 7.503] | [0.213, 7.465] (2.0) | 0.0000 | 0.0000 |
| LoDoPaB-CT | clean | +0.294 | [0.164, 0.433] | [-0.016, 0.603] | [0.040, 0.547] (3.0) | 0.0000 | 0.0000 |
| LoDoPaB-CT | normalized_degradation_auc | +4.040 | [3.406, 4.471] | [2.615, 5.465] | [2.633, 5.447] (2.0) | 0.0000 | 0.0000 |
| fastMRI | clean | +0.022 | [-0.062, 0.093] | [-0.101, 0.144] | [-0.100, 0.144] (4.1) | 0.0000 | 0.0000 |
| fastMRI | normalized_degradation_auc | +1.433 | [0.102, 2.796] | [-0.659, 3.526] | [-0.659, 3.526] (4.0) | 0.0310 | 0.0310 |

## Planned coordinate, absolute area and DIV2K in-range fidelity
Each entry: estimate, crossed-RE 95% interval, per-seed range.

- DIV2K auc_physical: -1.953 [-3.154, -0.753]; seeds -2.487 to -1.425
- DIV2K abs_area_physical: -1.558 [-2.311, -0.806]; seeds -1.857 to -1.207
- DIV2K psnr_diff_sigma15: -0.280 [-1.245, 0.686]; seeds -0.735 to -0.050
- DIV2K psnr_diff_sigma25: -0.354 [-1.184, 0.477]; seeds -0.740 to -0.150
- JSRT auc_physical: +7.163 [1.431, 12.896]; seeds +4.523 to +8.939
- JSRT abs_area_physical: +8.333 [2.893, 13.773]; seeds +6.057 to +10.493
- LoDoPaB-CT auc_physical: +5.915 [4.524, 7.306]; seeds +5.559 to +6.572
- LoDoPaB-CT abs_area_physical: +6.209 [4.816, 7.601]; seeds +5.735 to +6.853
- fastMRI auc_physical: +1.433 [-0.659, 3.526]; seeds -0.892 to +3.780
- fastMRI abs_area_physical: +1.455 [-0.626, 3.537]; seeds -0.821 to +3.803
