# Protocol records and analysis of the transfer study

The records use the working names of the study: "pilot" is the transfer study of the paper, "reproduction gate"
its implementation check on JSRT, and "first study" the work in the rest of this repository.

## 1. Files

| File | Content | SHA-256 of the fixed file |
|---|---|---|
| `protocol_pilot_v1.md` | protocol: questions, datasets, arms, test levels, measures, decision rules, predictions; fixed on 25 Nov 2026, before the first run | `279bef23d7109724123b37fc903e706dc1148370f6f0ff4380d31f07ebb37301` |
| `addendum_1_2026-11-27.md` | Mayo chest CT and the external test sets added, before the first run | `3ad92957fdfdb2e64488a2b3c2a591043792d2b57cb705a0f9d7f5715a26726f` |
| `addendum_2_2026-11-27.md` | facts found while the external test sets were prepared | `26667138a4244cfe8721431ba57fe52599157e64cd0815ecce7641c44a225442` |
| `addendum_4_2026-11-30.md` | the task-measure stage | `fd665b60482d355cad3627eefb494ab7174cff56e248c73953ad07e06dc82102` |
| `predictions_v1.csv`, `predictions_v1_addendum1.csv` | predictions per dataset and contrast, read by the analysis | `9cc95f5432038a84955396101cf888c2280fedf586d4499e49aa05d8e8a8bc16`, `f973a5f407d560df1a601047f7711528ab36a025080d4f27a1cbb91ad97b0c1b` |
| `dataset_properties.csv` | image properties measured before training, from which the predictions were read (the five rows fixed with the protocol and the chest row of Addendum 1) | `274c3df291382fa8835e369c7288737ab12dbb7c16cd6ab2046c4b5491ede356` |
| `check_innorm_absorption.py`, `check_innorm_absorption.json` | check that instance normalization absorbs the down-scaling and layer normalization does not (Supplementary Table S28) | `d07cb40f9d818530b32b328a6c02b32a956ce3cb863ce5456615592b49e3f3da`, `5754ba98e282dfb3bd5f4a7bfe9ba8bd03a8a9e7b02b78077626db5db60487e3` |
| `analyse_pilot.py` | the analysis script, fixed with the protocol | `dfeb3399561c1d6dfdb536de3249cc567a589555982b38fa31e91284b796e254` |
| `sensitivity_all_seeds.py` | post hoc: runs the fixed script without its validity rule, on all completed runs (written on 21 Dec 2026, after the results) | `c835d7ccd0048d47a385e336a87242b3c7c8281d3f374dcb70f2b93c76d3d14c` |

## Reading the records

The protocol and Addenda 1, 2 and 4 use relative paths and generic host names here, and one paragraph of
Section 7 of the protocol is omitted and marked in its text. The hashes above identify the original files.
The numbering of the addenda has gaps: Addendum 3 was a draft that never took effect, and Addendum 5 is not
part of this copy. The frozen analysis and prediction files are unchanged.

Paths in these historical records are relative to the study folder. Code and pilot files
are under [transfer](../), and released summaries are in [results](../results/).
The records also refer to private work logs, cluster queues and build snapshots.
See the [reproduction instructions](../../README.md) to rerun the analysis.
