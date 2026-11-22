# R1-C Amendment 3: flat endpoint on LoDoPaB-CT (replaces ablation arm A2)

Fixed 2026-11-09 (~14:00 CET), before any LoDoPaB-CT flat run and before the C0 seeds 1002
and 1003 were evaluated.

**Reason.** The flat-endpoint claim needs a second task on which the phenomenon exists. Among
the original tasks, LoDoPaB-CT is the only other one where E/E collapses and H/E does not.
To keep the training freeze, it replaces arm A2 of Amendment 2. Arm A1 is unchanged.

## Condition

As in Amendment 2: the block runs only if JSRT C0 reads "Retained" (flag `checks/C0_RETAINED`).

## Runs

L0 is LoDoPaB-CT (exploratory task, as in the original SAP), reduced-form trainer at R = 0,
seeds 1001–1003. Everything else is the original H/E LoDoPaB-CT configuration:
- the same data, splits and preprocessing;
- no augmentation;
- the same evaluator and corruption cases.

## Endpoints and readings

- **Endpoints:** as in protocol §4, with the patient as the independent unit (60 units).
- **Primary:** the LoDoPaB-CT Gaussian degradation AUC, as L0 − H/E.
- **Margin:** δ_L = 2.0, half of the observed LoDoPaB-CT H/E − E/E AUC difference (4.04).
- **Collapse indicator:** below-identity rate > 0.5 at σ = 75, computed on the fixed slice
  sample of `failure_modes_extract.py` (5 evenly spaced slices per patient). Reference
  values: E/E 0.74, H/E 0.00 in all seeds.
- **Readings:** Retained / Lost / Inconclusive, exactly as in protocol §5.3, with δ_L.
- **Status:** results are labelled post hoc and exploratory, like the task itself.

## Scheduling

The second pool is reordered to A1-1001, L0-1001, A1-1002, L0-1002, A1-1003, L0-1003. A2 is
not run. Its implementation may stay in the code, off by default.
