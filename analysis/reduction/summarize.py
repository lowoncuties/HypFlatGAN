"""Recompute the entries of Supplementary Table S5 from the measured comparisons."""

import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd


def summarize(root: Path) -> dict[str, float]:
    forward = pd.read_csv(root / "full_v1/parity_free_running.csv")
    forward = forward[
        (forward.comparison == "reduced_exact_hyperjax_beta_vs_hyperjax")
        & (forward.dtype == "float64")
        & (forward.dtype_ref == "float64")
    ]
    gradients = pd.concat(
        pd.read_csv(root / group / "gradient_parity.csv")
        for group in ("gradients_v1", "gradients_v1_fastmri")
    )
    gradients = gradients[
        (gradients.test == "float64/reduced_hjbeta") & (gradients.reference == "float64/hyperjax")
    ]

    scaling = pd.concat(
        pd.read_csv(root / group / "curvature_redundancy_hyperjax.csv")
        for group in ("curvature_dose_v1", "curvature_dose_v1_jsrt")
    )
    exact = (scaling.variant == "full") & scaling.cap_active_all_layers
    # The negative controls omit one rescaling, or take the caps out of the active regime.
    controls = scaling.loc[
        scaling.variant.str.endswith("_not_rescaled")
        | ((scaling.variant == "full") & ~scaling.cap_active_all_layers),
        "output_raw_rel_l2",
    ]
    flat = pd.read_csv(root / "full_v1/flat_convergence.csv")
    ratio = flat.loc[
        (flat.path == "dose_family_F_R_c0.1") & flat.param.between(1e-4, 0.1), "rel_l2_over_param_power"
    ]

    parity = json.loads((root / "parity_float64_subset.json").read_text())
    reference = json.loads((root / "r0_independent_check_subset.json").read_text())
    r1 = [parity[stage]["a_R1_reduced_vs_hyperjax"] for stage in ("init", "trained")]
    return {
        "prediction_max_abs": forward.loc[forward.quantity == "output_sigmoid", "max_abs"].max(),
        "block_max_rel_l2": forward.loc[forward.coords == "ball", "rel_l2"].max(),
        "parameter_gradient_max_global_rel_l2": gradients.params_rel_l2_global.max(),
        "parameter_gradient_max_array_rel_l2": gradients.params_rel_l2_leaf_max.max(),
        "input_gradient_max_rel_l2": gradients.input_rel_l2.max(),
        "rescaling_max_rel_l2": scaling.loc[exact, "output_raw_rel_l2"].max(),
        "negative_control_min_rel_l2": controls.min(),
        "negative_control_max_rel_l2": controls.max(),
        "flat_error_over_R_squared_min": ratio.min(),
        "flat_error_over_R_squared_max": ratio.max(),
        "trainer_R1_max_output_rel_l2": max(r["raw_rel_l2"] for r in r1),
        "trainer_R1_max_gradient_rel_l2": max(r["grad_rel_l2_global"] for r in r1),
        "trainer_R0_max_output_rel_l2": max(
            r["forward_trainer_f64_vs_verifier_np_flat_rel_l2"] for r in reference.values()
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    values = summarize(parser.parse_args().measurements)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["measure", "value"])
    writer.writerows((key, f"{value:.8g}") for key, value in values.items())
