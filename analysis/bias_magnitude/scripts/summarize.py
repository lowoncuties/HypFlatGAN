#!/usr/bin/env python
"""Build the summary tables of the bias-magnitude analysis from the raw outputs.

Inputs: the server output directory (full_v1/<group>/{bias_layers.csv,
implementation_checks.csv, provenance.json}, full_v1/independent/), and the
reduced-form mechanism table (offset dominance of the original H/E models, copied,
not recomputed).  Writes into --output:

  bias_layers.csv               per arm, task, seed, layer, condition (all 19 convs)
  summary_per_model.csv         per model and condition: median over the 17 inner convs,
                                first conv (E1.conv1) and head
  summary_per_arm.csv           per arm, task, condition: mean and range over seeds
  validation.csv                per model: validation 1 and 2 errors
  offset_dominance_he_copied.csv  offset dominance per layer (copied) and its per-model summary
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

GROUPS = ("orig", "eeaug", "code", "code_a2")
ARM_ORDER = ["EE", "EE_aug", "HE", "HE_aug", "C0", "A1", "L0"]
ARM_LABEL = {"EE": "E/E", "EE_aug": "E/E+aug (R1-A)", "HE": "H/E", "HE_aug": "H/E+aug (R1-D, R=1 reduced)",
             "C0": "C0 (R=0, tied bias)", "A1": "A1 (R=0, free bias)", "L0": "L0 (R=0, tied bias)"}
TASK_ORDER = ["jsrt_bone", "lodopab_ct"]


def model_summary(df: pd.DataFrame, value_cols: list[str]) -> pd.DataFrame:
    keys = ["arm", "task", "seed", "run_id", "condition"]
    inner = df[df.layer_class == "inner"]
    counts = inner.groupby(keys).size()
    assert (counts == 17).all(), counts[counts != 17]
    out = inner.groupby(keys)[value_cols].median().add_suffix("_inner_median")
    for cls, tag in (("first", "first"), ("head", "head")):
        part = df[df.layer_class == cls].set_index(keys)[value_cols].add_suffix(f"_{tag}")
        out = out.join(part)
    return out.reset_index()


def order(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["_a"] = df.arm.map({a: i for i, a in enumerate(ARM_ORDER)})
    df["_t"] = df.task.map({t: i for i, t in enumerate(TASK_ORDER)})
    sort = ["_a", "_t"] + [c for c in ("seed", "condition", "layer_index") if c in df.columns]
    return df.sort_values(sort).drop(columns=["_a", "_t"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True, help="copy of outputs/full_v1 (and extra group dirs)")
    ap.add_argument("--extra", nargs="*", default=[], help="additional group dirs below --raw (e.g. A1 seed 1003)")
    ap.add_argument("--mechanism", type=Path, required=True, help="reduced_form data/full_v1/mechanism_layers.csv")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    groups = [g for g in (*GROUPS, *args.extra) if (args.raw / g / "bias_layers.csv").is_file()]
    layers = pd.concat([pd.read_csv(args.raw / g / "bias_layers.csv") for g in groups], ignore_index=True)
    checks = pd.concat([pd.read_csv(args.raw / g / "implementation_checks.csv") for g in groups], ignore_index=True)
    prov = {}
    for g in groups:
        prov.update(json.loads((args.raw / g / "provenance.json").read_text())["runs"])
    layer_names = [f"{b}.conv{i}" for b in ("E1", "E2", "E3", "E4", "B", "D4", "D3", "D2", "D1") for i in (1, 2)]
    layer_index = {n: i for i, n in enumerate([*layer_names, "head"])}
    layers["layer_index"] = layers.layer.map(layer_index)
    assert not layers.duplicated(["run_id", "layer", "condition"]).any()
    layers.insert(1, "arm_label", layers.arm.map(ARM_LABEL))
    order(layers).to_csv(out / "bias_layers.csv", index=False)

    values = ["S", "E", "S_centered", "E_centered"]
    per_model = model_summary(layers, values)
    per_model.insert(1, "arm_label", per_model.arm.map(ARM_LABEL))
    per_model["checkpoint_sha256"] = per_model.run_id.map(lambda r: prov[r]["checkpoint_sha256"])
    order(per_model).to_csv(out / "summary_per_model.csv", index=False)

    stat_cols = [c for c in per_model.columns if c.endswith(("_inner_median", "_first", "_head"))]
    rows = []
    for (arm, task, cond), grp in per_model.groupby(["arm", "task", "condition"]):
        row = {"arm": arm, "arm_label": ARM_LABEL[arm], "task": task, "condition": cond, "n_seeds": len(grp),
               "seeds": " ".join(str(s) for s in sorted(grp.seed))}
        for c in stat_cols:
            row[f"{c}_mean"] = grp[c].mean()
            row[f"{c}_min"] = grp[c].min()
            row[f"{c}_max"] = grp[c].max()
        rows.append(row)
    order(pd.DataFrame(rows)).to_csv(out / "summary_per_arm.csv", index=False)

    # validation 1 (decomposition vs implementation) and implementation self-checks
    keys = ["arm", "task", "seed", "run_id"]
    v = layers.groupby(keys).agg(decomposition_max_rel=("check_max_rel", "max"),
                                 decomposition_max_rel_l2=("check_rel_l2", "max"),
                                 decomposition_check=("check", "first")).reset_index()
    blk = checks[checks.quantity.str.endswith("_recompute_vs_capture")]
    v = v.merge(blk.groupby("run_id").agg(teacher_forced_recompute_max_rel=("check_max_rel", "max")).reset_index(),
                on="run_id", how="left")
    red = checks[checks.quantity == "reduced_instance_raw_vs_trainer_capture"]
    v = v.merge(red.groupby("run_id").agg(reduced_instance_vs_trainer_max_abs=("check_max_abs", "max")).reset_index(),
                on="run_id", how="left")
    ind_path = args.raw / "independent" / "independent_check.csv"
    if ind_path.is_file():
        ind = pd.read_csv(ind_path)
        v = v.merge(ind.groupby("run_id").agg(independent_S_max_rel_diff=("S_rel_diff", "max"),
                                              independent_E_max_rel_diff=("E_rel_diff", "max")).reset_index(),
                    on="run_id", how="left")
    v["source_tree_hash_matches_producer"] = v.run_id.map(lambda r: prov[r]["imported_tree_hash_matches_producer"])
    at_start = {}
    for path in sorted(args.raw.glob("tree_hash_check*.json")):  # trees that gained files after a run started
        for run_id, rec in json.loads(path.read_text()).items():
            at_start[run_id] = rec["matches"]
    v["source_tree_hash_matches_producer_without_files_added_after_start"] = v.run_id.map(at_start)
    v["hyperjax_hash_matches_producer"] = v.run_id.map(lambda r: prov[r]["imported_hyperjax_hash_matches_producer"])
    v["checkpoint_sha256_matches_run_status"] = v.run_id.map(lambda r: prov[r]["checkpoint_sha256_matches_run_status"])
    order(v).to_csv(out / "validation.csv", index=False)

    # offset dominance of the original H/E models: copied from the reduced-form analysis
    mech = pd.read_csv(args.mechanism)
    cols = ["task", "seed", "condition", "layer", "offset_dominance_median", "offset_dominance_p25",
            "offset_dominance_p75", "frac_offset_dominant"]
    od = mech[mech.task.isin(TASK_ORDER)][cols].copy()
    od["layer_class"] = np.select([od.layer == "E1.conv1", od.layer == "head"], ["first", "head"], "inner")
    od.insert(0, "arm", "HE")
    od["run_id"] = od.task + "_he_seed" + od.seed.astype(str)
    od["source"] = "manuscript_v2/reduced_form/data/full_v1/mechanism_layers.csv (copied, not recomputed)"
    od.to_csv(out / "offset_dominance_he_copied.csv", index=False)
    s = model_summary(od, ["offset_dominance_median"])
    s["source"] = od["source"].iloc[0]
    s.to_csv(out / "offset_dominance_he_summary.csv", index=False)
    print(order(pd.DataFrame(rows))[["arm", "task", "condition", "n_seeds", "S_inner_median_mean",
                                      "S_inner_median_min", "S_inner_median_max"]].to_string(index=False))


if __name__ == "__main__":
    main()
