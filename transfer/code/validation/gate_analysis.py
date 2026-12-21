"""Analysis of the Phase 0 reproduction gate: do the PyTorch arms reproduce the first study on JSRT?

Protocol: ``validation/GATE_reproduction.md``.  This script is frozen before the first run of the gate; its
SHA-256 is recorded in the protocol.  It analyses only the 20 runs of the gate.

No interim looks.  The script stops before reading any metric unless every run is accounted for: its
evaluation has completed, or its run directory holds a ``FAILED`` marker written by the queue worker.

Runs.  Arms ``ee`` (E/E), ``c0`` (flat network), ``c1`` (reduced form at R = 1) and ``ee_scal`` (E/E with the
feature down-scaling); seeds 1001-1005, the same in every arm.

Validity.  A run is valid if its mean clean test PSNR exceeds the PSNR of the identity map (test input
against target, mean over the radiographs).  A failed run is invalid.  Invalid runs are reported, excluded
and not replaced.  A paired contrast uses the seeds valid in both arms.

Endpoints.  PSNR averaged within radiograph; clean = level 0; degradation AUC = trapezoid area of
(clean - PSNR) over the normalized severity j/7; a run collapses if more than half of the radiographs have a
PSNR at sigma = 75 below that of their noisy input.  Contrasts are oriented so that positive favours the
first arm; for the AUC, "A vs B" is AUC(B) - AUC(A).  Interval: paired crossed bootstrap (10,000 replicates);
the crossed random-effects interval is printed next to it.  Margin delta = 1.9 dB.

Conditions, read on valid seeds.  Each one HOLDS, FAILS or is NOT RESOLVED (cannot be read):
  (i)   E/E has at least three valid seeds, and at least two thirds of them collapse.
  (ii)  no valid C0 seed collapses and at most one valid C1 seed collapses, with at least three valid seeds
        each.  (In the first study the reduced form at R = 1 collapsed in 1 of 7 valid seeds.)
  (iii) C0 vs C1 reads "retained" by the first study's rule: the bootstrap interval of the AUC contrast lies
        above -delta and no valid C0 seed collapses; on at least three valid pairs.
  (iv)  no valid E/E+scal seed collapses, and the bootstrap interval of the AUC contrast E/E+scal vs E/E
        lies above 0; on at least three valid pairs.
A condition that a collapse already decides FAILS even when seeds are missing; otherwise missing valid seeds
or pairs make it NOT RESOLVED.

Verdict.
  NOT REPRODUCED    (i) or (ii) fails
  NOT RESOLVED      otherwise, if (i) or (ii) cannot be read
  PARTLY REPRODUCED otherwise, if (iii) or (iv) fails
  NOT RESOLVED      otherwise, if (iii) or (iv) cannot be read
  REPRODUCED        all four hold
Nothing is started by any verdict.

Also printed, not deciding: the readings with E/E not screened for validity (as in the first study's published
contrast) and with no collapsed C1 seed allowed in (ii); every run's clean PSNR and AUC next to the first
study's JAX runs of the same arm.

Usage
  python -m validation.gate_analysis --runs <directory of the 20 run directories> --output <directory>
  python -m validation.gate_analysis --selftest
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from train.endpoints import below_identity_rate, compare, endpoints, unit_table

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "jax_reference"
ARMS = ("ee", "c0", "c1", "ee_scal")
LABEL = {"ee": "E/E", "c0": "C0", "c1": "C1", "ee_scal": "E/E+scal"}
SEEDS = (1001, 1002, 1003, 1004, 1005)
DATASET = "jsrt_bone"
DELTA = 1.9
TOP = 7
MIN_VALID = 3
MAX_C1_COLLAPSED = 1
HOLDS, FAILS, UNREAD = "HOLDS", "FAILS", "NOT RESOLVED"


def run_id(arm: str, seed: int) -> str:
    return f"gate_{DATASET}_{arm}_seed{seed}"


# ---- conditions and verdict --------------------------------------------------------------------------
def condition_i(valid: int, collapsed: int) -> str:
    if valid < MIN_VALID:
        return UNREAD
    return HOLDS if 3 * collapsed >= 2 * valid else FAILS


def condition_ii(c0_valid: int, c0_collapsed: int, c1_valid: int, c1_collapsed: int, c1_limit: int = MAX_C1_COLLAPSED) -> str:
    if c0_collapsed > 0 or c1_collapsed > c1_limit:
        return FAILS
    if c0_valid < MIN_VALID or c1_valid < MIN_VALID:
        return UNREAD
    return HOLDS


def retained(boot_lo: float, c0_collapsed: int) -> bool:
    """The first study's reading "retained" of the contrast C0 vs C1."""

    return boot_lo > -DELTA and c0_collapsed == 0


def condition_iii(pairs: int, boot_lo: float | None, c0_collapsed: int) -> str:
    if c0_collapsed > 0:
        return FAILS
    if pairs < MIN_VALID or boot_lo is None:
        return UNREAD
    return HOLDS if retained(boot_lo, c0_collapsed) else FAILS


def condition_iv(pairs: int, boot_lo: float | None, scal_collapsed: int) -> str:
    if scal_collapsed > 0:
        return FAILS
    if pairs < MIN_VALID or boot_lo is None:
        return UNREAD
    return HOLDS if boot_lo > 0.0 else FAILS


def verdict(i: str, ii: str, iii: str, iv: str) -> str:
    if FAILS in (i, ii):
        return "NOT REPRODUCED"
    if UNREAD in (i, ii):
        return "NOT RESOLVED"
    if FAILS in (iii, iv):
        return "PARTLY REPRODUCED"
    if UNREAD in (iii, iv):
        return "NOT RESOLVED"
    return "REPRODUCED"


# ---- analysis ----------------------------------------------------------------------------------------
def per_run_table(units: pd.DataFrame, inputs: pd.DataFrame, failed: dict[str, list[int]], seeds=SEEDS) -> pd.DataFrame:
    """One row per run: endpoints, below-identity rate, collapse and validity."""

    identity = float(inputs["psnr_input_clean"].mean())
    rows = []
    for arm in ARMS:
        for seed in seeds:
            row = {"arm": arm, "seed": seed, "run_failed": seed in failed.get(arm, []), "clean_psnr_db": np.nan, "degradation_auc_db": np.nan,
                   "absolute_mean_psnr_db": np.nan, "below_identity_rate_sigma75": np.nan, "collapsed": False, "valid": False}
            table = units[(units["arm"] == arm) & (units["seed"] == seed)]
            if not row["run_failed"] and len(table):
                per_unit = endpoints(table)
                rate = float(below_identity_rate(table, inputs["psnr_input_sigma75"], TOP).iloc[0])
                clean = float(per_unit["clean"].mean())
                row.update({"clean_psnr_db": clean, "degradation_auc_db": float(per_unit["deg_auc"].mean()),
                            "absolute_mean_psnr_db": float(per_unit["abs_mean"].mean()), "below_identity_rate_sigma75": rate,
                            "collapsed": rate > 0.5, "valid": clean > identity})
            rows.append(row)
    return pd.DataFrame(rows)


def contrast(units: pd.DataFrame, first: str, second: str, seeds: list[int], name: str) -> pd.DataFrame | None:
    if len(seeds) < 2:
        return None
    a = endpoints(units[(units["arm"] == first) & units["seed"].isin(seeds)])
    b = endpoints(units[(units["arm"] == second) & units["seed"].isin(seeds)])
    return compare(a, b, name, DATASET)


def read_conditions(runs: pd.DataFrame, units: pd.DataFrame, *, screen_ee: bool = True, c1_limit: int = MAX_C1_COLLAPSED) -> dict[str, object]:
    """Conditions and verdict; ``screen_ee=False`` keeps every evaluated E/E run (not deciding)."""

    usable = runs[~runs["run_failed"] & runs["clean_psnr_db"].notna()]
    valid = {arm: sorted(usable[(usable["arm"] == arm) & (usable["valid"] | ((arm == "ee") and not screen_ee))]["seed"]) for arm in ARMS}
    collapsed = {arm: sorted(usable[(usable["arm"] == arm) & usable["seed"].isin(valid[arm]) & usable["collapsed"]]["seed"]) for arm in ARMS}
    n = {arm: len(valid[arm]) for arm in ARMS}
    k = {arm: len(collapsed[arm]) for arm in ARMS}
    pairs_c = sorted(set(valid["c0"]) & set(valid["c1"]))
    pairs_s = sorted(set(valid["ee_scal"]) & set(valid["ee"]))
    c0_c1 = contrast(units, "c0", "c1", pairs_c, "c0_vs_c1") if len(pairs_c) >= MIN_VALID else None
    scal_ee = contrast(units, "ee_scal", "ee", pairs_s, "ee_scal_vs_ee") if len(pairs_s) >= MIN_VALID else None
    auc = lambda table: None if table is None else table[table["endpoint"] == "deg_auc"].iloc[0]  # noqa: E731
    auc_c, auc_s = auc(c0_c1), auc(scal_ee)
    i = condition_i(n["ee"], k["ee"])
    ii = condition_ii(n["c0"], k["c0"], n["c1"], k["c1"], c1_limit)
    iii = condition_iii(len(pairs_c), None if auc_c is None else float(auc_c["boot_lo"]), k["c0"])
    iv = condition_iv(len(pairs_s), None if auc_s is None else float(auc_s["boot_lo"]), k["ee_scal"])
    return {"valid": valid, "collapsed": collapsed, "pairs_c0_c1": pairs_c, "pairs_scal_ee": pairs_s, "c0_vs_c1": c0_c1, "ee_scal_vs_ee": scal_ee,
            "conditions": {"i": i, "ii": ii, "iii": iii, "iv": iv}, "verdict": verdict(i, ii, iii, iv)}


def _interval(table: pd.DataFrame | None) -> str:
    if table is None:
        return "not computed (fewer than three valid pairs)"
    parts = []
    for _, row in table.iterrows():
        parts.append(f"{row['endpoint']}: {row['estimate']:+.2f} dB, bootstrap [{row['boot_lo']:.2f}, {row['boot_hi']:.2f}], "
                     f"random effects [{row['re_lo']:.2f}, {row['re_hi']:.2f}], seed means {row['seed_means']}")
    return "; ".join(parts)


def report(runs: pd.DataFrame, units: pd.DataFrame, inputs: pd.DataFrame, reference: pd.DataFrame | None) -> tuple[str, dict[str, object]]:
    reading = read_conditions(runs, units)
    lines = ["Phase 0 reproduction gate (JSRT bone suppression, PyTorch arms against the first study)", "",
             f"VERDICT: {reading['verdict']}", ""]
    c = reading["conditions"]
    n = {arm: len(reading["valid"][arm]) for arm in ARMS}
    k = {arm: len(reading["collapsed"][arm]) for arm in ARMS}
    lines += [
        f"(i)   {c['i']}: E/E collapses in {k['ee']} of {n['ee']} valid seeds (needs at least {MIN_VALID} valid, two thirds collapsing)",
        f"(ii)  {c['ii']}: C0 collapses in {k['c0']} of {n['c0']} valid seeds, C1 in {k['c1']} of {n['c1']} (allowed: C0 none, C1 at most {MAX_C1_COLLAPSED}; at least {MIN_VALID} valid each)",
        f"(iii) {c['iii']}: C0 vs C1 on seeds {reading['pairs_c0_c1']}: {_interval(reading['c0_vs_c1'])}; retained needs the AUC bootstrap interval above {-DELTA} and no C0 collapse",
        f"(iv)  {c['iv']}: E/E+scal collapses in {k['ee_scal']} of {n['ee_scal']} valid seeds; E/E+scal vs E/E on seeds {reading['pairs_scal_ee']}: {_interval(reading['ee_scal_vs_ee'])}; needs the AUC bootstrap interval above 0",
        "",
        f"Identity map: {inputs['psnr_input_clean'].mean():.2f} dB; test input at sigma = 75: {inputs['psnr_input_sigma75'].mean():.2f} dB; {len(inputs)} radiographs.",
        "Invalid or failed runs (excluded, not replaced): " + (", ".join(f"{LABEL[r.arm]} {r.seed}" + (" (failed)" if r.run_failed else f" (clean {r.clean_psnr_db:.2f} dB)")
                                                                         for r in runs.itertuples() if not r.valid) or "none"),
        "",
        "Not deciding:",
    ]
    unscreened = read_conditions(runs, units, screen_ee=False)
    strict = read_conditions(runs, units, c1_limit=0)
    lines += [
        f"  with E/E not screened for validity: (i) {unscreened['conditions']['i']}, (iv) {unscreened['conditions']['iv']} "
        f"({_interval(unscreened['ee_scal_vs_ee'])}); verdict would read {unscreened['verdict']}",
        f"  with no collapsed C1 seed allowed in (ii): (ii) {strict['conditions']['ii']}; verdict would read {strict['verdict']}",
        "",
        "Runs (PyTorch), and the first study's JAX runs of the same arm and seed where one exists:",
        f"  {'arm':9s} {'seed':>5s} {'clean':>7s} {'AUC':>7s} {'abs mean':>9s} {'below id.':>10s} {'collapsed':>10s} {'valid':>6s}   |  JAX: clean, AUC, below id., collapsed, valid",
    ]
    for row in runs.itertuples():
        jax = ""
        if reference is not None:
            match = reference[(reference["arm"] == row.arm) & (reference["seed"] == row.seed)]
            if len(match):
                m = match.iloc[0]
                jax = f"{m['clean_psnr_db']:.2f}, {m['degradation_auc_db']:.2f}, {m['below_identity_rate_sigma75']:.2f}, {bool(m['collapsed'])}, {bool(m['valid'])}"
        if row.run_failed:
            lines.append(f"  {LABEL[row.arm]:9s} {row.seed:5d}  failed                                                    |  {jax}")
        else:
            lines.append(f"  {LABEL[row.arm]:9s} {row.seed:5d} {row.clean_psnr_db:7.2f} {row.degradation_auc_db:7.2f} {row.absolute_mean_psnr_db:9.2f} "
                         f"{row.below_identity_rate_sigma75:10.2f} {str(bool(row.collapsed)):>10s} {str(bool(row.valid)):>6s}   |  {jax}")
    lines.append("")
    lines.append("Arm means over valid seeds (PyTorch | JAX valid seeds among the same five):")
    for arm in ARMS:
        mine = runs[(runs["arm"] == arm) & runs["valid"]]
        text = f"  {LABEL[arm]:9s} clean {mine['clean_psnr_db'].mean():6.2f}  AUC {mine['degradation_auc_db'].mean():6.2f}  (n = {len(mine)})"
        if reference is not None:
            theirs = reference[(reference["arm"] == arm) & reference["seed"].isin(SEEDS) & reference["valid"]]
            text += f"  |  clean {theirs['clean_psnr_db'].mean():6.2f}  AUC {theirs['degradation_auc_db'].mean():6.2f}  (n = {len(theirs)})"
        lines.append(text)
    lines += ["", "Nothing is started by this verdict."]
    return "\n".join(lines) + "\n", reading


# ---- inputs ------------------------------------------------------------------------------------------
def account(root: Path) -> tuple[dict[tuple[str, int], Path], dict[str, list[int]], list[str]]:
    """Evaluated runs, failed runs and runs not accounted for; reads status files only."""

    evaluated: dict[tuple[str, int], Path] = {}
    failed: dict[str, list[int]] = {arm: [] for arm in ARMS}
    missing: list[str] = []
    for arm in ARMS:
        for seed in SEEDS:
            directory = root / run_id(arm, seed)
            status = directory / "evaluation" / "evaluation_status.json"
            if status.is_file() and json.loads(status.read_text()).get("status") == "COMPLETED":
                evaluated[(arm, seed)] = directory / "evaluation" / "test_metrics.parquet"
            elif (directory / "FAILED").is_file():
                failed[arm].append(seed)
            else:
                missing.append(run_id(arm, seed))
    return evaluated, failed, missing


def load(evaluated: dict[tuple[str, int], Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    tables, inputs = [], None
    for (arm, seed), path in sorted(evaluated.items()):
        metrics = pd.read_parquet(path)
        metrics = metrics[metrics["corruption_axis"] == "gaussian"]
        if set(metrics["seed"]) != {seed} or set(metrics["model_id"]) != {arm}:
            raise ValueError(f"{path}: arm or seed does not match the run")
        table = unit_table(metrics)
        table.insert(0, "arm", arm)
        tables.append(table)
        first = metrics[metrics["replicate"] == 0]
        current = pd.DataFrame({
            "psnr_input_clean": first[first["severity_order"] == 0].set_index("independent_unit_id")["psnr_input_db"],
            "psnr_input_sigma75": first[first["severity_order"] == TOP].set_index("independent_unit_id")["psnr_input_db"],
        }).sort_index()
        if inputs is None:
            inputs = current
        elif not (current.index.equals(inputs.index) and np.allclose(current.to_numpy(), inputs.to_numpy(), rtol=0, atol=1e-9)):
            raise ValueError(f"{path}: the test inputs differ from those of the other runs")
    return pd.concat(tables, ignore_index=True), inputs


# ---- self-test ---------------------------------------------------------------------------------------
PUBLISHED = {  # first study, analysis/r1_controls/amendment6_inference.csv and euclidean_baselines/baselines_inference.csv
    ("c0", "c1", "c0_vs_c1"): {"clean": (-0.2511, -0.8444, 0.1695, -1.6231, 1.1209), "deg_auc": (0.2123, -0.4622, 0.8762, -1.5166, 1.9412)},
    ("ee_scal", "ee", "10 ee_down vs E/E [1001, 1002, 1003]"): {"clean": (0.4509, 0.0293, 0.7931, -0.4804, 1.3821), "deg_auc": (5.0246, 3.7262, 5.8511, 2.2114, 7.8379)},
}


def selftest() -> None:
    units = pd.read_parquet(REFERENCE / "unit_tables.parquet")
    inputs = pd.read_csv(REFERENCE / "input_psnr.csv", index_col=0)
    # 1. published contrasts of the first study, through this script's code path
    for (first, second, name), expected in PUBLISHED.items():
        table = contrast(units, first, second, [1001, 1002, 1003], name).set_index("endpoint")
        for endpoint, values in expected.items():
            got = table.loc[endpoint, ["estimate", "boot_lo", "boot_hi", "re_lo", "re_hi"]].to_numpy(float)
            assert np.max(np.abs(got - np.array(values))) < 1e-4, (name, endpoint, got, values)
    # 2. conditions and verdict on fixed cases
    assert condition_i(5, 4) == HOLDS and condition_i(5, 3) == FAILS and condition_i(3, 2) == HOLDS and condition_i(4, 2) == FAILS
    assert condition_i(2, 2) == UNREAD and condition_i(6, 4) == HOLDS
    assert condition_ii(5, 0, 5, 0) == HOLDS and condition_ii(5, 1, 5, 0) == FAILS and condition_ii(2, 0, 5, 0) == UNREAD
    assert condition_ii(5, 0, 2, 0) == UNREAD and condition_ii(2, 1, 5, 0) == FAILS
    assert condition_ii(5, 0, 5, 1, c1_limit=0) == FAILS and condition_ii(5, 0, 5, 1, c1_limit=1) == HOLDS and condition_ii(5, 0, 5, 2, c1_limit=1) == FAILS
    assert condition_iii(5, -0.5, 0) == HOLDS and condition_iii(5, -1.9, 0) == FAILS and condition_iii(5, -2.5, 0) == FAILS
    assert condition_iii(2, None, 0) == UNREAD and condition_iii(5, 0.3, 1) == FAILS and condition_iii(2, None, 1) == FAILS
    assert condition_iv(5, 0.1, 0) == HOLDS and condition_iv(5, 0.0, 0) == FAILS and condition_iv(5, -0.1, 0) == FAILS
    assert condition_iv(2, None, 0) == UNREAD and condition_iv(5, 3.0, 1) == FAILS and condition_iv(2, None, 1) == FAILS
    assert verdict(HOLDS, HOLDS, HOLDS, HOLDS) == "REPRODUCED"
    assert verdict(HOLDS, HOLDS, FAILS, HOLDS) == "PARTLY REPRODUCED" and verdict(HOLDS, HOLDS, HOLDS, FAILS) == "PARTLY REPRODUCED"
    assert verdict(HOLDS, HOLDS, FAILS, UNREAD) == "PARTLY REPRODUCED"
    assert verdict(FAILS, HOLDS, HOLDS, HOLDS) == "NOT REPRODUCED" and verdict(HOLDS, FAILS, UNREAD, UNREAD) == "NOT REPRODUCED"
    assert verdict(UNREAD, FAILS, HOLDS, HOLDS) == "NOT REPRODUCED"
    assert verdict(UNREAD, HOLDS, HOLDS, HOLDS) == "NOT RESOLVED" and verdict(HOLDS, UNREAD, FAILS, FAILS) == "NOT RESOLVED"
    assert verdict(HOLDS, HOLDS, HOLDS, UNREAD) == "NOT RESOLVED" and verdict(HOLDS, HOLDS, UNREAD, HOLDS) == "NOT RESOLVED"
    # 3. the whole analysis on the first study's JAX runs of seeds 1001-1005 (one failed run added), every path
    runs = per_run_table(units, inputs, {"ee_scal": []})
    text, reading = report(runs, units, inputs, pd.read_csv(REFERENCE / "per_run.csv"))
    assert reading["valid"]["ee"] == [1002, 1003, 1004, 1005] and reading["collapsed"]["ee"] == [1002, 1003, 1004, 1005]
    assert reading["valid"]["c1"] == [1001, 1002, 1003, 1004] and reading["collapsed"]["c1"] == [1004] and reading["collapsed"]["c0"] == []
    assert reading["conditions"]["i"] == HOLDS and reading["conditions"]["iii"] == HOLDS and reading["conditions"]["iv"] == HOLDS
    assert reading["conditions"]["ii"] == (HOLDS if MAX_C1_COLLAPSED >= 1 else FAILS)
    assert reading["verdict"] == ("REPRODUCED" if MAX_C1_COLLAPSED >= 1 else "NOT REPRODUCED")
    with_failure = per_run_table(units, inputs, {"ee": [1002, 1003], "c0": [1001]})
    _, reading_failure = report(with_failure, units, inputs, None)
    assert reading_failure["valid"]["ee"] == [1004, 1005] and reading_failure["conditions"]["i"] == UNREAD and reading_failure["conditions"]["iv"] == UNREAD
    print("selftest passed: reproduces the first study's published contrasts C0 vs C1 and E/E+scal vs E/E (seeds 1001-1003) to 1e-4, "
          "the conditions and the verdict on 34 fixed cases, and the whole analysis on the JAX runs of seeds 1001-1005 "
          f"(verdict of the rule on the JAX runs: {reading['verdict']}).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analysis of the Phase 0 reproduction gate")
    parser.add_argument("--runs")
    parser.add_argument("--output")
    parser.add_argument("--selftest", action="store_true")
    arguments = parser.parse_args()
    if arguments.selftest:
        selftest()
        return
    selftest()
    evaluated, failed, missing = account(Path(arguments.runs))
    if missing:
        print(f"{len(missing)} of {len(ARMS) * len(SEEDS)} runs are not accounted for; no analysis before all runs are evaluated or failed.")
        sys.exit(2)
    units, inputs = load(evaluated)
    runs = per_run_table(units, inputs, failed)
    reference = pd.read_csv(REFERENCE / "per_run.csv") if (REFERENCE / "per_run.csv").is_file() else None
    text, reading = report(runs, units, inputs, reference)
    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "GATE_verdict.txt").write_text(text, encoding="utf-8")
    runs.to_csv(output / "gate_runs.csv", index=False, float_format="%.4f")
    tables = [table for table in (reading["c0_vs_c1"], reading["ee_scal_vs_ee"]) if table is not None]
    if tables:
        pd.concat(tables).to_csv(output / "gate_inference.csv", index=False, float_format="%.4f")
    print(text)


if __name__ == "__main__":
    main()
