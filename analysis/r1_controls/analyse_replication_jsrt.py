"""JSRT replication block: C0, C1, E/E and E/E + down-scaling on new paired seeds 3001-3005.

Protocol: docs/protocol/followup/r1c_replication_jsrt.md. The script was frozen before any run of the block. The
protocol records the sha256 of the frozen file; this copy differs from it only in where it reads the per-run metrics and
the stored contrast of its self-test, and in the docstring lines that name these places. It analyses only the 20 runs
of this block and pools them with no earlier run.

No interim looks: the script stops before reading any input unless all 20 runs are accounted for: an evaluation
output in data/metrics/ (or $HGC_METRICS), or an explicit --failed <run id> for a run with a failure marker in the
queue.

Validity: a run is valid if its seed-mean clean test PSNR exceeds the identity map; a failed run is invalid. Invalid
runs are reported and excluded, no seed is replaced. A paired contrast uses the seeds valid in both arms; with fewer
than three such seeds its reading is "NOT RESOLVED (fewer than three valid pairs)".

Endpoints and intervals as in the paper (analyse_r1_controls.compare): PSNR averaged within radiograph, clean = Gaussian
level 0, degradation AUC over normalized severity; paired crossed bootstrap and crossed random-effects interval.
Orientation: positive favours the first-named arm; for the AUC, "A vs B" is AUC(B) - AUC(A). delta = 1.9 dB.
Collapse: below-identity rate > 0.5 at sigma = 75 (analyse_r1_controls.collapse).

Readings (fixed in the protocol):
  R1  C0 vs C1.  REPLICATED: lower bound > -delta under both intervals and no valid C0 seed collapses.
      NOT REPLICATED: bootstrap lower bound <= -delta, or at least two valid C0 seeds collapse.  Else NOT RESOLVED.
  R2  E/E collapse.  REPLICATED: at least four valid seeds collapse.  NOT REPLICATED: at most two collapse and at
      least four seeds are valid.  Else NOT RESOLVED.
  R3  E/E+scal. vs E/E.  REPLICATED: no valid E/E+scal. seed collapses and lower bound > +delta under both intervals.
      NOT REPLICATED: at least two valid E/E+scal. seeds collapse.  Else NOT RESOLVED.
Descriptive: E/E+scal. vs C0, C0 vs E/E, C1 vs E/E; collapse counts; absolute mean PSNR over sigma > 0.

Usage: python analyse_replication_jsrt.py [--failed <run id> ...]
       python analyse_replication_jsrt.py --selftest   (reproduces a stored earlier contrast; reads no new data)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

import analyse_a7cdf as a
import analyse_l0_lodopab as l0
from analyse_r1_controls import compare, endpoints

HERE = Path(__file__).resolve().parent
METRICS = Path(os.environ.get("HGC_METRICS", Path(__file__).resolve().parents[2] / "data" / "metrics"))
J = a.J
DELTA = 1.9
SEEDS = (3001, 3002, 3003, 3004, 3005)
PREFIX = {"c0": "jsrt_bone_he_followup_r1c_r0_fold0_seed",
          "c1": "jsrt_bone_he_followup_r1c_r1reduced_fold0_seed",
          "ee": "jsrt_bone_ee_followup_r1c_ee_fold0_seed",
          "ee_scal": "jsrt_bone_ee_followup_r1c_eedownscale_fold0_seed"}
LABEL = {"c0": "C0", "c1": "C1", "ee": "E/E", "ee_scal": "E/E+scal."}


def path(arm: str, seed: int) -> Path:
    return METRICS / f"{PREFIX[arm]}{seed}_test_metrics.parquet"


def load(arm: str, seeds) -> pd.DataFrame:
    m = pd.concat(pd.read_parquet(path(arm, s)) for s in seeds)
    return m[m.corruption_axis == "gaussian"]


def paired(e: dict, x: str, y: str, name: str) -> tuple[pd.DataFrame | None, list]:
    shared = sorted(set(e[x].index.get_level_values("seed")) & set(e[y].index.get_level_values("seed")))
    if len(shared) < 3:
        return None, shared
    return pd.DataFrame(compare(e[x].loc[shared], e[y].loc[shared], f"{name} {shared}")), shared


def reading_r1(auc, n_pairs: int, c0_collapsed: int) -> str:
    if n_pairs < 3:
        return "NOT RESOLVED (fewer than three valid pairs)"
    if auc.boot_lo <= -DELTA or c0_collapsed >= 2:
        return "NOT REPLICATED"
    if auc.re_lo > -DELTA and c0_collapsed == 0:
        return "REPLICATED"
    return "NOT RESOLVED"


def reading_r2(collapsed: int, valid: int) -> str:
    if collapsed >= 4:
        return "REPLICATED"
    if collapsed <= 2 and valid >= 4:
        return "NOT REPLICATED"
    return "NOT RESOLVED"


def reading_r3(auc, n_pairs: int, scal_collapsed: int) -> str:
    if scal_collapsed >= 2:
        return "NOT REPLICATED"
    if n_pairs < 3:
        return "NOT RESOLVED (fewer than three valid pairs)"
    if scal_collapsed == 0 and auc.boot_lo > DELTA and auc.re_lo > DELTA:
        return "REPLICATED"
    return "NOT RESOLVED"


def selftest() -> None:
    """The stored contrast E/E+scal. vs C0 over seeds 1001-1005 (analysis/euclidean_baselines/baselines_inference.csv),
    through this script's code path, and the reading functions on fixed cases."""
    ref = pd.read_csv(HERE.parent / "euclidean_baselines" / "baselines_inference.csv")
    name = "10 ee_down vs C0"
    e = {k: endpoints(l0.unit_table(load(k, range(1001, 1006)))) for k in ("ee_scal", "c0")}
    res, shared = paired(e, "ee_scal", "c0", name)
    row = ref[ref.comparison == f"{name} {shared}"].set_index("endpoint")
    for ep in ("clean", "deg_auc"):
        got = res.set_index("endpoint").loc[ep]
        for col in ("estimate", "boot_lo", "boot_hi", "re_lo", "re_hi"):
            assert abs(got[col] - row.loc[ep, col]) < 1e-4, (ep, col, got[col], row.loc[ep, col])

    class R:  # noqa: D401
        def __init__(self, boot_lo, re_lo):
            self.boot_lo, self.re_lo = boot_lo, re_lo

    assert reading_r1(R(-0.5, -1.0), 5, 0) == "REPLICATED" and reading_r1(R(-0.5, -2.5), 5, 0) == "NOT RESOLVED"
    assert reading_r1(R(-2.0, -3.0), 5, 0) == "NOT REPLICATED" and reading_r1(R(-0.5, -1.0), 5, 2) == "NOT REPLICATED"
    assert reading_r1(R(-0.5, -1.0), 5, 1) == "NOT RESOLVED" and reading_r1(R(0.1, 0.1), 2, 0).startswith("NOT RESOLVED")
    assert reading_r2(4, 5) == "REPLICATED" and reading_r2(2, 5) == "NOT REPLICATED" and reading_r2(3, 5) == "NOT RESOLVED"
    assert reading_r2(2, 3) == "NOT RESOLVED" and reading_r2(4, 4) == "REPLICATED"
    assert reading_r3(R(2.5, 2.0), 5, 0) == "REPLICATED" and reading_r3(R(2.5, 1.0), 5, 0) == "NOT RESOLVED"
    assert reading_r3(R(2.5, 2.0), 5, 2) == "NOT REPLICATED" and reading_r3(R(2.5, 2.0), 5, 1) == "NOT RESOLVED"
    print("selftest passed: reproduces the stored E/E+scal. vs C0 contrast (seeds 1001-1005):",
          res.set_index("endpoint").loc["deg_auc", ["estimate", "boot_lo", "boot_hi"]].round(4).to_dict(),
          "and the reading rules on 13 fixed cases")


def main() -> None:
    failed = {sys.argv[i + 1] for i, v in enumerate(sys.argv[:-1]) if v == "--failed"}
    runs = {(arm, s): f"{PREFIX[arm]}{s}" for arm in PREFIX for s in SEEDS}
    unknown = failed - set(runs.values())
    if unknown:
        sys.exit(f"--failed names runs outside this block: {sorted(unknown)}")
    missing = [rid for (arm, s), rid in runs.items() if rid not in failed and not path(arm, s).exists()]
    if missing:
        print(f"{len(missing)} of 20 runs not accounted for; no analysis before all runs are done or failed.")
        sys.exit(0)

    log, data, e, cnt, absm = [], {}, {}, {}, {}
    for arm in PREFIX:
        seeds = [s for s in SEEDS if runs[(arm, s)] not in failed]
        log.append(f"{LABEL[arm]}: failed runs {[s for s in SEEDS if runs[(arm, s)] in failed]}")
        if not seeds:
            data[arm] = None
            continue
        data[arm] = a.valid(load(arm, seeds), J, LABEL[arm], log)
    print("\n".join(log))
    for arm, m in data.items():
        if m is None or m.empty:
            cnt[arm], e[arm] = (0, 0, {}), pd.DataFrame()
            continue
        cnt[arm] = a.n_coll(m, J, LABEL[arm])
        t = l0.unit_table(m)
        e[arm] = endpoints(t)
        absm[arm] = t[t.severity_order > 0].groupby("seed").psnr_db.mean()
        s = e[arm].deg_auc.groupby("seed").mean()
        print(f"{LABEL[arm]:10s} collapse {a.cp(cnt[arm][0], cnt[arm][1])} {cnt[arm][2]} | AUC mean {s.mean():.2f} "
              f"{s.round(2).to_dict()} | clean {e[arm].clean.groupby('seed').mean().round(2).to_dict()} | "
              f"abs mean PSNR {absm[arm].mean():.2f}")

    rows, results = [], {}
    for x, y, name in (("c0", "c1", "replication C0 vs C1"), ("ee_scal", "ee", "replication E/E+scal. vs E/E"),
                       ("ee_scal", "c0", "replication E/E+scal. vs C0"), ("c0", "ee", "replication C0 vs E/E"),
                       ("c1", "ee", "replication C1 vs E/E")):
        if len(e[x]) == 0 or len(e[y]) == 0:
            results[name] = (None, [])
            continue
        res, shared = paired(e, x, y, name)
        results[name] = (res, shared)
        if res is not None:
            rows.append(res)
    if rows:
        out = pd.concat(rows)
        out.to_csv(HERE / "replication_jsrt_inference.csv", index=False, float_format="%.4f")
        pd.set_option("display.width", 220)
        print(out.drop(columns=["seeds", "units"]).to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    def auc_of(name):
        res, shared = results[name]
        return (None if res is None else res[res.endpoint == "deg_auc"].iloc[0]), len(shared)

    auc, n = auc_of("replication C0 vs C1")
    r1 = reading_r1(auc, n, cnt["c0"][0]) if auc is not None else "NOT RESOLVED (fewer than three valid pairs)"
    print(f"R1 curvature not needed (C0 vs C1): {r1}")
    if auc is not None:
        for label, lo, hi in (("bootstrap", auc.boot_lo, auc.boot_hi), ("random effects", auc.re_lo, auc.re_hi)):
            print(f"   paper's rule, {label} [{lo:.2f}, {hi:.2f}]: {a.rule(lo, hi, cnt['c0'][0], DELTA)}")
    print(f"R2 the Euclidean generator collapses (E/E {cnt['ee'][0]} of {cnt['ee'][1]} valid): "
          f"{reading_r2(cnt['ee'][0], cnt['ee'][1])}")
    auc, n = auc_of("replication E/E+scal. vs E/E")
    r3 = reading_r3(auc, n, cnt["ee_scal"][0]) if auc is not None else (
        "NOT REPLICATED" if cnt["ee_scal"][0] >= 2 else "NOT RESOLVED (fewer than three valid pairs)")
    print(f"R3 the down-scaling alone protects the Euclidean generator (E/E+scal. vs E/E): {r3}")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
