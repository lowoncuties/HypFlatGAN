"""Down-scaling block on LoDoPaB-CT: E/E and E/E + down-scaling on the paired seeds 3001-3005.

Protocol: docs/protocol/followup/r1c_downscaling_ct.md. The script was frozen before any run of the block. The
protocol records the sha256 of the frozen file; this copy differs from it only in where it reads the per-run metrics and
the stored results of its self-test, and in the docstring lines that name these places. It analyses the ten new runs of
the block together with the C0 and C1 runs of the confirmatory LoDoPaB-CT block on the same seeds
(r1c_confirmatory_ct.md, analysed on 2026-11-25), which serve as reference arms. No other run is pooled.

No interim looks: the script stops before reading any input unless all ten new runs are accounted for: an evaluation
output in data/metrics/ (or $HGC_METRICS), or an explicit --failed <run id> for a run with a failure marker in the
queue.

Validity (as the earlier CT blocks): a run is valid if its seed-mean clean PSNR exceeds the identity map on the fixed
failure-mode slice sample; a failed run is invalid. Invalid runs are reported and excluded, no seed is replaced. A
paired contrast uses the seeds valid in both arms; with fewer than three such seeds it has no interval.

Endpoints and intervals as in the paper (analyse_r1_controls.compare): PSNR averaged within patient (60 units), clean =
Gaussian level 0, degradation AUC over normalized severity; paired crossed bootstrap (official seeds, 10,000
replicates) and crossed random-effects interval. Orientation: positive favours the first-named arm; for the AUC,
"A vs B" is AUC(B) - AUC(A). delta_L = 2.0 dB. Collapse: below-identity rate > 0.5 at sigma = 75 on the fixed slice
sample, replicate 0 (analyse_l0_lodopab.collapse_rates).

Readings (fixed in the protocol), each read under the bootstrap interval (the paper's rule) and under the
random-effects interval:
  D1  E/E+scal. vs E/E (the paper's rule "robust").
      NOT ROBUST: at least two valid E/E+scal. seeds collapse, or the upper bound lies below +delta_L.
      ROBUST: the lower bound lies above +delta_L and no valid E/E+scal. seed collapses.
      Else UNDECIDED (also with fewer than three valid pairs, unless two seeds collapse).
  D2  E/E+scal. vs C0 (the paper's rule "retained").
      LOST: at least two valid E/E+scal. seeds collapse, or the upper bound lies below -delta_L.
      RETAINED: the lower bound lies above -delta_L and no valid E/E+scal. seed collapses.
      Else UNDECIDED (also with fewer than three valid pairs, unless two seeds collapse).
Descriptive: collapse counts of the four arms; E/E+scal. vs C1, C0 vs E/E, C1 vs E/E; clean PSNR; absolute mean PSNR
over sigma > 0 and PSNR at sigma = 75.

Usage: python analyse_downscaling_ct.py [--failed <run id> ...]
       python analyse_downscaling_ct.py --selftest   (reproduces stored earlier results; reads no new run)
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
C = a.C
DELTA_L = 2.0
SEEDS = (3001, 3002, 3003, 3004, 3005)
PREFIX = {"ee": "lodopab_ct_exploratory_ee_followup_r1c_ee_seed",
          "ee_scal": "lodopab_ct_exploratory_ee_followup_r1c_eedownscale_seed",
          "c0": "lodopab_ct_exploratory_he_followup_r1c_r0_seed",
          "c1": "lodopab_ct_exploratory_he_followup_r1c_r1reduced_seed"}
LABEL = {"ee": "E/E", "ee_scal": "E/E+scal.", "c0": "C0", "c1": "C1"}
NEW = ("ee", "ee_scal")  # the arms trained in this block; C0 and C1 exist
CONTRASTS = (("ee_scal", "ee", "downscaling_ct E/E+scal. vs E/E"), ("ee_scal", "c0", "downscaling_ct E/E+scal. vs C0"),
             ("ee_scal", "c1", "downscaling_ct E/E+scal. vs C1"), ("c0", "ee", "downscaling_ct C0 vs E/E"),
             ("c1", "ee", "downscaling_ct C1 vs E/E"))


def path(arm: str, seed: int) -> Path:
    return METRICS / f"{PREFIX[arm]}{seed}_test_metrics.parquet"


def load(arm: str, seeds) -> pd.DataFrame:
    m = pd.concat(pd.read_parquet(path(arm, s)) for s in seeds)
    return m[m.corruption_axis == "gaussian"]


def paired(e: dict, x: str, y: str, name: str) -> tuple[pd.DataFrame | None, list]:
    shared = sorted(set(e[x].index.get_level_values("seed")) & set(e[y].index.get_level_values("seed")))
    if len(shared) < 3:
        return None, shared
    return pd.DataFrame(compare(e[x].loc[shared], e[y].loc[shared], f"{name} {shared}", C)), shared


def reading_d1(lo: float | None, hi: float | None, n_pairs: int, scal_collapsed: int) -> str:
    if scal_collapsed >= 2:
        return "NOT ROBUST"
    if n_pairs < 3:
        return "UNDECIDED (fewer than three valid pairs)"
    if hi < DELTA_L:
        return "NOT ROBUST"
    if lo > DELTA_L and scal_collapsed == 0:
        return "ROBUST"
    return "UNDECIDED"


def reading_d2(lo: float | None, hi: float | None, n_pairs: int, scal_collapsed: int) -> str:
    if scal_collapsed >= 2:
        return "LOST"
    if n_pairs < 3:
        return "UNDECIDED (fewer than three valid pairs)"
    if hi < -DELTA_L:
        return "LOST"
    if lo > -DELTA_L and scal_collapsed == 0:
        return "RETAINED"
    return "UNDECIDED"


def selftest() -> None:
    """Stored earlier results through this script's code path, and the reading functions on fixed cases:
    C0 vs C1 on seeds 3001-3005 (ct_confirm_inference.csv, estimate and both intervals); the seed means of C0 vs E/E
    for seeds 1004 and 1005 (analysis/euclidean_baselines/added_seeds_inference.csv); the collapse count of E/E on seeds
    1004-1008 (2 of 5)."""
    e = {k: endpoints(l0.unit_table(load(k, SEEDS))) for k in ("c0", "c1")}
    got = pd.DataFrame(compare(e["c0"], e["c1"], "c0_vs_c1_confirmatory_ct", C)).set_index("endpoint")
    ref = pd.read_csv(HERE / "ct_confirm_inference.csv").set_index("endpoint")
    for ep in ("clean", "deg_auc"):
        for col in ("estimate", "boot_lo", "boot_hi", "re_lo", "re_hi"):
            assert abs(got.loc[ep, col] - ref.loc[ep, col]) < 1e-4, (ep, col, got.loc[ep, col], ref.loc[ep, col])
    res, shared = paired(e, "c0", "c1", "selftest")  # the paired path: same estimate and random-effects interval
    assert shared == list(SEEDS)
    for ep in ("clean", "deg_auc"):
        for col in ("estimate", "re_lo", "re_hi"):
            assert abs(res.set_index("endpoint").loc[ep, col] - ref.loc[ep, col]) < 1e-4, (ep, col)
    old = {k: endpoints(l0.unit_table(load(k, (1004, 1005)))) for k in ("c0", "ee")}
    means = pd.DataFrame(compare(old["c0"], old["ee"], "selftest", C)).set_index("endpoint").seed_means
    stored = pd.read_csv(HERE.parent / "euclidean_baselines" / "added_seeds_inference.csv")
    stored = stored[stored.comparison == "10d C0 vs E/E (CT) [1001, 1002, 1003, 1004, 1005]"].set_index("endpoint")
    for ep in ("clean", "deg_auc"):
        assert means[ep].split() == stored.loc[ep, "seed_means"].split()[3:], (ep, means[ep], stored.loc[ep, "seed_means"])
    k, n, _ = a.n_coll(a.valid(load("ee", range(1004, 1009)), C, "E/E", []), C, "E/E")
    assert (k, n) == (2, 5), (k, n)

    assert reading_d1(2.5, 5.0, 5, 0) == "ROBUST" and reading_d1(1.5, 5.0, 5, 0) == "UNDECIDED"
    assert reading_d1(0.2, 1.9, 5, 0) == "NOT ROBUST" and reading_d1(2.5, 5.0, 5, 2) == "NOT ROBUST"
    assert reading_d1(2.5, 5.0, 5, 1) == "UNDECIDED" and reading_d1(None, None, 2, 0).startswith("UNDECIDED")
    assert reading_d1(None, None, 2, 2) == "NOT ROBUST" and reading_d1(2.0, 5.0, 5, 0) == "UNDECIDED"
    assert reading_d2(-1.0, 0.5, 5, 0) == "RETAINED" and reading_d2(-2.5, 0.5, 5, 0) == "UNDECIDED"
    assert reading_d2(-4.0, -2.1, 5, 0) == "LOST" and reading_d2(-1.0, 0.5, 5, 2) == "LOST"
    assert reading_d2(-1.0, 0.5, 5, 1) == "UNDECIDED" and reading_d2(None, None, 2, 0).startswith("UNDECIDED")
    print("selftest passed: reproduces C0 vs C1 on seeds 3001-3005 (estimate and both intervals):",
          got.loc["deg_auc", ["estimate", "boot_lo", "boot_hi"]].round(4).to_dict(),
          "the seed means of C0 vs E/E for seeds 1004 and 1005, the collapse count of E/E on seeds 1004-1008 (2 of 5),",
          "and the reading rules on 14 fixed cases")


def main() -> None:
    failed = {sys.argv[i + 1] for i, v in enumerate(sys.argv[:-1]) if v == "--failed"}
    runs = {(arm, s): f"{PREFIX[arm]}{s}" for arm in PREFIX for s in SEEDS}
    new_runs = {k: v for k, v in runs.items() if k[0] in NEW}
    unknown = failed - set(new_runs.values())
    if unknown:
        sys.exit(f"--failed names runs outside this block: {sorted(unknown)}")
    missing = [rid for (arm, s), rid in new_runs.items() if rid not in failed and not path(arm, s).exists()]
    if missing:
        print(f"{len(missing)} of 10 runs not accounted for; no analysis before all runs are done or failed.")
        sys.exit(0)

    log, data, e, cnt, absm, top = [], {}, {}, {}, {}, {}
    for arm in PREFIX:
        seeds = [s for s in SEEDS if runs[(arm, s)] not in failed]
        log.append(f"{LABEL[arm]}: failed runs {[s for s in SEEDS if runs[(arm, s)] in failed]}")
        data[arm] = a.valid(load(arm, seeds), C, LABEL[arm], log) if seeds else None
    print("\n".join(log))
    collapse_rows = []
    for arm, m in data.items():
        if m is None or m.empty:
            cnt[arm], e[arm] = (0, 0, {}), pd.DataFrame()
            continue
        cnt[arm] = a.n_coll(m, C, LABEL[arm])
        collapse_rows += [dict(arm=LABEL[arm], seed=s, below=v) for s, v in cnt[arm][2].items()]
        t = l0.unit_table(m)
        e[arm] = endpoints(t)
        absm[arm] = t[t.severity_order > 0].groupby("seed").psnr_db.mean()
        top[arm] = t[t.severity_order == t.severity_order.max()].groupby("seed").psnr_db.mean()
        s = e[arm].deg_auc.groupby("seed").mean()
        print(f"{LABEL[arm]:10s} collapse {a.cp(cnt[arm][0], cnt[arm][1])} {cnt[arm][2]} | AUC mean {s.mean():.2f} "
              f"{s.round(2).to_dict()} | clean {e[arm].clean.groupby('seed').mean().round(2).to_dict()} | "
              f"abs mean PSNR {absm[arm].mean():.2f} | PSNR at the strongest noise {top[arm].mean():.2f}")
    pd.DataFrame(collapse_rows).to_csv(HERE / "downscaling_ct_collapse.csv", index=False, float_format="%.4f")

    rows, results = [], {}
    for x, y, name in CONTRASTS:
        if len(e[x]) == 0 or len(e[y]) == 0:
            results[name] = (None, [])
            continue
        res, shared = paired(e, x, y, name)
        results[name] = (res, shared)
        if res is not None:
            rows.append(res)
    if rows:
        out = pd.concat(rows)
        out.to_csv(HERE / "downscaling_ct_inference.csv", index=False, float_format="%.4f")
        pd.set_option("display.width", 220)
        print(out.drop(columns=["seeds", "units"]).to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    k = cnt["ee_scal"][0]
    for tag, name, reading in (("D1 the down-scaling alone protects the Euclidean generator on low-dose CT "
                                "(E/E+scal. vs E/E)", CONTRASTS[0][2], reading_d1),
                               ("D2 the down-scaled Euclidean generator keeps the robustness of the flat network "
                                "(E/E+scal. vs C0)", CONTRASTS[1][2], reading_d2)):
        res, shared = results[name]
        if res is None:
            verdict = reading(None, None, len(shared), k)
            print(f"{tag}: bootstrap {verdict}; random effects {verdict}")
            continue
        auc = res[res.endpoint == "deg_auc"].iloc[0]
        print(f"{tag}: estimate {auc.estimate:.2f} over seeds {shared}; "
              f"bootstrap [{auc.boot_lo:.2f}, {auc.boot_hi:.2f}] {reading(auc.boot_lo, auc.boot_hi, len(shared), k)}; "
              f"random effects [{auc.re_lo:.2f}, {auc.re_hi:.2f}] {reading(auc.re_lo, auc.re_hi, len(shared), k)}")
    print(f"collapse: E/E {a.cp(cnt['ee'][0], cnt['ee'][1]) if cnt['ee'][1] else 'no valid seed'}; "
          f"E/E+scal. {a.cp(k, cnt['ee_scal'][1]) if cnt['ee_scal'][1] else 'no valid seed'}")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
