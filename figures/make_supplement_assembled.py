"""Supplement tables that are assembled from other generators' outputs.

Usage (from the repository root, after figures/make_euclidean_tables.py and figures/make_complete_tables.py):
    python figures/make_supplement_assembled.py

Writes into tables/:
  supp_tab_arms.tex          complete arm summary (every row of the main Results-at-a-Glance table plus the
                             calibration-only Euclidean arm), from glance_summary.csv and euclid_arms.csv
  supp_tab_comparisons_all.tex  the one comparisons table: every row of supp_tab_comparisons.tex (degradation AUC
                             and clean PSNR with both intervals) with the two alternative measures of
                             supp_tab_sens_delta.tex, panel (b), as two extra columns, plus the unpaired LoDoPaB-CT
                             contrast C1 vs H/E from keycomp_rows.csv
  supp_tab_sets_euclid.tex   the Euclidean-baseline rows of the table of sets prompted by earlier results, from
                             the rows that make_euclidean_tables.py writes (supp_tab_blocks_euclid.tex)
  supp_tab_euclid_seeds.tex, supp_tab_euclid_comp.tex, supp_tab_euclid_more.tex
                             the three tables of the Euclidean baselines, cut out of the section that
                             make_euclidean_tables.py writes (supp_s_euclid.tex, no longer \\input itself)
  supp_tab_lr_selection.tex  learning-rate selection of the standard U-Net (results/euclidean_baselines/lr_selection.json)
  supp_euclid_numbers.tex    the numbers quoted in the supplement text, as macros (euclid_contrasts.csv,
                             euclid_arms.csv)
The comparisons table also takes the row of the paired LoDoPaB-CT replication from ct_repl_contrasts.csv
(make_ct_replication_tables.py, run before this script), the rows of the replication on JSRT from
jsrt_repl_contrasts.csv (make_jsrt_replication_tables.py, run before this script) and the rows of the down-scaling
test on LoDoPaB-CT from ct_downscaling_contrasts.csv (make_ct_downscaling_tables.py, run before this script).

glance_summary.csv and keycomp_rows.csv are the complete files that make_complete_tables.py writes.
Only the standard library is used.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "tables"


def rows(name: str) -> list[dict]:
    with open(OUT / name, newline="") as f:
        return list(csv.DictReader(f))


# The CSVs hold four decimals. A value ending in ...50 cannot be rounded to two decimals reliably, so each such
# value is listed here with the two-decimal string of the full-precision values (the comparison rows of
# make_complete_tables.py and supp_s_euclid.tex); main() fails if a new one appears.
EXACT = {"0.6750": "0.68",   # calib. only (A12) vs C0, upper bootstrap bound
         "4.4550": "4.45"}   # E/E+calib. vs E/E, estimate


def two(v: str | float) -> str:
    s = str(v).lstrip("-")
    if s in EXACT:
        return EXACT[s]
    assert not (len(s.split(".")[-1]) == 4 and s.endswith("50")), f"ambiguous rounding: {v}"
    return f"{abs(float(v)):.2f}"


def sgn(v: str | float) -> str:
    return ("+" if float(v) >= 0 else "$-$") + two(v)


def num(v: str | float) -> str:
    return ("$-$" if float(v) < 0 else "") + two(v)


def iv(lo, hi, br="[]") -> str:
    return f"{br[0]}{num(lo)}, {num(hi)}{br[1]}"


TASKS = [("jsrt_bone", r"\emph{Bone suppression (JSRT)}; noisy input at $\sigma=75$: 12.5~dB; identity map: 32.58~dB"),
         ("lodopab_ct_exploratory", r"\emph{Low-dose CT (LoDoPaB-CT)}; noisy input at $\sigma=75$: 12.6~dB; identity map: 33.84~dB"),
         ("div2k", r"\emph{Natural images (DIV2K, trained with noise)}; noisy input at $\sigma=75$: 12.3~dB")]


def arms_table() -> None:
    data = rows("glance_summary.csv")
    eu = {r["arm"]: r for r in rows("euclid_arms.csv")}
    out = [r"{\scriptsize\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
           r"\textbf{Arm} & \textbf{Configuration} & \textbf{Valid seeds} & \textbf{Collapsed} & "
           r"\textbf{Degr.\ AUC} & \textbf{PSNR, $\sigma=75$} & \textbf{Clean PSNR}\\", r"\midrule"]
    for i, (task, head) in enumerate(TASKS):
        if i:
            out.append(r"\midrule")
        out.append(rf"\multicolumn{{7}}{{@{{}}l}}{{{head}}}\\")
        for r in (r for r in data if r["task"] == task):
            v, t = int(r["valid"]), int(r["total"])
            seeds = f"{v}" if v == t else f"{v} of {t}"
            out.append(f"{r['arm']} & {r['configuration']} & {seeds} & {int(r['collapsed'])}/{v} & "
                       f"{float(r['auc']):.2f} & {float(r['p75']):.1f} & {float(r['clean']):.2f}\\\\")
            if task == "jsrt_bone" and r["arm"] == "E/E+scal.":
                c = eu["calib"]
                out.append(r"E/E+calib. & E/E with a calibrated initialization & "
                           f"{int(c['valid'])} of {int(c['run'])} & {int(c['collapsed'])}/{int(c['valid'])} & "
                           f"{float(c['auc']):.2f} & {float(c['p75']):.1f} & {float(c['clean']):.2f}\\\\")
    out += [r"\bottomrule", r"\end{tabular}}"]
    (OUT / "supp_tab_arms.tex").write_text("\n".join(out) + "\n")


MARK = re.compile(r"\$\^\{[^}]*\}\$")


def cells(line: str) -> list[str]:
    assert line.rstrip().endswith("\\\\"), line
    return [c.strip() for c in line.rstrip()[:-2].split("&")]


def comparisons_table() -> None:
    """All comparisons with the alternative measures as two extra columns (one table instead of three)."""
    src = (OUT / "supp_tab_comparisons.tex").read_text()
    note = src[src.index("\\par\\smallskip\\begin{minipage}"):src.index("\\end{table}")].rstrip()
    body = src[src.index("\\midrule") + len("\\midrule"):src.index("\\bottomrule")].strip().splitlines()
    alt_src = (OUT / "supp_tab_sens_delta.tex").read_text()
    panel = alt_src[alt_src.index("(b) The contrasts of Table"):]
    panel = panel[panel.index("\\midrule") + len("\\midrule"):panel.index("\\bottomrule")].strip().splitlines()
    alt = {}
    for ln in panel:
        if "&" in ln:
            c = cells(ln)
            assert len(c) == 9, ln
            key = (c[0], MARK.sub("", c[1]))
            if key == ("LoDoPaB-CT", "C0 vs C1"):  # panel (b) names the unpaired five-against-five contrast so
                assert c[8] == "5\\,/\\,5", c[8]
                key = ("LoDoPaB-CT", "C0 vs C1 (unpaired)")
            alt[key] = (c[2], c[5])  # sigma/75 estimate, mean-PSNR estimate
    extra = [r for r in rows("keycomp_rows.csv") if r["contrast"] == "C1 vs H/E" and r["n"] == "5+3"]
    assert len(extra) == 1, len(extra)
    x = extra[0]
    out, used = [], set()
    for ln in body:
        if "&" not in ln:
            out.append(ln)
            continue
        c = cells(ln)
        assert len(c) == 9, ln
        key = (c[0], MARK.sub("", c[1]))
        a = alt.get(key, ("--", "--"))
        used.add(key) if key in alt else None
        out.append(" & ".join(c[:5] + list(a) + c[5:]) + "\\\\")
        if key == ("LoDoPaB-CT", "C0 vs C1 (unpaired)"):  # the post hoc contrast of the two curved arms follows it
            out.append(f"LoDoPaB-CT & C1 vs H/E (unpaired)$^{{m}}$ & {sgn(x['estimate'])} & "
                       f"{iv(x['boot_lo'], x['boot_hi'])} & {iv(x['re_lo'], x['re_hi'], '()')} & -- & "
                       f"{sgn(x['absm'])} & {sgn(x['clean'])} & -- & -- & 5\\,/\\,3\\\\")
    assert used == set(alt), sorted(set(alt) - used)
    assert sum("C1 vs H/E (unpaired)" in ln for ln in out) == 1
    # The paired replication of the LoDoPaB-CT comparison (make_ct_replication_tables.py) follows these rows; it is
    # a row of its own and is never pooled with the earlier unpaired contrast.
    rep = {r["measure"]: r for r in rows("ct_repl_contrasts.csv")}
    a_, c_ = rep["deg_auc"], rep["clean"]
    at = max(i for i, ln in enumerate(out) if "C1 vs H/E (unpaired)" in ln) + 1
    out.insert(at, f"LoDoPaB-CT & C0 vs C1 (replication)$^{{n}}$ & {sgn(a_['estimate'])} & "
                   f"{iv(a_['boot_lo'], a_['boot_hi'])} & {iv(a_['re_lo'], a_['re_hi'], '()')} & -- & "
                   f"{sgn(rep['abs_mean']['estimate'])} & {sgn(c_['estimate'])} & {iv(c_['boot_lo'], c_['boot_hi'])} & "
                   f"{iv(c_['re_lo'], c_['re_hi'], '()')} & {int(float(a_['n']))}\\\\")
    # The replication on JSRT (make_jsrt_replication_tables.py) closes the JSRT rows; its rows are never pooled with
    # the earlier contrasts either.
    at = max(i for i, ln in enumerate(out) if ln.startswith("JSRT & ")) + 1
    for j, r in enumerate(rows("jsrt_repl_contrasts.csv")):
        name = r["contrast"].replace("scal. ", "scal.\\ ")
        out.insert(at + j, f"JSRT & {name} (replication)$^{{o}}$ & {sgn(r['auc'])} & "
                           f"{iv(r['auc_boot_lo'], r['auc_boot_hi'])} & {iv(r['auc_re_lo'], r['auc_re_hi'], '()')} & -- & "
                           f"{sgn(r['abs_mean'])} & {sgn(r['clean'])} & {iv(r['clean_boot_lo'], r['clean_boot_hi'])} & "
                           f"{iv(r['clean_re_lo'], r['clean_re_hi'], '()')} & {int(r['n'])}\\\\")
    assert sum("(replication)$^{o}$" in ln for ln in out) == 5
    # The down-scaling test on LoDoPaB-CT (make_ct_downscaling_tables.py) follows the paired replication, on whose
    # seeds it was run; its rows are never pooled with the earlier contrasts either.
    at = max(i for i, ln in enumerate(out) if "C0 vs C1 (replication)$^{n}$" in ln) + 1
    for j, r in enumerate(rows("ct_downscaling_contrasts.csv")):
        name = r["contrast"].replace("scal. ", "scal.\\ ")
        out.insert(at + j, f"LoDoPaB-CT & {name} (new seeds)$^{{p}}$ & {sgn(r['auc'])} & "
                           f"{iv(r['auc_boot_lo'], r['auc_boot_hi'])} & {iv(r['auc_re_lo'], r['auc_re_hi'], '()')} & -- & "
                           f"{sgn(r['abs_mean'])} & {sgn(r['clean'])} & {iv(r['clean_boot_lo'], r['clean_boot_hi'])} & "
                           f"{iv(r['clean_re_lo'], r['clean_re_hi'], '()')} & {int(r['n'])}\\\\")
    assert sum("(new seeds)$^{p}$" in ln for ln in out) == 5
    note = note.replace("C2: curvature knob $R=2$;",
                        "$^{m}$Post hoc; the arms share no seed. $^{n}$Paired replication on five new seeds, fixed "
                        "before its runs and not pooled with the unpaired contrast of the earlier runs "
                        "(Table~\\ref{tab:supp-seeds-lodopab}(a)). $^{o}$Replication on five new seeds per arm, "
                        "fixed before its runs and not pooled with the earlier runs; paired over the seeds valid in "
                        "both arms (Table~\\ref{tab:supp-seeds-jsrt-a7}). $^{p}$Test of the down-scaling on the "
                        "five seeds of the replication$^{n}$, fixed before its runs and not pooled with the earlier "
                        "runs. C2: curvature knob $R=2$;")
    note = note.replace("JSRT: 50 test radiographs;",
                        "AUC, $\\sigma/75$ and Mean PSNR: the AUC with the levels at the spacing of the written plan and "
                        "the mean absolute PSNR over $\\sigma>0$ (post hoc; intervals in "
                        "Table~\\ref{tab:supp-sens-measures}(b)); --: not computed. Contrasts with the Euclidean "
                        "baselines and with the pooled E/E seeds: Table~\\ref{tab:supp-euclid-comp}. "
                        "JSRT: 50 test radiographs;")
    assert "$^{m}$Post hoc" in note and "Mean PSNR: the AUC" in note
    head = [r"\begin{table}[!htbp]", r"\caption{All Comparisons ``X vs Y'' (dB)}",
            r"\label{tab:supp-comparisons}\label{tab:supp-keycomp}\label{tab:supp-alt-all}", r"\centering\scriptsize",
            r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}llrllrrrllc@{}}", r"\toprule",
            r"\textbf{Task} & \textbf{Comparison} & \multicolumn{3}{c}{\textbf{Degradation AUC}} & "
            r"\textbf{AUC, $\sigma/75$} & \textbf{Mean PSNR} & \multicolumn{3}{c}{\textbf{Clean PSNR}} & "
            r"\textbf{Seeds}\\", r"\cmidrule(lr){3-5}\cmidrule(lr){8-10}", r"\midrule"]
    text = "\n".join(head + out + [r"\bottomrule", r"\end{tabular}", note, r"\end{table}"]) + "\n"
    (OUT / "supp_tab_comparisons_all.tex").write_text(text)


def sets_rows() -> None:
    """Euclidean-baseline rows of the table of sets prompted by a specific result or by a review of the results:
    added after, arms, rule, outcome. The four rows share one entry in the first column."""
    out = []
    for ln in (OUT / "supp_tab_blocks_euclid.tex").read_text().strip().splitlines():
        c = cells(ln)
        assert len(c) == 4 and c[3] == "yes", ln
        first = "all main results were known" if not out else ""
        out.append(f"{first} & {c[0]} & {c[1]} & {c[2]}\\\\")
    assert len(out) == 4, len(out)
    (OUT / "supp_tab_sets_euclid.tex").write_text("\n".join(out) + "\n")


def keycomp_check() -> None:
    """Every comparison of the main text (keycomp_rows.csv) is in the comparisons table or in the
    Euclidean comparisons table, with the same estimate and bootstrap interval (either orientation)."""
    hay = ((OUT / "supp_tab_comparisons_all.tex").read_text() + (OUT / "supp_tab_euclid_comp.tex").read_text())
    flip = lambda v: v if float(v) == 0 else (v[1:] if v.startswith("-") else "-" + v)  # noqa: E731
    for r in rows("keycomp_rows.csv"):
        same = f"{sgn(r['estimate'])} & {iv(r['boot_lo'], r['boot_hi'])}"
        rev = f"{sgn(flip(r['estimate']))} & {iv(flip(r['boot_hi']), flip(r['boot_lo']))}"
        assert same in hay or rev in hay, r["contrast"]


def euclid_tables() -> None:
    text = (OUT / "supp_s_euclid.tex").read_text()
    tabs = re.findall(r"\\begin\{table\}.*?\\end\{table\}", text, flags=re.S)
    want = {"supp-euclid-seeds": "supp_tab_euclid_seeds.tex", "supp-euclid-comp": "supp_tab_euclid_comp.tex",
            "supp-euclid-more": "supp_tab_euclid_more.tex"}
    found = {}
    for t in tabs:
        for key, fn in want.items():
            if f"\\label{{tab:{key}}}" in t:
                found[key] = (fn, t)
    assert set(found) == set(want), sorted(found)
    edits = [("Euclidean Generators Added Later: Comparisons", "Euclidean Baselines: Comparisons"),
             ("Standard and Property-Augmented Euclidean Generators on Bone Suppression: Per Seed",
              "Euclidean Baselines on Bone Suppression: Per Seed"),
             ("\\emph{More seeds for the original Euclidean arms (Section~\\ref{supp:euclid-more})}",
              "\\emph{Original Euclidean arms with their added seeds (Table~\\ref{tab:supp-euclid-more})}"),
             ("of the first augmentation block (E/E+aug)", "of the first augmentation set (E/E+aug)")]
    for key, (fn, t) in found.items():
        for old, new in edits:
            t = t.replace(old, new)
        assert "supp:euclid-more" not in t, key
        if key == "supp-euclid-comp":  # random-effects intervals in parentheses, the convention of the supplement
            t, n = re.subn(r"(& \[[^\]\n]*\] & )\[([^\]\n]*)\]", r"\1(\2)", t)
            assert n == 39, n
        if key != "supp-euclid-comp":  # the two per-seed tables share one float (side by side) in the supplement
            t = t.replace("\\begin{table}[!htbp]\n", "").replace("\n\\end{table}", "")
            t = t.replace("\\setlength{\\tabcolsep}{3pt}", "\\setlength{\\tabcolsep}{2pt}")
            head = ("\\textbf{Clean} & \\textbf{Below input} & \\textbf{Coll.} & \\textbf{AUC} & "
                    "\\textbf{PSNR, $\\sigma=75$} & \\textbf{Mean PSNR}")
            assert head in t, key  # narrower headers, defined in the note of the first table
            t = t.replace(head, "\\textbf{Clean} & \\textbf{Below} & \\textbf{Coll.} & \\textbf{AUC} & "
                                "\\textbf{PSNR$_{75}$} & \\textbf{Mean}")
            t = t.replace("Below input: fraction of test images", "Below: fraction of test images")
            t = t.replace("Mean PSNR: mean absolute PSNR over $\\sigma>0$.",
                          "PSNR$_{75}$: mean PSNR at $\\sigma=75$. Mean: mean absolute PSNR over $\\sigma>0$.")
            assert "{table}" not in t, key
        (OUT / fn).write_text(t + "\n")


def lr_table() -> None:
    d = json.loads((REPO / "results" / "euclidean_baselines" / "lr_selection.json").read_text())
    sc = d["scores_mean_clean_psnr_db"]
    names = [("lrx03", r"$\times0.3$", r"$6\times10^{-5}$"), ("lrx1", r"$\times1$", r"$2\times10^{-4}$"),
             ("lrx3", r"$\times3$", r"$6\times10^{-4}$")]
    out = [r"{\footnotesize", r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
           r"\textbf{Candidate} & \textbf{Learning rate} & \textbf{Validation PSNR (dB)} & \textbf{Selected}\\",
           r"\midrule"]
    for key, lab, lr in names:
        out.append(f"{lab} of the E/E rate & {lr} & {sc[key]:.2f} & {'yes' if key == d['selected'] else 'no'}\\\\")
    out += [r"\midrule", rf"Identity map & -- & {d['identity_mean_psnr_db']:.2f} & --\\", r"\bottomrule",
            r"\end{tabular}}"]
    (OUT / "supp_tab_lr_selection.tex").write_text("\n".join(out) + "\n")


def numbers() -> None:
    con = rows("euclid_contrasts.csv")
    arms = {r["arm"]: r for r in rows("euclid_arms.csv")}

    def get(arm, ref, ep):
        hit = [r for r in con if r["arm"] == arm and r["ref"] == ref and r["endpoint"] == ep]
        assert len(hit) == 1, (arm, ref, ep, len(hit))
        return hit[0]

    def full(arm, ref, ep):  # estimate [bootstrap] (random effects), supplement convention
        r = get(arm, ref, ep)
        return f"{sgn(r['estimate'])}~dB {iv(r['boot_lo'], r['boot_hi'])} {iv(r['re_lo'], r['re_hi'], '()')}"

    m = {"eucStdVsEE": full("std", "ee", "deg_auc"), "eucStdMeanVsEE": full("std", "ee", "abs_mean"),
         "eucStdVsCzero": full("std", "c0", "deg_auc"), "eucStdMeanVsCzero": full("std", "c0", "abs_mean"),
         "eucScalVsEE": full("scal", "ee", "deg_auc"), "eucScalVsEEorig": full("scal", "ee_orig", "deg_auc"),
         "eucScalVsCzero": full("scal", "c0", "deg_auc"), "eucScalMeanVsCzero": full("scal", "c0", "abs_mean"),
         "eucCalibVsEE": full("calib", "ee", "deg_auc"), "eucCalibVsCzero": full("calib", "c0", "deg_auc"),
         "eucCzeroVsEE": full("c0", "ee", "deg_auc"), "eucCzeroVsEEct": full("c0ct", "eect", "deg_auc"),
         "eucAugVsEE": full("eeaug", "ee", "deg_auc")}
    for k, a in (("Std", "std"), ("Scal", "scal"), ("Calib", "calib"), ("EE", "ee"), ("EEaug", "eeaug"),
                 ("EEct", "eect")):
        r = arms[a]
        m[f"euc{k}Coll"] = f"{int(r['collapsed'])} of {int(r['valid'])}"
        m[f"euc{k}Valid"] = f"{int(r['valid'])} of {int(r['run'])}"
    r = arms["std"]
    m["eucStdCleanRange"] = f"{float(r['clean_min']):.2f} to {float(r['clean_max']):.2f}"
    m["eucStdPsev"] = f"{float(r['p75']):.1f}"
    m["eucStdMean"] = f"{float(r['abs_mean']):.1f}"
    m["eucCzeroMean"] = f"{float(arms['c0']['abs_mean']):.1f}"
    m["eucScalPsev"] = f"{float(arms['scal']['p75']):.1f}"
    m["eucCzeroPsev"] = f"{float(arms['c0']['p75']):.1f}"
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    (OUT / "supp_euclid_numbers.tex").write_text("\n".join(lines) + "\n")


def harmonize() -> None:
    """Wording in tables written by the study generators: in this version the block that added seeds 1004-1006
    of A12 and A23 is no longer the last one, and "all runs" of the stalled-start scan are the first 115. Idempotent."""
    edits = {"supp_tab_seeds_jsrt_a7.tex": [("were added in the last block.", "were added later.")],
             "supp_tab_comparisons.tex": [("(1004--1006 added in the last block)", "(1004--1006 added later)")],
             "supp_tab_r2_factorial.tex": [("(1004--1006 added in the\nlast block)", "(1004--1006 added later)")],
             # the scan covers the 115 runs of the comparison and the follow-up, not the 33 Euclidean baselines
             "supp_tab_stuck.tex": [("from the Training Logs of All Runs (Post Hoc)",
                                     "from the Training Logs of the First 115 Runs (Post Hoc)")],
             # the supplement no longer has a table that lists every set of runs with its rule
             "supp_tab_sens_delta.tex": [("the rule for A4 in Table~\\ref{tab:supp-blocks} uses",
                                          "the rule for A4 uses")],
             }
    for fn, pairs in edits.items():
        p = OUT / fn
        t = p.read_text()
        for old, new in pairs:
            assert old in t or new in t, (fn, old)
            t = t.replace(old, new)
        p.write_text(t)
    p = OUT / "supp_tab_seeds_lodopab.tex"  # same reason; a sentence on the replication may follow this one
    p.write_text(re.sub(r"(seeds come from later (?:blocks|sets)) \(Table~\\ref\{tab:supp-blocks\}\)\.", r"\1.",
                        p.read_text()))
    # The supplement now says "set" for a group of runs fixed together; the study generators say "block".
    word = re.compile(r"(?<![-\\{:\w])block(s?)\b")
    for fn in ("supp_tab_levels.tex", "supp_tab_comparisons.tex", "supp_tab_sens_delta.tex",
               "supp_tab_seeds_lodopab.tex", "supp_tab_r2_key.tex"):
        p = OUT / fn
        t = p.read_text().replace("were defined before the last training block; its C2 and E/E\\,(aff.) seeds are not members",
                                  "were defined before the set that added C2 and E/E\\,(aff.), whose seeds are not members")
        p.write_text(word.sub(lambda m: "set" + m.group(1), t))
    # The paper calls the verdict of a rule that is neither met nor failed "undecided"; the study generators and
    # the protocol records say "inconclusive".
    for fn in ("supp_tab_sens_delta.tex", "supp_tab_sens_numbers.tex", "supp_tab_comparisons.tex"):
        p = OUT / fn
        t = re.sub(r"\binconclusive\b", "undecided", p.read_text())
        p.write_text(re.sub(r"\binconcl\.", "undec.", t))


if __name__ == "__main__":
    harmonize()
    arms_table()
    euclid_tables()
    comparisons_table()
    sets_rows()
    keycomp_check()
    lr_table()
    numbers()
    print("wrote supp_tab_arms, supp_tab_comparisons_all, supp_tab_sets_euclid, supp_tab_euclid_{seeds,comp,more}, "
          "supp_tab_lr_selection, supp_euclid_numbers")
