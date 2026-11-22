"""Write contrast labels in the supplement tables as "X vs Y", as in the main text.

The generators label paired contrasts "X $-$ Y". In every table listed here the values are oriented so
that positive favors X (the first-named arm), which the main text writes as "X vs Y"; the
literal minus therefore reads the wrong way round. The bone-region table is excluded: its contrasts
are literal differences (negative favors X). The half-knob arm is written C0.5, as in the main text.
Run after the table generators (analysis/reproduce_paper.py does this). Idempotent.
"""
from __future__ import annotations

import re
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "tables"
TABLES = ["supp_tab_comparisons.tex", "supp_tab_r2_key.tex", "supp_tab_r2_levels.tex", "supp_tab_r2_holm.tex",
          "supp_tab_sens_delta.tex", "supp_tab_sens_numbers.tex", "supp_tab_sens_secondary.tex",
          "supp_tab_seeds_lodopab.tex", "supp_tab_seeds_jsrt_a7.tex"]
# An arm label, a spaced minus, an arm label (numbers never have a space after the minus).
ARM = r"(?:Zero-bias control|C0\\,\(L1\)|E/E\\,\(L1\)|E/E\\,\(aff\.\)|C0 \(L1\)|E/E \(L1\)|C1\+aug|E/E\+aug|H/E|E/E|C0\.5|C0|C1|C2|A1|A2|A3|A4|A12|A13|A23|\$R=0\.5\$)"
PAT = re.compile(rf"({ARM}(?: \([^)]*\))?) \$-\$ (?={ARM})")


def main() -> None:
    for name in TABLES:
        p = OUT / name
        if not p.exists():
            continue
        s = p.read_text()
        t = s.replace("$R=0.5$ (LoDoPaB-CT)", "C0.5 (LoDoPaB-CT)").replace("$R=0.5$ (JSRT)", "C0.5 (JSRT)")
        t = PAT.sub(r"\1 vs ", t)
        t = re.sub(r"\$R=0\.5\$ vs ", "C0.5 vs ", t)
        if t != s:
            p.write_text(t)
            print("harmonized", name)


if __name__ == "__main__":
    main()
