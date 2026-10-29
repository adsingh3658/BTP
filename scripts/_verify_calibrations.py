"""Extract equation fragments from the calibration PDFs to verify the coefficients
used in calibrations.py. Writes a plain-text report to data/papers/_equation_check.txt.
"""
from __future__ import annotations
import os
import re
from pypdf import PdfReader

BASE = r"C:\Users\z0058wwu\BTP\data\papers"
OUT = os.path.join(BASE, "_equation_check.txt")

PAPERS = {
    "WatsonHarrison1983": ("1-s2.0-0012821X8390211X-main.pdf",
                            ["12900", "3.80", "0.85", "496000", "496,000"]),
    "Boehnke2013": ("1-s2.0-S0009254113002349-main.pdf",
                    ["10108", "1.16", "1.48", "saturation", "ln"]),
    "Gervasoni2016": ("s00410-016-1227-y.pdf",
                      ["ln(Zr", "0.0056", "1.35", "4.29", "3*Al", "G ="]),
    "Crisp2022": ("s00410-022-01925-6.pdf",
                  ["5790", "optical bas", "12.39", "0.83", "2.06", "1.28",
                   "626", "196", "ln(Zr", "log"]),
}


def clean(t: str) -> str:
    t = t.replace("\u2212", "-").replace("\u2013", "-").replace("\u2019", "'")
    t = t.encode("ascii", "replace").decode("ascii")
    return re.sub(r"[ \t]+", " ", t)


def main():
    lines = []
    for name, (fn, kws) in PAPERS.items():
        r = PdfReader(os.path.join(BASE, fn))
        txt = clean("\n".join((p.extract_text() or "") for p in r.pages[:8]))
        lines.append(f"\n{'='*30} {name} ({len(r.pages)} pp) {'='*30}")
        for kw in kws:
            found = False
            for m in re.finditer(re.escape(kw), txt):
                s = max(0, m.start() - 90)
                e = min(len(txt), m.start() + 110)
                frag = txt[s:e].replace("\n", " ")
                lines.append(f"  [{kw}] ...{frag}...")
                found = True
                break
            if not found:
                lines.append(f"  [{kw}] (not found in first 8 pages)")
    report = "\n".join(lines)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
