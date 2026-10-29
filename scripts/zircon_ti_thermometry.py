"""Compute Ti-in-zircon crystallisation temperatures (Watson, Wark & Thomas
2006) from the Roberts et al. (2024) detrital zircon trace-element database,
and analyse the secular (age) structure of zircon Ti-T and REE — the
zircon-scale, bulk-composition-orthogonal signal the whole-rock ZST model lacks.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zst_classifier.calibrations import ti_in_zircon_temperature

SRC = ROOT / "data" / "data process" / "DZ TE Final.xlsx"
PROC = ROOT / "data" / "processed"


def main() -> None:
    pd.set_option("display.width", 140)
    d = pd.ExcelFile(SRC).parse("Filtered Database v1")
    ti = pd.to_numeric(d["Ti"], errors="coerce")
    age = pd.to_numeric(d["Best Age"], errors="coerce")
    # Ti-in-zircon T (Watson et al. 2006), a_TiO2=0.7 typical for
    # rutile-absent granites; Ti in ppm.
    t = ti_in_zircon_temperature(ti.to_numpy(), a_sio2=1.0, a_tio2=0.7)
    d["TiT_C"] = t
    d["age_Ma"] = age

    print(f"Roberts detrital zircon: {len(d):,} grains, Ti-in-zircon T computed")
    print(f"TiT range: {np.nanmin(t):.0f} - {np.nanmax(t):.0f} C, "
          f"median {np.nanmedian(t):.0f} C")

    print("\nSecular Ti-in-zircon T by era (the deep-time signal):")
    era = pd.cut(age, [0, 541, 2500, 4600], labels=["Phanerozoic", "Proterozoic", "Archean"])
    tbl = pd.DataFrame({"era": era, "TiT": t})
    print(tbl.groupby("era", observed=True)["TiT"].agg(["count", "median", "mean"]).round(0).to_string())

    # Save a compact zircon Ti-T + age + key REE table for downstream use.
    out = pd.DataFrame({
        "age_Ma": age, "TiT_C": t,
        "Eu_EuStar": pd.to_numeric(d["Eu"], errors="coerce") /
                    np.sqrt(pd.to_numeric(d["Sm"], errors="coerce") * pd.to_numeric(d["Gd"], errors="coerce")),
        "U_Yb": pd.to_numeric(d["U"], errors="coerce") / pd.to_numeric(d["Yb"], errors="coerce"),
    })
    dest = PROC / "roberts_zircon_ti.csv"
    out.to_csv(dest, index=False)
    print(f"\nSaved compact zircon Ti-T table -> {dest} ({len(out):,} rows)")
    print("\nDone.")


if __name__ == "__main__":
    main()
