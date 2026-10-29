"""GEOSCRAPE22 (Martin et al. 2021) — compute Ti-in-zircon T and epsilon-Hf,
and characterise the magmatic-zircon secular + source-type structure. This is the
zircon-scale, bulk-composition-orthogonal data (Ti-in-zircon T, eHf, d18O)
that the whole-rock ZST model lacks.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zst_classifier.calibrations import ti_in_zircon_temperature

SRC = ROOT / "data" / "data process" / "geoscrape22" / "2021-10-FWQ7DT_Martin_data.csv"
PROC = ROOT / "data" / "processed"
# CHUR present-day ratios and 176Lu decay constant for epsilon-Hf(t).
CHUR_HF = 0.282785
CHUR_LU_HF = 0.0336
LAMBDA_LU = 1.867e-11


def main() -> None:
    pd.set_option("display.width", 140)
    d = pd.read_csv(SRC, encoding="latin-1", low_memory=False)
    mag = d[d["mag_det"].astype(str).str.lower().isin(["magmatic", "magmatic "])].copy()
    print(f"GEOSCRAPE22: {len(d):,} analyses, {len(mag):,} magmatic zircons")

    ti = pd.to_numeric(mag["ti_ppm"], errors="coerce")
    mag["TiT_C"] = ti_in_zircon_temperature(ti.to_numpy(), a_sio2=1.0, a_tio2=0.7)
    age = pd.to_numeric(mag["age"], errors="coerce")
    hf = pd.to_numeric(mag["hf176_hf177"], errors="coerce")
    lu_hf = pd.to_numeric(mag["lu176_hf177"], errors="coerce")
    # epsilon-Hf(t): age-correct both the sample and CHUR to crystallisation.
    t_yr = age * 1e6
    with np.errstate(over="ignore", invalid="ignore"):
        decay = np.exp(LAMBDA_LU * t_yr) - 1.0
    hf_t = hf - lu_hf * decay
    chur_t = CHUR_HF - CHUR_LU_HF * decay
    mag["eHf"] = 1e4 * (hf_t - chur_t) / chur_t

    print(f"Magmatic zircons with Ti-in-zircon T: {mag['TiT_C'].notna().sum():,}"
          f"  (median {np.nanmedian(mag['TiT_C']):.0f} C)")
    print(f"  with eHf: {mag['eHf'].notna().sum():,}  (median {np.nanmedian(mag['eHf']):.1f})")

    print("\nSecular Ti-in-zircon T by era (magmatic zircons):")
    era = pd.cut(age, [0, 541, 2500, 4600], labels=["Phanerozoic", "Proterozoic", "Archean"])
    tbl = pd.DataFrame({"era": era, "TiT": mag["TiT_C"], "eHf": mag["eHf"]})
    print(tbl.groupby("era", observed=True)[["TiT", "eHf"]].median().round(1).to_string())

    # Granite-lithology magmatic zircons (closest to our I/S/A problem).
    gran = mag[mag["lithology"].astype(str).str.lower().str.contains("granit", na=False)]
    print(f"\nGranite-lithology magmatic zircons: {len(gran):,}")
    if len(gran):
        print(f"  median Ti-in-zircon T: {np.nanmedian(gran['TiT_C']):.0f} C, "
              f"median eHf: {np.nanmedian(gran['eHf']):.1f}")

    out = mag[["age", "TiT_C", "eHf", "do18m", "lithology", "suite_pluton_name",
               "craton", "orogen", "terrane"]].copy()
    out.columns = ["age_Ma", "TiT_C", "eHf", "d18O", "lithology", "suite",
                   "craton", "orogen", "terrane"]
    dest = PROC / "geoscrape22_magmatic_zircon.csv"
    out.to_csv(dest, index=False)
    print(f"\nSaved magmatic-zircon table -> {dest} ({len(out):,} rows)")
    print("Done.")


if __name__ == "__main__":
    main()
