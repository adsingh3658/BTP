"""Definitive validation on the Zhou (2026) labelled zircon set: 4,058 zircons
from I/S/A1/A2-type granitoids across 62 studies, with Ti on ~75 % of grains.

This finally enables what no previous dataset allowed:
  (1) STUDY-GROUPED CV with every class present in all folds (14-20 studies/class),
  (2) the definitive Ti-in-zircon ablation on complete-Ti grains with grouped CV,
  (3) real A1/A2 labels (not Y/Nb-derived) for 4-class and merged-A 3-class tasks.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zst_classifier.model import spatial_cross_validate
from zst_classifier.calibrations import ti_in_zircon_temperature

PROC = ROOT / "data" / "processed"
RANDOM_STATE = 42
REE = ["La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"]


def features(d: pd.DataFrame, with_ti: bool) -> pd.DataFrame:
    f = pd.DataFrame(index=d.index)
    for c in REE + ["Th", "U", "Nb", "Ta", "Hf", "Y"]:
        v = pd.to_numeric(d[c], errors="coerce")
        f[f"log_{c}"] = np.log10(v.clip(lower=1e-4))
    th = pd.to_numeric(d["Th"], errors="coerce")
    u = pd.to_numeric(d["U"], errors="coerce")
    yb = pd.to_numeric(d["Yb"], errors="coerce")
    gd = pd.to_numeric(d["Gd"], errors="coerce")
    sm = pd.to_numeric(d["Sm"], errors="coerce")
    eu = pd.to_numeric(d["Eu"], errors="coerce")
    la = pd.to_numeric(d["La"], errors="coerce")
    ce = pd.to_numeric(d["Ce"], errors="coerce")
    pr = pd.to_numeric(d["Pr"], errors="coerce")
    f["Th_U"] = th / u
    f["U_Yb"] = u / yb
    f["Yb_Gd"] = yb / gd
    with np.errstate(invalid="ignore"):
        f["Eu_EuStar"] = eu / np.sqrt(sm * gd)
        f["Ce_CeStar"] = ce / np.sqrt(la * pr)
    if with_ti:
        ti = pd.to_numeric(d["Ti"], errors="coerce")
        f["TiT_C"] = ti_in_zircon_temperature(ti.to_numpy(), a_sio2=1.0, a_tio2=0.7)
    return f.replace([np.inf, -np.inf], np.nan)


def run(d, y, tag, with_ti):
    X = features(d, with_ti).reset_index(drop=True)
    g = d["Reference"].astype(str).reset_index(drop=True)
    cv = spatial_cross_validate(X, y.reset_index(drop=True), groups=g,
                                sample_weight=pd.Series(1.0, index=X.index),
                                n_splits=5, random_state=RANDOM_STATE,
                                oversample=True)
    print(f"  {tag:<28} macro-F1={cv.macro_f1:.3f}")
    return cv


def main() -> None:
    pd.set_option("display.width", 140)
    d = pd.read_csv(PROC / "zhou2026_zircon_isa12.csv")
    d = d[d["inherit"] == 0].reset_index(drop=True)  # drop inherited cores
    print(f"Zhou 2026 labelled zircons (autocrystic): {len(d):,}, "
          f"{d['Reference'].nunique()} studies")
    print(d["Genetic type"].value_counts().to_string())

    # --- 3-class I/S/A (A1+A2 merged), all grains ---
    y3 = d["Genetic type"].str[0].replace({"A": "A", "I": "I", "S": "S"})
    print("\n3-class I/S/A (study-grouped CV, all grains):")
    run(d, y3, "REE+ratios (no Ti)", with_ti=False)

    # --- Complete-Ti subset: the definitive Ti ablation under grouped CV ---
    ti_ok = pd.to_numeric(d["Ti"], errors="coerce").notna()
    dt = d[ti_ok].reset_index(drop=True)
    yt3 = dt["Genetic type"].str[0]
    print(f"\nComplete-Ti subset (N={len(dt):,}): definitive Ti ablation, grouped CV:")
    cv_no = run(dt, yt3, "REE+ratios (no Ti)", with_ti=False)
    cv_ti = run(dt, yt3, "+ Ti-in-zircon T", with_ti=True)
    print(f"  >> Ti-in-zircon contribution: {cv_ti.macro_f1 - cv_no.macro_f1:+.3f}")

    # --- 4-class with real A1/A2 labels ---
    y4 = dt["Genetic type"]
    print(f"\n4-class I/S/A1/A2 (real Eby labels), complete-Ti, grouped CV:")
    cv4_no = run(dt, y4, "REE+ratios (no Ti)", with_ti=False)
    cv4_ti = run(dt, y4, "+ Ti-in-zircon T", with_ti=True)
    print(f"  >> Ti contribution (4-class): {cv4_ti.macro_f1 - cv4_no.macro_f1:+.3f}")
    print("\nPer-class report (+Ti, 4-class):")
    print(cv4_ti.report)


if __name__ == "__main__":
    main()
