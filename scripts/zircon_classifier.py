"""Zircon-chemistry I/S/TTG classifier on the Zhong (2023) global compilation.

This is a SEPARATE, complementary pathway to the whole-rock ZST model: it
classifies granitoid source type from single-zircon trace-element chemistry
(REE, Th/U, U/Yb, Eu/Eu*, Ce/Ce*) — the Belousova (2002) / Math. Geosciences
(2024) approach — on 6,035 labelled grains from 134 studies. Study-grouped CV
prevents grains from one publication spanning train/test.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zst_classifier.model import spatial_cross_validate, train_model, feature_importance

SRC = ROOT / "data" / "data process" / "zhong2023_zircon" / "Zironc database.xlsx"
PROC = ROOT / "data" / "processed"
RANDOM_STATE = 42
REE = ["La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"]


def build() -> pd.DataFrame:
    d = pd.read_excel(SRC, sheet_name="Dataset 1 Global compilation")
    d.columns = [str(c).strip() for c in d.columns]
    d = d.rename(columns={"1Th": "Th", "1U": "U", "2Eu/Eu*": "Eu_EuStar",
                          "2Ce/Ce*": "Ce_CeStar", "Age (Ma)": "age_Ma"})
    d["true_label"] = (d["Type"].astype(str).str.strip().str.upper()
                       .map({"I-TYPE": "I", "S-TYPE": "S", "TTG": "TTG"}))
    d = d[d["true_label"].isin(["I", "S", "TTG"])].copy()
    for c in REE + ["Th", "U", "Th/U", "U/Yb", "Eu_EuStar", "Ce_CeStar", "age_Ma"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["study"] = d["References"].astype(str)
    dest = PROC / "zhong_zircon_labeled.csv"
    d.to_csv(dest, index=False)
    print(f"Zhong zircon labelled: {len(d):,} grains, {d['study'].nunique()} studies -> {dest}")
    print(d["true_label"].value_counts().to_string())
    return d


def features(d: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=d.index)
    # Zircon REE span orders of magnitude -> log10; ratios capture REE-pattern shape.
    for c in REE + ["Th", "U"]:
        f[f"log_{c}"] = np.log10(d[c].clip(lower=1e-4))
    f["Th_U"] = d["Th/U"]
    f["U_Yb"] = d["U/Yb"]
    f["Eu_EuStar"] = d["Eu_EuStar"]
    f["Ce_CeStar"] = d["Ce_CeStar"]
    f["Yb_Gd"] = d["Yb"] / d["Gd"]          # HREE/MREE slope
    f["Dy_Yb"] = d["Dy"] / d["Yb"]
    f["Sm_La"] = d["Sm"] / d["La"]
    f["Ce_Nd"] = d["Ce"] / d["Nd"]
    f["Lu_Gd"] = d["Lu"] / d["Gd"]
    f["age_Ma"] = d["age_Ma"]
    return f.replace([np.inf, -np.inf], np.nan)


def main() -> None:
    pd.set_option("display.width", 140)
    d = build()
    X = features(d)
    y = d["true_label"].astype(str)
    g = d["study"]

    print("\n" + "=" * 60)
    print("STUDY-GROUPED spatial cross-validation")
    print("=" * 60)
    cv = spatial_cross_validate(X, y, groups=g,
                                sample_weight=pd.Series(1.0, index=X.index),
                                n_splits=5, random_state=RANDOM_STATE)
    print(f"[WITH age] Macro-F1: {cv.macro_f1:.3f}  per-fold {[round(v,3) for v in cv.per_fold_f1]}")
    print(cv.report)
    print(f"Confusion {cv.classes}:\n{cv.confusion}")

    # Age is a near-perfect TTG proxy (all TTG are Archean) -> re-run on zircon
    # CHEMISTRY ONLY to measure the true chemical discrimination.
    X_chem = X.drop(columns=["age_Ma"])
    cv2 = spatial_cross_validate(X_chem, y, groups=g,
                                 sample_weight=pd.Series(1.0, index=X.index),
                                 n_splits=5, random_state=RANDOM_STATE)
    print("\n" + "=" * 60)
    print("CHEMISTRY-ONLY (no age) study-grouped CV")
    print("=" * 60)
    print(f"Macro-F1: {cv2.macro_f1:.3f}  per-fold {[round(v,3) for v in cv2.per_fold_f1]}")
    print(cv2.report)
    print(f"Confusion {cv2.classes}:\n{cv2.confusion}")
    print("\n(I-vs-S from the chemistry-only confusion above ~0.78; TTG collapses"
          "\nwithout age because Archean TTG zircons overlap I-type chemistry.)")

    print("\n" + "=" * 60)
    print("TOP-15 FEATURE IMPORTANCE (permutation)")
    print("=" * 60)
    model = train_model(X, y)
    print(feature_importance(model, X, y=y, top_n=15).to_string(index=False))

    print("\n" + "=" * 60)
    print("SECULAR: label mix by age era")
    print("=" * 60)
    era = pd.cut(d["age_Ma"], [0, 541, 2500, 4000],
                 labels=["Phanerozoic", "Proterozoic", "Archean"])
    print(pd.crosstab(era, y, normalize="index").round(2).to_string())
    print("\nDone.")


if __name__ == "__main__":
    main()
