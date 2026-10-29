"""Validate the ZST classifier on the real, labelled Gard et al. (2019) granitoid
benchmark (built by scripts/download_gard2019.py).

Three checks:
  1. Physics: do the ZST calibrations reproduce the literature T_Zr ordering on
     real data (A-type hottest, I-type intermediate, S-type coolest)?
  2. Classification: terrane-grouped spatial CV macro-F1, per-class recall, and
     confusion matrix on real labels.
  3. Ablation: full physics-informed feature set vs a raw-oxides-only baseline,
     quantifying the value added by the thermometric + process-flag features.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zst_classifier.qaqc import apply_qaqc
from zst_classifier.features import build_feature_table
from zst_classifier.calibrations import compute_all_tzr
from zst_classifier.indices import compute_indices
from zst_classifier.model import spatial_cross_validate

DATA = ROOT / "data" / "processed" / "gard2019_granites_labeled.csv"
SUBSAMPLE = 45_000     # stratified cap to keep CV tractable
RANDOM_STATE = 42


def load_and_qaqc() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    print(f"Loaded {len(df):,} labelled rows.")
    qc = apply_qaqc(df)
    passed = qc[qc["qc_pass"]].reset_index(drop=True)
    print(f"QA/QC pass (SiO2 55-78, totals 98.5-101.5, LOI, Zr>0): {len(passed):,}")
    print("  fail breakdown:")
    for col in ["qc_flag_sio2", "qc_flag_total", "qc_flag_loi", "qc_flag_zr"]:
        print(f"    {col} pass rate: {qc[col].mean():.1%}")
    print("Class balance after QA/QC:")
    print(passed["true_label"].value_counts().to_string())
    return passed


def stratified_subsample(df: pd.DataFrame, n: int) -> pd.DataFrame:
    if len(df) <= n:
        return df
    frac = n / len(df)
    out = (
        df.groupby("true_label", group_keys=False)
        .sample(frac=frac, random_state=RANDOM_STATE)
        .reset_index(drop=True)
    )
    print(f"\nStratified subsample -> {len(out):,} rows for CV.")
    return out


def physics_check(df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("1) PHYSICS CHECK — T_Zr distribution by true class (real data)")
    print("=" * 70)
    idx = compute_indices(df)
    tzr = compute_all_tzr(pd.to_numeric(df["Zr"], errors="coerce"), idx)
    t = tzr["TZr_best"]
    tbl = pd.DataFrame({"label": df["true_label"].values, "TZr": t.values})
    summary = tbl.groupby("label")["TZr"].describe(percentiles=[0.25, 0.5, 0.75])
    print(summary[["count", "mean", "25%", "50%", "75%"]].round(0).to_string())
    med = tbl.groupby("label")["TZr"].median()
    print("\nLiterature expectation: median T_Zr  A > I > S")
    print(f"  observed medians: A={med.get('A', np.nan):.0f}  "
          f"I={med.get('I', np.nan):.0f}  S={med.get('S', np.nan):.0f} degC")
    ok = med.get("A", -1) > med.get("I", -1) > med.get("S", -1)
    print(f"  ordering A>I>S holds: {ok}")


def _feature_matrix(feats: pd.DataFrame) -> pd.DataFrame:
    drop = {"true_label", "label_rule", "label_weight", "terrane", "suite",
            "rock_name", "latitude", "longitude"}
    return feats[[c for c in feats.columns if c not in drop]]


def classification_check(df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("2) CLASSIFICATION — terrane-grouped spatial cross-validation")
    print("=" * 70)
    feats = build_feature_table(df, monte_carlo=False)
    feats["terrane"] = df["terrane"].values
    X = _feature_matrix(feats)
    y = df["true_label"].astype(str)
    groups = df["terrane"]
    weights = pd.Series(1.0, index=df.index)
    cv = spatial_cross_validate(X, y, groups=groups, sample_weight=weights,
                                n_splits=5, random_state=RANDOM_STATE)
    print(f"Groups (terranes): {groups.nunique():,}")
    print(f"Macro-F1 (mean over folds): {cv.macro_f1:.3f}")
    print(f"Per-fold macro-F1: {[round(v, 3) for v in cv.per_fold_f1]}")
    print("\nPooled out-of-fold classification report:")
    print(cv.report)
    print(f"Confusion matrix (rows=true, cols=pred), classes={cv.classes}:")
    print(cv.confusion)
    return feats, X, y, groups


def ablation_check(df: pd.DataFrame, feats: pd.DataFrame, y, groups) -> None:
    print("\n" + "=" * 70)
    print("3) ABLATION — physics-informed features vs raw-oxides-only baseline")
    print("=" * 70)
    weights = pd.Series(1.0, index=df.index)

    full_X = _feature_matrix(feats)
    cv_full = spatial_cross_validate(full_X, y, groups=groups,
                                     sample_weight=weights, n_splits=5,
                                     random_state=RANDOM_STATE)

    raw_cols = ["SiO2", "TiO2", "Al2O3", "Fe2O3", "FeO", "MnO", "MgO", "CaO",
                "Na2O", "K2O", "P2O5", "Zr", "Nb", "Ce", "Y", "Ga", "Th", "U",
                "Yb", "Ta", "Hf", "La"]
    raw_X = df[[c for c in raw_cols if c in df.columns]].apply(pd.to_numeric, errors="coerce")
    cv_raw = spatial_cross_validate(raw_X, y, groups=groups,
                                    sample_weight=weights, n_splits=5,
                                    random_state=RANDOM_STATE)

    print(f"Raw-oxides-only baseline  macro-F1: {cv_raw.macro_f1:.3f}")
    print(f"Full physics-informed set macro-F1: {cv_full.macro_f1:.3f}")
    print(f"Delta (value added by physics features): "
          f"{cv_full.macro_f1 - cv_raw.macro_f1:+.3f}")


def main() -> None:
    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 40)
    df = load_and_qaqc()
    physics_check(df)
    sub = stratified_subsample(df, SUBSAMPLE)
    feats, X, y, groups = classification_check(sub)
    ablation_check(sub, feats, y, groups)
    print("\nDone.")


if __name__ == "__main__":
    main()
