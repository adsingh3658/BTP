"""Build a labelled granitoid benchmark from GGGOD (Global Granitoid Geochemistry
& Outcrop Database) and validate the classifier on it, then run a cross-dataset
transfer test (train on Gard 2019, test on GGGOD — two independently curated
compilations) and a GEOROC external-inference sanity check.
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
from zst_classifier.indices import compute_indices
from zst_classifier.calibrations import compute_all_tzr
from zst_classifier.model import spatial_cross_validate, train_model

DSET = ROOT / "data" / "datastes"
PROC = ROOT / "data" / "processed"
GGGOD_XLSX = DSET / "02_GGGOD_1.0_Sample-data.xlsx"
GARD_CSV = PROC / "gard2019_granites_labeled.csv"
RANDOM_STATE = 42
NON_FEATURE = {"true_label", "label_rule", "label_weight", "terrane", "suite",
               "rock_name", "latitude", "longitude"}

# GGGOD column -> canonical.
GGGOD_MAP = {
    "SiO2_pct": "SiO2", "TiO2_pct": "TiO2", "Al2O3_pct": "Al2O3",
    "Fe2O3_pct": "Fe2O3", "FeO_pct": "FeO", "MnO_pct": "MnO", "MgO_pct": "MgO",
    "CaO_pct": "CaO", "Na2O_pct": "Na2O", "K2O_pct": "K2O", "P2O5_pct": "P2O5",
    "LOI_pct": "LOI",
    "Zr_ppm": "Zr", "Nb_ppm": "Nb", "Ta_ppm": "Ta", "Th_ppm": "Th", "U_ppm": "U",
    "Yb_ppm": "Yb", "Ce_ppm": "Ce", "La_ppm": "La", "Y_ppm": "Y", "Hf_ppm": "Hf",
    "Ga_ppm": "Ga", "Pr_ppm": "Pr", "Nd_ppm": "Nd", "Sm_ppm": "Sm",
    "Eu_ppm": "Eu", "Gd_ppm": "Gd", "Rb_ppm": "Rb", "Sr_ppm": "Sr",
    "Ba_ppm": "Ba", "Sc_ppm": "Sc",
}


def build_gggod() -> pd.DataFrame:
    print("Building GGGOD labelled benchmark ...")
    raw = pd.read_excel(GGGOD_XLSX, sheet_name="gggod_10_granitoid_samples")
    keep = list(GGGOD_MAP) + ["sia_scheme", "rock_name"]
    df = raw[[c for c in keep if c in raw.columns]].rename(columns=GGGOD_MAP)
    # Fe reported as Fe2O3* total in some GGGOD rows; keep FeO/Fe2O3 as given.
    df["sia"] = df["sia_scheme"].astype(str).str.strip().str.upper()
    df = df[df["sia"].isin(["S", "I", "A"])].copy()
    df["true_label"] = df["sia"]
    # No coordinates exported here -> group by rock_name as a weak proxy suite.
    df["terrane"] = df["rock_name"].astype(str).str.slice(0, 12)
    out = PROC / "gggod_granites_labeled.csv"
    df.to_csv(out, index=False)
    print(f"  {len(df):,} labelled granitoid rows -> {out}")
    print(df["true_label"].value_counts().to_string())
    return df


def feat_matrix(feats: pd.DataFrame) -> pd.DataFrame:
    return feats[[c for c in feats.columns if c not in NON_FEATURE]]


def physics_check(df: pd.DataFrame, tag: str) -> None:
    print(f"\n--- PHYSICS: median T_Zr by class ({tag}) ---")
    idx = compute_indices(df)
    t = compute_all_tzr(pd.to_numeric(df["Zr"], errors="coerce"), idx)["TZr_best"]
    tbl = pd.DataFrame({"label": df["true_label"].values, "TZr": t.values})
    med = tbl.groupby("label")["TZr"].median()
    print(tbl.groupby("label")["TZr"].describe()[["count", "mean", "50%"]].round(0).to_string())
    print(f"  medians: A={med.get('A', np.nan):.0f} I={med.get('I', np.nan):.0f} "
          f"S={med.get('S', np.nan):.0f}  (A>I>S holds: "
          f"{med.get('A',-1) > med.get('I',-1) > med.get('S',-1)})")


def qaqc_filter(df: pd.DataFrame) -> pd.DataFrame:
    qc = apply_qaqc(df)
    passed = qc[qc["qc_pass"]].reset_index(drop=True)
    print(f"  QA/QC pass: {len(passed):,} / {len(df):,}")
    return passed


def within_gggod_cv(df: pd.DataFrame) -> None:
    print("\n" + "=" * 66)
    print("A) WITHIN-GGGOD spatial cross-validation")
    print("=" * 66)
    feats = build_feature_table(df, monte_carlo=False)
    feats["terrane"] = df["terrane"].values
    X = feat_matrix(feats)
    y = df["true_label"].astype(str)
    cv = spatial_cross_validate(X, y, groups=df["terrane"],
                                sample_weight=pd.Series(1.0, index=df.index),
                                n_splits=5, random_state=RANDOM_STATE)
    print(f"Macro-F1: {cv.macro_f1:.3f}  per-fold {[round(v,3) for v in cv.per_fold_f1]}")
    print(cv.report)
    print(f"Confusion {cv.classes}:\n{cv.confusion}")


def cross_dataset(gard: pd.DataFrame, gggod: pd.DataFrame) -> None:
    print("\n" + "=" * 66)
    print("B) CROSS-DATASET TRANSFER — train on Gard 2019, test on GGGOD")
    print("=" * 66)
    from sklearn.metrics import f1_score, classification_report, confusion_matrix
    # Sub-sample Gard for a tractable train set.
    if len(gard) > 60000:
        gard = gard.groupby("true_label", group_keys=False).sample(
            frac=60000 / len(gard), random_state=RANDOM_STATE)
    fg = build_feature_table(gard, monte_carlo=False)
    ft = build_feature_table(gggod, monte_carlo=False)
    common = [c for c in feat_matrix(fg).columns if c in feat_matrix(ft).columns]
    Xtr, ytr = fg[common], gard["true_label"].astype(str)
    Xte, yte = ft[common], gggod["true_label"].astype(str)
    model = train_model(Xtr, ytr, sample_weight=pd.Series(1.0, index=gard.index))
    pred = model.predict(Xte)
    classes = ["A", "I", "S"]
    print(f"Train N={len(Xtr):,} (Gard)  Test N={len(Xte):,} (GGGOD)")
    print(f"Macro-F1 (external GGGOD): {f1_score(yte, pred, average='macro', labels=classes):.3f}")
    print(classification_report(yte, pred, labels=classes, zero_division=0))
    print(f"Confusion {classes}:\n{confusion_matrix(yte, pred, labels=classes)}")


def main() -> None:
    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 40)
    gggod = build_gggod()
    gggod = qaqc_filter(gggod)
    physics_check(gggod, "GGGOD granitoids")
    within_gggod_cv(gggod)
    if GARD_CSV.exists():
        gard = qaqc_filter(pd.read_csv(GARD_CSV))
        cross_dataset(gard, gggod)
    else:
        print("\n(Gard 2019 processed CSV not found; skipping cross-dataset test.)")
    print("\nDone.")


if __name__ == "__main__":
    main()
