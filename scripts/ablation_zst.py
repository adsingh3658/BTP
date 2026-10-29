"""Quantify how much the Zircon Saturation Thermometry (ZST) features actually
contribute to classification, on the real GGGOD granitoid set.

  (1) Feature-importance ranking (permutation) of the full model.
  (2) Ablation across four feature sets:
        - full                 (all physics-informed features)
        - no-ZST               (full minus the thermometry-derived features)
        - ZST-only             (only the thermometry-derived features)
        - raw-oxides baseline  (major oxides + raw traces, no engineering)
      The (full - no-ZST) gap is the ZST contribution.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zst_classifier.qaqc import apply_qaqc
from zst_classifier.features import build_feature_table
from zst_classifier.model import spatial_cross_validate, train_model, feature_importance

PROC = ROOT / "data" / "processed"
GGGOD = PROC / "gggod_granites_labeled.csv"
RANDOM_STATE = 42

# Thermometry-derived (ZST) features — the outputs of the saturation model, not
# the compositional indices that feed it (those stay as 'composition').
ZST_FEATURES = {
    "TZr_watson_harrison", "TZr_boehnke", "TZr_gervasoni", "TZr_crisp",
    "TZr_ti_crisp_divergence", "TZr_best", "calibration", "ZSI",
    "inheritance_risk", "TZr_mc_mean", "TZr_mc_std", "TZr_ti_in_zircon",
}
# The ZST *framework*: the thermometry outputs PLUS the melt-composition
# parameters that were invented for / used by the saturation calibrations
# (M = Watson-Harrison, optical basicity = Crisp, G = Gervasoni).
ZST_FRAMEWORK = ZST_FEATURES | {"M", "optical_basicity", "G"}
NON_FEATURE = {"true_label", "terrane", "suite", "rock_name", "latitude",
               "longitude", "province"}
RAW_OXIDES = ["SiO2", "TiO2", "Al2O3", "Fe2O3", "FeO", "MnO", "MgO", "CaO",
              "Na2O", "K2O", "P2O5", "Zr", "Nb", "Ce", "Y", "Ga", "Th", "U",
              "Yb", "Hf", "La", "Rb", "Sr", "Ba"]


def _cv(X, y, g):
    return spatial_cross_validate(
        X, y, groups=g, sample_weight=pd.Series(1.0, index=X.index),
        n_splits=5, random_state=RANDOM_STATE,
    ).macro_f1


def main() -> None:
    pd.set_option("display.width", 140)
    df = apply_qaqc(pd.read_csv(GGGOD))
    df = df[df["qc_pass"]].reset_index(drop=True)
    y = df["true_label"].astype(str)
    g = df["terrane"]
    feats = build_feature_table(df, monte_carlo=False)
    feats["terrane"] = df["terrane"].values
    full = feats[[c for c in feats.columns if c not in NON_FEATURE]]

    zst_cols = [c for c in full.columns if c in ZST_FEATURES]
    no_zst = full[[c for c in full.columns if c not in ZST_FEATURES]]
    zst_only = full[zst_cols]
    raw = df[[c for c in RAW_OXIDES if c in df.columns]].apply(pd.to_numeric, errors="coerce")

    print(f"GGGOD QA/QC-passed: {len(df):,}   ZST features ({len(zst_cols)}): {zst_cols}\n")
    print("=" * 60)
    print("ABLATION — terrane-grouped spatial CV macro-F1")
    print("=" * 60)
    f_full = _cv(full, y, g)
    f_nozst = _cv(no_zst, y, g)
    f_zst = _cv(zst_only, y, g)
    f_raw = _cv(raw, y, g)
    print(f"  full (all physics)         : {f_full:.3f}")
    print(f"  no-ZST (physics minus ZST) : {f_nozst:.3f}")
    print(f"  ZST-only                   : {f_zst:.3f}")
    print(f"  raw-oxides baseline        : {f_raw:.3f}")
    print(f"\n  >> ZST contribution (full - no-ZST): {f_full - f_nozst:+.3f}")
    print(f"  >> total physics gain (full - raw) : {f_full - f_raw:+.3f}")

    # Fair ablation: treat the ZST *framework* (outputs + its melt parameters
    # M, optical basicity, G) as one block.
    fw_cols = [c for c in full.columns if c in ZST_FRAMEWORK]
    no_fw = full[[c for c in full.columns if c not in ZST_FRAMEWORK]]
    fw_only = full[fw_cols]
    print("\n" + "=" * 60)
    print("FAIR ABLATION — ZST framework = thermometry + M/optical-basicity/G")
    print("=" * 60)
    f_nofw = _cv(no_fw, y, g)
    f_fw = _cv(fw_only, y, g)
    print(f"  no-ZST-framework           : {f_nofw:.3f}")
    print(f"  ZST-framework-only         : {f_fw:.3f}")
    print(f"\n  >> ZST-FRAMEWORK contribution (full - no-framework): {f_full - f_nofw:+.3f}")
    print(f"  >> ZST-framework alone vs raw oxides              : {f_fw - f_raw:+.3f}")

    print("\n" + "=" * 60)
    print("TOP-15 FEATURE IMPORTANCE (permutation, f1_macro) — ZST marked *")
    print("=" * 60)
    model = train_model(full, y)
    imp = feature_importance(model, full, y=y, top_n=15)
    imp["ZST"] = imp["feature"].map(lambda c: "*" if c in ZST_FEATURES else "")
    print(imp.to_string(index=False))


if __name__ == "__main__":
    main()
