"""Does ZST contribute on INDEPENDENT (literature) labels? Repeat the ZST-framework
ablation on the OZCHEM gold set (Chappell-lineage labels, not the geochemically
derived sia_scheme), to test whether ZST's redundancy is an artefact of
geochemically-defined labels.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zst_classifier.qaqc import apply_qaqc
from zst_classifier.features import build_feature_table
from zst_classifier.model import spatial_cross_validate

PROC = ROOT / "data" / "processed"
ZST_FRAMEWORK = {
    "TZr_watson_harrison", "TZr_boehnke", "TZr_gervasoni", "TZr_crisp",
    "TZr_ti_crisp_divergence", "TZr_best", "calibration", "ZSI",
    "inheritance_risk", "TZr_ti_in_zircon", "M", "optical_basicity", "G",
}
NON_FEATURE = {"true_label", "terrane", "suite", "rock_name", "latitude",
               "longitude", "province"}


def _cv(X, y, g):
    return spatial_cross_validate(
        X, y, groups=g, sample_weight=pd.Series(1.0, index=X.index),
        n_splits=5, random_state=42, oversample=True).macro_f1


def run(name, csv):
    df = apply_qaqc(pd.read_csv(PROC / csv)); df = df[df["qc_pass"]].reset_index(drop=True)
    feats = build_feature_table(df, monte_carlo=False)
    feats["terrane"] = df["terrane"].values
    full = feats[[c for c in feats.columns if c not in NON_FEATURE]]
    no_fw = full[[c for c in full.columns if c not in ZST_FRAMEWORK]]
    y = df["true_label"].astype(str); g = df["terrane"]
    f_full, f_no = _cv(full, y, g), _cv(no_fw, y, g)
    print(f"\n{name} (N={len(df)}, labels={csv.split('_')[0]}):")
    print(f"  full           : {f_full:.3f}")
    print(f"  no-ZST-framework: {f_no:.3f}")
    print(f"  >> ZST contribution: {f_full - f_no:+.3f}")


def main():
    print("ZST-framework contribution on GEOCHEMICAL vs LITERATURE labels")
    print("=" * 60)
    run("GGGOD (sia_scheme = geochemical labels)", "gggod_granites_labeled.csv")
    run("OZCHEM gold (Chappell literature labels)", "ozchem_lachlan_gold.csv")
    print("\nIf ZST contributes on OZCHEM but not GGGOD -> its value is real but"
          "\nmasked when labels are themselves defined by geochemistry.")


if __name__ == "__main__":
    main()
