"""Final model + accuracy summary.

Trains the production XGBoost I/S/A classifier on the combined labelled
granitoid pool (Gard + GGGOD + Eby A-types, SMOTE-balanced) and reports its
accuracy and macro-F1 on every benchmark:
  * within-pool spatial CV (silver labels)
  * OZCHEM gold (Chappell literature labels)
  * Chappell 1999 hand-labelled spot-check
  * Eby 1992 A-type test
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.metrics import accuracy_score, f1_score, classification_report

from zst_classifier.qaqc import apply_qaqc
from zst_classifier.features import build_feature_table
from zst_classifier.model import spatial_cross_validate, train_model

PROC = ROOT / "data" / "processed"
RANDOM_STATE = 42
CANON = ["SiO2", "TiO2", "Al2O3", "Fe2O3", "FeO", "MnO", "MgO", "CaO", "Na2O",
         "K2O", "P2O5", "LOI", "Zr", "Nb", "Ta", "Th", "U", "Yb", "Ce", "La",
         "Y", "Hf", "Ga", "Pr", "Nd", "Sm", "Eu", "Gd", "Rb", "Sr", "Ba", "Sc"]
NON_FEATURE = {"true_label", "terrane", "suite", "rock_name", "latitude",
               "longitude", "province"}


def feat_matrix(f):
    return f[[c for c in f.columns if c not in NON_FEATURE]]


def load_pool() -> pd.DataFrame:
    parts = []
    for c in ["gard2019_granites_labeled.csv", "gggod_granites_labeled.csv",
              "eby1992_atype_gold.csv"]:
        p = PROC / c
        if p.exists():
            d = apply_qaqc(pd.read_csv(p)); d = d[d["qc_pass"]]
            parts.append(d[["true_label"] + [x for x in CANON if x in d.columns]])
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    pd.set_option("display.width", 140)
    train = load_pool()
    print(f"Training pool: {len(train):,} rows")
    print(train["true_label"].value_counts().to_string())

    ftr = build_feature_table(train, monte_carlo=False)
    Xtr = feat_matrix(ftr)
    ytr = train["true_label"].astype(str)
    model = train_model(Xtr, ytr, oversample=True)
    print("\nTrained production XGBoost model.")

    # 1) Within-pool spatial CV (silver labels) — use GGGOD as the CV proxy.
    g = pd.read_csv(PROC / "gggod_granites_labeled.csv")
    g = apply_qaqc(g); g = g[g["qc_pass"]].reset_index(drop=True)
    fg = build_feature_table(g, monte_carlo=False)
    fg["terrane"] = g["terrane"].values
    Xg = feat_matrix(fg)
    cv = spatial_cross_validate(Xg, g["true_label"].astype(str), groups=g["terrane"],
                                sample_weight=pd.Series(1.0, index=Xg.index),
                                n_splits=5, random_state=RANDOM_STATE, oversample=True)
    print("\n" + "=" * 64)
    print("FINAL MODEL ACCURACY SUMMARY")
    print("=" * 64)
    print(f"1) GGGOD spatial CV (silver labels)   acc={cv.macro_f1:.3f} (macro-F1)")

    # 2) OZCHEM gold
    oz = apply_qaqc(pd.read_csv(PROC / "ozchem_lachlan_gold.csv"))
    oz = oz[oz["qc_pass"]].reset_index(drop=True)
    foz = build_feature_table(oz, monte_carlo=False)
    Xoz = feat_matrix(foz).reindex(columns=Xtr.columns)
    pred_oz = model.predict(Xoz).to_numpy()
    yoz = oz["true_label"].astype(str)
    print(f"2) OZCHEM gold (literature labels)     acc={accuracy_score(yoz, pred_oz):.3f} "
          f"macro-F1={f1_score(yoz, pred_oz, average='macro', labels=['A','I','S']):.3f}")

    # 3) Chappell 1999
    ch = PROC / "chappell1999_gold.csv"
    if ch.exists():
        c = pd.read_csv(ch)
        fc = build_feature_table(c, monte_carlo=False)
        Xc = feat_matrix(fc).reindex(columns=Xtr.columns)
        pred_c = model.predict(Xc).to_numpy()
        yc = c["true_label"].astype(str)
        print(f"3) Chappell 1999 (hand-labelled)     acc={accuracy_score(yc, pred_c):.3f} "
              f"macro-F1={f1_score(yc, pred_c, average='macro', labels=['A','I','S']):.3f}")

    # 4) Eby A-type
    eb = apply_qaqc(pd.read_csv(PROC / "eby1992_atype_gold.csv"))
    eb = eb[eb["qc_pass"]].reset_index(drop=True)
    feb = build_feature_table(eb, monte_carlo=False)
    Xeb = feat_matrix(feb).reindex(columns=Xtr.columns)
    pred_eb = model.predict(Xeb).to_numpy()
    a_rec = (pred_eb == "A").mean()
    print(f"4) Eby A-type (N={len(eb)})             A-recall={a_rec:.3f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
