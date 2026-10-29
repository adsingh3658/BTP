"""Exp 1: Retrain on LITERATURE-GOLD labels (OZCHEM + Chappell 1999 + Eby),
test on the SILVER (sia_scheme) sets (GGGOD). This inverts the usual setup
to attack the label-provenance ceiling: a model trained on true literature
labels should generalise to the geochemical labels better than the reverse.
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
from zst_classifier.model import train_model

PROC = ROOT / "data" / "processed"
RANDOM_STATE = 42
CANON = ["SiO2", "TiO2", "Al2O3", "Fe2O3", "FeO", "MnO", "MgO", "CaO", "Na2O",
         "K2O", "P2O5", "LOI", "Zr", "Nb", "Ta", "Th", "U", "Yb", "Ce", "La",
         "Y", "Hf", "Ga", "Pr", "Nd", "Sm", "Eu", "Gd", "Rb", "Sr", "Ba", "Sc"]
NON_FEATURE = {"true_label", "terrane", "suite", "rock_name", "latitude",
               "longitude", "province"}


def feat_matrix(f):
    return f[[c for c in f.columns if c not in NON_FEATURE]]


def load_gold_train() -> pd.DataFrame:
    parts = []
    for c in ["ozchem_lachlan_gold.csv", "chappell1999_gold.csv",
              "eby1992_atype_gold.csv"]:
        p = PROC / c
        if p.exists():
            d = apply_qaqc(pd.read_csv(p)); d = d[d["qc_pass"]]
            parts.append(d[["true_label"] + [x for x in CANON if x in d.columns]])
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    pd.set_option("display.width", 140)
    train = load_gold_train()
    print(f"GOLD training pool: {len(train):,} rows")
    print(train["true_label"].value_counts().to_string())
    ftr = build_feature_table(train, monte_carlo=False)
    Xtr = feat_matrix(ftr)
    ytr = train["true_label"].astype(str)
    model = train_model(Xtr, ytr, oversample=True)
    print("Trained on gold labels.")

    # Test on silver sets (GGGOD + Gard) — the reverse of the usual setup.
    for name, csv in [("GGGOD", "gggod_granites_labeled.csv"),
                       ("Gard", "gard2019_granites_labeled.csv")]:
        d = apply_qaqc(pd.read_csv(PROC / csv)); d = d[d["qc_pass"]].reset_index(drop=True)
        f = build_feature_table(d, monte_carlo=False)
        X = feat_matrix(f).reindex(columns=Xtr.columns)
        pred = model.predict(X).to_numpy()
        y = d["true_label"].astype(str)
        acc = accuracy_score(y, pred)
        f1 = f1_score(y, pred, average="macro", labels=["A", "I", "S"])
        print(f"\n=== Test on {name} (silver labels) ===")
        print(f"  accuracy={acc:.3f}  macro-F1={f1:.3f}")
        print(classification_report(y, pred, labels=["A", "I", "S"], zero_division=0))


if __name__ == "__main__":
    main()
