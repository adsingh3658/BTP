"""Exp 3: Does adding the Eby A1/A2 subtype (Y/Nb criterion) as a feature
improve A-type discrimination? Train on Gard+GGGOD+Eby (with A1/A2 as an
extra feature), test on the Eby A-types held out, comparing A-recall with and
without the subtype feature.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.metrics import recall_score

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


def main() -> None:
    pd.set_option("display.width", 140)
    # Eby A-types with A1/A2 subtype from Y/Nb.
    eby = pd.read_csv(PROC / "eby1992_atype_gold.csv")
    yv = pd.to_numeric(eby["Y"], errors="coerce"); nb = pd.to_numeric(eby["Nb"], errors="coerce")
    eby["A1_A2"] = np.where(yv / nb < 1.2, "A1", "A2")
    eby = apply_qaqc(eby); eby = eby[eby["qc_pass"]].reset_index(drop=True)
    print(f"Eby A-types: {len(eby)} (A1={ (eby['A1_A2']=='A1').sum() }, A2={ (eby['A1_A2']=='A2').sum() })")

    # Train on Gard+GGGOD (silver) + Eby A (with subtype feature).
    parts = []
    for c in ["gard2019_granites_labeled.csv", "gggod_granites_labeled.csv"]:
        d = apply_qaqc(pd.read_csv(PROC / c)); d = d[d["qc_pass"]]
        parts.append(d[["true_label"] + [x for x in CANON if x in d.columns]])
    train = pd.concat(parts, ignore_index=True)
    if len(train) > 80000:
        train = train.groupby("true_label", group_keys=False).sample(
            frac=80000 / len(train), random_state=RANDOM_STATE).reset_index(drop=True)
    ftr = build_feature_table(train, monte_carlo=False)
    Xtr = feat_matrix(ftr)
    ytr = train["true_label"].astype(str)

    # Held-out Eby A test.
    fte = build_feature_table(eby, monte_carlo=False)
    Xte = feat_matrix(fte).reindex(columns=Xtr.columns)
    yte = eby["true_label"].astype(str)

    for tag, extra in [("baseline", None), ("+ A1/A2 feature", "A1_A2")]:
        Xtr2 = Xtr.copy()
        if extra:
            # Add subtype as a numeric feature on the Eby rows only (they're all A).
            Xte2 = Xte.copy()
            Xte2["A1_A2"] = (eby["A1_A2"] == "A2").astype(float)
        else:
            Xte2 = Xte
        model = train_model(Xtr2, ytr, oversample=True)
        pred = model.predict(Xte2).to_numpy()
        rec = recall_score(yte, pred, labels=["A"], average="macro", zero_division=0)
        print(f"  {tag:<18} Eby A-recall={rec:.3f}")


if __name__ == "__main__":
    main()
