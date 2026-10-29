"""A1 vs A2 (Eby 1992) — is the A->I confusion concentrated in A2?

Eby (1992) subdivides A-type granites by the Y/Nb ratio: A1 (Y/Nb < 1.2,
anorogenic/OIB-like, mantle-sourced) vs A2 (Y/Nb > 1.2, post-collisional,
crust-reworked and geochemically closer to I-types). We split the Eby A-type
gold set on that criterion and measure the model's A-recall separately for each,
testing whether the A2 subgroup is the specific source of A->I misclassification.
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
    eby = pd.read_csv(PROC / "eby1992_atype_gold.csv")
    yv = pd.to_numeric(eby["Y"], errors="coerce")
    nb = pd.to_numeric(eby["Nb"], errors="coerce")
    eby["Y_Nb"] = yv / nb
    eby["subtype"] = np.where(eby["Y_Nb"] < 1.2, "A1", "A2")
    eby = apply_qaqc(eby); eby = eby[eby["qc_pass"]].reset_index(drop=True)
    print("Eby A-type split by Eby (1992) Y/Nb=1.2 criterion:")
    print(eby["subtype"].value_counts().to_string())

    # Train on Gard+GGGOD (NO Eby) so the Eby test is clean.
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
    model = train_model(Xtr, train["true_label"].astype(str), oversample=True)

    fte = build_feature_table(eby, monte_carlo=False)
    Xte = feat_matrix(fte).reindex(columns=Xtr.columns)
    pred = model.predict(Xte).to_numpy()
    eby["pred"] = pred

    print("\nA-recall (fraction correctly called A) by subtype:")
    for sub in ["A1", "A2"]:
        m = eby["subtype"] == sub
        if m.sum() == 0:
            continue
        rec = (eby.loc[m, "pred"] == "A").mean()
        mix = eby.loc[m, "pred"].value_counts(normalize=True).round(2).to_dict()
        print(f"  {sub} (N={m.sum():3d}): A-recall={rec:.2f}   predicted mix={mix}")
    overall = (eby["pred"] == "A").mean()
    print(f"\n  Overall Eby A-recall: {overall:.2f}")
    print("\nHypothesis: A2 (Y/Nb>1.2, crust-reworked) is misread as I more than A1.")


if __name__ == "__main__":
    main()
