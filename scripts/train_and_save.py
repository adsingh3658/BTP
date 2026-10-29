"""Train the classifier ONCE on the combined labelled granitoid sets
(Gard 2019 + GGGOD) with A-type oversampling, and persist it to
artifacts/zst_model.joblib for reuse — no per-dataset retraining.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zst_classifier.qaqc import apply_qaqc
from zst_classifier.features import build_feature_table
from zst_classifier.model import train_model, save_model

PROC = ROOT / "data" / "processed"
ART = ROOT / "artifacts"
ART.mkdir(exist_ok=True)
SOURCES = ["gard2019_granites_labeled.csv", "gggod_granites_labeled.csv",
           "eby1992_atype_gold.csv"]
CANON = ["SiO2", "TiO2", "Al2O3", "Fe2O3", "FeO", "MnO", "MgO", "CaO", "Na2O",
         "K2O", "P2O5", "LOI", "Zr", "Nb", "Ta", "Th", "U", "Yb", "Ce", "La",
         "Y", "Hf", "Ga", "Pr", "Nd", "Sm", "Eu", "Gd", "Rb", "Sr", "Ba", "Sc"]
NON_FEATURE = {"true_label", "terrane", "suite", "rock_name", "latitude",
               "longitude", "province"}


def main() -> None:
    parts = []
    for s in SOURCES:
        p = PROC / s
        if not p.exists():
            print(f"  (missing {s}, skipping)")
            continue
        d = apply_qaqc(pd.read_csv(p))
        d = d[d["qc_pass"]]
        parts.append(d[["true_label"] + [c for c in CANON if c in d.columns]])
        print(f"  {s}: {len(d):,} QA/QC-passed")
    train = pd.concat(parts, ignore_index=True)
    print(f"Total training rows: {len(train):,}")
    print(train["true_label"].value_counts().to_string())

    feats = build_feature_table(train, monte_carlo=False)
    X = feats[[c for c in feats.columns if c not in NON_FEATURE]]
    print("Training (SMOTE A-type oversampling) ...")
    model = train_model(X, train["true_label"].astype(str), oversample=True)
    out = ART / "zst_model.joblib"
    save_model(model, str(out))
    print(f"Saved model -> {out}")
    print("Feature columns baked in:", len(X.columns))


if __name__ == "__main__":
    main()
