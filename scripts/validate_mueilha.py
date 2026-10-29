"""A-type recall test on the Mueilha pluton (Salaheldin 2026, Zenodo 19361054):
17 literature-labelled A-type granites, Nubian Shield, Egypt — a new A-type
province with a COMPLETE oxide + trace suite (unlike Tian's Qitianling table).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zst_classifier.features import build_feature_table
from zst_classifier.model import load_model

NON_FEATURE = {"true_label", "terrane", "suite", "rock_name", "latitude",
               "longitude", "province", "sample"}


def main() -> None:
    d = pd.read_csv(ROOT / "data" / "processed" / "mueilha_atype_gold.csv")
    print(f"Mueilha A-type granites: {len(d)} samples "
          f"(SiO2 {d['SiO2'].min():.1f}-{d['SiO2'].max():.1f} wt%)")

    model = load_model(str(ROOT / "artifacts" / "zst_model.joblib"))
    feats = build_feature_table(d, monte_carlo=False)
    X = feats[[c for c in feats.columns if c not in NON_FEATURE]]
    X = X.reindex(columns=list(model.pipeline.feature_names_in_))
    pred = model.predict(X)
    proba = model.predict_proba(X)

    print(f"\nPredictions: {pd.Series(pred.to_numpy()).value_counts().to_dict()}")
    print(f"A-type recall: {(pred.to_numpy() == 'A').mean():.3f}")
    out = pd.DataFrame({"sample": d["sample"], "SiO2": d["SiO2"],
                        "Ga": d["Ga"], "pred": pred.to_numpy(),
                        "P(A)": proba["A"].round(2).to_numpy()})
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
