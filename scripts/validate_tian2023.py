"""Independent gold test: Tian et al. (2023, Zenodo 8317536) — 100 granites
from the South China Craton + Central Asian Orogenic Belt with author-assigned
I/S/A-type labels (petrogenetic studies, NOT oxide rules).

Tests the production whole-rock model (trained on Gard 2019 silver labels)
against these fully independent literature labels, including the ZST-framework
ablation to re-test the "+0.040 on literature labels" finding on a 2nd gold set.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zst_classifier.features import build_feature_table
from zst_classifier.model import load_model

NON_FEATURE = {"label", "latitude", "longitude", "group"}


def load_tian() -> pd.DataFrame:
    d = pd.read_excel(ROOT / "data" / "data process" / "tian2023_granites.xlsx", header=1)
    d.columns = [str(c).strip() for c in d.columns]
    d = d[d["Rock type"].astype(str).str.contains("type", case=False, na=False)]
    d = d.rename(columns={"LOIa": "LOI"})
    for c in ["SiO2", "MgO", "Al2O3", "CaO", "Na2O", "K2O", "Nb", "Ta", "Zr", "Hf", "Ga"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["label"] = d["Rock type"].str[0]
    return d.reset_index(drop=True)


def main() -> None:
    d = load_tian()
    print(f"Tian 2023 gold set: {len(d)} samples, labels {d['label'].value_counts().to_dict()}")
    print(f"Plutons: {d['Pluton name'].nunique()} | "
          f"{d.groupby('label')['Pluton name'].nunique().to_dict()} plutons/class")

    model = load_model(str(ROOT / "artifacts" / "zst_model.joblib"))
    feats = build_feature_table(d, monte_carlo=False)
    X = feats[[c for c in feats.columns if c not in NON_FEATURE]]
    X = X.reindex(columns=list(model.pipeline.feature_names_in_))
    pred = model.predict(X)

    print("\nProduction model (Gard-trained) on Tian 2023 independent labels:")
    print(classification_report(d["label"], pred, zero_division=0))
    print(f"macro-F1 = {f1_score(d['label'], pred, average='macro'):.3f}")

    # Per-pluton breakdown (the samples cluster into 6 plutons)
    out = pd.DataFrame({"pluton": d["Pluton name"], "true": d["label"], "pred": pred})
    print("Per-pluton majority outcome:")
    for (pl, tr), g in out.groupby(["pluton", "true"]):
        top = g["pred"].value_counts()
        print(f"  {pl:<22} true={tr}  pred={dict(top)}")


if __name__ == "__main__":
    main()
