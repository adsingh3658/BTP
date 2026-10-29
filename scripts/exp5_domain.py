"""Exp 5: Domain-invariance (secular) test. The Zhong I/S/TTG zircon data has a
strong age structure (TTG = Archean). Train on Phanerozoic+Proterozoic,
test on Archean (and vice versa) to measure how badly a plain model transfers
across the secular domain — the problem a DANN is designed to solve.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.metrics import f1_score

from zst_classifier.model import train_model
from zst_classifier.zircon_features import ree_shape_features

PROC = ROOT / "data" / "processed"
RANDOM_STATE = 42


def main() -> None:
    pd.set_option("display.width", 140)
    d = pd.read_csv(PROC / "zhong_zircon_labeled.csv")
    d["era"] = pd.cut(d["age_Ma"], [0, 541, 2500, 4600],
                      labels=["Phan", "Prot", "Arch"])
    d = d[d["era"].notna()].reset_index(drop=True)
    X = ree_shape_features(d)
    y = d["true_label"].astype(str)

    # Train on Phanerozoic+Proterozoic, test on Archean (the hard transfer).
    for train_era, test_era in [(["Phan", "Prot"], "Arch"),
                                 (["Phan"], "Prot")]:
        tr = d["era"].isin(train_era).values
        te = d["era"] == test_era
        if tr.sum() == 0 or te.sum() == 0:
            continue
        model = train_model(X[tr], y[tr], oversample=True)
        pred = model.predict(X[te]).to_numpy()
        f1 = f1_score(y[te], pred, average="macro", labels=["I", "S", "TTG"])
        print(f"Train {train_era} -> Test {test_era}: N_test={te.sum()}, "
              f"macro-F1={f1:.3f}")
        print(f"  test label mix: {y[te].value_counts().to_dict()}")
    print("\nA low cross-era F1 quantifies the secular domain shift a DANN targets.")


if __name__ == "__main__":
    main()
