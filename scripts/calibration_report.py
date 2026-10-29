"""Probability calibration report — are the model's confidences trustworthy?

Collects out-of-fold predicted probabilities under terrane-grouped spatial CV on
GGGOD, then reports the multiclass Brier score, Expected Calibration Error (ECE),
and a reliability table (confidence bin -> mean confidence vs empirical accuracy).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.model_selection import StratifiedGroupKFold

from zst_classifier.qaqc import apply_qaqc
from zst_classifier.features import build_feature_table
from zst_classifier.model import train_model

PROC = ROOT / "data" / "processed"
RANDOM_STATE = 42
NON_FEATURE = {"true_label", "terrane", "suite", "rock_name", "latitude",
               "longitude", "province"}


def main() -> None:
    pd.set_option("display.width", 140)
    df = apply_qaqc(pd.read_csv(PROC / "gggod_granites_labeled.csv"))
    df = df[df["qc_pass"]].reset_index(drop=True)
    feats = build_feature_table(df, monte_carlo=False)
    X = feats[[c for c in feats.columns if c not in NON_FEATURE]].reset_index(drop=True)
    y = df["true_label"].astype(str).to_numpy()
    g = df["terrane"].to_numpy()
    classes = ["A", "I", "S"]

    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    P = np.zeros((len(y), 3))
    for tr, te in skf.split(X, y, g):
        m = train_model(X.iloc[tr], pd.Series(y[tr]))
        proba = m.predict_proba(X.iloc[te])[classes].to_numpy()
        P[te] = proba

    # One-hot truth in class order.
    Y = np.zeros((len(y), 3))
    for i, c in enumerate(classes):
        Y[y == c, i] = 1.0

    brier = np.mean(np.sum((P - Y) ** 2, axis=1))
    conf = P.max(axis=1)
    pred = np.array(classes)[P.argmax(axis=1)]
    correct = (pred == y).astype(float)

    print(f"Multiclass Brier score (lower=better, 0=perfect): {brier:.4f}")
    print("\nReliability table (confidence bin -> mean conf vs accuracy):")
    bins = np.linspace(0.33, 1.0, 8)
    ece = 0.0
    print(f"{'bin':>12}{'n':>7}{'mean_conf':>11}{'accuracy':>10}{'gap':>8}")
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf >= lo) & (conf < hi if hi < 1.0 else conf <= hi)
        if m.sum() == 0:
            continue
        mc, ac = conf[m].mean(), correct[m].mean()
        ece += (m.sum() / len(y)) * abs(mc - ac)
        print(f"{lo:.2f}-{hi:.2f}{m.sum():>7}{mc:>11.3f}{ac:>10.3f}{mc-ac:>8.3f}")
    print(f"\nExpected Calibration Error (ECE): {ece:.4f}  (lower=better)")
    print(f"Overall: mean confidence {conf.mean():.3f} vs accuracy {correct.mean():.3f}")


if __name__ == "__main__":
    main()
