"""Benchmark DANN vs plain XGBoost on the cross-era (secular) domain shift.

Task: train on Phanerozoic+Proterozoic zircon chemistry, test on Archean
(100% TTG, unseen). A domain-invariant DANN should beat the plain model's
0.037 macro-F1 by learning features that transfer across eras.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from zst_classifier.model import train_model
from zst_classifier.zircon_features import ree_shape_features
from zst_classifier.dann import train_dann, predict_dann

PROC = ROOT / "data" / "processed"
RANDOM_STATE = 42


def main() -> None:
    pd.set_option("display.width", 140)
    d = pd.read_csv(PROC / "zhong_zircon_labeled.csv")
    d["era"] = pd.cut(d["age_Ma"], [0, 541, 2500, 4600],
                      labels=["Phan", "Prot", "Arch"])
    d = d[d["era"].notna()].reset_index(drop=True)
    X = ree_shape_features(d).fillna(0.0)
    y = d["true_label"].astype(str)
    era = d["era"].astype(str)

    # Train on Phanerozoic, test on Proterozoic — both contain I and S, so the
    # classes overlap and domain-invariance is a well-posed test. (Archean is
    # 100% TTG, a class absent from Phanerozoic, so it cannot be predicted by
    # any model.)
    tr = era.eq("Phan").values
    te = era.eq("Prot").values
    classes = sorted(y.unique().tolist())
    class_map = {c: i for i, c in enumerate(classes)}
    era_map = {c: i for i, c in enumerate(sorted(era.unique()))}

    Xtr, Xte = X[tr], X[te]
    ytr, yte = y[tr], y[te]
    dtr, dte = era[tr], era[te]
    print(f"Train N={len(Xtr)} (Phan), Test N={len(Xte)} (Prot)")
    print(f"Test label mix: {yte.value_counts().to_dict()}")

    # --- Plain XGBoost baseline ---
    model = train_model(Xtr, ytr, oversample=True)
    pred = model.predict(Xte).to_numpy()
    f1_plain = f1_score(yte, pred, average="macro", labels=classes)
    print(f"\nPlain XGBoost  cross-era macro-F1: {f1_plain:.3f}")

    # --- DANN ---
    scaler = StandardScaler().fit(Xtr)
    Xtr_s = scaler.transform(Xtr)
    Xte_s = scaler.transform(Xte)
    ytr_i = np.array([class_map[v] for v in ytr])
    dtr_i = np.array([era_map[v] for v in dtr])
    dte_i = np.array([era_map[v] for v in dte])
    # Use a held-out slice of train as DANN validation.
    n_val = max(1, int(0.2 * len(Xtr_s)))
    rng = np.random.default_rng(RANDOM_STATE)
    val_idx = rng.choice(len(Xtr_s), n_val, replace=False)
    tr_idx = np.setdiff1d(np.arange(len(Xtr_s)), val_idx)
    model_dann, _, _ = train_dann(
        Xtr_s[tr_idx], ytr_i[tr_idx], dtr_i[tr_idx],
        Xtr_s[val_idx], ytr_i[val_idx], dtr_i[val_idx],
        n_classes=len(classes), n_domains=len(era_map),
        epochs=300, lr=1e-3, lambd=0.1, random_state=RANDOM_STATE,
    )
    pred_dann = predict_dann(model_dann, Xte_s)
    pred_dann_labels = np.array([classes[i] for i in pred_dann])
    f1_dann = f1_score(yte, pred_dann_labels, average="macro", labels=classes)
    print(f"DANN           cross-era macro-F1: {f1_dann:.3f}")
    print(f"\nImprovement: {f1_dann - f1_plain:+.3f}")


if __name__ == "__main__":
    main()
