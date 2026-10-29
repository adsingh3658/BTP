"""Compare the single gradient-boosted-tree model (XGBoost) against the
GBT + MLP soft-voting ensemble on the real GGGOD labelled granitoid set, using
terrane-grouped spatial cross-validation.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zst_classifier import model as M
from zst_classifier.qaqc import apply_qaqc
from zst_classifier.features import build_feature_table
from zst_classifier.model import spatial_cross_validate

GGGOD = ROOT / "data" / "processed" / "gggod_granites_labeled.csv"
NON_FEATURE = {"true_label", "label_rule", "label_weight", "terrane", "suite",
               "rock_name", "latitude", "longitude"}


def main() -> None:
    print(f"XGBoost active backend: {M._HAS_XGB}")
    df = pd.read_csv(GGGOD)
    qc = apply_qaqc(df)
    df = df[qc["qc_pass"]].reset_index(drop=True)
    print(f"GGGOD QA/QC-passed: {len(df):,}")
    feats = build_feature_table(df, monte_carlo=False)
    feats["terrane"] = df["terrane"].values
    X = feats[[c for c in feats.columns if c not in NON_FEATURE]]
    y = df["true_label"].astype(str)
    g = df["terrane"]
    w = pd.Series(1.0, index=df.index)

    for tag, ens in [("XGBoost single", False), ("XGBoost + MLP ensemble", True)]:
        t0 = time.time()
        cv = spatial_cross_validate(X, y, groups=g, sample_weight=w,
                                    n_splits=5, random_state=42, ensemble=ens)
        dt = time.time() - t0
        print(f"\n=== {tag} ===")
        print(f"  macro-F1: {cv.macro_f1:.3f}   per-fold {[round(v,3) for v in cv.per_fold_f1]}"
              f"   ({dt:.0f}s)")
        print(f"  per-class recall (A/I/S) from confusion {cv.classes}:")
        cm = cv.confusion
        for i, c in enumerate(cv.classes):
            rec = cm[i, i] / cm[i].sum() if cm[i].sum() else 0.0
            print(f"    {c}: {rec:.3f}")


if __name__ == "__main__":
    main()
