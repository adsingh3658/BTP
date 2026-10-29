"""Does a T_Zr *anomaly* feature make ZST non-redundant?

T_Zr (absolute) is a deterministic transform of M + Zr, so trees reconstruct it.
The *informative* part of ZST is the ANOMALY: how far T_Zr sits from what the
bulk composition predicts (undersaturation / inheritance / decoupling). We build
a fold-safe residual  TZr_anom = TZr_best - E[TZr_best | SiO2, M, FeOt/MgO]
(the reference regression is fit on the TRAIN fold only — no leakage) and test
whether adding it lifts macro-F1, on geochemical (GGGOD) vs literature (OZCHEM)
labels.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score

from zst_classifier.qaqc import apply_qaqc
from zst_classifier.features import build_feature_table
from zst_classifier.model import train_model

PROC = ROOT / "data" / "processed"
RANDOM_STATE = 42
NON_FEATURE = {"true_label", "terrane", "suite", "rock_name", "latitude",
               "longitude", "province"}
REF = ["SiO2", "M", "FeOt_MgO"]  # composition predictors of the expected T_Zr


def _add_anomaly(feats, tr_idx):
    """Fold-safe: fit E[TZr|composition] on TRAIN rows, residual for all rows."""
    X = feats[REF].apply(pd.to_numeric, errors="coerce").fillna(
        feats[REF].apply(pd.to_numeric, errors="coerce").median())
    t = pd.to_numeric(feats["TZr_best"], errors="coerce").fillna(
        pd.to_numeric(feats["TZr_best"], errors="coerce").median())
    lr = LinearRegression().fit(X.iloc[tr_idx], t.iloc[tr_idx])
    return t - lr.predict(X)


def run(name, csv):
    df = apply_qaqc(pd.read_csv(PROC / csv)); df = df[df["qc_pass"]].reset_index(drop=True)
    feats = build_feature_table(df, monte_carlo=False)
    y = df["true_label"].astype(str).to_numpy()
    g = df["terrane"].to_numpy()
    base = feats[[c for c in feats.columns if c not in NON_FEATURE]].reset_index(drop=True)

    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    f_base, f_anom, true = [], [], []
    for tr, te in skf.split(base, y, g):
        # baseline
        m = train_model(base.iloc[tr], pd.Series(y[tr]), oversample=True)
        p_base = m.predict(base.iloc[te]).to_numpy()
        # + anomaly (fit reference on train only)
        anom = _add_anomaly(feats, tr).reset_index(drop=True)
        Xa = base.copy(); Xa["TZr_anomaly"] = anom.values
        m2 = train_model(Xa.iloc[tr], pd.Series(y[tr]), oversample=True)
        p_anom = m2.predict(Xa.iloc[te]).to_numpy()
        f_base.append(f1_score(y[te], p_base, average="macro", labels=["A", "I", "S"]))
        f_anom.append(f1_score(y[te], p_anom, average="macro", labels=["A", "I", "S"]))
    print(f"\n{name} (N={len(df)}):")
    print(f"  baseline features      : {np.mean(f_base):.3f}")
    print(f"  + T_Zr anomaly feature : {np.mean(f_anom):.3f}")
    print(f"  >> anomaly contribution: {np.mean(f_anom) - np.mean(f_base):+.3f}")


def main():
    print("Does a fold-safe T_Zr ANOMALY feature help? (geochemical vs literature labels)")
    print("=" * 66)
    run("GGGOD (sia_scheme geochemical labels)", "gggod_granites_labeled.csv")
    run("OZCHEM gold (Chappell literature labels)", "ozchem_lachlan_gold.csv")
    print("\nDone.")


if __name__ == "__main__":
    main()
