"""Hierarchical two-stage I/S/A classifier vs the flat 3-way model.

Rationale: A-type is defined on a different axis (HFSE / Ga-Al / Fe*) than the
I/S source distinction, so a flat 3-way model confuses mild A-types with I-types.
Two stages:
    Stage 1  A  vs  non-A     (the HFSE/alkalinity gate)
    Stage 2  I  vs  S         (source distinction, on non-A rows)

Benchmarks flat vs hierarchical on GGGOD spatial CV and on the independent
Eby-A / OZCHEM / Chappell gold tests.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, confusion_matrix

from zst_classifier.qaqc import apply_qaqc
from zst_classifier.features import build_feature_table
from zst_classifier.model import build_pipeline, train_model

PROC = ROOT / "data" / "processed"
RANDOM_STATE = 42
CANON = ["SiO2", "TiO2", "Al2O3", "Fe2O3", "FeO", "MnO", "MgO", "CaO", "Na2O",
         "K2O", "P2O5", "LOI", "Zr", "Nb", "Ta", "Th", "U", "Yb", "Ce", "La",
         "Y", "Hf", "Ga", "Pr", "Nd", "Sm", "Eu", "Gd", "Rb", "Sr", "Ba", "Sc"]
NON_FEATURE = {"true_label", "terrane", "suite", "rock_name", "latitude",
               "longitude", "province"}


def feat_matrix(f):
    return f[[c for c in f.columns if c not in NON_FEATURE]]


class HierarchicalISA:
    """Stage-1 A-vs-nonA gate, then Stage-2 I-vs-S; both oversampled."""

    def fit(self, X, y):
        y = np.asarray(y)
        y_a = np.where(y == "A", "A", "nonA")
        self.s1 = train_model(X, pd.Series(y_a), oversample=True)
        mask = y != "A"
        self.s2 = train_model(X[mask], pd.Series(y[mask]), oversample=True)
        return self

    def predict(self, X):
        a = self.s1.predict(X).to_numpy()
        out = np.array(a, dtype=object)
        nonA = a != "A"
        if nonA.any():
            out[nonA] = self.s2.predict(X[nonA]).to_numpy()
        return out


def _metrics(y, pred, tag):
    cls = ["A", "I", "S"]
    acc = (np.asarray(pred) == np.asarray(y)).mean()
    f1 = f1_score(y, pred, average="macro", labels=cls)
    cm = confusion_matrix(y, pred, labels=cls)
    rec = {c: (cm[i, i] / max(1, (np.asarray(y) == c).sum())) for i, c in enumerate(cls)}
    print(f"  [{tag}] acc={acc:.3f} macroF1={f1:.3f} "
          f"recall A/I/S={rec['A']:.2f}/{rec['I']:.2f}/{rec['S']:.2f}")
    return f1, rec


def gggod_cv():
    print("=" * 60)
    print("GGGOD terrane-grouped spatial CV: flat vs hierarchical")
    print("=" * 60)
    df = apply_qaqc(pd.read_csv(PROC / "gggod_granites_labeled.csv"))
    df = df[df["qc_pass"]].reset_index(drop=True)
    feats = build_feature_table(df, monte_carlo=False)
    X = feat_matrix(feats).reset_index(drop=True)
    y = df["true_label"].astype(str).to_numpy()
    g = df["terrane"].to_numpy()
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    flat_p, hier_p, true = [], [], []
    for tr, te in skf.split(X, y, g):
        flat = train_model(X.iloc[tr], pd.Series(y[tr]), oversample=True)
        flat_p.append(flat.predict(X.iloc[te]).to_numpy())
        hier = HierarchicalISA().fit(X.iloc[tr], y[tr])
        hier_p.append(hier.predict(X.iloc[te]))
        true.append(y[te])
    yt = np.concatenate(true)
    _metrics(yt, np.concatenate(flat_p), "flat 3-way")
    _metrics(yt, np.concatenate(hier_p), "hierarchical")


def gold_tests():
    print("\n" + "=" * 60)
    print("INDEPENDENT GOLD TESTS (train Gard+GGGOD, NO Eby): flat vs hierarchical")
    print("=" * 60)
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
    flat = train_model(Xtr, train["true_label"].astype(str), oversample=True)
    hier = HierarchicalISA().fit(Xtr, train["true_label"].astype(str).to_numpy())

    for name, csv in [("Eby A-type (N~129)", "eby1992_atype_gold.csv"),
                      ("OZCHEM gold", "ozchem_lachlan_gold.csv"),
                      ("Chappell 1999", "chappell1999_gold.csv")]:
        p = PROC / csv
        if not p.exists():
            continue
        g = apply_qaqc(pd.read_csv(p)); g = g[g["qc_pass"]].reset_index(drop=True)
        fte = build_feature_table(g, monte_carlo=False)
        # Align gold features to the training columns (missing -> NaN, imputed).
        Xte = feat_matrix(fte).reindex(columns=Xtr.columns)
        yte = g["true_label"].astype(str).to_numpy()
        print(f"\n-- {name} (N={len(g)}) --")
        _metrics(yte, flat.predict(Xte).to_numpy(), "flat")
        _metrics(yte, hier.predict(Xte), "hierarchical")


def main():
    pd.set_option("display.width", 140)
    gggod_cv()
    gold_tests()
    print("\nDone.")


if __name__ == "__main__":
    main()
