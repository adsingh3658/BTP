"""Gold-union experiment: does adding independent literature-labelled (gold)
data to the silver training pool improve generalisation to *unseen* gold sets?

Setup: 4 gold sets (OZCHEM Lachlan, Chappell 1999, Eby 1992 A-types, Tian 2023).
For each held-out gold set, train (a) silver-only baseline, (b) silver + other
gold sets with 5x sample weight. Compare macro-F1 on the held-out set.
This is a leave-one-gold-SOURCE-out protocol, so no label-provenance leakage.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zst_classifier.qaqc import apply_qaqc
from zst_classifier.features import build_feature_table
from zst_classifier.model import train_model

PROC = ROOT / "data" / "processed"
CANON = ["SiO2", "TiO2", "Al2O3", "Fe2O3", "FeO", "MnO", "MgO", "CaO", "Na2O",
         "K2O", "P2O5", "LOI", "Zr", "Nb", "Ta", "Th", "U", "Yb", "Ce", "La",
         "Y", "Hf", "Ga", "Pr", "Nd", "Sm", "Eu", "Gd", "Rb", "Sr", "Ba", "Sc"]
NON_FEATURE = {"true_label", "terrane", "suite", "rock_name", "latitude",
               "longitude", "province"}
GOLD_FILES = {
    "ozchem": "ozchem_lachlan_gold.csv",
    "chappell99": "chappell1999_gold.csv",
    "eby_atype": "eby1992_atype_gold.csv",
    "tian2023": "tian2023_gold.csv",
}
GOLD_WEIGHT = 5.0


def feat_matrix(f: pd.DataFrame) -> pd.DataFrame:
    return f[[c for c in f.columns if c not in NON_FEATURE]]


def load_clean(name: str) -> pd.DataFrame:
    d = pd.read_csv(PROC / name)
    # chappell (12 rows) and tian (incomplete oxide suite) skip the QC sum checks
    if name not in ("chappell1999_gold.csv", "tian2023_gold.csv"):
        d = apply_qaqc(d)
        d = d[d["qc_pass"]]
    return d[["true_label"] + [c for c in CANON if c in d.columns]].reset_index(drop=True)


def main() -> None:
    silver = pd.concat([load_clean("gard2019_granites_labeled.csv"),
                        load_clean("gggod_granites_labeled.csv")], ignore_index=True)
    gold = {k: load_clean(v) for k, v in GOLD_FILES.items()}
    print(f"Silver pool: {len(silver):,} | gold sets: "
          f"{ {k: len(v) for k, v in gold.items()} }")

    fs = build_feature_table(silver, monte_carlo=False)
    Xs, ys = feat_matrix(fs), silver["true_label"].astype(str)

    results = []
    for held in gold:
        d_te = gold[held]
        fte = build_feature_table(d_te, monte_carlo=False)
        yte = d_te["true_label"].astype(str)

        # (a) silver-only baseline
        m0 = train_model(Xs, ys, oversample=True)
        Xte = feat_matrix(fte).reindex(columns=Xs.columns)
        p0 = m0.predict(Xte).to_numpy()

        # (b) silver + other gold (weighted)
        others = [gold[k] for k in gold if k != held]
        d_tr = pd.concat([silver] + others, ignore_index=True)
        w = pd.Series(np.r_[np.ones(len(silver)),
                            GOLD_WEIGHT * np.ones(sum(len(o) for o in others))])
        ftr = build_feature_table(d_tr, monte_carlo=False)
        Xtr, ytr = feat_matrix(ftr), d_tr["true_label"].astype(str)
        m1 = train_model(Xtr, ytr, sample_weight=w, oversample=False)
        p1 = m1.predict(Xte.reindex(columns=Xtr.columns)).to_numpy()

        labels = sorted(yte.unique())
        f0 = f1_score(yte, p0, average="macro", labels=labels, zero_division=0)
        f1_ = f1_score(yte, p1, average="macro", labels=labels, zero_division=0)
        a0 = recall_score(yte, p0, labels=["A"], average="macro", zero_division=0) if "A" in set(yte) else np.nan
        a1 = recall_score(yte, p1, labels=["A"], average="macro", zero_division=0) if "A" in set(yte) else np.nan
        results.append((held, len(d_te), f0, f1_, a0, a1))
        print(f"{held:<12} N={len(d_te):>4}  silver-only mF1={f0:.3f}  +gold mF1={f1_:.3f} "
              f"(delta {f1_-f0:+.3f})  A-recall {a0:.2f} -> {a1:.2f}" if not np.isnan(a0)
              else f"{held:<12} N={len(d_te):>4}  silver-only mF1={f0:.3f}  +gold mF1={f1_:.3f} "
                   f"(delta {f1_-f0:+.3f})")

    print("\nMean delta:",
          f"{np.mean([r[3]-r[2] for r in results]):+.3f}")


if __name__ == "__main__":
    main()
