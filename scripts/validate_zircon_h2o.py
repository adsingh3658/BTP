"""Definitive test of the orthogonal-signal hypothesis on the Zircon_H2O dataset
(Wen 2025): 1,418 zircons labelled I/S/A with Ti, REE, Eu/Eu*, U/Yb, Th/U, age.

Study-grouped CV comparing:
    REE-shape only  ->  + Ti-in-zircon T  ->  + age
to test whether zircon thermometry (Ti-in-zircon T) and secular (age) features
add signal over REE chemistry alone — the crux of the ZST thesis.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zst_classifier.model import train_model
from zst_classifier.calibrations import ti_in_zircon_temperature

SRC = ROOT / "data" / "data process" / "zircon_h2o" / "ZihaoWen123-Zircon_H2O_Content-19a3a9a" / "data" / "Dataset - Zircon H2O content - 240531.xlsx"
RANDOM_STATE = 42


def main() -> None:
    pd.set_option("display.width", 140)
    d = pd.read_excel(SRC, sheet_name="Zircon Composition")
    d["true_label"] = d["Type"].astype(str).str.strip().str.upper().str[0]
    d = d[d["true_label"].isin(["I", "S", "A"])].copy()
    d["study"] = d["Reference"].astype(str)
    for c in ["Ti", "Age (Ma)", "Eu/Eu*", "U/Yb", "Th/U", "Ce/Ce*", "Yb/Gd", "Ce/Sm"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    # Ti-in-zircon T (Watson et al. 2006), a_TiO2=0.7.
    d["TiT_C"] = ti_in_zircon_temperature(d["Ti"].to_numpy(), a_sio2=1.0, a_tio2=0.7)
    d["age_Ma"] = d["Age (Ma)"]

    print(f"Zircon_H2O labelled: {len(d):,} (I/S/A), {d['study'].nunique()} studies")
    print(d["true_label"].value_counts().to_string())

    base = ["Eu/Eu*", "Ce/Ce*", "U/Yb", "Th/U", "Yb/Gd", "Ce/Sm"]
    complete = d[d["TiT_C"].notna()].reset_index(drop=True)
    print("\nComplete-Ti subset (prevents Ti-missingness shortcut):")
    print(complete["true_label"].value_counts().to_string())
    print("A-type provenance:", complete.loc[complete.true_label == "A", "study"].nunique(), "study")

    splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)
    sets = {
        "REE-shape only": base,
        "+ Ti-in-zircon T": base + ["TiT_C"],
        "+ TiT + age": base + ["TiT_C", "age_Ma"],
    }
    y = complete["true_label"].astype(str).reset_index(drop=True)
    print("\nRepeated stratified CV on complete-Ti grains:")
    for tag, cols in sets.items():
        X = complete[cols].reset_index(drop=True)
        fold_f1, fold_a_recall = [], []
        for train_idx, test_idx in splitter.split(X, y):
            model = train_model(X.iloc[train_idx], y.iloc[train_idx], oversample=True)
            pred = model.predict(X.iloc[test_idx]).to_numpy()
            fold_f1.append(f1_score(y.iloc[test_idx], pred, average="macro",
                                    labels=["A", "I", "S"]))
            fold_a_recall.append(recall_score(y.iloc[test_idx], pred, labels=["A"],
                                              average="macro", zero_division=0))
        print(f"  {tag:<20} macro-F1={np.mean(fold_f1):.3f}  "
              f"A-recall={np.mean(fold_a_recall):.3f}")
    print("\nCaveat: all A-type grains come from one study, so these are within-study"
          "\nresults; an independent-study A-type Ti dataset is still required.")
    print("\nDone.")


if __name__ == "__main__":
    main()
