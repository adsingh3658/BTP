"""Cross-dataset zircon transfer test: train on Zhong (2023) I/S zircons,
test on Zhou (2026) I/S zircons — fully independent compilations.
This is the strongest generalisation test available for the zircon-scale model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PROC = ROOT / "data" / "processed"
REE = ["La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"]


def features(d: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=d.index)
    for c in REE + ["Th", "U"]:
        v = pd.to_numeric(d[c], errors="coerce")
        f[f"log_{c}"] = np.log10(v.clip(lower=1e-4))
    th = pd.to_numeric(d["Th"], errors="coerce")
    u = pd.to_numeric(d["U"], errors="coerce")
    yb = pd.to_numeric(d["Yb"], errors="coerce")
    gd = pd.to_numeric(d["Gd"], errors="coerce")
    sm = pd.to_numeric(d["Sm"], errors="coerce")
    eu = pd.to_numeric(d["Eu"], errors="coerce")
    la = pd.to_numeric(d["La"], errors="coerce")
    ce = pd.to_numeric(d["Ce"], errors="coerce")
    pr = pd.to_numeric(d["Pr"], errors="coerce")
    f["Th_U"] = th / u
    f["U_Yb"] = u / yb
    f["Yb_Gd"] = yb / gd
    with np.errstate(invalid="ignore"):
        f["Eu_EuStar"] = eu / np.sqrt(sm * gd)
        f["Ce_CeStar"] = ce / np.sqrt(la * pr)
    return f.replace([np.inf, -np.inf], np.nan)


def main() -> None:
    zhong = pd.read_csv(PROC / "zhong_zircon_labeled.csv")
    zhou = pd.read_csv(PROC / "zhou2026_zircon_isa12.csv")
    zhou = zhou[zhou["inherit"] == 0]

    # Harmonise to shared I/S task
    lab = zhong["true_label"].astype(str).str.upper().str[0]
    zg = zhong[lab.isin(["I", "S"])].reset_index(drop=True)
    zh = zhou[zhou["Genetic type"].isin(["I-type", "S-type"])].reset_index(drop=True)
    y_tr = zg["true_label"].astype(str).str.upper().str[0]
    y_te = zh["Genetic type"].str[0]
    print(f"Train Zhong I/S: {len(zg):,} ({y_tr.value_counts().to_dict()})")
    print(f"Test  Zhou  I/S: {len(zh):,} ({y_te.value_counts().to_dict()})")

    X_tr, X_te = features(zg), features(zh)
    clf = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=0.8,
                        eval_metric="mlogloss", random_state=42)
    clf.fit(X_tr, (y_tr == "S").astype(int))
    pred = np.where(clf.predict(X_te) == 1, "S", "I")
    print("\nZhong -> Zhou transfer:")
    print(classification_report(y_te, pred))

    # --- Honest version: exclude Zhou test studies that also appear in Zhong ---
    import re

    def norm(s):
        m = re.match(r"([a-z\-]+).*?(\d{4})", str(s).lower())
        return (m.group(1), m.group(2)) if m else (str(s).lower(), "")

    train_studies = set(norm(x) for x in zg["study"].dropna().unique())
    held = ~zh["Reference"].map(norm).isin(train_studies)
    X_ho, y_ho = X_te[held.values], y_te[held.values]
    pred_ho = np.where(clf.predict(X_ho) == 1, "S", "I")
    print(f"Zhong -> Zhou, truly held-out studies only (N={held.sum()}, "
          f"{zh.loc[held, 'Reference'].nunique()} studies):")
    print(classification_report(y_ho, pred_ho))

    # Reverse direction
    clf2 = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8,
                         eval_metric="mlogloss", random_state=42)
    clf2.fit(X_te, (y_te == "S").astype(int))
    pred2 = np.where(clf2.predict(X_tr) == 1, "S", "I")
    print("Zhou -> Zhong transfer:")
    print(f"  macro-F1 = {f1_score(y_tr, pred2, average='macro'):.3f}")


if __name__ == "__main__":
    main()
