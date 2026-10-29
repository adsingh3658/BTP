"""Build a GOLD-STANDARD Lachlan Fold Belt I/S/A benchmark from OZCHEM
(Geoscience Australia national whole-rock geochemistry, NSW+VIC), whose
``description`` field carries literature I-/S-/A-type classifications
(Chappell & White lineage) — independent of the Hasterok `sia_scheme` used by
Gard/GGGOD. Then validate: (1) within-OZCHEM spatial CV, and (2) the true
external gold test — train on Gard 2019, predict the OZCHEM gold labels.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zst_classifier.qaqc import apply_qaqc
from zst_classifier.features import build_feature_table
from zst_classifier.indices import compute_indices
from zst_classifier.calibrations import compute_all_tzr
from zst_classifier.model import spatial_cross_validate, train_model

OZDIR = ROOT / "data" / "data process"
PROC = ROOT / "data" / "processed"
GARD_CSV = PROC / "gard2019_granites_labeled.csv"
GGGOD_CSV = PROC / "gggod_granites_labeled.csv"
RANDOM_STATE = 42
NON_FEATURE = {"true_label", "label_rule", "label_weight", "terrane", "suite",
               "rock_name", "latitude", "longitude", "province"}

# OZCHEM already uses our oxide names; only a few need mapping.
OZ_RENAME = {"LOi": "LOI"}
CANON = ["SiO2", "TiO2", "Al2O3", "Fe2O3", "FeO", "MnO", "MgO", "CaO", "Na2O",
         "K2O", "P2O5", "LOI", "Zr", "Nb", "Ta", "Th", "U", "Yb", "Ce", "La",
         "Y", "Hf", "Ga", "Pr", "Nd", "Sm", "Eu", "Gd", "Rb", "Sr", "Ba", "Sc"]

_TYPE_RE = re.compile(r"\b([ISA])-type\b", re.IGNORECASE)
_INFORMAL_RE = re.compile(r"informal_name:\s*([^\]]+)")


def _parse_label(desc):
    m = _TYPE_RE.search(str(desc))
    return m.group(1).upper() if m else None


def _parse_suite(desc):
    m = _INFORMAL_RE.search(str(desc))
    return (m.group(1).strip() if m else "") or "unknown"


def build_ozchem() -> pd.DataFrame:
    print("Building OZCHEM gold I/S/A set ...")
    frames = []
    for reg in ("nsw", "vic"):
        p = OZDIR / f"ozchem_{reg}" / f"Geochemistry_{reg.upper()}_11_10_2007.csv"
        frames.append(pd.read_csv(p, encoding="latin-1", low_memory=False))
    df = pd.concat(frames, ignore_index=True).rename(columns=OZ_RENAME)

    # OZCHEM stores the literature I/S/A class on separate (classification) rows
    # from the chemistry rows; the two are linked by the intrusive SUITE name
    # (Chappell classifies at suite level), so transfer labels by unit/informal.
    df["_lab"] = df["description"].map(_parse_label)
    df["_inf"] = df["description"].map(_parse_suite)
    lab_rows = df[df["_lab"].notna()]

    def _majority(s):
        return s.value_counts().index[0]

    inf_map = (lab_rows[lab_rows["_inf"] != "unknown"]
               .groupby(lab_rows["_inf"].str.lower())["_lab"].agg(_majority))
    unit_map = (lab_rows.groupby(lab_rows["unitname"].astype(str).str.lower())["_lab"]
                .agg(_majority))
    # Suite tokens (>=5 chars) for substring matching against chem unit names.
    suite_tokens = [(k, v) for k, v in inf_map.items() if len(k) >= 5]

    chem = df[pd.to_numeric(df["SiO2"], errors="coerce").notna()].copy()
    u = chem["unitname"].astype(str).str.lower()
    lab = chem["informal"].astype(str).str.lower().map(inf_map)
    lab = lab.fillna(u.map(unit_map))
    # Substring pass for rows still unlabelled (e.g. unit 'Strathbogie Granite').
    unl = lab.isna()
    if unl.any():
        def _sub(uname):
            uname = str(uname)
            for tok, lb in suite_tokens:
                if tok in uname:
                    return lb
            return None
        lab.loc[unl] = u[unl].map(_sub)

    chem["true_label"] = lab
    chem = chem[chem["true_label"].isin(["I", "S", "A"])].copy()
    chem["suite"] = chem["informal"].astype(str)
    chem["terrane"] = chem["unitname"].astype(str)
    keep = ["true_label", "terrane", "suite", "province", "unitname",
            "latitude", "longitude"] + [c for c in CANON if c in chem.columns]
    out = chem[[c for c in keep if c in chem.columns]].reset_index(drop=True)
    dest = PROC / "ozchem_lachlan_gold.csv"
    out.to_csv(dest, index=False)
    print(f"  {len(out):,} literature-labelled chemistry rows -> {dest}")
    print(out["true_label"].value_counts().to_string())
    return out


def feat_matrix(feats: pd.DataFrame) -> pd.DataFrame:
    return feats[[c for c in feats.columns if c not in NON_FEATURE]]


def qaqc(df: pd.DataFrame) -> pd.DataFrame:
    q = apply_qaqc(df)
    passed = q[q["qc_pass"]].reset_index(drop=True)
    print(f"  QA/QC pass: {len(passed):,} / {len(df):,}")
    return passed


def physics(df: pd.DataFrame) -> None:
    print("\n--- PHYSICS: median T_Zr by literature class (OZCHEM gold) ---")
    idx = compute_indices(df)
    t = compute_all_tzr(pd.to_numeric(df["Zr"], errors="coerce"), idx)["TZr_best"]
    tbl = pd.DataFrame({"label": df["true_label"].values, "TZr": t.values})
    print(tbl.groupby("label")["TZr"].describe()[["count", "mean", "50%"]].round(0).to_string())


def within_cv(df: pd.DataFrame) -> None:
    print("\n" + "=" * 64)
    print("A) WITHIN-OZCHEM spatial CV (suite-grouped)")
    print("=" * 64)
    feats = build_feature_table(df, monte_carlo=False)
    feats["terrane"] = df["terrane"].values
    cv = spatial_cross_validate(feat_matrix(feats), df["true_label"].astype(str),
                                groups=df["terrane"],
                                sample_weight=pd.Series(1.0, index=df.index),
                                n_splits=5, random_state=RANDOM_STATE)
    print(f"Macro-F1: {cv.macro_f1:.3f}  per-fold {[round(v,3) for v in cv.per_fold_f1]}")
    print(cv.report)
    print(f"Confusion {cv.classes}:\n{cv.confusion}")


def external_gold(gold: pd.DataFrame) -> None:
    print("\n" + "=" * 64)
    print("B) EXTERNAL GOLD TEST — train Gard+GGGOD (Hasterok labels),")
    print("   predict OZCHEM literature (Chappell) labels")
    print("=" * 64)
    from sklearn.metrics import f1_score, classification_report, confusion_matrix
    train_parts = []
    for name, csv in [("Gard", GARD_CSV), ("GGGOD", GGGOD_CSV)]:
        if csv.exists():
            d = qaqc(pd.read_csv(csv))
            train_parts.append(d[["true_label"] + [c for c in CANON if c in d.columns]])
    train = pd.concat(train_parts, ignore_index=True)
    if len(train) > 80000:
        train = train.groupby("true_label", group_keys=False).sample(
            frac=80000 / len(train), random_state=RANDOM_STATE).reset_index(drop=True)
    ftr = build_feature_table(train, monte_carlo=False)
    fte = build_feature_table(gold, monte_carlo=False)
    common = [c for c in feat_matrix(ftr).columns if c in feat_matrix(fte).columns]
    yte = gold["true_label"].astype(str)
    classes = ["A", "I", "S"]

    for tag, over in [("baseline", False), ("SMOTE A-type oversampling", True)]:
        model = train_model(ftr[common], train["true_label"].astype(str), oversample=over)
        pred = model.predict(fte[common])
        print(f"\n-- {tag} --  Train N={len(train):,}  Test N={len(gold):,} (OZCHEM gold)")
        print(f"   Macro-F1: {f1_score(yte, pred, average='macro', labels=classes):.3f}"
              f"   Accuracy: {(pred.values==yte.values).mean():.3f}")
        print(classification_report(yte, pred, labels=classes, zero_division=0))
        print(f"   Confusion {classes}:\n{confusion_matrix(yte, pred, labels=classes)}")


def chappell1999_gold() -> None:
    print("\n" + "=" * 64)
    print("C) CHAPPELL (1999) TABLE 1 — hand-labelled LFB spot-check")
    print("=" * 64)
    from sklearn.metrics import f1_score, confusion_matrix
    p = PROC / "chappell1999_gold.csv"
    if not p.exists():
        print("  (chappell1999_gold.csv not found; skipping)")
        return
    gold = pd.read_csv(p)
    train_parts = []
    for csv in [GARD_CSV, GGGOD_CSV]:
        if csv.exists():
            d = qaqc(pd.read_csv(csv))
            train_parts.append(d[["true_label"] + [c for c in CANON if c in d.columns]])
    train = pd.concat(train_parts, ignore_index=True)
    if len(train) > 80000:
        train = train.groupby("true_label", group_keys=False).sample(
            frac=80000 / len(train), random_state=RANDOM_STATE).reset_index(drop=True)
    ftr = build_feature_table(train, monte_carlo=False)
    fte = build_feature_table(gold, monte_carlo=False)
    common = [c for c in feat_matrix(ftr).columns if c in feat_matrix(fte).columns]
    model = train_model(ftr[common], train["true_label"].astype(str), oversample=True)
    pred = model.predict(fte[common])
    yte = gold["true_label"].astype(str)
    classes = ["A", "I", "S"]
    print(f"  N={len(gold)} hand-labelled samples (6 I, 5 S, 1 A)")
    print(f"  Accuracy: {(pred.values==yte.values).mean():.3f}  "
          f"Macro-F1: {f1_score(yte, pred, average='macro', labels=classes):.3f}")
    res = gold[["sample", "true_label"]].copy()
    res["pred"] = pred.values
    res["correct"] = res["true_label"] == res["pred"]
    print(res.to_string(index=False))


def main() -> None:
    pd.set_option("display.width", 140)
    gold = qaqc(build_ozchem())
    physics(gold)
    within_cv(gold)
    external_gold(gold)
    chappell1999_gold()
    print("\nDone.")


if __name__ == "__main__":
    main()
