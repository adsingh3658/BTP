"""Build the Eby (1992) A-type gold set and the multi-state OZCHEM gold set,
then quantify how adding the Eby A-types to training changes A-type recall on the
independent OZCHEM + Chappell-1999 gold tests.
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
from zst_classifier.model import train_model

OZDIR = ROOT / "data" / "data process"
PROC = ROOT / "data" / "processed"
GARD_CSV = PROC / "gard2019_granites_labeled.csv"
GGGOD_CSV = PROC / "gggod_granites_labeled.csv"
STATES = ["nsw", "vic", "qld", "sa", "tas"]
RANDOM_STATE = 42
CANON = ["SiO2", "TiO2", "Al2O3", "Fe2O3", "FeO", "MnO", "MgO", "CaO", "Na2O",
         "K2O", "P2O5", "LOI", "Zr", "Nb", "Ta", "Th", "U", "Yb", "Ce", "La",
         "Y", "Hf", "Ga", "Pr", "Nd", "Sm", "Eu", "Gd", "Rb", "Sr", "Ba", "Sc"]
NON_FEATURE = {"true_label", "terrane", "suite", "rock_name", "latitude",
               "longitude", "province"}
_TYPE_RE = re.compile(r"\b([ISA])-type\b", re.IGNORECASE)
_INF_RE = re.compile(r"informal_name:\s*([^\]]+)")


def feat_matrix(f):
    return f[[c for c in f.columns if c not in NON_FEATURE]]


# ---------------- Eby 1992 A-type ----------------
def build_eby() -> pd.DataFrame:
    d = pd.read_excel(OZDIR / "A-type92.xlsx", sheet_name="Atype92").replace("na", np.nan)
    si = pd.to_numeric(d["SiO2"], errors="coerce")
    d["suite"] = d["Sample"].where(si.isna()).ffill()
    data = d[si.notna()].copy()
    for c in CANON:
        if c in data.columns:
            data[c] = pd.to_numeric(data[c], errors="coerce")
    data["true_label"] = "A"
    data["terrane"] = data["suite"].astype(str)
    out = data[["true_label", "terrane"] + [c for c in CANON if c in data.columns]]
    dest = PROC / "eby1992_atype_gold.csv"
    out.to_csv(dest, index=False)
    print(f"Eby A-type gold: {len(out)} rows -> {dest}")
    return out


# ---------------- OZCHEM (all states) ----------------
def build_ozchem() -> pd.DataFrame:
    frames = []
    for reg in STATES:
        p = OZDIR / f"ozchem_{reg}" / f"Geochemistry_{reg.upper()}_11_10_2007.csv"
        if p.exists():
            frames.append(pd.read_csv(p, encoding="latin-1", low_memory=False))
    df = pd.concat(frames, ignore_index=True).rename(columns={"LOi": "LOI"})

    def _lab(s):
        m = _TYPE_RE.search(str(s)); return m.group(1).upper() if m else None

    def _inf(s):
        m = _INF_RE.search(str(s)); return (m.group(1).strip() if m else "") or "unknown"

    df["_lab"] = df["description"].map(_lab)
    df["_inf"] = df["description"].map(_inf)
    lab_rows = df[df["_lab"].notna()]
    maj = lambda s: s.value_counts().index[0]
    inf_map = (lab_rows[lab_rows["_inf"] != "unknown"]
               .groupby(lab_rows["_inf"].str.lower())["_lab"].agg(maj))
    unit_map = lab_rows.groupby(lab_rows["unitname"].astype(str).str.lower())["_lab"].agg(maj)
    tokens = [(k, v) for k, v in inf_map.items() if len(k) >= 5]

    chem = df[pd.to_numeric(df["SiO2"], errors="coerce").notna()].copy()
    u = chem["unitname"].astype(str).str.lower()
    lab = chem["informal"].astype(str).str.lower().map(inf_map).fillna(u.map(unit_map))
    unl = lab.isna()
    if unl.any():
        def _sub(uname):
            uname = str(uname)
            for tok, lb in tokens:
                if tok in uname:
                    return lb
            return None
        lab.loc[unl] = u[unl].map(_sub)
    chem["true_label"] = lab
    chem = chem[chem["true_label"].isin(["I", "S", "A"])].copy()
    chem["terrane"] = chem["unitname"].astype(str)
    out = chem[["true_label", "terrane"] + [c for c in CANON if c in chem.columns]].reset_index(drop=True)
    out.to_csv(PROC / "ozchem_lachlan_gold.csv", index=False)
    print(f"OZCHEM gold (5 states): {len(out)} rows  {out['true_label'].value_counts().to_dict()}")
    return out


def _train_frame(extra=None):
    parts = []
    for csv in [GARD_CSV, GGGOD_CSV]:
        d = apply_qaqc(pd.read_csv(csv)); d = d[d["qc_pass"]]
        parts.append(d[["true_label"] + [c for c in CANON if c in d.columns]])
    if extra is not None:
        parts.append(extra[["true_label"] + [c for c in CANON if c in extra.columns]])
    t = pd.concat(parts, ignore_index=True)
    if len(t) > 80000:
        t = t.groupby("true_label", group_keys=False).sample(
            frac=80000 / len(t), random_state=RANDOM_STATE).reset_index(drop=True)
    return t


def _eval(train, gold, tag):
    from sklearn.metrics import f1_score, confusion_matrix, classification_report
    ftr = build_feature_table(train, monte_carlo=False)
    fte = build_feature_table(gold, monte_carlo=False)
    common = [c for c in feat_matrix(ftr).columns if c in feat_matrix(fte).columns]
    model = train_model(ftr[common], train["true_label"].astype(str), oversample=True)
    pred = model.predict(fte[common])
    y = gold["true_label"].astype(str)
    cls = ["A", "I", "S"]
    acc = (pred.values == y.values).mean()
    f1 = f1_score(y, pred, average="macro", labels=cls)
    rec = {c: (confusion_matrix(y, pred, labels=cls)[i, i] /
               max(1, (y == c).sum())) for i, c in enumerate(cls)}
    print(f"\n[{tag}] train N={len(train):,}  acc={acc:.3f}  macroF1={f1:.3f}  "
          f"recall A/I/S = {rec['A']:.2f}/{rec['I']:.2f}/{rec['S']:.2f}")
    print(confusion_matrix(y, pred, labels=cls))
    return acc, f1, rec


def main() -> None:
    pd.set_option("display.width", 140)
    eby = build_eby()
    oz = build_ozchem()
    oz = apply_qaqc(oz); oz = oz[oz["qc_pass"]].reset_index(drop=True)
    print(f"OZCHEM gold QA/QC-passed: {len(oz)}  {oz['true_label'].value_counts().to_dict()}")

    print("\n" + "=" * 64)
    print("EFFECT OF ADDING EBY A-TYPES TO TRAINING (test = OZCHEM gold)")
    print("=" * 64)
    _eval(_train_frame(None), oz, "Gard+GGGOD only")
    _eval(_train_frame(eby), oz, "Gard+GGGOD + Eby A")

    # Eby as an independent A-type TEST set (155 QA/QC-passed literature A-types)
    # — the statistically meaningful A-recall measurement (OZCHEM has only ~7 A).
    print("\n" + "=" * 64)
    print("EBY 1992 AS A-TYPE TEST SET (all true label = A)")
    print("=" * 64)
    eby_q = apply_qaqc(eby); eby_q = eby_q[eby_q["qc_pass"]].reset_index(drop=True)
    _eval(_train_frame(None), eby_q, f"Eby A-type test (N={len(eby_q)})")

    # Can the model LEARN a broader A-definition? Train on Gard+GGGOD + 80% of
    # Eby A (kept un-diluted), test on the held-out 20% Eby A.
    print("\n" + "=" * 64)
    print("CAN IT LEARN EBY A? (train +80% Eby A, test held-out 20%)")
    print("=" * 64)
    eby_tr = eby_q.sample(frac=0.8, random_state=RANDOM_STATE)
    eby_te = eby_q.drop(eby_tr.index).reset_index(drop=True)
    base = _train_frame(None)
    train = pd.concat([base, eby_tr[["true_label"] + [c for c in CANON if c in eby_tr.columns]]],
                      ignore_index=True)
    _eval(train, eby_te, f"held-out Eby A (N={len(eby_te)})")

    ch = PROC / "chappell1999_gold.csv"
    if ch.exists():
        print("\n" + "=" * 64)
        print("CHAPPELL 1999 spot-check (test = 12 hand-labelled)")
        print("=" * 64)
        gold = pd.read_csv(ch)
        _eval(_train_frame(eby), gold, "Gard+GGGOD + Eby A")
    print("\nDone.")


if __name__ == "__main__":
    main()
