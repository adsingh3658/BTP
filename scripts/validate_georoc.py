"""GEOROC external-inference sanity check. GEOROC precompiled files carry no
I/S/A label, so we train on the labelled Gard 2019 set and predict on each
GEOROC rock-name file, checking that the predicted I/S/A mix matches petrological
expectation (tonalite/trondhjemite dominantly I-type; syeno/monzogranite carry
more A-type).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zst_classifier.qaqc import apply_qaqc
from zst_classifier.features import build_feature_table
from zst_classifier.model import train_model

DSET = ROOT / "data" / "datastes"
GARD_CSV = ROOT / "data" / "processed" / "gard2019_granites_labeled.csv"
RANDOM_STATE = 42
NON_FEATURE = {"true_label", "label_rule", "label_weight", "terrane", "suite",
               "rock_name", "latitude", "longitude"}

GEOROC_FILES = {
    "TONALITE": "2026-06-2JETOA_TONALITE.csv",
    "TRONDHJEMITE": "2026-06-2JETOA_TRONDHJEMITE.csv",
    "GRANODIORITE": "2026-06-2JETOA_GRANODIORITE.csv",
    "MONZOGRANITE": "2026-06-2JETOA_MONZOGRANITE.csv",
    "SYENOGRANITE": "2026-06-2JETOA_SYENOGRANITE.csv",
    "GRANITE": "2026-06-2JETOA_GRANITE_part1.csv",
}

GEOROC_MAP = {
    "SIO2(WT%)": "SiO2", "TIO2(WT%)": "TiO2", "AL2O3(WT%)": "Al2O3",
    "FE2O3(WT%)": "Fe2O3", "FEO(WT%)": "FeO", "MNO(WT%)": "MnO", "MGO(WT%)": "MgO",
    "CAO(WT%)": "CaO", "NA2O(WT%)": "Na2O", "K2O(WT%)": "K2O", "P2O5(WT%)": "P2O5",
    "LOI(WT%)": "LOI",
    "ZR(PPM)": "Zr", "NB(PPM)": "Nb", "TA(PPM)": "Ta", "TH(PPM)": "Th",
    "U(PPM)": "U", "YB(PPM)": "Yb", "CE(PPM)": "Ce", "LA(PPM)": "La",
    "Y(PPM)": "Y", "HF(PPM)": "Hf", "GA(PPM)": "Ga", "PR(PPM)": "Pr",
    "ND(PPM)": "Nd", "SM(PPM)": "Sm", "EU(PPM)": "Eu", "GD(PPM)": "Gd",
    "RB(PPM)": "Rb", "SR(PPM)": "Sr", "BA(PPM)": "Ba", "SC(PPM)": "Sc",
}


def feat_matrix(feats: pd.DataFrame) -> pd.DataFrame:
    return feats[[c for c in feats.columns if c not in NON_FEATURE]]


def load_georoc(fn: str) -> pd.DataFrame:
    df = pd.read_csv(DSET / fn, encoding="latin-1", low_memory=False)
    df = df.rename(columns={k: v for k, v in GEOROC_MAP.items() if k in df.columns})
    # GEOROC often reports only total Fe (FEOT); use it as FeO where FeO is blank.
    if "FEOT(WT%)" in df.columns:
        feot = pd.to_numeric(df["FEOT(WT%)"], errors="coerce")
        if "FeO" in df.columns:
            df["FeO"] = pd.to_numeric(df["FeO"], errors="coerce").fillna(feot)
        else:
            df["FeO"] = feot
    return df


def main() -> None:
    pd.set_option("display.width", 140)
    print("Training model on Gard 2019 labelled set ...")
    gard = pd.read_csv(GARD_CSV)
    gard = apply_qaqc(gard)
    gard = gard[gard["qc_pass"]].reset_index(drop=True)
    if len(gard) > 60000:
        gard = gard.groupby("true_label", group_keys=False).sample(
            frac=60000 / len(gard), random_state=RANDOM_STATE).reset_index(drop=True)
    fg = build_feature_table(gard, monte_carlo=False)
    Xtr = feat_matrix(fg)
    model = train_model(Xtr, gard["true_label"].astype(str),
                        sample_weight=pd.Series(1.0, index=gard.index))
    print(f"  trained on {len(Xtr):,} samples.\n")

    print("Predicted I/S/A mix per GEOROC rock-name file (QA/QC-passed rows):")
    print(f"{'rock file':<14}{'N':>7}{'I%':>7}{'S%':>7}{'A%':>7}   median T_Zr(A/I/S)")
    rows = []
    for tag, fn in GEOROC_FILES.items():
        df = load_georoc(fn)
        qc = apply_qaqc(df)
        df = df[qc["qc_pass"]].reset_index(drop=True)
        if len(df) < 20:
            print(f"{tag:<14}{len(df):>7}   (too few QA/QC-passed rows)")
            continue
        feats = build_feature_table(df, monte_carlo=False)
        common = [c for c in feat_matrix(feats).columns if c in Xtr.columns]
        X = feat_matrix(feats).reindex(columns=Xtr.columns)
        pred = model.predict(X)
        vc = pred.value_counts(normalize=True) * 100
        tzr = feats["TZr_best"]
        med = pd.Series(tzr.values).groupby(pred.values).median()
        print(f"{tag:<14}{len(df):>7}{vc.get('I',0):>7.0f}{vc.get('S',0):>7.0f}"
              f"{vc.get('A',0):>7.0f}   "
              f"{med.get('A',np.nan):.0f}/{med.get('I',np.nan):.0f}/{med.get('S',np.nan):.0f}")
    print("\nExpectation: tonalite/trondhjemite dominantly I; syeno/monzogranite carry more A.")
    print("Done.")


if __name__ == "__main__":
    main()
