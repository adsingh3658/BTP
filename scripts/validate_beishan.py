"""Out-of-sample validation of the fractionated-A rule on Yu Yuan et al. (2020,
Zenodo 4012870): Devonian A-type granite belt, Beishan orogen, NW China.

This province was NOT used to tune the Ga/Al-FeOt/MgO rule threshold (tuned on
Eby/Mueilha/Chappell), so it is a genuine held-out A-type test. Table S1 (PDF)
holds whole-rock majors+traces for ~56 granites the authors assign to the
Devonian A-type suite (plus a granodiorite and two mylonitic granites noted).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zst_classifier.features import build_feature_table
from zst_classifier.model import load_model

ELEMENTS = ["SiO2", "TiO2", "Al2O3", "Fe2O3", "FeOt", "FeO", "MnO", "MgO", "CaO",
            "Na2O", "K2O", "P2O5", "LOI", "Rb", "Sr", "Ba", "Th", "U", "Nb", "Ta",
            "Zr", "Hf", "Ga", "Y", "La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd",
            "Yb", "Lu", "Sc"]
NON_FEATURE = {"true_label", "terrane", "suite", "rock_name", "latitude",
               "longitude", "province", "sample"}
NUM = re.compile(r"-?\d+\.?\d*")


def parse_page(text: str) -> pd.DataFrame | None:
    lines = text.split("\n")
    joined = " ".join(lines)
    m = re.search(r"Samples?\s*Nam\w*\s+(.+?)\s+Tectonic", joined)
    if not m:
        return None
    samples = m.group(1).split()
    n = len(samples)
    data = {}
    for ln in lines:
        parts = ln.strip().split()
        if not parts:
            continue
        el = parts[0]
        if el in ELEMENTS and el not in data:
            vals = [float(v) for v in NUM.findall(" ".join(parts[1:]))]
            if len(vals) >= n:
                data[el] = vals[:n]
    if "SiO2" not in data:
        return None
    df = pd.DataFrame({k: v for k, v in data.items()})
    df.insert(0, "sample", samples[: len(df)])
    return df


def main() -> None:
    reader = PdfReader(ROOT / "data" / "data process" / "yuyuan_Table_S1.pdf")
    pages = [parse_page(p.extract_text()) for p in reader.pages]
    d = pd.concat([p for p in pages if p is not None], ignore_index=True)
    # FeOt -> FeO slot the pipeline understands as total iron
    if "FeOt" in d.columns and "FeO" not in d.columns:
        d = d.rename(columns={"FeOt": "FeO"})
    d = d[d["SiO2"].between(60, 82)].reset_index(drop=True)
    print(f"Parsed Beishan Devonian A-type granites: {len(d)} samples")
    print(f"columns: {list(d.columns)}")

    d.to_csv(ROOT / "data" / "processed" / "beishan_atype_gold.csv", index=False)

    model = load_model(str(ROOT / "artifacts" / "zst_model.joblib"))
    feats = build_feature_table(d, monte_carlo=False)
    X = feats[[c for c in feats.columns if c not in NON_FEATURE]]
    X = X.reindex(columns=list(model.pipeline.feature_names_in_))

    pred_rule = model.predict(X).to_numpy()
    pred_norule = model.predict(X, rule_consistency=False).to_numpy()
    in_mask = ((feats["Ga_Al_x1e4"] > 48000) & (feats["FeOt_MgO"] > 10)).fillna(False)

    print(f"\nHeld-out A-recall WITHOUT rules: {(pred_norule == 'A').mean():.3f}")
    print(f"Held-out A-recall WITH rules:    {(pred_rule == 'A').mean():.3f}")
    print(f"samples in fractionated-A mask:  {in_mask.sum()}/{len(d)}")
    print(f"\nPrediction mix with rules: "
          f"{pd.Series(pred_rule).value_counts().to_dict()}")
    print(f"Ga_Al_x1e4 median: {feats['Ga_Al_x1e4'].median():.0f} | "
          f"FeOt_MgO median: {feats['FeOt_MgO'].median():.1f} | "
          f"Zr_Nb_Ce_Y median: {feats['Zr_Nb_Ce_Y'].median():.0f}")


if __name__ == "__main__":
    main()
