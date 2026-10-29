"""Validate the hypothesis: do zircon-scale thermometry (Ti-in-zircon T) and
age add ORTHOGONAL signal over REE-shape chemistry alone, on the Zhong (2023)
I/S/TTG labelled zircon set? Study-grouped CV, three feature sets:
    REE-shape only  ->  + Ti-in-zircon T  ->  + age
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zst_classifier.model import spatial_cross_validate
from zst_classifier.zircon_features import build_zircon_features

PROC = ROOT / "data" / "processed"
RANDOM_STATE = 42


def main() -> None:
    pd.set_option("display.width", 140)
    d = pd.read_csv(PROC / "zhong_zircon_labeled.csv")
    y = d["true_label"].astype(str)
    g = d["study"]
    f = build_zircon_features(d)
    w = pd.Series(1.0, index=d.index)

    sets = {
        "REE-shape only": ["Eu_EuStar", "Ce_CeStar", "Yb_Gd", "Dy_Yb", "Sm_La"],
        "+ Ti-in-zircon T": ["Eu_EuStar", "Ce_CeStar", "Yb_Gd", "Dy_Yb", "Sm_La", "TiT_C"],
        "+ age": ["Eu_EuStar", "Ce_CeStar", "Yb_Gd", "Dy_Yb", "Sm_La", "TiT_C", "age_Ma"],
    }
    print("Zhong I/S/TTG — does zircon thermometry/age add orthogonal signal?")
    print("=" * 60)
    for tag, cols in sets.items():
        X = f[cols]
        cv = spatial_cross_validate(X, y, groups=g, sample_weight=w,
                                    n_splits=5, random_state=RANDOM_STATE)
        print(f"  {tag:<18} macro-F1: {cv.macro_f1:.3f}")


if __name__ == "__main__":
    main()
