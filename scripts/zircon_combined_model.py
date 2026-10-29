"""Combined zircon classifier: Zhong 2023 (I/S/TTG) + Zhou 2026 (I/S/A1/A2).

First zircon-scale model covering all four magma classes (I, S, A, TTG).
Overlapping source studies (shared between compilations) are deduplicated
(Zhou version kept — richer element suite). Study-grouped 5-fold CV.
Artifacts: artifacts/zircon_model.joblib for grain-scale inference.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zst_classifier.model import spatial_cross_validate, train_model, save_model

PROC = ROOT / "data" / "processed"
REE = ["La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"]


def norm_study(s: str):
    m = re.match(r"([a-z\-]+).*?(\d{4})", str(s).lower())
    return f"{m.group(1)}_{m.group(2)}" if m else str(s).lower()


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

    zhou_studies = set(zhou["Reference"].map(norm_study))
    zhong["study_key"] = zhong["study"].map(norm_study)
    zhong_unique = zhong[~zhong["study_key"].isin(zhou_studies)].copy()
    print(f"Zhong: {len(zhong):,} -> {len(zhong_unique):,} after removing "
          f"{zhong['study_key'].isin(zhou_studies).sum():,} rows from studies shared with Zhou")

    a = pd.DataFrame({
        "label": zhong_unique["true_label"].astype(str).str.upper().str[0]
                 .replace({"T": "TTG"}),
        "study": zhong_unique["study_key"],
    })
    a = pd.concat([a, zhong_unique[REE + ["Th", "U"]].reset_index(drop=True)
                   .set_index(a.index)], axis=1)
    b = pd.DataFrame({
        "label": zhou["Genetic type"].str[0].replace({"A": "A"}),
        "study": zhou["Reference"].map(norm_study),
    })
    b = pd.concat([b, zhou[REE + ["Th", "U"]].reset_index(drop=True)
                   .set_index(b.index)], axis=1)
    d = pd.concat([a, b], ignore_index=True)
    print(f"Combined: {len(d):,} zircons, {d['study'].nunique()} studies")
    print(d["label"].value_counts().to_string())

    X = features(d)
    y = d["label"]
    cv = spatial_cross_validate(X, y, groups=d["study"],
                                sample_weight=pd.Series(1.0, index=X.index),
                                n_splits=5, random_state=42, oversample=True)
    print(f"\nStudy-grouped CV (4-class I/S/A/TTG): macro-F1 = {cv.macro_f1:.3f}")
    print(cv.report)

    model = train_model(X, y, oversample=True)
    out = ROOT / "artifacts" / "zircon_model.joblib"
    save_model(model, str(out))
    print(f"Saved zircon-scale model -> {out}")


if __name__ == "__main__":
    main()
