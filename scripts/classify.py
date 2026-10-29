"""Classify ANY new geochemistry CSV with the saved model — no retraining.

Usage:
    python scripts/classify.py <input.csv> [output.csv]

The input needs at least SiO2, Al2O3, Zr (canonical names). If your columns
differ, rename them first (see zst_classifier.datasets.load_csv column_map), or
pass a --map "src:canon,src2:canon2" argument.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zst_classifier.features import build_feature_table
from zst_classifier.model import load_model
from zst_classifier.pipeline import predict_with_caveats

MODEL = ROOT / "artifacts" / "zst_model.joblib"
NON_FEATURE = {"true_label", "terrane", "suite", "rock_name", "latitude",
               "longitude", "province"}


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    inp = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else inp.with_name(inp.stem + "_classified.csv")
    col_map = {}
    for a in sys.argv[3:]:
        if a.startswith("--map"):
            spec = a.split("=", 1)[-1] if "=" in a else sys.argv[sys.argv.index(a) + 1]
            for pair in spec.split(","):
                s, c = pair.split(":")
                col_map[s.strip()] = c.strip()

    if not MODEL.exists():
        print(f"No saved model at {MODEL}. Run scripts/train_and_save.py first.")
        sys.exit(1)
    model = load_model(str(MODEL))

    df = pd.read_csv(inp, encoding="latin-1", low_memory=False)
    if col_map:
        df = df.rename(columns=col_map)
    feats = build_feature_table(df, monte_carlo=False)
    X = feats[[c for c in feats.columns if c not in NON_FEATURE]]
    X = X.reindex(columns=[c for c in model.pipeline.feature_names_in_]) \
        if hasattr(model.pipeline, "feature_names_in_") else X
    res = predict_with_caveats(model, feats)
    res.to_csv(out, index=False)
    print(f"Classified {len(res):,} rows -> {out}")
    print(res["prediction"].value_counts().to_string())


if __name__ == "__main__":
    main()
