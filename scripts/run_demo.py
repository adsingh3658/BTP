"""End-to-end demo: generate synthetic granites, run the full pipeline, print results.

Run from the project root after installing requirements::

    python scripts/run_demo.py

This exercises every stage (QA/QC -> features -> spatial CV -> model -> caveats)
on synthetic data so you can confirm the install works before wiring in the real
GEOROC/GGGOD datasets.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make ``src`` importable without an editable install.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from zst_classifier.synth import make_synthetic_granites
from zst_classifier.pipeline import run_pipeline, predict_with_caveats


def main() -> None:
    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 40)

    print("1) Generating synthetic I/S/A granite dataset ...")
    data = make_synthetic_granites(n_per_class=200, random_state=7)
    print(f"   {len(data)} samples, class counts:")
    print(data["true_label"].value_counts().to_string())

    print("\n2) Running physics-informed pipeline (QA/QC -> features -> spatial CV) ...")
    result = run_pipeline(
        data,
        label_col="true_label",
        group_col="terrane",
        monte_carlo=True,
        n_draws=60,
        n_splits=5,
    )

    print("\n3) Spatial (terrane-grouped) cross-validation results")
    print(f"   Macro-F1 (mean over folds): {result.cv.macro_f1:.3f}")
    print(f"   Per-fold macro-F1: {[round(v, 3) for v in result.cv.per_fold_f1]}")
    print("\n   Classification report (pooled out-of-fold):")
    print(result.cv.report)
    print("   Confusion matrix (rows=true, cols=pred), classes="
          f"{result.cv.classes}:")
    print(result.cv.confusion)

    print("\n4) Top feature importances")
    print(result.importances.to_string(index=False))

    print("\n5) Stage-6 output with T_Zr and geological caveat flags (first 8 rows)")
    caveats = predict_with_caveats(result.model, result.features)
    show_cols = [c for c in
                 ["prediction", "confidence", "entropy", "top2_margin",
                  "TZr_best_C", "TZr_uncertainty_C", "flag_transitional_hybrid",
                  "flag_high_inheritance_risk", "flag_peralkaline_regime",
                  "flag_highly_fractionated"] if c in caveats.columns]
    print(caveats[show_cols].head(8).to_string())

    print("\nDone. Replace synthetic data with a harmonised GEOROC/GGGOD table to train for real.")


if __name__ == "__main__":
    main()
