import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from zst_classifier.synth import make_synthetic_granites
from zst_classifier.pipeline import run_pipeline, predict_with_caveats


@pytest.fixture(scope="module")
def result():
    data = make_synthetic_granites(n_per_class=80, random_state=3)
    return run_pipeline(
        data, label_col="true_label", group_col="terrane",
        monte_carlo=False, n_splits=4,
    )


def test_pipeline_runs_and_scores(result):
    # On cleanly separated synthetic data the model should be well above chance.
    assert result.cv.macro_f1 > 0.75


def test_feature_table_has_physics_features(result):
    for col in ["TZr_best", "ZSI", "inheritance_risk", "M", "ASI", "Zr_Nb_Ce_Y"]:
        assert col in result.features.columns


def test_feature_table_has_new_robustness_features(result):
    # REE anomalies, top ML ratios, redox, and direct oxides added for robustness.
    for col in ["Eu_EuStar", "Ce_CeStar", "Zr_Hf", "Rb_Sr", "K2O_Na2O",
                "Fe2O3_FeO", "SiO2", "P2O5"]:
        assert col in result.features.columns
    # A-types should show a stronger negative Eu anomaly than I-types.
    eu = result.features.assign(label=result.labels).groupby("label")["Eu_EuStar"].median()
    assert eu["A"] < eu["I"]


def test_predict_with_caveats(result):
    out = predict_with_caveats(result.model, result.features)
    assert "prediction" in out.columns
    assert "confidence" in out.columns
    assert out["prediction"].isin(["I", "S", "A"]).all()


def test_output_has_uncertainty_and_flags(result):
    out = predict_with_caveats(result.model, result.features)
    for col in ["entropy", "top2_margin", "flag_transitional_hybrid"]:
        assert col in out.columns
    assert (out["entropy"] >= 0).all()
    assert out["top2_margin"].between(0, 1).all()


def test_aggregated_zircon_features_reach_model_table():
    from zst_classifier.features import build_feature_table

    data = make_synthetic_granites(n_per_class=2, random_state=11)
    data["zircon_TiT_C_median"] = 700.0
    data["zircon_eHf_median"] = -2.0
    features = build_feature_table(data, monte_carlo=False)
    assert "zircon_TiT_C_median" in features.columns
    assert "zircon_eHf_median" in features.columns
    assert np.allclose(
        features["TZr_Ti_gap_C"], features["TZr_best"] - 700.0,
        equal_nan=True,
    )


def test_rule_consistency_penalises_hfse_s_type(result):
    # A high-HFSE row should not be confidently S-type after rule-consistency.
    feats = result.features.copy()
    high = feats["Zr_Nb_Ce_Y"].idxmax()
    out = predict_with_caveats(result.model, feats.loc[[high]])
    assert out.loc[high, "prediction"] != "S" or out.loc[high, "confidence"] < 0.6


def test_ensemble_runs_and_scores():
    # GBT + MLP soft-voting ensemble should train, score, and predict I/S/A.
    data = make_synthetic_granites(n_per_class=70, random_state=5)
    res = run_pipeline(
        data, label_col="true_label", group_col="terrane",
        monte_carlo=False, n_splits=3, ensemble=True,
    )
    assert res.cv.macro_f1 > 0.75
    out = predict_with_caveats(res.model, res.features)
    assert out["prediction"].isin(["I", "S", "A"]).all()


def test_oversample_runs():
    # SMOTE A-type oversampling path should train and score.
    data = make_synthetic_granites(n_per_class=80, random_state=6)
    res = run_pipeline(
        data, label_col="true_label", group_col="terrane",
        monte_carlo=False, n_splits=3, oversample=True,
    )
    assert res.cv.macro_f1 > 0.7


def test_save_load_roundtrip(tmp_path):
    from zst_classifier.model import save_model, load_model
    data = make_synthetic_granites(n_per_class=60, random_state=8)
    res = run_pipeline(data, label_col="true_label", group_col="terrane",
                       monte_carlo=False, n_splits=3)
    p = tmp_path / "m.joblib"
    save_model(res.model, str(p))
    loaded = load_model(str(p))
    out = predict_with_caveats(loaded, res.features)
    assert out["prediction"].isin(["I", "S", "A"]).all()
