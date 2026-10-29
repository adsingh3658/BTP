import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from zst_classifier.indices import compute_indices, m_parameter, asi, gervasoni_g
from zst_classifier.synth import make_synthetic_granites


@pytest.fixture(scope="module")
def data():
    return make_synthetic_granites(n_per_class=30, random_state=1)


def test_indices_columns(data):
    idx = compute_indices(data)
    for col in ["M", "ASI", "MALI", "PA", "G", "optical_basicity", "FeOt_MgO"]:
        assert col in idx.columns
    assert len(idx) == len(data)


def test_m_parameter_positive(data):
    m = m_parameter(data)
    assert (m.dropna() > 0).all()


def test_asi_discriminates_types(data):
    idx = compute_indices(data)
    idx["label"] = data["true_label"].values
    mean_asi = idx.groupby("label")["ASI"].mean()
    # S-type should be the most peraluminous on average.
    assert mean_asi["S"] > mean_asi["A"]


def test_optical_basicity_range(data):
    idx = compute_indices(data)
    lam = idx["optical_basicity"].dropna()
    assert lam.between(0.3, 0.9).mean() > 0.9


def test_gervasoni_g_positive(data):
    g = gervasoni_g(data).dropna()
    assert (g > 0).all()
