import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from zst_classifier.indices import compute_indices
from zst_classifier.calibrations import (
    tzr_watson_harrison,
    tzr_boehnke,
    tzr_gervasoni,
    tzr_crisp,
    ti_in_zircon_temperature,
    compute_all_tzr,
    route_calibration,
)


def test_boehnke_below_watson_harrison():
    # Boehnke (2013) yields systematically lower T than Watson-Harrison (1983).
    zr = np.array([200.0, 150.0, 300.0])
    M = np.array([1.2, 1.0, 1.5])
    wh = tzr_watson_harrison(zr, M)
    bk = tzr_boehnke(zr, M)
    assert np.all(bk < wh)


def test_temperatures_are_reasonable():
    zr = np.array([180.0])
    M = np.array([1.3])
    t = tzr_boehnke(zr, M)[0]
    assert 650 < t < 950


def test_higher_zr_gives_higher_temperature():
    M = np.array([1.2, 1.2])
    low = tzr_boehnke(np.array([120.0, 120.0]), M)[0]
    high = tzr_boehnke(np.array([400.0, 400.0]), M)[0]
    assert high > low


def test_ti_in_zircon_monotonic():
    low = ti_in_zircon_temperature(np.array([5.0]))[0]
    high = ti_in_zircon_temperature(np.array([30.0]))[0]
    assert high > low


def test_route_calibration():
    asi = np.array([0.9, 1.4, 1.0])
    pa = np.array([-0.2, -0.1, 0.3])
    route = route_calibration(asi, pa)
    assert route[0] == "boehnke"
    assert route[1] == "crisp"
    assert route[2] == "gervasoni"


def test_compute_all_tzr_columns():
    df = pd.DataFrame(
        {
            "SiO2": [70.0], "Al2O3": [14.5], "CaO": [2.0], "Na2O": [3.5],
            "K2O": [4.0], "MgO": [0.8], "FeO": [2.5], "TiO2": [0.4],
            "P2O5": [0.1], "Zr": [250.0],
        }
    )
    idx = compute_indices(df)
    out = compute_all_tzr(df["Zr"], idx)
    for c in ["TZr_boehnke", "TZr_gervasoni", "TZr_crisp", "TZr_best", "calibration"]:
        assert c in out.columns
