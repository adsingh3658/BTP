import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from zst_classifier.zircon_features import (
    aggregate_zircon_by_sample,
    epsilon_hf_t,
    inheritance_fraction,
    thermometry_gap,
)


def test_epsilon_hf_present_day_chur_is_zero():
    df = pd.DataFrame(
        {"hf176_hf177": [0.282785], "lu176_hf177": [0.0336], "age_Ma": [0.0]}
    )
    assert np.isclose(epsilon_hf_t(df).iloc[0], 0.0)


def test_thermometry_gap():
    gap = thermometry_gap(pd.Series([850.0, 790.0]), pd.Series([700.0, 810.0]))
    assert gap.tolist() == [150.0, -20.0]


def test_inheritance_fraction_and_sample_aggregation():
    zircon = pd.DataFrame(
        {
            "sample": ["a", "a", "b"],
            "age_Ma": [100.0, 220.0, 300.0],
            "host_age_Ma": [100.0, 100.0, 300.0],
            "Ti": [10.0, 20.0, 15.0],
            "d18O": [6.0, 8.0, 5.0],
        }
    )
    inherited = inheritance_fraction(zircon["age_Ma"], zircon["host_age_Ma"])
    assert inherited.tolist() == [False, True, False]
    aggregate = aggregate_zircon_by_sample(zircon)
    row_a = aggregate.set_index("sample").loc["a"]
    assert row_a["zircon_age_range_Ma"] == 120.0
    assert row_a["zircon_inherited_fraction"] == 0.5
    assert row_a["zircon_d18O_median"] == 7.0