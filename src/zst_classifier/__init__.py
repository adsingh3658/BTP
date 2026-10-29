"""Physics-informed ML classification of I/S/A-type granites via Zircon Saturation Thermometry.

Public API re-exports the most commonly used functions so downstream code can do::

    from zst_classifier import compute_indices, compute_all_tzr, build_feature_table
"""

from .indices import compute_indices
from .calibrations import (
    tzr_watson_harrison,
    tzr_boehnke,
    tzr_gervasoni,
    tzr_crisp,
    ti_in_zircon_temperature,
    compute_all_tzr,
)
from .features import build_feature_table
from .labeling import assign_rule_based_labels
from .qaqc import apply_qaqc

__all__ = [
    "compute_indices",
    "tzr_watson_harrison",
    "tzr_boehnke",
    "tzr_gervasoni",
    "tzr_crisp",
    "ti_in_zircon_temperature",
    "compute_all_tzr",
    "build_feature_table",
    "assign_rule_based_labels",
    "apply_qaqc",
]

__version__ = "0.1.0"
