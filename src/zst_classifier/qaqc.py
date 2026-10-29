"""Data harmonisation and QA/QC filtering (Part 3, Factor 10 of the design).

Filters legacy compiled geochemistry down to the compositional window where
Zircon Saturation Thermometry is experimentally validated, and flags analyses
that fail basic quality checks rather than silently trusting them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .constants import MAJOR_OXIDES
from .indices import feo_total


DEFAULT_SIO2_RANGE = (55.0, 78.0)
DEFAULT_TOTAL_RANGE = (98.5, 101.5)


def oxide_total(df: pd.DataFrame, include_loi: bool = True) -> pd.Series:
    """Sum of major oxides (wt%), reconciling Fe as total FeO to avoid double count."""
    total = pd.Series(0.0, index=df.index)
    for ox in MAJOR_OXIDES:
        if ox in ("FeO", "Fe2O3"):
            continue
        if ox in df.columns:
            total = total + pd.to_numeric(df[ox], errors="coerce").fillna(0.0)
    total = total + feo_total(df)
    if include_loi and "LOI" in df.columns:
        total = total + pd.to_numeric(df["LOI"], errors="coerce").fillna(0.0)
    return total


def apply_qaqc(
    df: pd.DataFrame,
    sio2_range: tuple[float, float] = DEFAULT_SIO2_RANGE,
    total_range: tuple[float, float] = DEFAULT_TOTAL_RANGE,
    max_loi: float = 3.0,
    require_zr: bool = True,
) -> pd.DataFrame:
    """Return ``df`` with a boolean ``qc_pass`` column and per-check flag columns.

    Rows are not dropped — flags are attached so the caller can decide whether to
    filter or down-weight. This preserves in-progress / borderline samples.
    """
    out = df.copy()
    sio2 = pd.to_numeric(out.get("SiO2", np.nan), errors="coerce")

    flag_sio2 = sio2.between(*sio2_range)
    total = oxide_total(out)
    flag_total = total.between(*total_range)

    if "LOI" in out.columns:
        loi = pd.to_numeric(out["LOI"], errors="coerce").fillna(0.0)
        flag_loi = loi <= max_loi
    else:
        flag_loi = pd.Series(True, index=out.index)

    if require_zr and "Zr" in out.columns:
        zr = pd.to_numeric(out["Zr"], errors="coerce")
        flag_zr = zr.notna() & (zr > 0)
    else:
        flag_zr = pd.Series(True, index=out.index)

    # Guard against physically impossible negative major-oxide values (data-entry
    # or sign errors in legacy compilations).
    flag_nonneg = pd.Series(True, index=out.index)
    for ox in MAJOR_OXIDES:
        if ox in out.columns:
            vals = pd.to_numeric(out[ox], errors="coerce")
            flag_nonneg = flag_nonneg & (vals.isna() | (vals >= 0.0))

    out["qc_flag_sio2"] = flag_sio2.fillna(False)
    out["qc_flag_total"] = flag_total.fillna(False)
    out["qc_flag_loi"] = flag_loi
    out["qc_flag_zr"] = flag_zr
    out["qc_flag_nonneg"] = flag_nonneg
    out["oxide_total"] = total
    out["qc_pass"] = (
        out["qc_flag_sio2"]
        & out["qc_flag_total"]
        & out["qc_flag_loi"]
        & out["qc_flag_zr"]
        & out["qc_flag_nonneg"]
    )
    return out
