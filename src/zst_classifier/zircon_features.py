"""Zircon-scale feature engineering — the bulk-composition-orthogonal signals
that make thermometry/isotopes non-redundant with whole-rock chemistry.

These operate on single-zircon trace-element / isotope tables (Zhong 2023,
GEOSCRAPE22, Roberts 2024) and produce:
  * Ti-in-zircon crystallisation temperature (Watson, Wark & Thomas 2006),
  * epsilon-Hf(t) (age-corrected Lu-Hf),
  * REE-pattern shape features (Eu/Eu*, Ce/Ce*, HREE/MREE slopes),
  * the T_Zr - Ti-in-zircon "hot/cold + inheritance" gap when both are present.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .calibrations import ti_in_zircon_temperature

# CHUR present-day 176Hf/177Hf, 176Lu/177Hf, and 176Lu decay constant.
CHUR_HF = 0.282785
CHUR_LU_HF = 0.0336
LAMBDA_LU = 1.867e-11

REE = ["La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"]


def _num(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce")
    return pd.Series(np.nan, index=df.index)


def ti_in_zircon_t(df: pd.DataFrame, a_sio2: float = 1.0, a_tio2: float = 0.7) -> pd.Series:
    """Ti-in-zircon crystallisation T (degC) from zircon Ti (ppm)."""
    ti = _num(df, "Ti") if "Ti" in df.columns else _num(df, "ti_ppm")
    if ti.isna().all():
        return pd.Series(np.nan, index=df.index)
    return pd.Series(
        ti_in_zircon_temperature(ti.to_numpy(), a_sio2=a_sio2, a_tio2=a_tio2),
        index=df.index,
    )


def epsilon_hf_t(df: pd.DataFrame) -> pd.Series:
    """Age-corrected epsilon-Hf(t) from measured 176Hf/177Hf, 176Lu/177Hf, age(Ma)."""
    hf = _num(df, "hf176_hf177")
    lu_hf = _num(df, "lu176_hf177")
    age = _num(df, "age_Ma")
    t_yr = age * 1e6
    with np.errstate(over="ignore", invalid="ignore"):
        decay = np.exp(LAMBDA_LU * t_yr) - 1.0
    hf_t = hf - lu_hf * decay
    chur_t = CHUR_HF - CHUR_LU_HF * decay
    return 1e4 * (hf_t - chur_t) / chur_t


def thermometry_gap(tzr_bulk, ti_t_zircon) -> pd.Series:
    """Bulk zircon-saturation T minus zircon crystallisation T (degrees C).

    Large positive gaps indicate zircon growth substantially below saturation T;
    negative or anomalous gaps flag inheritance, disequilibrium, or bad pairing.
    """
    bulk = pd.to_numeric(pd.Series(tzr_bulk), errors="coerce")
    zircon = pd.to_numeric(pd.Series(ti_t_zircon), errors="coerce")
    return bulk - zircon


def oxygen_isotope(df: pd.DataFrame) -> pd.Series:
    """Return zircon delta-18O from common source-column aliases."""
    for name in ("d18O", "delta18O", "do18m", "do18n"):
        if name in df.columns:
            return _num(df, name)
    return pd.Series(np.nan, index=df.index)


def inheritance_fraction(
    zircon_age, host_age, tolerance_ma: float = 50.0
) -> pd.Series:
    """Flag zircon analyses older than their host by more than ``tolerance_ma``."""
    zircon = pd.to_numeric(pd.Series(zircon_age), errors="coerce")
    host = pd.to_numeric(pd.Series(host_age), errors="coerce")
    return (zircon > host + tolerance_ma).where(zircon.notna() & host.notna())


def ree_shape_features(df: pd.DataFrame) -> pd.DataFrame:
    """REE-pattern shape: anomalies + slopes (log-normalised)."""
    out = pd.DataFrame(index=df.index)
    sm, eu, gd = _num(df, "Sm"), _num(df, "Eu"), _num(df, "Gd")
    la, ce, pr, nd = _num(df, "La"), _num(df, "Ce"), _num(df, "Pr"), _num(df, "Nd")
    yb, dy = _num(df, "Yb"), _num(df, "Dy")
    with np.errstate(invalid="ignore"):
        out["Eu_EuStar"] = eu / np.sqrt(sm * gd)
        out["Ce_CeStar"] = ce / np.sqrt(la * pr)
        out["Yb_Gd"] = yb / gd
        out["Dy_Yb"] = dy / yb
        out["Sm_La"] = sm / la
    return out.replace([np.inf, -np.inf], np.nan)


def build_zircon_features(df: pd.DataFrame) -> pd.DataFrame:
    """Assemble the full zircon-scale feature set (REE shape + Ti-T + eHf)."""
    out = ree_shape_features(df)
    out["TiT_C"] = ti_in_zircon_t(df)
    out["eHf"] = epsilon_hf_t(df)
    out["d18O"] = oxygen_isotope(df)
    out["age_Ma"] = _num(df, "age_Ma")
    if "TZr_best" in df.columns:
        out["TZr_Ti_gap_C"] = thermometry_gap(df["TZr_best"], out["TiT_C"])
    if "host_age_Ma" in df.columns:
        out["inherited_core"] = inheritance_fraction(
            out["age_Ma"], df["host_age_Ma"]
        ).astype(float)
    return out


def aggregate_zircon_by_sample(
    df: pd.DataFrame, sample_col: str = "sample"
) -> pd.DataFrame:
    """Aggregate grain-scale features to one row per whole-rock sample.

    Medians represent the central magmatic population; standard deviations and
    age ranges expose mixed populations, inheritance, and protracted growth.
    """
    if sample_col not in df.columns:
        raise ValueError(f"Missing zircon sample identifier column: {sample_col}")
    features = build_zircon_features(df)
    features[sample_col] = df[sample_col].values
    value_cols = [c for c in ("TiT_C", "eHf", "d18O", "age_Ma", "inherited_core")
                  if c in features.columns]
    grouped = features.groupby(sample_col, dropna=False)
    parts = []
    for col in value_cols:
        stats = grouped[col].agg(["median", "std", "count"])
        stats.columns = [f"zircon_{col}_{name}" for name in stats.columns]
        parts.append(stats)
    age_range = grouped["age_Ma"].agg(lambda s: s.max() - s.min()).rename(
        "zircon_age_range_Ma"
    )
    out = pd.concat(parts + [age_range], axis=1).reset_index()
    if "inherited_core" in features.columns:
        inherited = grouped["inherited_core"].mean().rename(
            "zircon_inherited_fraction"
        )
        out = out.merge(inherited.reset_index(), on=sample_col, how="left")
    return out


def merge_zircon_features(
    whole_rock: pd.DataFrame,
    zircon: pd.DataFrame,
    whole_rock_sample_col: str = "sample",
    zircon_sample_col: str = "sample",
) -> pd.DataFrame:
    """Left-join sample-aggregated zircon features onto whole-rock analyses."""
    aggregate = aggregate_zircon_by_sample(zircon, zircon_sample_col)
    if zircon_sample_col != whole_rock_sample_col:
        aggregate = aggregate.rename(columns={zircon_sample_col: whole_rock_sample_col})
    return whole_rock.merge(aggregate, on=whole_rock_sample_col, how="left")
