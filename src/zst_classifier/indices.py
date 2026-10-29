"""Petrological indices computed from whole-rock major-element oxides (wt%).

These indices encode the melt-structure physics that controls Zr solubility and
distinguishes I/S/A-type granites. They are used both directly as ML features and
as inputs to the Zircon Saturation Thermometry (ZST) calibrations in
:mod:`zst_classifier.calibrations`.

Index reference
---------------
* ``M``        : Watson & Harrison (1983) melt-composition parameter
                 M = (Na + K + 2Ca) / (Al * Si)  [cation fractions]
* ``ASI``      : Aluminium Saturation Index, molar Al2O3/(CaO + Na2O + K2O),
                 with optional apatite (P) correction.
* ``MALI``     : Modified Alkali-Lime Index, Na2O + K2O - CaO (wt%) — Frost et al. (2001).
* ``PA``       : Peralkalinity index, (Na + K - Al)/Al [cations] — Gervasoni et al. (2016).
* ``G``        : Gervasoni et al. (2016) composition parameter for their calibration.
* ``optical_basicity`` (Lambda): Duffy melt optical basicity — Crisp & Berry (2022).
* ``FeOt_MgO`` : FeO(total)/MgO ratio — A-type discriminant (Whalen et al. 1987).
* ``FeNumber`` : FeOt/(FeOt + MgO) — Frost et al. (2001) Fe* index.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .constants import (
    OXIDE_MOLAR_MASS,
    CATIONS_PER_OXIDE,
    OXYGENS_PER_OXIDE,
    OPTICAL_BASICITY,
)

# Fe2O3 -> FeO conversion factor (molar mass FeO / (0.5 * molar mass Fe2O3)).
_FE2O3_TO_FEO = OXIDE_MOLAR_MASS["FeO"] / (0.5 * OXIDE_MOLAR_MASS["Fe2O3"])


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    """Return an oxide column as float, treating missing columns as 0 wt%."""
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").fillna(0.0)
    return pd.Series(0.0, index=df.index)


def feo_total(df: pd.DataFrame) -> pd.Series:
    """Total iron expressed as FeO (wt%), combining FeO and Fe2O3 columns."""
    return _col(df, "FeO") + _FE2O3_TO_FEO * _col(df, "Fe2O3")


def cation_moles(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Cation moles per 100 g for each element (not normalised)."""
    moles: dict[str, pd.Series] = {}
    # Iron is handled as total FeO to keep the cation budget internally consistent.
    feo_t = feo_total(df)
    for oxide, mm in OXIDE_MOLAR_MASS.items():
        if oxide in ("Fe2O3", "FeO", "H2O"):
            continue
        wt = _col(df, oxide)
        moles_oxide = wt / mm
        element = oxide
        moles[element] = moles_oxide * CATIONS_PER_OXIDE[oxide]
    moles["FeOt"] = feo_t / OXIDE_MOLAR_MASS["FeO"]
    return moles


def _element_cations(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Return cation moles keyed by element symbol (Si, Al, Ca, Na, K, ...)."""
    m = cation_moles(df)
    return {
        "Si": m["SiO2"],
        "Ti": m["TiO2"],
        "Al": m["Al2O3"],
        "Mn": m["MnO"],
        "Mg": m["MgO"],
        "Ca": m["CaO"],
        "Na": m["Na2O"],
        "K": m["K2O"],
        "P": m["P2O5"],
        "Fe": m["FeOt"],
    }


def m_parameter(df: pd.DataFrame) -> pd.Series:
    """Watson & Harrison (1983) M = (Na + K + 2Ca) / (Al * Si), cation fractions.

    Cation moles are normalised to fractions before forming the ratio, following
    the standard convention so that M is dimensionless and calibration-compatible.
    """
    e = _element_cations(df)
    total = sum(e.values())
    total = total.replace(0.0, np.nan)
    na, k, ca, al, si = (e["Na"] / total, e["K"] / total, e["Ca"] / total,
                         e["Al"] / total, e["Si"] / total)
    denom = (al * si).replace(0.0, np.nan)
    return (na + k + 2.0 * ca) / denom


def asi(df: pd.DataFrame, apatite_correction: bool = True) -> pd.Series:
    """Aluminium Saturation Index = molar Al2O3 / (CaO + Na2O + K2O).

    With ``apatite_correction`` the CaO bound in apatite is removed using
    (Ca - 1.67 * P), the standard correction, preventing spurious metaluminous
    classification of P-rich S-types.
    """
    e = _element_cations(df)
    al = e["Al"] / 2.0  # back to Al2O3 molar units
    ca = e["Ca"]
    if apatite_correction:
        ca = (ca - 1.67 * e["P"]).clip(lower=0.0)
    denom = (ca + e["Na"] + e["K"]) / 2.0  # to oxide-molar basis
    denom = denom.replace(0.0, np.nan)
    return al / denom


def peralkalinity_index(df: pd.DataFrame) -> pd.Series:
    """PA = (Na + K - Al) / Al  [cation moles]. Positive => peralkaline."""
    e = _element_cations(df)
    al = e["Al"].replace(0.0, np.nan)
    return (e["Na"] + e["K"] - e["Al"]) / al


def gervasoni_g(df: pd.DataFrame) -> pd.Series:
    """Gervasoni et al. (2016) G = (3*Al2O3 + SiO2)/(Na2O + K2O + CaO + MgO + FeO).

    Computed on an oxide-molar basis, as defined by the authors.
    """
    def oxmol(name: str) -> pd.Series:
        return _col(df, name) / OXIDE_MOLAR_MASS[name]

    al2o3 = oxmol("Al2O3")
    sio2 = oxmol("SiO2")
    na2o = oxmol("Na2O")
    k2o = oxmol("K2O")
    cao = oxmol("CaO")
    mgo = oxmol("MgO")
    feo = feo_total(df) / OXIDE_MOLAR_MASS["FeO"]
    denom = (na2o + k2o + cao + mgo + feo).replace(0.0, np.nan)
    return (3.0 * al2o3 + sio2) / denom


def optical_basicity(df: pd.DataFrame, water_wt: pd.Series | float = 0.0) -> pd.Series:
    """Melt optical basicity Lambda (Duffy) from oxide composition.

    Lambda = sum(X_i * n_O_i * Lambda_i) / sum(X_i * n_O_i)
    where X_i is oxide mole fraction and n_O_i the oxygens per formula unit.
    Optional dissolved ``water_wt`` (wt% H2O) is included when available.
    """
    oxide_mol: dict[str, pd.Series] = {}
    for oxide in OXIDE_MOLAR_MASS:
        if oxide == "H2O":
            continue
        if oxide == "FeO":
            oxide_mol["FeO"] = feo_total(df) / OXIDE_MOLAR_MASS["FeO"]
        elif oxide == "Fe2O3":
            continue
        else:
            oxide_mol[oxide] = _col(df, oxide) / OXIDE_MOLAR_MASS[oxide]

    if isinstance(water_wt, (int, float)):
        water_series = pd.Series(float(water_wt), index=df.index)
    else:
        water_series = pd.to_numeric(water_wt, errors="coerce").fillna(0.0)
    oxide_mol["H2O"] = water_series / OXIDE_MOLAR_MASS["H2O"]

    numerator = pd.Series(0.0, index=df.index)
    denominator = pd.Series(0.0, index=df.index)
    for oxide, mol in oxide_mol.items():
        n_o = OXYGENS_PER_OXIDE[oxide]
        lam = OPTICAL_BASICITY[oxide]
        contribution = mol * n_o
        numerator = numerator + contribution * lam
        denominator = denominator + contribution
    denominator = denominator.replace(0.0, np.nan)
    return numerator / denominator


def feot_mgo(df: pd.DataFrame) -> pd.Series:
    """FeO(total)/MgO ratio (Whalen et al. 1987 A-type discriminant)."""
    mgo = _col(df, "MgO").replace(0.0, np.nan)
    return feo_total(df) / mgo


def fe_number(df: pd.DataFrame) -> pd.Series:
    """Fe* = FeOt/(FeOt + MgO) — Frost et al. (2001)."""
    feo_t = feo_total(df)
    denom = (feo_t + _col(df, "MgO")).replace(0.0, np.nan)
    return feo_t / denom


def mali(df: pd.DataFrame) -> pd.Series:
    """Modified Alkali-Lime Index = Na2O + K2O - CaO (wt%)."""
    return _col(df, "Na2O") + _col(df, "K2O") - _col(df, "CaO")


def compute_indices(df: pd.DataFrame, water_wt: pd.Series | float = 0.0) -> pd.DataFrame:
    """Compute the full suite of petrological indices for each sample.

    Parameters
    ----------
    df:
        Whole-rock major-element oxides in wt% using canonical column names.
    water_wt:
        Optional dissolved H2O (wt%) column or scalar used for optical basicity.

    Returns
    -------
    DataFrame with columns: M, ASI, ASI_no_apatite, MALI, PA, G,
    optical_basicity, FeOt, FeOt_MgO, FeNumber.
    """
    out = pd.DataFrame(index=df.index)
    out["M"] = m_parameter(df)
    out["ASI"] = asi(df, apatite_correction=True)
    out["ASI_no_apatite"] = asi(df, apatite_correction=False)
    out["MALI"] = mali(df)
    out["PA"] = peralkalinity_index(df)
    out["G"] = gervasoni_g(df)
    out["optical_basicity"] = optical_basicity(df, water_wt=water_wt)
    out["FeOt"] = feo_total(df)
    out["FeOt_MgO"] = feot_mgo(df)
    out["FeNumber"] = fe_number(df)
    return out
