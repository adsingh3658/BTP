"""Zircon Saturation Thermometry (ZST) calibrations.

Every function returns the zircon saturation temperature T_Zr in degrees Celsius,
computed by inverting the published solubility model for a measured whole-rock
[Zr] (ppm) and the relevant melt-composition parameter(s).

Calibrations
------------
* Watson & Harrison (1983)   -- founding metaluminous calibration.
* Boehnke et al. (2013)      -- community-default recalibration.
* Gervasoni et al. (2016)    -- aluminous/peralkaline extension (uses G).
* Crisp & Berry (2022)       -- unified model with P, H2O and optical-basicity terms.
* Watson, Wark & Thomas (2006) Ti-in-zircon thermometer (companion, in-situ).

Notes
-----
Coefficients were verified against the primary-source PDFs (Watson & Harrison
1983; Boehnke et al. 2013; Gervasoni et al. 2016; Crisp & Berry 2022) and match
the published forms. D_Zr = 496000 / [Zr]_melt for the Watson-Harrison / Boehnke
family.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .constants import ZR_IN_ZIRCON_PPM, KELVIN

ArrayLike = "pd.Series | np.ndarray | float"


def _as_array(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def _safe_log_dzr(zr_ppm) -> np.ndarray:
    """ln(D_Zr) = ln(496000 / [Zr]_melt), guarding against non-positive Zr."""
    zr = _as_array(zr_ppm)
    zr = np.where(zr > 0, zr, np.nan)
    return np.log(ZR_IN_ZIRCON_PPM / zr)


def tzr_watson_harrison(zr_ppm, M) -> np.ndarray:
    """Watson & Harrison (1983): ln D_Zr = -3.80 - 0.85(M-1) + 12900/T(K).

    Inversion: T(K) = 12900 / [ln D_Zr + 3.80 + 0.85 (M - 1)].
    """
    ln_dzr = _safe_log_dzr(zr_ppm)
    M = _as_array(M)
    denom = ln_dzr + 3.80 + 0.85 * (M - 1.0)
    t_k = 12900.0 / denom
    return t_k - KELVIN


def tzr_boehnke(zr_ppm, M) -> np.ndarray:
    """Boehnke et al. (2013): ln D_Zr = 10108/T(K) - 1.16(M-1) - 1.48.

    Inversion: T(K) = 10108 / [ln D_Zr + 1.16(M-1) + 1.48].
    """
    ln_dzr = _safe_log_dzr(zr_ppm)
    M = _as_array(M)
    denom = ln_dzr + 1.16 * (M - 1.0) + 1.48
    t_k = 10108.0 / denom
    return t_k - KELVIN


def tzr_gervasoni(zr_ppm, G) -> np.ndarray:
    """Gervasoni et al. (2016): ln[Zr]_melt = 4.29 - 1.35 ln(G) + 0.0056 T(degC).

    Solved directly for T(degC): T = (ln[Zr] - 4.29 + 1.35 ln G) / 0.0056.
    ``G`` is the Gervasoni composition parameter (see indices.gervasoni_g).
    """
    zr = _as_array(zr_ppm)
    zr = np.where(zr > 0, zr, np.nan)
    G = _as_array(G)
    G = np.where(G > 0, G, np.nan)
    return (np.log(zr) - 4.29 + 1.35 * np.log(G)) / 0.0056


def tzr_crisp(
    zr_ppm,
    optical_basicity,
    pressure_gpa=0.3,
    water_wt=None,
) -> np.ndarray:
    """Crisp & Berry (2022) unified model.

    log10([Zr]) = 0.96 - 5790/T(K) - 1.28 P + 12.39 Lambda
                  + 0.83 xH2O + 2.06 P Lambda

    where P is pressure in GPa, Lambda is melt optical basicity, and xH2O is the
    melt water content (mole fraction proxy; wt% H2O/100 used when only wt% known).
    Solved for T(K) then returned in degrees Celsius.
    """
    zr = _as_array(zr_ppm)
    zr = np.where(zr > 0, zr, np.nan)
    lam = _as_array(optical_basicity)
    P = _as_array(pressure_gpa)
    if water_wt is None:
        xh2o = 0.0
    else:
        xh2o = _as_array(water_wt) / 100.0

    log_zr = np.log10(zr)
    # Move all non-T terms to the RHS: 5790/T = 0.96 - 1.28P + 12.39*Lam
    #                                          + 0.83*xH2O + 2.06*P*Lam - log_zr
    rhs = (0.96 - 1.28 * P + 12.39 * lam + 0.83 * xh2o + 2.06 * P * lam) - log_zr
    t_k = 5790.0 / rhs
    return t_k - KELVIN


def ti_in_zircon_temperature(ti_ppm, a_sio2=1.0, a_tio2=1.0) -> np.ndarray:
    """Watson, Wark & Thomas (2006) Ti-in-zircon thermometer.

    log10([Ti]_zircon) = 5.711 - 4800/T(K) - log a_SiO2 - log a_TiO2

    Returns crystallisation temperature in degrees Celsius. ``a_TiO2`` should be
    the rutile-referenced activity (1.0 if rutile present; typically 0.5-0.7 in
    rutile-absent granites).
    """
    ti = _as_array(ti_ppm)
    ti = np.where(ti > 0, ti, np.nan)
    a_sio2 = _as_array(a_sio2)
    a_tio2 = _as_array(a_tio2)
    denom = 5.711 - np.log10(ti) - np.log10(a_sio2) - np.log10(a_tio2)
    t_k = 4800.0 / denom
    return t_k - KELVIN


def route_calibration(asi_values, pa_values) -> np.ndarray:
    """Return the recommended calibration name per sample (the 'calibration router').

    * peralkaline (PA > 0)                 -> 'gervasoni'
    * strongly peraluminous (ASI > 1.3)    -> 'crisp'
    * otherwise (metaluminous/weakly peral.)-> 'boehnke'
    """
    asi_values = _as_array(asi_values)
    pa_values = _as_array(pa_values)
    out = np.full(asi_values.shape, "boehnke", dtype=object)
    out[asi_values > 1.3] = "crisp"
    out[pa_values > 0.0] = "gervasoni"
    return out


def compute_all_tzr(
    zr_ppm,
    indices: pd.DataFrame,
    pressure_gpa: float = 0.3,
    water_wt=None,
) -> pd.DataFrame:
    """Compute T_Zr under every calibration plus the routed best estimate.

    Parameters
    ----------
    zr_ppm:
        Whole-rock Zr concentration (ppm).
    indices:
        DataFrame produced by :func:`zst_classifier.indices.compute_indices`
        (must contain M, G, ASI, PA, optical_basicity).
    pressure_gpa, water_wt:
        Optional physical inputs for the Crisp & Berry (2022) model.

    Returns
    -------
    DataFrame with per-calibration T_Zr (degC), the routed ``TZr_best``,
    the selected calibration name, and the Boehnke-vs-Gervasoni divergence
    (a diagnostic feature that is large for peralkaline A-types).
    """
    idx = indices
    out = pd.DataFrame(index=idx.index)
    out["TZr_watson_harrison"] = tzr_watson_harrison(zr_ppm, idx["M"])
    out["TZr_boehnke"] = tzr_boehnke(zr_ppm, idx["M"])
    out["TZr_gervasoni"] = tzr_gervasoni(zr_ppm, idx["G"])
    out["TZr_crisp"] = tzr_crisp(
        zr_ppm, idx["optical_basicity"], pressure_gpa=pressure_gpa, water_wt=water_wt
    )
    out["TZr_ti_crisp_divergence"] = out["TZr_boehnke"] - out["TZr_gervasoni"]

    route = route_calibration(idx["ASI"].to_numpy(), idx["PA"].to_numpy())
    out["calibration"] = route
    best = np.where(
        route == "gervasoni",
        out["TZr_gervasoni"],
        np.where(route == "crisp", out["TZr_crisp"], out["TZr_boehnke"]),
    )
    out["TZr_best"] = best
    return out
