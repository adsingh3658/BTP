"""Physics-informed feature engineering (Stage 3 of the pipeline).

Turns raw whole-rock geochemistry into the model-ready feature table, combining:

* petrological indices (melt-structure physics),
* multi-calibration T_Zr with Monte-Carlo uncertainty,
* process flags that encode the Part 3 confounds (inheritance risk, fractionation
  stage, zircon saturation index, contamination-sensitive trace ratios),
* optional isotopic features when present.

The goal is that the ML layer sees geologically meaningful, confound-aware
features rather than raw oxides alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .indices import compute_indices
from .calibrations import compute_all_tzr, ti_in_zircon_temperature
from .constants import CHONDRITE_REE

# Trace-element columns that carry source / contamination / redox information.
TRACE_RATIO_INPUTS = ("Nb", "Ta", "Th", "U", "Yb", "Ce", "La", "Y", "Zr", "Hf", "Ga")


def _num(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce")
    return pd.Series(np.nan, index=df.index)


def trace_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Contamination-, source-, and redox-sensitive trace-element ratios.

    Covers the A-type HFSE discriminants (Whalen 1987) plus the ratios the ML
    literature repeatedly ranks as top I/S/A features (Hf, Nb/Ta, U/Yb, Th/U,
    K2O/Na2O, Rb/Sr — Belousova 2002; Math. Geosciences 2024; Geology in China
    2025).
    """
    out = pd.DataFrame(index=df.index)
    nb, ta = _num(df, "Nb"), _num(df, "Ta")
    th, u = _num(df, "Th"), _num(df, "U")
    yb = _num(df, "Yb")
    ce, la = _num(df, "Ce"), _num(df, "La")
    y, zr = _num(df, "Y"), _num(df, "Zr")
    hf = _num(df, "Hf")
    ga, al = _num(df, "Ga"), _num(df, "Al2O3")
    rb, sr = _num(df, "Rb"), _num(df, "Sr")
    ba = _num(df, "Ba")
    k2o, na2o = _num(df, "K2O"), _num(df, "Na2O")
    nb2 = _num(df, "Nb")

    out["Nb_Ta"] = nb / ta.replace(0.0, np.nan)
    out["Th_U"] = th / u.replace(0.0, np.nan)
    out["U_Yb"] = u / yb.replace(0.0, np.nan)
    out["Ce_Y"] = ce / y.replace(0.0, np.nan)
    out["Zr_Hf"] = zr / hf.replace(0.0, np.nan)
    out["Rb_Sr"] = rb / sr.replace(0.0, np.nan)
    out["K2O_Na2O"] = k2o / na2o.replace(0.0, np.nan)
    # Hf, Sr, Ba passed through directly (Hf = Belousova's single strongest
    # discriminant; low Sr/Ba are canonical A-type markers).
    out["Hf"] = hf
    out["Sr"] = sr
    out["Ba"] = ba
    # 10000*Ga/Al (Whalen A-type discriminant); Al from Al2O3 wt% -> elemental proxy.
    al_elem = al * (2 * 26.982) / 101.961
    out["Ga_Al_x1e4"] = 1.0e4 * ga / al_elem.replace(0.0, np.nan)
    # Zr+Nb+Ce+Y (Whalen 1987 A-type sum, ppm).
    out["Zr_Nb_Ce_Y"] = zr.fillna(0) + nb2.fillna(0) + ce.fillna(0) + y.fillna(0)
    return out


def _chondrite_normalise(series: pd.Series, element: str) -> pd.Series:
    return series / CHONDRITE_REE[element]


def ree_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Ce/Ce* and Eu/Eu* chondrite-normalised anomalies (redox + feldspar proxies).

    * Eu/Eu* = Eu_N / sqrt(Sm_N * Gd_N) — feldspar fractionation / A-type marker.
    * Ce/Ce* = Ce_N / sqrt(La_N * Pr_N) — magmatic redox proxy (falls back to a
      La-Nd interpolation when Pr is unavailable).

    Both are top-ranked discriminators in the zircon/granite ML literature. Rows
    lacking the required REE return NaN (tolerated natively by tree models).
    """
    out = pd.DataFrame(index=df.index)

    sm, eu, gd = _num(df, "Sm"), _num(df, "Eu"), _num(df, "Gd")
    sm_n = _chondrite_normalise(sm, "Sm")
    eu_n = _chondrite_normalise(eu, "Eu")
    gd_n = _chondrite_normalise(gd, "Gd")
    with np.errstate(invalid="ignore"):
        eu_star = np.sqrt(sm_n * gd_n)
    out["Eu_EuStar"] = eu_n / eu_star.replace(0.0, np.nan)

    la, ce, pr, nd = _num(df, "La"), _num(df, "Ce"), _num(df, "Pr"), _num(df, "Nd")
    la_n = _chondrite_normalise(la, "La")
    ce_n = _chondrite_normalise(ce, "Ce")
    pr_n = _chondrite_normalise(pr, "Pr")
    nd_n = _chondrite_normalise(nd, "Nd")
    with np.errstate(invalid="ignore"):
        ce_star = np.sqrt(la_n * pr_n)
        # Fallback interpolation when Pr is missing: geometric mean of La and Nd.
        ce_star_fallback = np.sqrt(la_n * nd_n)
    ce_star_final = ce_star.where(pr.notna(), ce_star_fallback)
    out["Ce_CeStar"] = ce_n / ce_star_final.replace(0.0, np.nan)
    return out


def redox_ratio(df: pd.DataFrame) -> pd.Series:
    """Fe2O3/FeO oxidation proxy (magnetite- vs ilmenite-series; Part 3, Factor 8).

    Higher values indicate more oxidised (magnetite-series, typically I-type)
    magmas. NaN where the two iron oxides are not reported separately.
    """
    fe2o3 = _num(df, "Fe2O3")
    feo = _num(df, "FeO")
    return fe2o3 / feo.replace(0.0, np.nan)


def zircon_saturation_index(
    zr_ppm: pd.Series, indices: pd.DataFrame, t_ref_c: float = 800.0
) -> pd.Series:
    """ZSI = measured Zr / Zr predicted at a reference temperature (Boehnke).

    ZSI ~ 1 near saturation; << 1 suggests undersaturation, >> 1 suggests excess
    Zr from inheritance/restite or accumulation. A dimensionless saturation state.
    """
    from .constants import ZR_IN_ZIRCON_PPM, KELVIN

    M = indices["M"].to_numpy()
    t_k = t_ref_c + KELVIN
    ln_dzr = 10108.0 / t_k - 1.16 * (M - 1.0) - 1.48
    zr_pred = ZR_IN_ZIRCON_PPM / np.exp(ln_dzr)
    return pd.to_numeric(zr_ppm, errors="coerce") / zr_pred


def inheritance_risk_score(
    df: pd.DataFrame, indices: pd.DataFrame, tzr: pd.DataFrame
) -> pd.Series:
    """Heuristic 0-1 inheritance/restite risk flag (Part 3, Factor 4).

    Combines three literature signals that a cold, inheritance-rich (typically
    S-type) sample tends to show:
      * strong peraluminosity / normative corundum (ASI high),
      * anomalously low routed T_Zr,
      * excess Zr relative to saturation (high ZSI) at high SiO2.
    """
    asi = indices["ASI"]
    tzr_best = tzr["TZr_best"]
    zsi = df["ZSI"] if "ZSI" in df.columns else zircon_saturation_index(_num(df, "Zr"), indices)

    # Normalise each signal to ~[0, 1].
    s_asi = ((asi - 1.0) / 0.3).clip(0.0, 1.0)
    s_cold = ((800.0 - tzr_best) / 100.0).clip(0.0, 1.0)
    s_excess = ((zsi - 1.5) / 2.0).clip(0.0, 1.0)
    score = (0.4 * s_asi + 0.4 * s_cold + 0.2 * s_excess).clip(0.0, 1.0)
    return score.fillna(0.0)


def sio2_bin(df: pd.DataFrame) -> pd.Series:
    """Fractionation-stage bin from SiO2 (Part 3, Factor 5).

    Above ~72-75 wt% SiO2, T_Zr trends are strongly fractionation-controlled and
    should be interpreted per-bin rather than on a single global trend.
    """
    sio2 = _num(df, "SiO2")
    bins = [-np.inf, 65.0, 70.0, 73.0, 75.0, np.inf]
    labels = ["intermediate", "felsic_low", "felsic_mid", "felsic_high", "highly_fractionated"]
    return pd.cut(sio2, bins=bins, labels=labels)


def monte_carlo_tzr(
    df: pd.DataFrame,
    indices: pd.DataFrame,
    n_draws: int = 200,
    zr_rel_err: float = 0.03,
    oxide_rel_err: float = 0.02,
    pressure_gpa: float = 0.3,
    random_state: int | None = 42,
) -> pd.DataFrame:
    """Propagate analytical error into the routed T_Zr via Monte-Carlo resampling.

    Perturbs Zr and major oxides by realistic relative error, recomputes indices
    and the routed T_Zr each draw, and returns the mean and std as two features.
    """
    rng = np.random.default_rng(random_state)
    zr = _num(df, "Zr").to_numpy()
    n = len(df)
    draws = np.empty((n_draws, n), dtype=float)

    oxide_cols = [c for c in ("SiO2", "Al2O3", "CaO", "Na2O", "K2O", "MgO", "FeO", "Fe2O3")
                  if c in df.columns]
    base_ox = df[oxide_cols].apply(pd.to_numeric, errors="coerce")

    for i in range(n_draws):
        zr_i = zr * (1.0 + rng.normal(0.0, zr_rel_err, size=n))
        ox_i = base_ox * (1.0 + rng.normal(0.0, oxide_rel_err, size=base_ox.shape))
        df_i = df.copy()
        df_i[oxide_cols] = ox_i
        idx_i = compute_indices(df_i)
        tzr_i = compute_all_tzr(zr_i, idx_i, pressure_gpa=pressure_gpa)
        draws[i, :] = tzr_i["TZr_best"].to_numpy()

    return pd.DataFrame(
        {
            "TZr_mc_mean": np.nanmean(draws, axis=0),
            "TZr_mc_std": np.nanstd(draws, axis=0),
        },
        index=df.index,
    )


def isotopic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Pass through isotopic tracers when present (Part 3, Factors 6-7)."""
    cols = ["epsilon_Nd", "epsilon_Hf", "delta18O", "Sr87_Sr86_i"]
    present = [c for c in cols if c in df.columns]
    if not present:
        return pd.DataFrame(index=df.index)
    return df[present].apply(pd.to_numeric, errors="coerce")


def zircon_population_features(df: pd.DataFrame) -> pd.DataFrame:
    """Pass through grain-population features aggregated by zircon sample."""
    present = [c for c in df.columns if c.startswith("zircon_")]
    if not present:
        return pd.DataFrame(index=df.index)
    return df[present].apply(pd.to_numeric, errors="coerce")


def direct_composition_features(df: pd.DataFrame) -> pd.DataFrame:
    """Expose the few raw oxides that carry first-order I/S/A signal directly.

    SiO2 lets tree models learn the T_Zr-vs-SiO2 fractionation interaction
    (Part 3, Factor 5) rather than relying on the coarse SiO2 bin alone, and
    P2O5 is a critical discriminator: phosphorus is incompatible-then-compatible
    (monazite/apatite saturation) in peraluminous S-type melts but behaves
    differently in I-types — models that drop P lose large accuracy (per the
    design synthesis). CaO/Na2O/K2O round out the alkali-lime signal.
    """
    cols = ("SiO2", "P2O5", "TiO2", "CaO", "Na2O", "K2O")
    out = pd.DataFrame(index=df.index)
    for c in cols:
        out[c] = _num(df, c)
    return out


def secular_features(df: pd.DataFrame) -> pd.DataFrame:
    """Emplacement-age passthrough for secular / deep-time robustness (Part 3, 3G).

    Archean magmas formed from hotter mantle and more mafic crust, systematically
    shifting T_Zr and the M range. Exposing ``age_Ma`` lets the model condition on
    geological time; the Precambrian flag is surfaced in the pipeline output.
    """
    out = pd.DataFrame(index=df.index)
    if "age_Ma" in df.columns:
        out["age_Ma"] = _num(df, "age_Ma")
    return out


def ti_in_zircon_feature(df: pd.DataFrame, a_sio2: float = 1.0, a_tio2: float = 0.7) -> pd.Series:
    """Ti-in-zircon crystallisation T (Watson et al. 2006) when in-situ Ti present.

    Complements bulk T_Zr with a crystal-scale temperature. ``a_TiO2`` defaults to
    0.7 for typically rutile-absent granites. Returns NaN when Ti is unavailable.
    """
    if "Ti_zircon" in df.columns:
        ti = _num(df, "Ti_zircon")
    elif "Ti" in df.columns:
        ti = _num(df, "Ti")
    else:
        return pd.Series(np.nan, index=df.index)
    return pd.Series(
        ti_in_zircon_temperature(ti.to_numpy(), a_sio2=a_sio2, a_tio2=a_tio2),
        index=df.index,
    )


def build_feature_table(
    df: pd.DataFrame,
    pressure_gpa: float = 0.3,
    water_wt=None,
    monte_carlo: bool = True,
    n_draws: int = 200,
    random_state: int | None = 42,
) -> pd.DataFrame:
    """Assemble the full physics-informed feature matrix for a set of samples.

    Parameters
    ----------
    df:
        Whole-rock geochemistry (major oxides wt% + trace elements ppm). Optional
        columns: LOI, isotopes, Ti (for Ti-in-zircon), H2O.
    pressure_gpa, water_wt:
        Optional physical inputs for the Crisp & Berry (2022) calibration.
    monte_carlo:
        If True, add MC-propagated T_Zr mean/std (slower but recommended).

    Returns
    -------
    A single DataFrame of numeric + categorical features, indexed like ``df``.
    """
    indices = compute_indices(df, water_wt=water_wt if water_wt is not None else 0.0)
    tzr = compute_all_tzr(_num(df, "Zr"), indices, pressure_gpa=pressure_gpa, water_wt=water_wt)

    feats = pd.concat([indices, tzr.drop(columns=["calibration"])], axis=1)
    feats["calibration"] = tzr["calibration"].astype("category")

    ratios = trace_ratios(df)
    feats = pd.concat([feats, ratios], axis=1)

    ree = ree_anomalies(df)
    feats = pd.concat([feats, ree], axis=1)

    feats["Fe2O3_FeO"] = redox_ratio(df)
    if "Ti_zircon" in df.columns or "Ti" in df.columns:
        feats["TZr_ti_in_zircon"] = ti_in_zircon_feature(df)
        feats["TZr_Ti_gap_C"] = feats["TZr_best"] - feats["TZr_ti_in_zircon"]

    direct = direct_composition_features(df)
    feats = pd.concat([feats, direct], axis=1)

    feats["ZSI"] = zircon_saturation_index(_num(df, "Zr"), indices)
    df_with_zsi = df.copy()
    df_with_zsi["ZSI"] = feats["ZSI"]
    feats["inheritance_risk"] = inheritance_risk_score(df_with_zsi, indices, tzr)
    feats["sio2_bin"] = sio2_bin(df).astype("category")

    iso = isotopic_features(df)
    if not iso.empty:
        feats = pd.concat([feats, iso], axis=1)

    zircon = zircon_population_features(df)
    if not zircon.empty:
        feats = pd.concat([feats, zircon], axis=1)
        if "zircon_TiT_C_median" in zircon.columns:
            feats["TZr_Ti_gap_C"] = (
                feats["TZr_best"] - zircon["zircon_TiT_C_median"]
            )

    sec = secular_features(df)
    if not sec.empty:
        feats = pd.concat([feats, sec], axis=1)

    if monte_carlo:
        mc = monte_carlo_tzr(
            df, indices, n_draws=n_draws, pressure_gpa=pressure_gpa, random_state=random_state
        )
        feats = pd.concat([feats, mc], axis=1)

    return feats
