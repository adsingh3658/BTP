"""Synthetic granite geochemistry generator for demos, tests, and pipeline smoke-checks.

Produces geologically plausible I/S/A-type whole-rock analyses with realistic
correlations (S-types peraluminous and cool, A-types HFSE-rich and hot, I-types
metaluminous and intermediate-T). This lets the pipeline run end-to-end without
requiring a download of GEOROC/GGGOD, and gives tests deterministic fixtures.

Synthetic data is NOT a substitute for the real benchmark datasets in
``datasets.py`` — it exists only so the code is runnable out of the box.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _draw(rng, mean, sd, lo, hi, n):
    return np.clip(rng.normal(mean, sd, n), lo, hi)


def make_synthetic_granites(
    n_per_class: int = 200, random_state: int = 42, n_terranes: int = 12
) -> pd.DataFrame:
    """Generate a balanced synthetic dataset of I/S/A granites.

    Returns a DataFrame with major oxides (wt%), key trace elements (ppm),
    a ``true_label`` column, and a ``terrane`` group column for spatial CV.
    """
    rng = np.random.default_rng(random_state)
    frames = []

    specs = {
        "I": dict(
            sio2=(67, 4), al2o3=(15.0, 1.0), cao=(3.5, 1.0), na2o=(3.4, 0.4),
            k2o=(3.2, 0.6), mgo=(1.6, 0.7), feo=(3.2, 1.0), tio2=(0.5, 0.2),
            p2o5=(0.15, 0.05), zr=(180, 60), nb=(10, 4), ce=(55, 20), y=(25, 8),
            ga=(17, 3), th=(15, 6), u=(3, 1.2), yb=(2.4, 0.8), ta=(0.9, 0.3),
            hf=(5, 1.5), la=(28, 10), pr=(6.0, 2.0), nd=(25, 8), sm=(5.0, 1.5),
            eu=(1.0, 0.3), gd=(4.0, 1.2), rb=(140, 40), sr=(300, 90), ba=(600, 180),
        ),
        "S": dict(
            sio2=(71, 3), al2o3=(15.6, 1.0), cao=(1.6, 0.6), na2o=(2.6, 0.4),
            k2o=(4.2, 0.7), mgo=(1.0, 0.5), feo=(2.4, 0.8), tio2=(0.45, 0.2),
            p2o5=(0.22, 0.08), zr=(140, 45), nb=(11, 4), ce=(60, 22), y=(22, 7),
            ga=(17, 3), th=(16, 6), u=(3.5, 1.4), yb=(2.1, 0.7), ta=(1.0, 0.35),
            hf=(4.2, 1.3), la=(30, 11), pr=(6.5, 2.0), nd=(27, 9), sm=(5.0, 1.5),
            eu=(0.7, 0.25), gd=(4.2, 1.2), rb=(200, 50), sr=(120, 50), ba=(400, 150),
        ),
        "A": dict(
            sio2=(73, 3), al2o3=(13.2, 1.0), cao=(1.1, 0.5), na2o=(3.9, 0.5),
            k2o=(4.6, 0.6), mgo=(0.3, 0.2), feo=(3.0, 1.0), tio2=(0.35, 0.18),
            p2o5=(0.05, 0.03), zr=(520, 180), nb=(38, 14), ce=(160, 55), y=(75, 25),
            ga=(24, 4), th=(28, 10), u=(5.5, 2.0), yb=(6.5, 2.2), ta=(2.6, 0.9),
            hf=(13, 4), la=(80, 28), pr=(18, 6), nd=(70, 22), sm=(13, 4),
            eu=(0.8, 0.3), gd=(12, 4), rb=(220, 60), sr=(30, 20), ba=(150, 90),
        ),
    }

    for label, s in specs.items():
        n = n_per_class
        d = {
            "SiO2": _draw(rng, *s["sio2"], 55, 78, n),
            "TiO2": _draw(rng, *s["tio2"], 0.02, 1.5, n),
            "Al2O3": _draw(rng, *s["al2o3"], 10, 18, n),
            "FeO": _draw(rng, *s["feo"], 0.3, 8, n),
            "MnO": _draw(rng, 0.06, 0.03, 0.0, 0.3, n),
            "MgO": _draw(rng, *s["mgo"], 0.02, 4, n),
            "CaO": _draw(rng, *s["cao"], 0.2, 6, n),
            "Na2O": _draw(rng, *s["na2o"], 1.5, 6, n),
            "K2O": _draw(rng, *s["k2o"], 1.5, 6, n),
            "P2O5": _draw(rng, *s["p2o5"], 0.0, 0.5, n),
            "Zr": _draw(rng, *s["zr"], 40, 1200, n),
            "Nb": _draw(rng, *s["nb"], 1, 120, n),
            "Ce": _draw(rng, *s["ce"], 5, 400, n),
            "Y": _draw(rng, *s["y"], 3, 200, n),
            "Ga": _draw(rng, *s["ga"], 8, 40, n),
            "Th": _draw(rng, *s["th"], 1, 80, n),
            "U": _draw(rng, *s["u"], 0.3, 20, n),
            "Yb": _draw(rng, *s["yb"], 0.3, 20, n),
            "Ta": _draw(rng, *s["ta"], 0.1, 10, n),
            "Hf": _draw(rng, *s["hf"], 1, 40, n),
            "La": _draw(rng, *s["la"], 3, 250, n),
            "Pr": _draw(rng, *s["pr"], 0.5, 60, n),
            "Nd": _draw(rng, *s["nd"], 2, 250, n),
            "Sm": _draw(rng, *s["sm"], 0.5, 60, n),
            "Eu": _draw(rng, *s["eu"], 0.05, 8, n),
            "Gd": _draw(rng, *s["gd"], 0.5, 60, n),
            "Rb": _draw(rng, *s["rb"], 10, 500, n),
            "Sr": _draw(rng, *s["sr"], 5, 900, n),
            "Ba": _draw(rng, *s["ba"], 5, 2000, n),
        }
        frame = pd.DataFrame(d)
        frame["true_label"] = label
        # Assign a terrane group so spatial CV has meaningful groupings.
        frame["terrane"] = rng.integers(0, n_terranes, size=n)
        frame["terrane"] = label + "_T" + frame["terrane"].astype(str)
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True)
    # Add small Fe2O3 component and LOI so QA/QC has realistic inputs.
    data["Fe2O3"] = data["FeO"] * 0.15
    data["FeO"] = data["FeO"] * 0.85
    data["LOI"] = np.clip(rng.normal(0.8, 0.4, len(data)), 0.0, 3.0)
    # Emplacement age (Ma) so the secular/deep-time feature and Precambrian flag
    # have realistic inputs (mostly Phanerozoic with a Precambrian tail).
    data["age_Ma"] = np.clip(rng.lognormal(mean=5.7, sigma=0.7, size=len(data)), 5.0, 3000.0)
    return data.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
