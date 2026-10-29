"""Chemistry constants: oxide molar masses, cations per oxide, oxygens per oxide,
and Duffy single-cation optical basicity values.

All major-element inputs across the package are expressed as oxide weight
percent using these canonical column names.
"""

from __future__ import annotations

# Canonical major-oxide column names used throughout the package (wt%).
MAJOR_OXIDES: tuple[str, ...] = (
    "SiO2",
    "TiO2",
    "Al2O3",
    "Fe2O3",
    "FeO",
    "MnO",
    "MgO",
    "CaO",
    "Na2O",
    "K2O",
    "P2O5",
)

# Molar mass of each oxide (g/mol).
OXIDE_MOLAR_MASS: dict[str, float] = {
    "SiO2": 60.083,
    "TiO2": 79.866,
    "Al2O3": 101.961,
    "Fe2O3": 159.687,
    "FeO": 71.844,
    "MnO": 70.937,
    "MgO": 40.304,
    "CaO": 56.077,
    "Na2O": 61.979,
    "K2O": 94.196,
    "P2O5": 141.944,
    "H2O": 18.015,
}

# Number of cations contributed per oxide formula unit.
CATIONS_PER_OXIDE: dict[str, int] = {
    "SiO2": 1,
    "TiO2": 1,
    "Al2O3": 2,
    "Fe2O3": 2,
    "FeO": 1,
    "MnO": 1,
    "MgO": 1,
    "CaO": 1,
    "Na2O": 2,
    "K2O": 2,
    "P2O5": 2,
    "H2O": 2,
}

# Number of oxygens per oxide formula unit (used for optical basicity).
OXYGENS_PER_OXIDE: dict[str, int] = {
    "SiO2": 2,
    "TiO2": 2,
    "Al2O3": 3,
    "Fe2O3": 3,
    "FeO": 1,
    "MnO": 1,
    "MgO": 1,
    "CaO": 1,
    "Na2O": 1,
    "K2O": 1,
    "P2O5": 5,
    "H2O": 1,
}

# Duffy (1993) single-cation optical basicity values (Lambda_i).
# Used to compute the melt optical basicity feature for the Crisp & Berry (2022) model.
OPTICAL_BASICITY: dict[str, float] = {
    "SiO2": 0.48,
    "TiO2": 0.61,
    "Al2O3": 0.60,
    "Fe2O3": 0.75,
    "FeO": 1.00,
    "MnO": 0.95,
    "MgO": 0.78,
    "CaO": 1.00,
    "Na2O": 1.15,
    "K2O": 1.40,
    "P2O5": 0.33,
    "H2O": 0.40,
}

# Zr content of stoichiometric zircon (ZrSiO4), ppm. D_Zr = ZR_IN_ZIRCON / [Zr]_melt.
ZR_IN_ZIRCON_PPM: float = 496_000.0

KELVIN = 273.15

# CI-chondrite REE abundances (ppm), Sun & McDonough (1989). Used to normalise
# rare-earth elements before computing Ce/Ce* and Eu/Eu* anomalies — two of the
# most discriminating features in the zircon/granite ML literature.
CHONDRITE_REE: dict[str, float] = {
    "La": 0.237,
    "Ce": 0.612,
    "Pr": 0.095,
    "Nd": 0.467,
    "Sm": 0.153,
    "Eu": 0.058,
    "Gd": 0.2055,
    "Tb": 0.0374,
    "Dy": 0.254,
    "Ho": 0.0566,
    "Er": 0.1655,
    "Tm": 0.0255,
    "Yb": 0.170,
    "Lu": 0.0254,
}
