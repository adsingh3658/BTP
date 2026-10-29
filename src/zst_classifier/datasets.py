"""Registry of public geochemical datasets for training, validation, and benchmarking.

This module is a *registry + loader scaffold*, not a downloader. It documents each
dataset (scale, access, licence, role) and provides a single ``load_csv`` helper
that maps arbitrary source column names onto the package's canonical schema.

Populate ``data/raw/`` with downloaded files, then use ``load_csv`` with a
``column_map`` to harmonise them.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .constants import MAJOR_OXIDES


@dataclass(frozen=True)
class DatasetInfo:
    key: str
    name: str
    content: str
    scale: str
    access: str
    licence: str
    role: str
    url: str


DATASETS: dict[str, DatasetInfo] = {
    "georoc": DatasetInfo(
        key="georoc",
        name="GEOROC",
        content="Whole-rock major/trace/isotope geochemistry, all igneous rock types.",
        scale=">600,000 samples",
        access="Free CSV export",
        licence="CC BY-SA 4.0",
        role="Primary raw-data source; filter to plutonic felsic-intermediate.",
        url="https://georoc.eu",
    ),
    "earthchem": DatasetInfo(
        key="earthchem",
        name="EarthChem Portal / PetDB 2.0",
        content="Federated GEOROC + PetDB + SedDB + USGS NGDB.",
        scale="Millions of records",
        access="Free web portal",
        licence="Varies by source",
        role="One-stop query layer; constrain Sample Type = granitoid.",
        url="https://www.earthchem.org",
    ),
    "gggod": DatasetInfo(
        key="gggod",
        name="GGGOD (Global Granitoid Geochemistry & Outcrop Database, 2024)",
        content="GIS-based, granitoid-specific compilation.",
        scale="Global coverage",
        access="Open access",
        licence="Open",
        role="Best-matched core training set (granitoid-specific).",
        url="https://doi.org/10.20350/digitalCSIC/16505",
    ),
    "granite2017": DatasetInfo(
        key="granite2017",
        name="GRANITE2017",
        content=(
            "Global heat-production database (Th, U, K) with free-text rock type. "
            "NOTE: verified NOT to carry I/S/A labels, SiO2, Al2O3, or Zr, so it "
            "cannot drive the ZST pipeline (Artemieva & Thybo 2017)."
        ),
        scale="Global",
        access="Journal supplementary data",
        licence="Publisher terms",
        role="Heat-production reference only; not usable as an I/S/A benchmark.",
        url="",
    ),
    "lachlan": DatasetInfo(
        key="lachlan",
        name="Lachlan Fold Belt granite database (Chappell & White)",
        content="Original I/S type-locality dataset.",
        scale="Regional (SE Australia)",
        access="Published compilations / survey archives",
        licence="Varies",
        role="Gold-standard labelled training/validation for the I/S split.",
        url="",
    ),
    "gard2019": DatasetInfo(
        key="gard2019",
        name="Gard et al. (2019) Global Whole-Rock Geochemical Database",
        content="Major/trace + isotopes, all rock types.",
        scale=">1,000,000 samples",
        access="Zenodo",
        licence="Open",
        role="Large-N pretraining pool and external validation source.",
        url="https://doi.org/10.5281/zenodo.2592822",
    ),
    "geoscrape22": DatasetInfo(
        key="geoscrape22",
        name="GEOSCRAPE22",
        content="Zircon U-Pb, Lu-Hf, REE, d18O scraped from 260+ articles.",
        scale=">150,000 zircon analyses",
        access="Published compilation",
        licence="Varies",
        role="Zircon-grain-level features incl. isotopic tracers.",
        url="",
    ),
    "onedz": DatasetInfo(
        key="onedz",
        name="OneDZ",
        content="Global detrital zircon U-Pb and Lu-Hf database.",
        scale="~2.55M U-Pb; ~297k Lu-Hf",
        access="Open access",
        licence="Open",
        role="Provenance/source-type cross-checks at grain scale.",
        url="",
    ),
    "roberts2024": DatasetInfo(
        key="roberts2024",
        name="Roberts et al. (2024) Global Detrital Zircon Trace-Element Database",
        content="Zircon trace-element compilation.",
        scale="Large-N",
        access="Figshare",
        licence="Open",
        role="Direct benchmark for zircon-chemistry classifiers.",
        url="",
    ),
}


def datasets_table() -> pd.DataFrame:
    """Return the dataset registry as a tidy DataFrame."""
    return pd.DataFrame([vars(d) for d in DATASETS.values()])


# Canonical trace elements the loader recognises (ppm).
CANONICAL_TRACE = (
    "Zr", "Nb", "Ta", "Th", "U", "Yb", "Ce", "La", "Y", "Hf", "Ga", "Ti",
    "Pr", "Nd", "Sm", "Eu", "Gd", "Rb", "Sr", "Ba", "Sc", "Ti_zircon",
)
CANONICAL_ISOTOPE = ("epsilon_Nd", "epsilon_Hf", "delta18O", "Sr87_Sr86_i")
CANONICAL_META = ("terrane", "suite", "true_label", "LOI", "H2O", "age_Ma")


def load_csv(
    path: str,
    column_map: dict[str, str] | None = None,
    encoding: str = "utf-8",
) -> pd.DataFrame:
    """Load a source CSV and rename columns onto the canonical schema.

    Parameters
    ----------
    path:
        Path to the downloaded CSV.
    column_map:
        Mapping of ``{source_column: canonical_column}``. Canonical columns are
        the major oxides in :data:`constants.MAJOR_OXIDES`, the trace elements in
        :data:`CANONICAL_TRACE`, isotopes in :data:`CANONICAL_ISOTOPE`, and the
        metadata columns in :data:`CANONICAL_META`.

    Returns
    -------
    DataFrame with harmonised column names (unmapped columns are preserved).
    """
    df = pd.read_csv(path, encoding=encoding)
    if column_map:
        df = df.rename(columns=column_map)
    known = set(MAJOR_OXIDES) | set(CANONICAL_TRACE) | set(CANONICAL_ISOTOPE) | set(CANONICAL_META)
    missing = [c for c in ("SiO2", "Al2O3", "Zr") if c not in df.columns]
    if missing:
        raise ValueError(
            f"Loaded data is missing required canonical columns {missing}. "
            "Provide a column_map to rename source columns."
        )
    return df
