"""Download the granitoid subset of the Gard et al. (2019) global whole-rock
geochemical database (Zenodo 3359791, CC-BY 4.0) and build a labelled I/S/A
benchmark by joining the sample, major-oxide, and trace-element tables.

The dataset carries a literature-derived ``sia_scheme`` column (S / I / A), which
we use as ground-truth labels for validating the classifier on real data.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RAW.mkdir(parents=True, exist_ok=True)
PROC.mkdir(parents=True, exist_ok=True)

BASE = "https://zenodo.org/records/3359791/files/"
FILES = ("sample.csv", "major.csv", "trace.csv")


def download() -> None:
    for f in FILES:
        dest = RAW / f
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  have {f} ({dest.stat().st_size/1e6:.1f} MB)")
            continue
        print(f"  downloading {f} ...")
        urllib.request.urlretrieve(BASE + f, dest)
        print(f"    done ({dest.stat().st_size/1e6:.1f} MB)")


# Gard trace/major column -> package canonical column.
TRACE_MAP = {
    "zr_ppm": "Zr", "nb_ppm": "Nb", "ta_ppm": "Ta", "th_ppm": "Th", "u_ppm": "U",
    "yb_ppm": "Yb", "ce_ppm": "Ce", "la_ppm": "La", "y_ppm": "Y", "hf_ppm": "Hf",
    "ga_ppm": "Ga", "pr_ppm": "Pr", "nd_ppm": "Nd", "sm_ppm": "Sm", "eu_ppm": "Eu",
    "gd_ppm": "Gd", "rb_ppm": "Rb", "sr_ppm": "Sr", "ba_ppm": "Ba", "sc_ppm": "Sc",
}
MAJOR_MAP = {
    "sio2": "SiO2", "tio2": "TiO2", "al2o3": "Al2O3", "fe2o3": "Fe2O3", "feo": "FeO",
    "mno": "MnO", "mgo": "MgO", "cao": "CaO", "na2o": "Na2O", "k2o": "K2O",
    "p2o5": "P2O5", "loi": "LOI",
}


def build() -> None:
    print("Loading sample table (labels + join keys) ...")
    sample = pd.read_csv(
        RAW / "sample.csv",
        usecols=[
            "sample_id", "sample_name", "latitude", "longitude", "rock_name",
            "sia_scheme", "rgroup_id", "major_id", "trace_id",
        ],
        encoding="latin-1",
        low_memory=False,
    )
    print(f"  {len(sample):,} samples total")
    print("  sia_scheme value counts (raw):")
    print(sample["sia_scheme"].value_counts(dropna=False).head(15).to_string())

    # Keep only rows with an S/I/A label and both major + trace analyses.
    sample["sia"] = sample["sia_scheme"].astype(str).str.strip().str.upper()
    labelled = sample[sample["sia"].isin(["S", "I", "A"])].copy()
    labelled = labelled.dropna(subset=["major_id", "trace_id"])
    print(f"  {len(labelled):,} samples with an S/I/A label + major + trace ids")

    print("Loading major oxides ...")
    major = pd.read_csv(
        RAW / "major.csv", usecols=["major_id"] + list(MAJOR_MAP),
        encoding="latin-1", low_memory=False,
    ).rename(columns=MAJOR_MAP)

    print("Loading trace elements ...")
    trace = pd.read_csv(
        RAW / "trace.csv", usecols=["trace_id"] + list(TRACE_MAP),
        encoding="latin-1", low_memory=False,
    ).rename(columns=TRACE_MAP)

    df = labelled.merge(major, on="major_id", how="inner").merge(
        trace, on="trace_id", how="inner"
    )
    df["true_label"] = df["sia"]
    # A coarse spatial group for terrane-grouped CV: 5-degree lat/long cells.
    lat = pd.to_numeric(df["latitude"], errors="coerce")
    lon = pd.to_numeric(df["longitude"], errors="coerce")
    df["terrane"] = (
        (lat // 5).fillna(-999).astype(int).astype(str)
        + "_"
        + (lon // 5).fillna(-999).astype(int).astype(str)
    )

    keep = (
        ["true_label", "terrane", "rock_name", "latitude", "longitude"]
        + list(MAJOR_MAP.values())
        + list(TRACE_MAP.values())
    )
    df = df[[c for c in keep if c in df.columns]]
    out = PROC / "gard2019_granites_labeled.csv"
    df.to_csv(out, index=False)
    print(f"\nWrote {len(df):,} labelled rows -> {out}")
    print("Class balance:")
    print(df["true_label"].value_counts().to_string())


if __name__ == "__main__":
    download()
    build()
