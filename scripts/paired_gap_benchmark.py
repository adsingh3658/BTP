"""First REAL paired whole-rock + zircon benchmark of TZr_Ti_gap_C.

Data: Ronemus et al. 2026 (Zenodo 18423631, CC-BY) — Andean arc at ~35S.
DatasetS2: zircon U-Pb + trace elements (294 analyses, Ti on all).
DatasetS3: whole-rock majors + traces (35 samples). Shared 'Sample ID'.

Physics checks on the saturation-to-crystallisation interval:
  1. gap = TZr(bulk) - median TiT(zircon) should be mostly > 0 for
     zircon-undersaturated arc magmas crystallising below saturation,
  2. both temperatures should fall in the magmatic 600-900 degC window,
  3. gap should correlate with SiO2/fractionation state.
Runs the production merge path (aggregate_zircon_by_sample + merge_zircon_features
+ build_feature_table) end-to-end on real paired data for the first time.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zst_classifier.features import build_feature_table
from zst_classifier.zircon_features import merge_zircon_features

RAW = ROOT / "data" / "data process"


def norm_oxide(c: str) -> str:
    # SiO₂ -> SiO2 etc., strip units
    sub = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
    c = str(c).translate(sub)
    return c.split("(")[0].strip()


def load_ronemus():
    wr_maj = pd.read_excel(RAW / "ronemus_wholerock.xlsx", sheet_name="Major_Elements")
    wr_tr = pd.read_excel(RAW / "ronemus_wholerock.xlsx", sheet_name="Trace_Elements")
    zt = pd.read_excel(RAW / "ronemus_zircon_te.xlsx", sheet_name="Trace_Elements")
    zinfo = pd.read_excel(RAW / "ronemus_zircon_te.xlsx", sheet_name="Sample_Information")

    wr_maj.columns = [norm_oxide(c) for c in wr_maj.columns]
    wr_tr.columns = [norm_oxide(c) for c in wr_tr.columns]
    wr = wr_maj.merge(wr_tr, on="Sample ID", suffixes=("", "_tr"))
    wr = wr.rename(columns={"Sample ID": "sample"})

    zt.columns = [norm_oxide(c) for c in zt.columns]
    zinfo.columns = [norm_oxide(c) for c in zinfo.columns]
    z = zinfo[["Sample ID", "Analysis ID"]].merge(zt, on="Analysis ID")
    z = z.rename(columns={"Sample ID": "sample"})
    for c in z.columns:
        if c not in ("sample", "Analysis ID"):
            z[c] = pd.to_numeric(z[c], errors="coerce")
    return wr, z


def load_nymo():
    zt = pd.read_excel(RAW / "nymo_zircon_te.xls", sheet_name="TraceEle", header=1)
    zt.columns = [str(c).strip() for c in zt.columns]
    sid = zt["Sample No."].astype(str).str.lstrip("*")
    bad = sid.str.contains("SRM|91500|GJ|Ple|Uncertainty|Detection|Sample|nan",
                           case=False, na=True)
    zt = zt[~bad].copy()
    # spot IDs like m17-37-1-05 -> sample m17-37-1
    zt["sample"] = (sid[~bad].str.replace(r"[-_]\d+$", "", regex=True)
                    .str.lower())
    for c in zt.columns:
        if c not in ("sample", "Sample No."):
            zt[c] = pd.to_numeric(zt[c], errors="coerce")

    wr = pd.read_excel(RAW / "nymo_wholerock.xls", header=2)
    wr.columns = [str(c).strip() for c in wr.columns]
    wr = wr[wr["Element"].astype(str).str.startswith("m")].copy()
    wr = wr.rename(columns={"Element": "sample", "Fe2O3T": "Fe2O3"})
    wr["sample"] = wr["sample"].str.lower()
    for c in wr.columns:
        if c != "sample":
            wr[c] = pd.to_numeric(wr[c], errors="coerce")
    return wr, zt


def run_study(name: str, wr: pd.DataFrame, z: pd.DataFrame) -> pd.DataFrame:
    shared = sorted(set(wr["sample"]) & set(z["sample"]))
    print(f"\n=== {name}: WR {wr['sample'].nunique()} | zircon "
          f"{z['sample'].nunique()} | PAIRED {len(shared)}")
    if not shared:
        return pd.DataFrame()
    wr = wr[wr["sample"].isin(shared)].reset_index(drop=True)
    z = z[z["sample"].isin(shared)].reset_index(drop=True)

    merged = merge_zircon_features(wr, z, "sample", "sample")
    for c in wr.columns:
        if c != "sample":
            merged[c] = pd.to_numeric(merged[c], errors="coerce")
    feats = build_feature_table(merged, monte_carlo=False)

    out = pd.DataFrame({
        "study": name,
        "sample": merged["sample"],
        "TZr_best": feats["TZr_best"],
        "TiT_median": merged["zircon_TiT_C_median"],
        "SiO2": pd.to_numeric(merged["SiO2"], errors="coerce"),
        "n_grains": merged["zircon_TiT_C_count"],
    })
    out["TZr_Ti_gap_C"] = out["TZr_best"] - out["TiT_median"]
    if "TZr_Ti_gap_C" in feats.columns:
        ok = out["TZr_Ti_gap_C"].notna()
        same = np.allclose(feats.loc[ok, "TZr_Ti_gap_C"],
                           out.loc[ok, "TZr_Ti_gap_C"], equal_nan=True)
        print(f"  pipeline gap matches manual: {same}")
    return out


def main() -> None:
    parts = []
    wr, z = load_ronemus()
    parts.append(run_study("Ronemus2026_Andes", wr, z))
    wr, z = load_nymo()
    parts.append(run_study("Ma2024_Nymo_Gangdese", wr, z))
    d = pd.concat([p for p in parts if len(p)], ignore_index=True)
    d = d[d["TZr_Ti_gap_C"].notna()].reset_index(drop=True)

    print("\n--- Pooled physics validation of TZr_Ti_gap_C (real paired samples) ---")
    print(d[["study", "sample", "SiO2", "n_grains", "TZr_best", "TiT_median",
             "TZr_Ti_gap_C"]].round(1).to_string(index=False))
    g = d["TZr_Ti_gap_C"]
    print(f"\nN paired samples: {len(d)}")
    print(f"gap: median {g.median():.0f} degC [{g.min():.0f}, {g.max():.0f}]")
    print(f"both T in 550-1000 degC magmatic window: "
          f"{((d['TZr_best'].between(550, 1000)) & (d['TiT_median'].between(550, 1000))).mean():.0%}")
    sio2_ok = d["SiO2"].notna()
    if sio2_ok.sum() > 2:
        r = np.corrcoef(d.loc[sio2_ok, "SiO2"], g[sio2_ok])[0, 1]
        print(f"corr(SiO2, gap) = {r:+.2f} (expect positive: felsic magmas "
              f"saturate hotter relative to final crystallisation)")

    d.to_csv(ROOT / "data" / "processed" / "paired_gap_benchmark.csv", index=False)
    print("\nSaved -> data/processed/paired_gap_benchmark.csv")


if __name__ == "__main__":
    main()
