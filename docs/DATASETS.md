# Datasets for Training, Validation & Benchmarking

The pipeline is dataset-agnostic. Download sources into `data/raw/`, harmonise
column names with `zst_classifier.datasets.load_csv(..., column_map=...)`, then
pass the frame to `pipeline.run_pipeline`.

`zst_classifier.datasets.datasets_table()` returns this registry programmatically.

## Whole-rock geochemistry (primary training data)

| Dataset | Content | Scale | Access | Role |
|---|---|---|---|---|
| **GEOROC** | WR major/trace/isotope, all igneous rocks | >600k samples | Free CSV, CC BY-SA 4.0 — https://georoc.eu | Primary raw source; filter to plutonic felsic-intermediate |
| **EarthChem / PetDB 2.0** | Federated GEOROC+PetDB+SedDB+USGS | Millions | https://www.earthchem.org | One-stop query; Sample Type = granitoid |
| **GGGOD (2024)** | Granitoid-specific GIS compilation | Global | doi:10.20350/digitalCSIC/16505 | **Best-matched core training set** |
| **Gard et al. (2019)** | WR major/trace + isotopes, carries a `sia_scheme` (I/S/A) column | >1M (759k labelled) | doi:10.5281/zenodo.2592822 (CC BY 4.0) | **Used here for real-data validation** — see below |

## Reproduce the real-data validation (Gard 2019)

```powershell
python scripts/download_gard2019.py    # downloads 3 CSVs, builds labelled benchmark
python scripts/validate_gard2019.py    # physics check + spatial CV + ablation
```

`download_gard2019.py` joins the Gard `sample`, `major`, and `trace` tables and
keeps the 759,102 rows whose literature-derived `sia_scheme` is I/S/A, writing
`data/processed/gard2019_granites_labeled.csv`. Results (45k stratified subsample,
terrane-grouped 5x spatial CV):

| Metric | Value |
|---|---|
| Macro-F1 (spatial CV) | **0.960** |
| Per-class recall | A 0.96 / I 0.98 / S 0.94 |
| Ablation: raw oxides only | 0.898 |
| Ablation: full physics-informed | **0.960 (+0.062)** |
| Physics: median T_Zr | A 784 > S 769 > I 709 °C (A hottest, as expected) |

**Caveat:** the Gard `sia_scheme` is a geochemically-derived (silver-standard)
label, so the raw accuracy partly reflects the model relearning that rule. The
**ablation delta (+0.062)** and the **physics T_Zr ordering** are the
label-provenance-independent results. The `I` class also spans cooler
intermediate igneous rocks, which depresses its median T_Zr below `S`.

## Additional real-data validation (GGGOD, GEOROC, GRANITE2017)

Three more datasets were tested (`scripts/validate_gggod.py`,
`scripts/validate_georoc.py`):

**GGGOD** (Global Granitoid Geochemistry & Outcrop DB) — 25,696 granitoid samples
that also carry a `sia_scheme` I/S/A label + full major/trace/REE. Granitoid-specific.

| Test | Result |
|---|---|
| Within-GGGOD spatial CV macro-F1 | **0.901** (A recall 0.64 — minority, only 693 rows after QA/QC) |
| **Cross-dataset transfer** (train Gard 2019 → test GGGOD) | **macro-F1 0.987** — strong generalisation across two independently-curated compilations |
| Physics median T_Zr | A 793 > S 740 > I 722 °C |

The S > I T_Zr ordering (on granitoids too) is the **inheritance-confound
signature**: inherited zircon inflates whole-rock Zr in S-types, raising their
*apparent* T_Zr — precisely why the model must not rely on T_Zr alone and carries
the `inheritance_risk` feature.

**GEOROC** precompiled rock-name files (tonalite, trondhjemite, granodiorite,
monzogranite, syenogranite, granite) — unlabelled. Training on Gard 2019 and
predicting each file gives a petrologically-coherent A-type fraction that rises
monotonically with granite evolution:

| GEOROC rock | N (QA/QC) | I% | S% | A% |
|---|---|---|---|---|
| Trondhjemite | 394 | 78 | 20 | **2** |
| Tonalite | 1504 | 83 | 13 | **4** |
| Granodiorite | 4941 | 78 | 16 | **6** |
| Monzogranite | 3683 | 62 | 30 | **8** |
| Granite | 7469 | 56 | 30 | **14** |
| Syenogranite | 1163 | 64 | 17 | **18** |

Sodic, metaluminous tonalites/trondhjemites are dominantly I-type; K-rich evolved
syeno/monzogranites carry the most A-type — the expected petrological pattern, on
data the model never saw.

**GRANITE2017** (Artemieva & Thybo 2017) was inspected and found to be a
**heat-production database (Th, U, K) with free-text rock names only** — it does
**not** carry I/S/A labels, SiO2, Al2O3, or Zr, so it cannot drive the ZST
pipeline. (The source synthesis's claim that it carries I/S/A labels is one of the
flagged "verify-before-citing" errors.)

**Shared-provenance caveat:** Gard 2019 and GGGOD are both curated by the same
group and share the same `sia_scheme` algorithm, so the cross-dataset transfer is
partly a rule-consistency check. The **GEOROC inference** (independent source, no
labels) is the strongest evidence of true petrological generalisation.

## GOLD-STANDARD test — OZCHEM literature labels (the honest number)

OZCHEM (Geoscience Australia national whole-rock DB, NSW+VIC) carries **literature
I/S/A classifications** (Chappell & White lineage) in its `description` field —
**independent of the Hasterok `sia_scheme`** used by Gard/GGGOD. The class label
sits on separate classification rows from the chemistry, linked by intrusive
**suite name**, so `scripts/validate_ozchem_gold.py` transfers labels
suite-to-chemistry (unit/informal name match + substring), giving
`data/processed/ozchem_lachlan_gold.csv` — **276 samples after QA/QC** (I 189, S
80, A 7).

| Test | Accuracy | Macro-F1 | Recall A / I / S |
|---|---|---|---|
| Within-OZCHEM spatial CV | 0.82 | 0.517 | 0.00 / 0.93 / 0.61 |
| **External gold** (train Gard+GGGOD → predict OZCHEM) | **0.75** | **0.571** | 0.43 / 0.83 / 0.59 |

**This is the key, label-independent result.** Accuracy drops from the
silver-standard **0.96–0.99** (against Hasterok labels) to **0.75** against genuine
literature labels — confirming that the high silver scores were partly the model
**re-learning the `sia_scheme` rule**. Honest read of true generalisation:
**strong on I-type (recall 0.83), moderate on S-type (0.59), weak on A-type**
(only 7 A samples survive QA/QC — statistically thin). The I/S confusion is
expected: Chappell's I/S split is **petrogenetic (source-based), not geochemical**
— ~52 % of Bega-Batholith I-types are peraluminous (Chappell 2012), so
ASI-leaning features misread some peraluminous I-types as S. Caveats: small N,
tiny A class, and suite-name transfer adds some label noise.

### Chappell (1999) Table 1 — hand-labelled spot-check

12 samples transcribed from Chappell (1999) Table 1 (6 I, 5 S, 1 A), each with
an explicit author-assigned type: `data/processed/chappell1999_gold.csv`. Trained
on Gard+GGGOD and predicted:

| | Result |
|---|---|
| Accuracy | **11/12 = 0.917** |
| I-type | 6/6 correct |
| S-type | 5/5 correct |
| A-type | 0/1 (AB141, an aluminous A-type, called I) |

**The model nails the I/S distinction** (11/11) on Chappell's own type samples —
the original problem the I/S scheme was built for. The lone A miss is the known
I/A overlap (aluminous A-types resemble felsic I-types).

### A-type rebalancing finding

SMOTE oversampling of A-types (`oversample=True`) was tested on the OZCHEM gold
set: accuracy **0.750 → 0.746**, A-recall unchanged (0.43). **Oversampling does
not fix A-type** here — the difficulty is genuine A/I petrological overlap plus a
tiny A sample count, not merely class imbalance.

### Eby (1992) A-type gold — the meaningful A-type test

The Eby (1992) A-type compilation (`A-type92.xlsx`) gives **160 literature
A-type analyses** (129 pass QA/QC) with full majors + traces →
`data/processed/eby1992_atype_gold.csv` — the first *statistically meaningful*
A-type test (OZCHEM has only ~7 A after QA/QC):

| Test (train = Gard+GGGOD) | A-recall | Dominant error |
|---|---|---|
| Eby A-type (N=129) | **0.45** | 68/129 A → **I** |
| OZCHEM gold A (N=7) | 0.43 | A → I |
| + Eby A in training, held-out Eby A (N=26) | **0.54** | A → I |

**Robust conclusion:** cross-scheme A-type recall is **~0.43–0.54**, A-types
systematically misread as **I-type**. Adding 160 Eby A-types to the ~12k-A
training pool did **not** change OZCHEM A-recall — **A-type training data is not
the bottleneck**. A-type is a **scheme-dependent concept**: many Eby anorogenic
A-types are mild/aluminous felsic granites overlapping I-type chemistry, so a
model trained on the HFSE-strict Hasterok A-definition only catches the extreme
A-types. Including in-distribution Eby A lifts held-out A to 0.54. **I/S, by
contrast, is excellent** (Chappell 11/12; OZCHEM I-recall 0.74–0.83).

### Multi-state OZCHEM

The gold OZCHEM set now spans **5 states** (NSW, VIC, QLD, SA, TAS): 788
suite-labelled rows, 342 after QA/QC (I 243, S 92, A 7) — a slightly harder,
more realistic external test (accuracy 0.75 → 0.71).

## Labelled 'gold-standard' sets (for supervised ground truth)

| Dataset | Content | Role |
|---|---|---|
| **GRANITE2017** | Heat-production DB (Th/U/K) + free-text rock type | ⚠️ **No I/S/A labels, no SiO2/Zr** — cannot drive the ZST pipeline (verified) |
| **GGGOD** | Granitoid-specific, carries a `sia_scheme` I/S/A column | Labelled granitoid benchmark — 25,696 samples (used in validation) |
| **Gard et al. (2019)** | WR compilation, carries a `sia_scheme` I/S/A column | Labelled benchmark — 759k samples (used in validation) |
| **Lachlan Fold Belt (Chappell & White)** | Original I/S type-locality data | Gold-standard for the I/S split |
| Eby-labelled A-type provinces | Published A1/A2 A-type suites | A-type ground truth |
| South China / Hercynian European granitoids | Published I/S/A assignments | External-province generalisation test |

## Zircon-grain-scale (for isotopic tracers & provenance cross-checks)

| Dataset | Content | Scale | Role |
|---|---|---|---|
| **GEOSCRAPE22** | Zircon U-Pb, Lu-Hf, REE, δ18O | >150k analyses | Grain-level isotopic mixing/contamination tracers |
| **OneDZ** | Detrital zircon U-Pb + Lu-Hf | ~2.55M / ~297k | Provenance/source-type cross-checks |
| **Roberts et al. (2024)** | Zircon trace-element compilation | Large-N | Direct benchmark for zircon-chemistry classifiers |

## Labelling strategy

None of the large global compilations (GEOROC, EarthChem, GGGOD) natively carry
I/S/A labels. Build a labelled subset by cross-referencing against
literature-classified suites (Lachlan, GRANITE2017, Eby A-type provinces, South
China / Hercynian granitoids). Remaining unlabelled samples are used either for
semi-supervised pretraining or given rule-engine labels (`labeling.py`) carrying
a lower confidence weight during training.

## Canonical schema expected by the loader

* **Major oxides (wt%)**: SiO2, TiO2, Al2O3, Fe2O3, FeO, MnO, MgO, CaO, Na2O, K2O, P2O5
* **Trace (ppm)**: Zr, Nb, Ta, Th, U, Yb, Ce, La, Y, Hf, Ga, Ti, Pr, Nd, Sm, Eu, Gd, Rb, Sr, Ba, Sc, Ti_zircon
* **Isotopes (optional)**: epsilon_Nd, epsilon_Hf, delta18O, Sr87_Sr86_i
* **Metadata**: terrane, suite, true_label, LOI, H2O, age_Ma

The REE (Pr, Nd, Sm, Eu, Gd) enable the Ce/Ce* and Eu/Eu* anomaly features; Rb,
Sr, Ba enable Rb/Sr and low-Sr/Ba A-type markers; `age_Ma` drives the secular
(deep-time) feature and Precambrian caveat flag.

Minimum required to run: `SiO2`, `Al2O3`, `Zr` (plus enough oxides to compute M).
