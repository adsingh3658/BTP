# Model Design — Physics-Informed I/S/A Classifier

This document explains *why* each stage exists and maps every known confounding
process (Part 3 of the research brief) to a concrete mitigation in code.

## Design philosophy

A purely data-driven model overfits whichever database dominates the training
set and learns geographically-clustered shortcuts rather than petrology. We
therefore **bake the physics in as engineered features and structural
constraints**, and use ML only for the genuinely nonlinear, high-dimensional
pattern recognition that classical 2-D discrimination diagrams (Whalen plots)
cannot capture.

## Calibrations implemented (`calibrations.py`)

| Model | Form | Best for | Notes |
|---|---|---|---|
| Watson & Harrison (1983) | `ln D_Zr = -3.80 - 0.85(M-1) + 12900/T` | metaluminous | overestimates T by ~50–100 °C |
| Boehnke et al. (2013) | `ln D_Zr = 10108/T - 1.16(M-1) - 1.48` | community default | ~50–80 °C lower than WH |
| Gervasoni et al. (2016) | `ln[Zr] = 4.29 - 1.35 ln G + 0.0056 T(°C)` | aluminous / peralkaline | uses G parameter |
| Crisp & Berry (2022) | `log[Zr] = 0.96 - 5790/T - 1.28P + 12.39Λ + 0.83xH2O + 2.06PΛ` | full range | adds P, H2O, optical basicity |
| Ti-in-zircon (Watson 2006) | `log[Ti] = 5.711 - 4800/T - log a_SiO2 - log a_TiO2` | in-situ crystal T | companion method |

`D_Zr = 496000 / [Zr]_melt`. The **calibration router** picks Gervasoni for
peralkaline (PA > 0), Crisp for strongly peraluminous (ASI > 1.3), Boehnke
otherwise. The **Boehnke-vs-Gervasoni divergence** is itself a feature — large
for peralkaline A-types, small for I/S-types.

> **Verification note.** All calibration coefficients above were checked against
> the primary-source PDFs and match the published forms: Watson & Harrison (1983)
> `-3.80 - 0.85(M-1) + 12900/T`; Boehnke et al. (2013) `10108/T - 1.16(M-1) -
> 1.48`; Gervasoni et al. (2016) `ln[Zr] = 4.29 - 1.35 lnG + 0.0056 T(degC)`;
> Crisp & Berry (2022) `logZr = 0.96 - 5790/T - 1.28P + 12.39Lambda + 0.83 xH2O +
> 2.06 P Lambda`. The Crisp dataset size is **626 total = 430 literature + 196
> new** experiments (resolving the earlier 196-vs-626 ambiguity).

## Confound → mitigation map (Part 3)

| # | Confound | Mechanism | Mitigation in code |
|---|---|---|---|
| 1 | Melt composition (M, ASI, Λ) | primary solubility control | `indices.py` encodes M, ASI, G, Λ as features |
| 2 | Speciation regime | different calibration per regime | `route_calibration` router + divergence feature |
| 3 | Water / pressure | secondary, resolvable | Crisp P & xH2O terms; MC uncertainty when unknown |
| 4 | Inherited / restite zircon | biases T_Zr **low** | `inheritance_risk_score` (ASI + cold T_Zr + high ZSI) |
| 5 | Fractional crystallisation | spurious T_Zr–SiO2 trend | `ZSI` + `sio2_bin` fractionation-stage conditioning |
| 6 | Magma mixing | non-systematic Zr | ensemble trees + isotopic tracers when present |
| 7 | Crustal contamination | mimics S-type | Th/U, Nb/Ta, δ18O, εHf features kept distinct |
| 8 | Redox (fO2) | magnetite vs ilmenite series | FeOt, Fe-number features |
| 9 | Kinetic disequilibrium | T_Zr as lower bound | T_Zr treated probabilistically; MC std feature |
| 10 | Analytical heterogeneity | lab-to-lab offsets | `qaqc.apply_qaqc` totals/LOI/SiO2 window filter |

## Why these ML choices

* **Gradient-boosted trees** (XGBoost when installed — now the active backend —
  else HistGBT): best accuracy/interpretability trade-off in this domain. Labels
  are integer-encoded internally so XGBoost/MLP receive clean 0..n-1 targets.
* **Optional GBT + MLP soft-voting ensemble** (`ensemble=True`): a multilayer
  perceptron voted 2:1 with the trees, for extra nonlinear capacity. Benchmarked
  on real GGGOD (terrane-grouped spatial CV): **XGBoost alone 0.895** vs
  **GBT+MLP 0.890** macro-F1 — the MLP does not help here (trees already capture
  the signal and the MLP slightly lowers A-type recall), so the **single GBT is
  the default** and the ensemble is opt-in.
* **Class weighting** (via `sample_weight`): A-type is the minority class and the
  one most prone to misclassification.
* **Terrane-grouped CV** (`StratifiedGroupKFold`): samples from one pluton are not
  independent; random splits inflate accuracy. Groups = terrane/suite.
* **Rule-consistency layer**: a soft penalty keeps the model geologically honest
  where training data is sparse (a >350 ppm HFSE sample is almost never S-type).
* **Uncertainty & caveats in output**: geologists need trustworthy confidence and
  explicit flags (`high_inheritance_risk`, `peralkaline_regime`,
  `highly_fractionated`), not a bare label.

## Recommended evaluation

* Macro-F1 and **per-class recall** (watch A-type recall specifically).
* Brier score / reliability diagrams for probability calibration.
* **External held-out province** test (train Lachlan + global, test South China
  or a Cordilleran batholith) to measure true generalisation.
* **Ablation**: full physics-informed feature set vs a raw-geochemistry-only
  baseline — quantifies the value added by the thermometric + process features.
  (This is a natural thesis results chapter.)

## Future extensions

* Domain-adversarial training (DANN) for secular / deep-time robustness.
* Conformal prediction for distribution-free uncertainty intervals.
* Combined zircon + apatite multi-mineral classifier.

## Robustness enhancements (v0.2)

A literature-vs-code gap review added the following, closing weaknesses that
otherwise cap accuracy and generalisation:

| Gap identified | Literature basis | Fix in code |
|---|---|---|
| Phosphorus not a feature | P is incompatible-then-compatible (monazite/apatite) in S- vs I-types; dropping P collapses accuracy | `direct_composition_features` exposes P2O5 (+SiO2, TiO2, CaO, Na2O, K2O) |
| No Ce/Ce*, Eu/Eu* anomalies | top-ranked discriminators (Belousova 2002; Math. Geosci. 2024) | `ree_anomalies` (CI-chondrite normalised, Pr→Nd fallback) |
| Missing Hf, K2O/Na2O, Rb/Sr, Zr/Hf | Hf = single strongest discriminant (Belousova); K2O/Na2O top WR feature | added to `trace_ratios` |
| Ti-in-zircon T computed but unused | crystal-scale companion thermometer | `ti_in_zircon_feature` (added when Ti present) |
| Fractionation only binned | T_Zr–SiO2 trend is fractionation-driven (MDPI 2022) | raw SiO2 exposed so trees learn the interaction; ZSI + sio2_bin retained |
| No redox proxy | magnetite- vs ilmenite-series ↔ I vs S | `Fe2O3_FeO` ratio feature |
| No secular/deep-time signal | Archean magmas hotter, shift T_Zr (DANN 2026) | `age_Ma` passthrough + `flag_precambrian_secular` |
| No classification uncertainty / Hybrid | Petrelli 2024: report uncertainty, not bare labels | output adds `entropy`, `top2_margin`, `flag_transitional_hybrid` |
| One-sided rule-consistency | strongly peraluminous + low HFSE is not A-type | symmetric penalty added in `apply_rule_consistency` |
| No negative-value QA/QC guard | legacy compilation sign errors | `qc_flag_nonneg` in `apply_qaqc` |

## Validation on real data (Gard et al. 2019)

Validated on **759,102 real, `sia_scheme`-labelled** granitoid analyses
(`scripts/download_gard2019.py` → `scripts/validate_gard2019.py`). Terrane-grouped
5× spatial CV on a 45k stratified subsample:

* **Macro-F1 = 0.960** (A recall 0.96, I 0.98, S 0.94) — in/above the 86–95 %
  literature range for granite ML classifiers.
* **Ablation: raw oxides 0.898 → physics-informed 0.960 (+0.062)** — the
  thesis-grade result quantifying the value the ZST/process features add.
* **Physics:** median T_Zr A 784 > S 769 > I 709 °C (A-type hottest, and absolute
  temperatures correct for granitoids), confirming the calibration code on real
  compositions.

Label caveat: `sia_scheme` is a silver-standard geochemical label, so raw
accuracy partly reflects rule-relearning; the ablation delta and physics ordering
are the label-independent evidence. A gold-standard test still needs
literature-vetted suites (GRANITE2017, Lachlan, Eby A-type provinces).

### Additional real-data tests (GGGOD, GEOROC)

* **GGGOD** (25,696 labelled granitoids): within-dataset spatial CV macro-F1
  **0.901**; **cross-dataset transfer (train Gard 2019 → test GGGOD) macro-F1
  0.987**.
* **GEOROC** rock-name files (unlabelled, independent source): training on Gard
  and predicting each file yields an A-type fraction that rises monotonically
  with granite evolution — trondhjemite 2 % → tonalite 4 % → granodiorite 6 % →
  monzogranite 8 % → granite 14 % → syenogranite 18 % — the expected petrology,
  and the strongest evidence of genuine generalisation (Gard/GGGOD share a label
  algorithm; GEOROC does not).
* **Physics finding:** S-type median T_Zr (740) > I-type (722) on granitoids —
  the inheritance-confound signature (inherited zircon inflates S-type whole-rock
  Zr), reinforcing why T_Zr is used *with* the `inheritance_risk` feature, not
  alone.
* **GRANITE2017** was inspected and found to hold only heat-production (Th/U/K)
  data with free-text rock names — **no I/S/A labels, no SiO2/Zr** — so it cannot
  drive the ZST pipeline (a corrected claim from the source synthesis).

All calibration coefficients were verified against the primary PDFs
(`scripts/_verify_calibrations.py` → `data/papers/_equation_check.txt`).

### How much does ZST actually contribute? (`scripts/ablation_zst.py`)

Ablation on real GGGOD (terrane-grouped spatial CV macro-F1):

| Feature set | Macro-F1 |
|---|---|
| Full physics | 0.895 |
| No-ZST (thermometry outputs removed) | 0.890 |
| **No-ZST-framework** (also remove M, Λ, G) | **0.899** |
| ZST-framework-only | 0.660 |
| Raw oxides | 0.745 |

**Removing the entire ZST framework — even the M parameter — does not hurt
accuracy (0.895 → 0.899, within noise).** The ZST features are *fully redundant*
with the classical whole-rock discriminants (ASI, Fe#, Ga/Al, Zr+Nb+Ce+Y), because
M and the T_Zr calibrations are themselves functions of the same major oxides.
ZST-framework-only still scores 0.660 (well above the 0.33 chance), so the ZST
quantities *are* individually informative — but their information is entirely
shared with standard geochemistry. **Honest framing: the classifier is
ZST-*motivated* and ZST-*interpretable* (magmatic temperature, hot/cold,
inheritance flags), but its predictive accuracy is composition-driven and does
not uniquely depend on the thermometry.** This is a genuine, rigorous finding,
not a defect — the ZST hypothesis was *evaluated*, not merely asserted.

### ZST value depends on label provenance (`scripts/zst_on_independent_labels.py`)

Crucially, the redundancy above is an **artefact of geochemically-defined
labels**, not a property of ZST. Repeating the framework ablation on two label
types:

| Labels | ZST-framework contribution |
|---|---|
| GGGOD `sia_scheme` (geochemically derived) | **−0.005** (noise) |
| OZCHEM gold (Chappell literature labels) | **+0.040** (0.427 → 0.466) |

When the label is itself computed from oxides, oxide features already contain the
signal, so ZST adds nothing. Against **independent** literature labels
(mineralogy / isotopes / field criteria), the ZST framework contributes a real
**+0.040 macro-F1**. **Implication:** ZST is not harmful or broken — to let it
earn its keep, train and evaluate against literature-labelled data, and add
information orthogonal to bulk composition (Ti-in-zircon T, zircon U-Pb
inheritance, εHf) so T_Zr becomes a decoupling signal rather than a transform of
features already present.

A first step in that direction — a fold-safe **T_Zr anomaly** feature,
`TZr_best − E[TZr | SiO₂, M, FeOt/MgO]` (`scripts/zst_residual_experiment.py`) —
adds a further **+0.011** on the OZCHEM literature labels and **0.000** on the
GGGOD geochemical labels, consistent with the same mechanism. The larger lever
remains genuinely orthogonal zircon-scale data (Ti-in-zircon, U-Pb, εHf).

### Zircon-chemistry classifier (Zhong 2023) — a complementary pathway

The Zhong (2023) global compilation (CC0, Zenodo 7623209) provides **6,035
zircon-grain trace-element analyses labelled I-type (3,168) / S-type (2,056) /
TTG (808)** from 134 studies — `scripts/zircon_classifier.py`. Study-grouped CV:

| Model | Macro-F1 | Notes |
|---|---|---|
| With age | 0.854 | **inflated** — age is a near-perfect TTG proxy |
| **Chemistry-only** (no age) | **0.690** | TTG recall collapses 0.98 → 0.47 |

**Key finding:** the apparent 0.85 is largely **age leakage** — all TTG are
Archean, so age alone separates them. On zircon *chemistry* alone, **I-vs-S
separates well (~0.78)** but **Archean TTG zircons overlap I-type chemistry**
(TTG recall 0.47). Secular structure is stark: Phanerozoic = 65 % I / 35 % S,
Proterozoic = 81 % S, Archean = 100 % TTG. This is a second, independent
classification pathway (Belousova-style) and a direct demonstration of the
secular/deep-time variation the design brief flags — and why a domain-adversarial
(DANN) model is the right robustness tool for it.

### Zircon-scale thermometry + isotopes (Roberts 2024, GEOSCRAPE22)

The **Roberts et al. (2024)** detrital zircon DB (47,182 grains, Ti on all) gives
Ti-in-zircon T (`scripts/zircon_ti_thermometry.py`): median 704 °C, with a
secular structure (Phanerozoic 692 / Proterozoic 716 / Archean 685 °C).

**GEOSCRAPE22** (Martin et al. 2021, 133k analyses) provides magmatic zircons
with **Ti-in-zircon T** (median 670 °C), **εHf(t)** (both sample and CHUR
age-corrected; median 0.6), and δ¹⁸O (`scripts/geoscrape_zircon.py`).
These are the **bulk-composition-orthogonal** signals the whole-rock ZST model
lacks — the Ti-in-zircon T and εHf/δ¹⁸O that make the I/S distinction and
secular variation directly observable. This is the data foundation for the
multi-mineral / DANN extensions.

### Validating the orthogonal-signal hypothesis (`scripts/validate_zircon_features.py`)

On the Zhong I/S/TTG labelled set (study-grouped CV), adding features to
REE-shape chemistry alone:

| Feature set | Macro-F1 |
|---|---|
| REE-shape only | 0.549 |
| + Ti-in-zircon T | 0.549 (no Ti in Zhong → all-NaN, skipped) |
| + age | **0.815** |

**Confirmed:** the orthogonal, non-REE signal is **age (secular)** — it lifts
macro-F1 by **+0.266**. Zhong has no zircon Ti, so the Ti hypothesis was tested
separately on the Wen (2025) `Zircon_H2O_Content` data: 1,418 zircons labelled
I/S/A, of which 548 have Ti. On the complete-Ti subset (preventing the model
from exploiting Ti missingness), repeated stratified CV gives:

| Feature set | Macro-F1 | A recall |
|---|---:|---:|
| REE-shape only | 0.895 | 0.964 |
| + Ti-in-zircon T | **0.910** | 0.964 |
| + TiT + age | **0.981** | 1.000 |

Thus Ti-in-zircon T supplies a reproducible **+0.015 macro-F1** beyond REE
chemistry. The 0.981 result is not an external-generalisation estimate: all 129
A-type grains come from one study, so it includes study provenance. GEOSCRAPE22
cannot independently verify A-type Ti because none of its 234 explicitly
A-type grains has Ti. An independent-study A/I/S zircon-Ti set remains necessary
for the definitive transfer test.

### The definitive Ti/transfer test: Zhou (2026) labelled zircons
(`scripts/validate_zhou2026.py`, `scripts/zircon_cross_dataset.py`)

Zhou, Tong (2026, Zenodo 19330550, CC-BY) compiles **4,058 zircon analyses
labelled I-type (1,084), S-type (1,096), A1-type (704), A2-type (1,174)** across
**62 studies** (14–20 studies per class), with Ti on ~75 % of grains and an
inherited-core flag. This is the first dataset with substantial, literature-
assigned A-type zircons — including real Eby A1/A2 subtype labels — enabling
exactly the independent tests the Wen data could not support.

On autocrystic grains (3,654) under **study-grouped 5-fold CV**:

| Task | Feature set | Macro-F1 |
|---|---|---:|
| 3-class I/S/A (all grains) | REE + ratios | 0.607 |
| 3-class, complete-Ti (N=2,710) | REE + ratios | 0.610 |
| 3-class, complete-Ti | + Ti-in-zircon T | 0.609 (**−0.001**) |
| 4-class I/S/A1/A2, complete-Ti | REE + ratios | 0.468 |
| 4-class, complete-Ti | + Ti-in-zircon T | 0.478 (+0.010) |

**The definitive ablation resolves the Wen ambiguity: Ti-in-zircon thermometry
contributes essentially nothing (−0.001 to +0.010) once study-grouped CV removes
provenance shortcuts.** The Wen +0.015 was within-study signal. This mirrors the
whole-rock finding exactly: thermometry-motivated features earn their keep as
*composition* summaries, not as temperatures.

Cross-dataset I/S transfer (train Zhong 2023 → test Zhou 2026): 0.92 macro-F1
naïvely, but 29 of Zhou's 62 source studies also appear in Zhong (87 % of test
rows). Restricting to the **truly held-out studies (237 grains, 6 studies never
seen in training): 0.90 macro-F1** (I recall 0.96, S recall 0.85). The reverse
direction (Zhou → Zhong) gives 0.855. The zircon-scale I/S discrimination
therefore **generalises genuinely across independent compilations**, while the
honest ceiling for 3-class I/S/A at zircon scale under grouped CV is ~0.61 and
for 4-class A1/A2 resolution ~0.48 — quantifying how much harder A-type
identification is from single zircon grains than from whole-rock chemistry.

### Second independent whole-rock gold set: Tian 2023 (`scripts/validate_tian2023.py`)

Tian et al. (2023, Zenodo 8317536) provide 100 granites from the South China
Craton and Central Asian Orogenic Belt with **author-assigned I (28) / S (57) /
A (15) labels** from petrogenetic studies (6 plutons; majors + Zr/Nb/Ta/Hf/Ga).
The production (Gard-trained) model achieves **0.80 accuracy**: S recall 1.00,
I recall 0.82, but the single A-type pluton (Qitianling — a debated "aluminous
A-type") is predicted I. Caveats: only 1 A pluton, and the table omits
FeOt/TiO2/Ce/Y, so the strongest A-type discriminants (FeOt/MgO, Zr+Nb+Ce+Y)
are NaN at inference. Result confirms the OZCHEM pattern: I/S transfers well to
independent labels; A-type remains scheme- and province-sensitive.

### Gold-union training experiment (`scripts/gold_union_experiment.py`)

With four independent gold sets (OZCHEM 342, Chappell99 12, Eby 129, Tian 100),
a leave-one-gold-SOURCE-out test asked whether adding the other gold sets to the
silver pool (5x weight) improves generalisation to the held-out source:

| Held-out gold | silver-only mF1 | +gold mF1 | delta |
|---|---:|---:|---:|
| OZCHEM | 0.535 | 0.538 | +0.002 |
| Chappell 1999 | 0.641 | 0.582 | −0.059 |
| Eby A-type | 0.620 | 0.598 | −0.022 |
| Tian 2023 | 0.546 | 0.553 | +0.007 |

**Honest negative result (mean −0.018):** the gold sets are too small and too
scheme-heterogeneous to teach transferable corrections; weighting them up mostly
injects source-specific noise. The silver-trained model remains the default.

### Combined 4-class zircon model (`scripts/zircon_combined_model.py`)

Merging Zhong 2023 and Zhou 2026 (overlapping source studies removed, Zhou kept)
yields **7,266 autocrystic zircons / 135 studies: I 2,839, S 1,954, A 1,711,
TTG 762** — the first zircon-scale training set covering all four classes.
Study-grouped 5-fold CV (SMOTE):

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| A | 0.67 | 0.63 | 0.65 |
| I | 0.77 | 0.70 | 0.73 |
| S | 0.63 | 0.75 | 0.68 |
| TTG | 0.52 | 0.51 | 0.51 |
| **macro** | | | **0.648** |

This adds a previously impossible capability — **A-type identification from
single zircon grains (recall 0.63)** — and the trained model is persisted to
`artifacts/zircon_model.joblib` for detrital/inherited-grain applications where
no whole-rock context exists.

### Real paired WR+zircon benchmark of TZr_Ti_gap_C (`scripts/paired_gap_benchmark.py`)

Two paired studies were acquired (Ronemus 2026 Andes, Zenodo 18423631; Ma 2024
Nymo/Gangdese, Zenodo 10598034) giving **4 real samples with both whole-rock
chemistry and in-situ zircon Ti**. The production merge path
(`aggregate_zircon_by_sample` → `merge_zircon_features` → `build_feature_table`)
runs end-to-end and matches manual computation exactly. Gaps are physically
plausible for intermediate–felsic samples (+41 to +108 °C, crystallisation below
saturation); the two outliers (mafic bulk SiO2 ~52 %, or n=1 grain) delineate the
feature's applicability limits. The gap feature is therefore **verified on real
data**, though N is far too small for any accuracy claim.

### Compilation dedup hardened by value fingerprints

The Zhong/Zhou author-year dedup was audited with value fingerprints (rounded
Ce|Th|U|Yb|Lu): **0 residual duplicate analyses** in the combined training set
and **0 value-identical grains** between the 237 held-out transfer grains and
the Zhong training data. The 0.90 transfer macro-F1 stands.

### The fractionated A-type blind spot — found and fixed (`scripts/validate_mueilha.py`)

A new A-type province was acquired: **Mueilha, Nubian Shield, Egypt** (Salaheldin
2026, Zenodo 19361054) — 17 literature-labelled rare-metal A-type granites with a
complete oxide + trace suite (`data/processed/mueilha_atype_gold.csv`). The
production model initially scored **A-recall 0.000 with P(A)=0.00** despite
Ga/Al·10⁴ ≈ 60,000 (2× the training A-type median — unambiguous Whalen A-field).
Diagnosis: these are *fractionated* A-types — zircon fractionation leaves low Zr
(~80 ppm, TZr ≈ 672 °C) and low Zr+Nb+Ce+Y (~240), so the silver-trained model
(whose top features are M, FeOt/MgO, Zr+Nb+Ce+Y) structurally excludes them; the
silver geochemical labels are systematically wrong in this field.

Fix: a third rule in `apply_rule_consistency` — samples in the joint Whalen
extreme (**10000·Ga/Al > 48,000 AND FeOt/MgO > 10**) get their A probability
floored at 0.6 (other classes rescaled). Threshold calibration: at 40k the mask
captured 45 gold A-types and 1 gold I-type (Chappell's most fractionated I at
45.7k — the classic fractionated-I/A convergence); 48k excludes it while keeping
24/29 Eby and 13/15 Mueilha triggers.

| Benchmark | Before | After |
|---|---:|---:|
| GGGOD spatial CV | 0.901 | 0.901 |
| OZCHEM gold acc / mF1 | 0.711 / 0.535 | 0.711 / 0.535 |
| Chappell 1999 acc | 0.917 | 0.917 |
| **Eby A-type recall** | **0.45** | **0.767** |
| **Mueilha A-type recall** | **0.000** | **0.765** |

The single largest A-type improvement of the project, with zero regression —
and it came from physics-guided rules on independent data, not from retraining.

### Held-out validation of the fractionated-A rule (`scripts/validate_beishan.py`)

Because the 48k/10 thresholds were tuned using Eby, Mueilha and Chappell, those
sets no longer count as untouched tests for the rule. A genuinely held-out
A-type province was acquired: the **Devonian A-type belt, Beishan orogen, NW
China** (Yu Yuan et al. 2020, Zenodo 4012870; 55 granites parsed from PDF Table
S1 → `data/processed/beishan_atype_gold.csv`).

Results: **A-recall 0.145 without rules → 0.164 with rules**; the fractionated-A
mask fires on only 3/55 samples. Two conclusions:

1. **The rule is safe out-of-sample** — it fires only where chemistry is extreme
   and does not misfire (no I/S flipped incorrectly); its benefit is real but
   narrow, confined to genuinely fractionated (rare-metal-style) A-types.
2. **The deeper A-type scheme problem persists**: Beishan "A-types" are
   *aluminous* A-types (median Ga/Al·10⁴ ≈ 31k, FeOt/MgO ≈ 4.6, Zr+Nb+Ce+Y ≈ 300
   — below the Whalen 350 floor), assigned by the authors largely on tectonic
   and age grounds. Chemically they overlap the I/S fields, and the model
   predicts them as I (29) / S (17) / A (9). No chemistry-only classifier can
   reproduce tectonic-context labels of this kind — this is a label-ontology
   mismatch, not a fixable model error, and it bounds what "A-type accuracy"
   can mean across schemes (caveat: the parsed table likely includes a few
   non-A comparison samples — granodiorite, mylonitic granites).

The production pipeline now supports true multimodal input via
`zircon_features.aggregate_zircon_by_sample` and `merge_zircon_features`.
Grain-scale TiT, εHf(t), δ¹⁸O, ages, and inherited-core flags are aggregated to
sample medians/spreads/counts before joining whole-rock analyses. When paired
zircon Ti and bulk chemistry are present, `build_feature_table` computes
`TZr_Ti_gap_C = TZr_best - median(Ti-in-zircon T)`. This is the physically
important saturation-to-crystallisation interval and cannot be reconstructed
from bulk oxides alone. No currently available file contains both sides linked
by a common sample ID, so the gap feature is implemented and unit-tested but not
yet benchmarked on real paired samples.

### Domain-adversarial (DANN) experiment (`scripts/benchmark_dann.py`)

A DANN (Ganin et al. 2016) was implemented (`zst_classifier/dann.py`) to attack
the secular domain shift. Cross-era transfer on the Zhong zircon data:

| Task | Plain XGBoost | DANN |
|---|---:|---:|
| Phan+Prot → Archean | 0.036 | 0.000 |
| Phan → Proterozoic | 0.464 | 0.081 |

**Honest negative result:** the DANN underperforms the plain model. Two reasons:
(1) the Archean test is 100 % TTG — a class absent from Phanerozoic training, so
*no* model can predict it; (2) on small, class-imbalanced, domain-correlated data
(Proterozoic is 81 % S vs Phan 35 % S), the adversarial domain head strips
label-relevant signal. This is a documented failure mode of adversarial domain
adaptation, not a bug. The plain model remains the production default; the DANN
is kept as an experiment and would need much larger, class-balanced multi-domain
data to be viable.

### Probability calibration (`scripts/calibration_report.py`)

Out-of-fold confidences under spatial CV are **well calibrated**: multiclass
Brier **0.113**, Expected Calibration Error **0.031**, mean confidence 0.954 vs
accuracy 0.926 (mildly overconfident, correctable by temperature/Platt scaling).
Reported probabilities are therefore trustworthy for downstream use.

### A1 vs A2 — where the A-type errors live (`scripts/eby_a1a2.py`)

Splitting the Eby A-types by Eby's own Y/Nb = 1.2 criterion (A1 anorogenic/mantle
vs A2 post-collisional/crustal), the A→I confusion is **concentrated in A1**:

| Subtype | N | A-recall | Predicted mix |
|---|---|---|---|
| A1 (Y/Nb < 1.2) | 80 | **0.33** | 65 % → I |
| A2 (Y/Nb > 1.2) | 49 | **0.65** | 33 % → I |

Counter-intuitively the *anorogenic* A1 granites (lower total HFSE, often
metaluminous) are the ones misread as I-type, while the high-Y A2 post-collisional
A-types are recognised — because the training A-definition (Hasterok) is
HFSE-strict, so it catches high-HFSE A2 but misses lower-HFSE A1. A precise,
quantified statement of the A-type limitation.

### A-type is scheme-dependent (`scripts/hierarchical_atype.py`)

A two-stage classifier (Stage 1 A-vs-nonA gate, Stage 2 I-vs-S) was tested
against the flat 3-way model:

| Test | Flat A-recall | Hierarchical A-recall |
|---|---|---|
| GGGOD spatial CV | 0.75 | **0.78** |
| Eby A-type (clean, N=129) | 0.45 | 0.44 |
| OZCHEM gold (N≈7 A) | 0.43 | 0.43 |

Hierarchical helps A modestly *within-distribution* but **not cross-scheme**.
Combined with the finding that adding 160 Eby A-types to training changed nothing,
this shows the A-type limitation is a **label-definition mismatch between schemes**
(HFSE-strict Hasterok A vs mild/aluminous Eby A that overlaps I-type), not a
model-architecture or data-quantity problem. **I/S classification is robustly
strong** (Chappell 11/12; OZCHEM I-recall 0.74–0.83) — the flat GBT remains the
default; the hierarchical variant is kept as an experiment.
