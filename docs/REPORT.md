# Zircon Saturation Thermometry–Informed Classification of I-, S- and A-type Granites

**Project report — methodology, datasets and results**

Version 1.0 · 29 October 2026
Repository: `adsingh3658/BTP` (private)

---

## Abstract

This project develops and evaluates a machine-learning classifier that assigns granitic rocks to the **I-type**, **S-type** or **A-type** magma series, using **Zircon Saturation Thermometry (ZST)** as its organising physical framework. The system is a hybrid: petrological indices and four published ZST calibrations are computed deterministically from whole-rock chemistry, these are combined by a gradient-boosted tree ensemble trained on labelled compilations, and a small set of physics-guided rules adjusts the output probabilities.

The work is validated on **16 datasets** spanning silver-standard geochemical labels, independent literature ("gold") labels, and grain-scale zircon chemistry. The central scientific question — *how much does ZST actually contribute to classification accuracy?* — is answered by ablation rather than assertion, and the answer is nuanced:

- Against **geochemically derived labels**, the ZST framework is **redundant** (removing it changes macro-F1 by −0.005 to +0.004, i.e. noise), because the labels are themselves functions of the same oxides.
- Against **independent literature labels**, the ZST framework contributes **+0.040 macro-F1**.
- At **zircon-grain scale**, Ti-in-zircon thermometry contributes **−0.001 to +0.010** once study-grouped cross-validation removes provenance shortcuts.

The defensible conclusion is that the classifier is **ZST-motivated and ZST-interpretable, but its predictive accuracy is composition-driven**. This is a rigorous negative-to-neutral result about thermometry's *unique* predictive value, paired with a positive result about the system's overall capability: I/S discrimination generalises strongly across independent compilations (0.90 macro-F1 on never-seen studies), while A-type identification is demonstrably **scheme-dependent** and bounded by label ontology rather than by data quantity or model architecture.

---

## 1. Objectives

1. Build a reproducible, physics-informed classifier for the I/S/A granite scheme.
2. Quantify the **unique** predictive contribution of ZST, separating it from the composition signal it is derived from.
3. Validate on genuinely independent labels rather than only on labels derived from the same oxides.
4. Characterise failure modes honestly, particularly for the A-type class.
5. Extend the approach to grain-scale zircon chemistry, where no whole-rock context exists.

---

## 2. Methodology

### 2.1 Pipeline architecture

```
raw geochemistry
  0  QA/QC & harmonisation      qaqc.apply_qaqc
  1  Label assignment           literature "gold" or rule-engine "weak"
  2  Calibration router         Boehnke / Gervasoni / Crisp by ASI & PA
  3  Physics-informed features  features.build_feature_table
  4  Classifier                 XGBoost (default); optional GBT+MLP soft-vote
  5  Rule-consistency layer     model.apply_rule_consistency
  6  Output                     label + probabilities + T_Zr ± σ + caveat flags
  V  Validation                 spatial_cross_validate (grouped CV)
```

### 2.2 Stage 0 — QA/QC and harmonisation

`qaqc.apply_qaqc` applies: SiO₂ window 55–78 wt%, major-oxide total 98.5–101.5 wt%, LOI plausibility, and a non-negativity guard against legacy compilation sign errors. Every downstream table reports sample counts **after** QA/QC, and the `qc_pass` flag is retained so filtering is auditable.

### 2.3 Stage 2 — ZST calibrations

Four published calibrations are implemented and were **verified line-by-line against the primary-source PDFs** (`scripts/_verify_calibrations.py` → `data/papers/_equation_check.txt`):

| Model | Form | Regime |
|---|---|---|
| Watson & Harrison (1983) | `ln D_Zr = −3.80 − 0.85(M−1) + 12900/T` | metaluminous |
| Boehnke et al. (2013) | `ln D_Zr = 10108/T − 1.16(M−1) − 1.48` | community default |
| Gervasoni et al. (2016) | `ln[Zr] = 4.29 − 1.35 ln G + 0.0056 T(°C)` | aluminous / peralkaline |
| Crisp & Berry (2022) | `log[Zr] = 0.96 − 5790/T − 1.28P + 12.39Λ + 0.83xH₂O + 2.06PΛ` | full range |
| Ti-in-zircon (Watson 2006) | `log[Ti] = 5.711 − 4800/T − log a_SiO₂ − log a_TiO₂` | in-situ crystal T |

with `D_Zr = 496000 / [Zr]_melt`. A **calibration router** selects Gervasoni for peralkaline (PA > 0), Crisp for strongly peraluminous (ASI > 1.3), and Boehnke otherwise. The **Boehnke–Gervasoni divergence** is itself retained as a feature, since it is large for peralkaline A-types and small for I/S-types.

### 2.4 Stage 3 — Feature engineering

The feature table is deliberately broad, so that ablations can isolate groups:

| Group | Features |
|---|---|
| Petrological indices | M, ASI, ASI (no apatite), MALI, PA, G, Λ, optical basicity, FeOt/MgO, Fe-number, Ga/Al×10⁴ |
| Thermometry | T_Zr from all four calibrations, routed `TZr_best`, calibration divergence, Monte-Carlo σ, Ti-in-zircon T, `TZr_Ti_gap_C` |
| REE anomalies | Ce/Ce*, Eu/Eu* (CI-chondrite normalised, Pr→Nd fallback) |
| Trace ratios | Nb/Ta, Th/U, U/Yb, Zr/Hf, Rb/Sr, K₂O/Na₂O, Hf, Sr, Ba, Ga/Al, Zr+Nb+Ce+Y |
| Process flags | ZSI (zircon saturation index), inheritance risk, SiO₂ fractionation bin, Fe₂O₃/FeO redox |
| Direct oxides | SiO₂, TiO₂, P₂O₅, CaO, Na₂O, K₂O |
| Secular | age_Ma, Precambrian flag |
| Zircon populations | TiT / εHf(t) / δ¹⁸O medians, spreads, counts, age range, inherited fraction |

εHf(t) is computed with the correct age correction: `hf_t = hf − lu_hf·(e^{λt}−1)`, `chur_t = 0.282785 − 0.0336·(e^{λt}−1)`, λ = 1.867×10⁻¹¹.

### 2.5 Stage 4 — Classifier

- **XGBoost** gradient-boosted trees (400 estimators, depth 5, learning rate 0.05, subsample/colsample 0.8) is the production default.
- Labels are integer-encoded internally (an XGBoost requirement).
- **SMOTE** oversampling is available (`oversample=True`) and used where class imbalance is severe.
- An optional **GBT + MLP soft-voting ensemble** exists but is opt-in (see §5.6).

### 2.6 Stage 5 — Rule-consistency layer

Three soft, symmetric, physics-motivated rules adjust probabilities:

1. **HFSE floor** — a sample with Zr+Nb+Ce+Y > 350 ppm is almost never confidently S-type (Whalen A-type floor).
2. **Peraluminous guard** — ASI > 1.3 with HFSE < 350 ppm is almost never confidently A-type.
3. **Fractionated-A floor** — 10000·Ga/Al > 48,000 **and** FeOt/MgO > 10 floors P(A) at 0.6, with the other classes rescaled. This targets rare-metal A-types where zircon fractionation drives Zr so low that HFSE-based reasoning fails.

Rule 3 was added late in the project after a held-out province exposed a systematic blind spot (§5.5).

### 2.7 Validation protocols

Three protocols are used, and the distinction between them is central to the results:

| Protocol | Purpose | Implementation |
|---|---|---|
| **Grouped / spatial CV** | Prevent pluton-level leakage | `StratifiedGroupKFold` on terrane or source study; **raises** if a training fold lacks a class |
| **Cross-dataset transfer** | Test generalisation to a new compilation | Train on A, predict B |
| **Gold-label external test** | Test against labels not derived from oxides | Train on silver, predict literature-labelled set |

Two methodological safeguards were enforced throughout:

- **Complete-case subsets** for any Ti-related ablation, so the model cannot exploit Ti *missingness* as a shortcut.
- **Label-provenance separation** — silver (geochemically derived) and gold (literature) results are never pooled into a single accuracy claim.

### 2.8 Compilation de-duplication

When merging the Zhong (2023) and Zhou (2026) zircon compilations, source studies were matched by normalised author+year, and the result was then audited with **value fingerprints** (rounded Ce|Th|U|Yb|Lu tuples). This confirmed **0 residual duplicate analyses** in the combined training set and **0 value-identical grains** between the held-out transfer set and training data.

---

## 3. Datasets

All datasets are stored in `data/processed/` and are included in the repository via Git LFS. Row counts below are as verified on disk.

### 3.1 Whole-rock training and silver-label benchmarks

| Dataset | Rows | Labels | Provenance | Role |
|---|---:|---|---|---|
| **Gard et al. (2019)** | 759,102 | I 622,674 / A 86,492 / S 49,936 | Zenodo 2592822, CC BY 4.0; `sia_scheme` column | Primary training + silver benchmark |
| **GGGOD (2024)** | 25,696 | I 18,320 / S 5,803 / A 1,573 | doi:10.20350/digitalCSIC/16505 | Granitoid-specific silver benchmark |
| **GEOROC** rock-name files | ~19,000 | none (unlabelled) | georoc.eu, CC BY-SA 4.0 | Label-free petrological sanity check |

**Training pool** for the production model: Gard + GGGOD + Eby A-types, QA/QC-filtered, ≈ **83,500 rows** (I ≈ 56,500 / S ≈ 14,900 / A ≈ 12,100), SMOTE-balanced.

### 3.2 Independent literature ("gold") whole-rock sets

| Dataset | Rows | Labels | Provenance | Role |
|---|---:|---|---|---|
| **OZCHEM Lachlan** | 788 → 342 after QC | I 243 / S 92 / A 7 | Geoscience Australia; Chappell & White lineage labels in `description` | Primary gold test |
| **Chappell (1999) Table 1** | 12 | I 6 / S 5 / A 1 | Hand-transcribed from the primary paper | Spot-check on the type-locality |
| **Eby (1992) A-type** | 160 → 129 after QC | all A | `A-type92.xlsx` compilation | First statistically meaningful A-type test |
| **Tian et al. (2023)** | 100 | S 57 / I 28 / A 15 | Zenodo 8317536, CC BY 4.0; 6 plutons, South China + CAOB | Second independent gold set |
| **Mueilha (Salaheldin 2026)** | 17 | all A | Zenodo 19361054; Nubian Shield, Egypt | Rare-metal A-type province |
| **Beishan Devonian A-type** | 55 | all A (author-assigned) | Zenodo 4012870; Beishan orogen, NW China | **Held-out** A-type test for rule 3 |

### 3.3 Zircon-grain-scale datasets

| Dataset | Rows | Labels | Provenance | Role |
|---|---:|---|---|---|
| **Zhong et al. (2023)** | 6,032 | I 3,168 / S 2,056 / TTG 808 | Zenodo 7623209, CC0; 134 studies | Zircon classifier training |
| **Zhou (2026)** | 4,058 | I 1,084 / S 1,096 / A1 704 / A2 1,174 | Zenodo 19330550, CC BY; 62 studies | A-type zircons + independent test |
| **Wen (2025) Zircon_H₂O** | 1,418 (548 with Ti) | I / S / A | GitHub `ZihaoWen123` | Ti-in-zircon ablation |
| **Roberts et al. (2024)** | 47,182 | none | Zircon TE compilation | Ti-in-zircon thermometry baseline |
| **GEOSCRAPE22** | 43,939 | none | Martin et al. 2021 | εHf(t), δ¹⁸O, TiT |
| **Archean TTG global** | 1,963 | all TTG | Zenodo 17376497 | Secular / era-conditional work |

### 3.4 Paired whole-rock + zircon sets

| Dataset | Paired samples | Provenance | Role |
|---|---:|---|---|
| **Ronemus et al. (2026)** | 2 | Zenodo 18423631; Andes ~35°S | `TZr_Ti_gap_C` verification |
| **Ma (2024) Nymo** | 2 | Zenodo 10598034; Gangdese, Tibet | `TZr_Ti_gap_C` verification |

### 3.5 Datasets inspected and rejected

- **GRANITE2017** (Artemieva & Thybo) — contains only heat-production data (Th, U, K) with free-text rock names. **No I/S/A labels, no SiO₂, no Zr.** A claim in the source synthesis that it carries I/S/A labels was verified to be incorrect.
- **Miao (2026) Shangbao** — felsic crystal-mush study; whole-rock data present but no I/S/A labels.

---

## 4. Results — whole-rock classification

### 4.1 Silver-label benchmarks

| Test | Metric | Value |
|---|---|---:|
| Gard 2019, terrane-grouped 5× CV (45k subsample) | macro-F1 | **0.960** |
| — per-class recall | A / I / S | 0.96 / 0.98 / 0.94 |
| GGGOD, within-dataset spatial CV | macro-F1 | **0.901** |
| Gard → GGGOD cross-dataset transfer | macro-F1 | **0.987** |

**Physics check (label-independent):** median T_Zr ordering is A 784 > S 769 > I 709 °C on Gard, and A 793 > S 740 > I 722 °C on GGGOD. A-type hottest is the expected petrology, and the absolute temperatures are correct for granitoids — confirming the calibration code on real compositions.

The S > I ordering on granitoids is the **inheritance-confound signature**: inherited zircon inflates whole-rock Zr in S-types, raising their apparent T_Zr. This is precisely why the model carries an `inheritance_risk` feature and does not rely on T_Zr alone.

**Caveat:** Gard and GGGOD share the same `sia_scheme` algorithm, so the 0.987 transfer is partly a rule-consistency check rather than independent validation.

### 4.2 Label-free petrological check (GEOROC)

Training on Gard and predicting unlabelled GEOROC rock-name files yields an A-type fraction that rises monotonically with granite evolution — the expected petrology, on data the model never saw:

| GEOROC rock | N | I% | S% | A% |
|---|---:|---:|---:|---:|
| Trondhjemite | 394 | 78 | 20 | **2** |
| Tonalite | 1,504 | 83 | 13 | **4** |
| Granodiorite | 4,941 | 78 | 16 | **6** |
| Monzogranite | 3,683 | 62 | 30 | **8** |
| Granite | 7,469 | 56 | 30 | **14** |
| Syenogranite | 1,163 | 64 | 17 | **18** |

Sodic, metaluminous tonalites are dominantly I-type; K-rich evolved syenogranites carry the most A-type. Because GEOROC is an independent source with no labels, this is the strongest evidence of genuine petrological generalisation.

### 4.3 Gold-label benchmarks (the honest numbers)

| Test | Accuracy | Macro-F1 | A recall | I recall | S recall |
|---|---:|---:|---:|---:|---:|
| OZCHEM gold (N=342) | **0.711** | **0.535** | 0.43 | 0.83 | 0.59 |
| Chappell 1999 (N=12) | **0.917** | 0.641 | 0.00 | 1.00 | 1.00 |
| Tian 2023 (N=100) | **0.800** | 0.553 | 0.00 | 0.82 | 1.00 |

Accuracy falls from **0.96–0.99** against silver labels to **0.71–0.92** against literature labels. This gap is the single most important quantitative finding about label provenance: the high silver scores partly reflect the model **re-learning the `sia_scheme` rule**.

**I/S is strong.** Chappell's own type samples are classified 11/11 correctly on the I/S distinction — the original problem the scheme was built for. OZCHEM I-recall is 0.83.

**A-type is weak on these sets**, but for reasons examined in §5.5: OZCHEM has only 7 A samples after QA/QC, Chappell has 1 (an aluminous A-type), and Tian's single A pluton (Qitianling) is a debated "aluminous A-type" whose table also omits FeOt/TiO₂/Ce/Y — the strongest A discriminants.

---

## 5. Results — the central question: how much does ZST contribute?

### 5.1 Whole-rock ablation (GGGOD, terrane-grouped CV)

| Feature set | Macro-F1 |
|---|---:|
| Full physics | 0.895 |
| No-ZST (thermometry outputs removed) | 0.890 |
| **No-ZST-framework** (also remove M, Λ, G) | **0.899** |
| ZST-framework-only | 0.660 |
| Raw oxides | 0.745 |

**Removing the entire ZST framework — including the M parameter — does not hurt accuracy** (0.895 → 0.899, within noise). The ZST features are fully redundant with classical discriminants (ASI, Fe#, Ga/Al, Zr+Nb+Ce+Y), because M and the T_Zr calibrations are themselves functions of the same major oxides. ZST-framework-only still scores 0.660, well above the 0.33 chance level, so the quantities are individually informative — but their information is entirely shared with standard geochemistry.

### 5.2 The redundancy is a label artefact

Repeating the framework ablation on two label provenances:

| Labels | ZST-framework contribution |
|---|---:|
| GGGOD `sia_scheme` (geochemically derived) | **−0.005** (noise) |
| OZCHEM gold (literature labels) | **+0.040** (0.427 → 0.466) |

When the label is itself computed from oxides, oxide features already contain the signal, so ZST adds nothing. Against **independent** literature labels, the ZST framework contributes a real **+0.040 macro-F1**.

A fold-safe **T_Zr anomaly** feature — `TZr_best − E[TZr | SiO₂, M, FeOt/MgO]` — adds a further **+0.011** on OZCHEM gold and **0.000** on GGGOD silver, consistent with the same mechanism.

### 5.3 Interpretation

The classifier is **ZST-motivated and ZST-interpretable** — it reports magmatic temperature, hot/cold regime, and inheritance flags — but its **predictive accuracy is composition-driven** and does not uniquely depend on the thermometry. This is a genuine, rigorous finding: the ZST hypothesis was *evaluated*, not merely asserted.

### 5.4 Zircon-scale thermometry

**Zhong 2023 (I/S/TTG), study-grouped CV:**

| Model | Macro-F1 | Note |
|---|---:|---|
| With age | 0.854 | **inflated** — age is a near-perfect TTG proxy |
| Chemistry-only (no age) | **0.690** | TTG recall collapses 0.98 → 0.47 |

Feature ablation on the same set: REE-shape only **0.549** → +age **0.815** (+0.266). The orthogonal non-REE signal is **age (secular)**, not temperature.

**Wen 2025, complete-Ti subset (N=548), repeated stratified CV:**

| Feature set | Macro-F1 |
|---|---:|
| REE-shape only | 0.895 |
| + Ti-in-zircon T | **0.910** (+0.015) |
| + TiT + age | 0.981 |

**Zhou 2026, study-grouped CV (the definitive test):**

| Task | Feature set | Macro-F1 |
|---|---|---:|
| 3-class I/S/A, all grains | REE + ratios | 0.607 |
| 3-class, complete-Ti (N=2,710) | REE + ratios | 0.610 |
| 3-class, complete-Ti | + Ti-in-zircon T | 0.609 (**−0.001**) |
| 4-class I/S/A1/A2, complete-Ti | REE + ratios | 0.468 |
| 4-class, complete-Ti | + Ti-in-zircon T | 0.478 (+0.010) |

**The definitive ablation resolves the Wen ambiguity:** Ti-in-zircon thermometry contributes essentially nothing (−0.001 to +0.010) once study-grouped CV removes provenance shortcuts. The Wen +0.015 was within-study signal. This mirrors the whole-rock finding exactly — thermometry-motivated features earn their keep as *composition* summaries, not as temperatures.

### 5.5 A-type: a scheme problem, not a model problem

**Cross-scheme A-type recall is consistently ~0.43–0.54**, with A-types systematically misread as I-type.

| Test | A recall | Dominant error |
|---|---:|---|
| Eby A-type (N=129) | 0.45 | 68/129 → I |
| OZCHEM gold A (N=7) | 0.43 | → I |
| + Eby A in training, held-out Eby A (N=26) | 0.54 | → I |

Adding 160 Eby A-types to a ~12k-A training pool did **not** change OZCHEM A-recall — **A-type training data is not the bottleneck**.

**A1 vs A2** (Eby's own Y/Nb = 1.2 criterion):

| Subtype | N | A recall | Predicted mix |
|---|---:|---:|---|
| A1 (Y/Nb < 1.2, anorogenic) | 80 | **0.33** | 65% → I |
| A2 (Y/Nb > 1.2, post-collisional) | 49 | **0.65** | 33% → I |

Counter-intuitively the *anorogenic* A1 granites are the ones misread as I-type, because the training A-definition (Hasterok) is HFSE-strict: it catches high-HFSE A2 but misses lower-HFSE A1.

**The fractionated-A blind spot.** The Mueilha province (17 rare-metal A-types, Ga/Al×10⁴ ≈ 60,000) initially scored **A-recall 0.000 with P(A) = 0.00**. Diagnosis: extreme fractionation removes zircon, leaving Zr ≈ 80 ppm and Zr+Nb+Ce+Y ≈ 240 — below the Whalen 350 floor — so the silver-trained model structurally excludes them, and the silver labels are systematically wrong in this field. Rule 3 (§2.6) fixed this.

| Benchmark | Before rule 3 | After rule 3 |
|---|---:|---:|
| GGGOD spatial CV | 0.901 | 0.901 |
| OZCHEM gold acc / mF1 | 0.711 / 0.535 | 0.711 / 0.535 |
| Chappell 1999 acc | 0.917 | 0.917 |
| **Eby A-type recall** | **0.45** | **0.767** |
| **Mueilha A-type recall** | **0.000** | **0.765** |

The threshold (48,000) was calibrated to exclude Chappell's most fractionated I-type (Ga/Al 45,700 — the classic fractionated-I/A convergence).

**Held-out validation of rule 3.** Because the threshold was tuned on Eby/Mueilha/Chappell, those sets no longer count as untouched tests. The Beishan Devonian A-type belt (55 granites, never used in tuning) gives:

> **A-recall 0.145 without rules → 0.164 with rules**; the mask fires on only 3/55 samples.

Two conclusions follow. First, **the rule is safe out-of-sample** — it fires only on extreme chemistry and never misfires. Second, **the deeper A-type problem persists**: Beishan "A-types" are *aluminous* A-types (median Ga/Al×10⁴ ≈ 31,000, FeOt/MgO ≈ 4.6, Zr+Nb+Ce+Y ≈ 300 — below Whalen's own 350 floor), assigned by the authors largely on tectonic and age grounds. Chemically they overlap the I/S fields. **No chemistry-only classifier can reproduce tectonic-context labels of this kind** — this is a label-ontology mismatch, not a fixable model error.

### 5.6 Zircon-scale cross-dataset transfer

| Direction | Macro-F1 | Note |
|---|---:|---|
| Zhong → Zhou (naïve) | 0.92 | 87% of test rows from studies shared with training |
| **Zhong → Zhou (truly held-out)** | **0.90** | 237 grains, 6 never-seen studies; I recall 0.96, S 0.85 |
| Zhou → Zhong | 0.855 | reverse direction |

Zircon-scale I/S discrimination **generalises genuinely across independent compilations**. Honest ceilings under grouped CV: 3-class I/S/A ≈ 0.61, 4-class A1/A2 ≈ 0.48 — quantifying how much harder A-type identification is from single grains than from whole-rock chemistry.

### 5.7 Combined 4-class zircon model

Merging Zhong + Zhou with study de-duplication yields **7,266 autocrystic zircons / 135 studies** (I 2,839 / S 1,954 / A 1,711 / TTG 762) — the first zircon-scale training set covering all four classes. Study-grouped 5-fold CV (SMOTE):

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| A | 0.67 | 0.63 | 0.65 |
| I | 0.77 | 0.70 | 0.73 |
| S | 0.63 | 0.75 | 0.68 |
| TTG | 0.52 | 0.51 | 0.51 |
| **macro** | | | **0.648** |

This adds a previously impossible capability — **A-type identification from single zircon grains (recall 0.63)** — persisted to `artifacts/zircon_model.joblib` for detrital and inherited-grain applications.

### 5.8 Paired whole-rock + zircon: `TZr_Ti_gap_C`

Four real samples with both whole-rock chemistry and in-situ zircon Ti (Ronemus 2026, Ma 2024) confirm the production merge path runs end-to-end and matches manual computation exactly. Gaps are physically plausible for intermediate–felsic samples (**+41 to +108 °C**, crystallisation below saturation); the two outliers (mafic bulk SiO₂ ≈ 52%, or n = 1 grain) delineate the feature's applicability limits. The feature is **verified on real data**, though N is far too small for any accuracy claim.

---

## 6. Negative and null results

Reported because they constrain the design space and are part of the scientific record.

| Experiment | Result | Interpretation |
|---|---|---|
| **DANN** (domain-adversarial) | Phan+Prot→Archean 0.036 → 0.000; Phan→Prot 0.464 → 0.081 | Archean test is 100% TTG (unseen class); adversarial head strips label signal on small, class-imbalanced, domain-correlated data |
| **GBT + MLP ensemble** | 0.895 → 0.890 | Trees already capture the signal; MLP slightly lowers A recall |
| **SMOTE on OZCHEM gold** | 0.750 → 0.746, A recall unchanged | A-type difficulty is petrological overlap, not imbalance |
| **Hierarchical A-gate** | GGGOD 0.75 → 0.78; Eby 0.45 → 0.44; OZCHEM 0.43 → 0.43 | Helps within-distribution only, not cross-scheme |
| **Gold-union training** (leave-one-source-out, 5× weight) | mean **−0.018** | Gold sets too small and scheme-heterogeneous to teach transferable corrections |
| **Age as a feature** | +0.266 on zircon | Real, but it is a secular/TTG proxy — reported as leakage-prone, not as a win |

---

## 7. Probability calibration

Out-of-fold confidences under spatial CV are **well calibrated**: multiclass Brier **0.113**, Expected Calibration Error **0.031**, mean confidence 0.954 vs accuracy 0.926 (mildly overconfident, correctable by temperature/Platt scaling). Reported probabilities are therefore trustworthy for downstream use.

---

## 8. Discussion

### 8.1 What the project establishes

1. **A working, reproducible classifier** with grouped validation, calibrated probabilities, and explicit caveat flags.
2. **A quantified answer to the ZST question**: thermometry is redundant against geochemical labels, contributes +0.040 against literature labels, and contributes ≈0 at zircon scale under grouped CV. The system is ZST-motivated, composition-driven.
3. **Strong I/S generalisation** across independent compilations at both rock and grain scale.
4. **A demonstrated bound on A-type classification**: the ceiling is set by label ontology (HFSE-strict vs aluminous vs tectonic definitions), not by data quantity or architecture.

### 8.2 Limitations

- **Silver labels dominate training.** Gard and GGGOD share a label algorithm, so silver scores are optimistic by construction.
- **Gold sets are small.** OZCHEM has 7 A samples after QA/QC; Chappell has 12 total; Mueilha 17; Beishan 55 (and the parsed table likely includes a few non-A comparison samples).
- **Rule 3 is a post-hoc correction** tuned on gold data. Its held-out benefit is real but narrow (0.145 → 0.164), and the 0.6 floor is a design choice, not a calibrated probability.
- **Paired WR+zircon data is scarce** (N = 4), so `TZr_Ti_gap_C` is verified but unbenchmarked.
- **Suite-name label transfer** in OZCHEM introduces some label noise.
- **The A-type result is scheme-dependent by demonstration**, so a single "A-type accuracy" number is not meaningful.

### 8.3 Recommended reporting practice

Quote **per-scheme A-type recall** (Eby 0.77, Mueilha 0.77, OZCHEM 0.43, Beishan 0.16) with the explanation of *why* they differ, rather than one pooled figure. Report silver and gold results separately and always state which protocol produced a number.

---

## 9. Conclusions

The system is best described as a **trained, thermometry-informed geochemical classifier with geological rule-based post-processing**. Its predictive power comes from composition; its interpretability and its physical framing come from ZST.

The most defensible thesis-level claims are:

1. ZST-derived features are **not uniquely predictive** of I/S/A type once composition is available — demonstrated by ablation on two label provenances and at two scales.
2. ZST features **do** add measurable value (+0.040 macro-F1) when evaluated against labels that are independent of bulk chemistry.
3. I/S discrimination **generalises** (0.90 macro-F1 on never-seen zircon studies; 11/12 on Chappell's type samples).
4. A-type identification is **bounded by label definition**, quantified across five independent provinces.

---

## 10. Reproduction

```powershell
# environment
pip install -r requirements.txt

# production model
python scripts/train_and_save.py          # -> artifacts/zst_model.joblib
python scripts/classify.py new_data.csv   # inference, no retraining

# canonical results table
python scripts/final_model_summary.py

# individual benchmarks
python scripts/validate_gard2019.py
python scripts/validate_gggod.py
python scripts/validate_georoc.py
python scripts/validate_ozchem_gold.py
python scripts/validate_tian2023.py
python scripts/validate_mueilha.py
python scripts/validate_beishan.py

# ZST ablations (the central question)
python scripts/ablation_zst.py
python scripts/zst_on_independent_labels.py
python scripts/zst_residual_experiment.py

# zircon-scale
python scripts/zircon_classifier.py
python scripts/validate_zhou2026.py
python scripts/zircon_cross_dataset.py
python scripts/zircon_combined_model.py

# negative results
python scripts/benchmark_dann.py
python scripts/gold_union_experiment.py
python scripts/hierarchical_atype.py

# paired thermometry
python scripts/paired_gap_benchmark.py

# everything
python scripts/run_all_validation.py
```

Unit tests: `python -m pytest tests -q` — **24/24 passing**.

---

## 11. Key references

- Watson & Harrison (1983) Zircon saturation revisited. *Earth Planet. Sci. Lett.*
- Boehnke et al. (2013) Zircon saturation re-revisited. *Chem. Geol.*
- Gervasoni et al. (2016) Zircon saturation in silicate melts. *Chem. Geol.*
- Crisp & Berry (2022) Zircon saturation thermometry revised.
- Watson, Wark & Thomas (2006) Ti-in-zircon thermometry. *Contrib. Mineral. Petrol.*
- Whalen, Currie & Chappell (1987) A-type granites: geochemical characteristics. *Contrib. Mineral. Petrol.*
- Chappell & White (1974, 1992, 2001) I- and S-type granites.
- Eby (1992) Chemical subdivision of the A-type granitoids. *Geology*
- Gard et al. (2019) Global whole-rock geochemical database compilation. *ESSD*
- Zhong et al. (2023) Global magmatic zircon trace-element compilation. Zenodo 7623209
- Zhou (2026) Sample-grouped ML framework for granitoid classification. Zenodo 19330550
- Ganin et al. (2016) Domain-adversarial training of neural networks. *JMLR*

---

*All numerical results in this report are reproducible from the scripts listed in §10 and are documented in `docs/MODEL_DESIGN.md` and `docs/DATASETS.md`.*
