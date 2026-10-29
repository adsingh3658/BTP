# Literature Review — Reviewed Sources

This synthesis underpins the model in `docs/MODEL_DESIGN.md`. Organised by the
three-part reading outline. Coefficients used in code are in `calibrations.py`.

## Part 1 — ZST foundations & how it works

1. **Watson & Harrison (1983)** — founding calibration; introduces the M
   parameter. *Earth Planet. Sci. Lett.* 64, 295–304.
2. **Harrison & Watson (1983)** — zircon dissolution kinetics (diffusion-limited;
   explains inheritance survival). *Contrib. Mineral. Petrol.* 84, 66–72.
3. **Boehnke et al. (2013)** — modern default recalibration. *Chem. Geol.* 351,
   324–334.
4. **Gervasoni et al. (2016)** — aluminous/peralkaline extension (G parameter).
   *Contrib. Mineral. Petrol.* 171, 21.
5. **Crisp & Berry (2022)** — unified model with P, H2O, optical basicity.
   *Contrib. Mineral. Petrol.* 177, 71.
6. **Acta Geochimica (2019) review** — best side-by-side calibration synthesis.
7. **Watson, Wark & Thomas (2006)** — Ti-in-zircon thermometer (companion).
   *Contrib. Mineral. Petrol.* 151, 413–433.

## Part 2 — I/S/A classification schemes & AI/ML

Classical / geochemical:

8. **Chappell & White (1974, 1992)** — I/S-type framework (Lachlan Fold Belt).
9. **Chappell, White & Williams (1998)** — HT/LT I-type ZST subdivision (~800 °C).
10. **Whalen, Currie & Chappell (1987)** — A-type discrimination (Ga/Al,
    Zr+Nb+Ce+Y > ~350 ppm, FeOt/MgO).
11. **Eby (1990, 1992)** — A1 (rift) vs A2 (post-collisional) subdivision.
12. **King et al. (1997, 2001)** — 'hot' vs 'cold' granites; I-type T_Zr ~820–840 °C
    vs S-type ~760–770 °C.
13. **Geology (2022)** — VLT/LT/MT/HT/UHT thermal classification.

Machine learning:

14. **Belousova et al. (2002)** — CART on zircon trace elements; pre-ML ancestor.
15. **Math. Geosciences (2024)** — RF/SVM S/I/A/M zircon classification (>90%).
16. **Earth Sci. Informatics (2023)** — RF/SVM/DT/XGBoost tectonic discrimination.
17. **Geology in China (2025)** — whole-rock RF/SVM/KNN/XGBoost/MLP I/S/A.
18. **Acta Petrologica (2025)** — apatite-based ML classification.
19. **Petrelli & Perugini (2016)** — spatial CV, feature selection, probabilistic
    labels (methodological foundation).
20. **Petrelli (2024)** — state of ML in petrology (SHAP, UQ, transfer learning).

Key ML finding used in design: **phosphorus (P) is a surprisingly critical
feature** (incompatible-then-compatible via monazite/apatite saturation differs
between peraluminous S-types and I-types); Th/U, U/Yb, Ce/Ce*, Eu/Eu*, Hf are
consistently top-ranked.

## Part 3 — Confounds & robustness

* **A** Melt composition/alkalinity — Watson-Harrison, Crisp, Gervasoni.
* **B** Pressure & water — Boehnke (negligible <15 kbar) vs Rubatto & Hermann
  (2007) (~40% at 20 kbar); contested.
* **C** Oxygen fugacity — Ballard et al. (2002) Ce oxybarometry; Loucks et al.
  (2020–2025); Kobylinski et al. (2018, 2020) fixed-threshold non-transfer.
* **D** Undersaturation / restite / fractional crystallisation — MDPI Minerals
  (2022); Geology (2020) crystal-melt dynamics; Lachlan U-Pb (2005).
* **E** Inherited / xenocrystic / antecrystic zircon — **Miller et al. (2003)**
  hot/cold granites; **Siégel et al. (2018)** antecryst filtering protocol;
  Olierook et al. (KDE + Chauvenet).
* **F** Source heterogeneity & partial melting — Lithos (2022); water-fluxed
  melting (Great Xing'an).
* **G** Secular / deep-time — DANN (2026) domain-adversarial provenance.
* **H** Label non-transferability — Geoscience Frontiers (2025), ~29% classifier–
  label disagreement.

## Identified gap (the contribution)

No published model uses **T_Zr itself, with uncertainty and geological caveat
flags, as an explicit engineered feature set** for I/S/A classification. This
project builds that bridge.
