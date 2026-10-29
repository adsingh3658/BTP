# ZST Magma Classifier — I/S/A-type Granite Classification via Zircon Saturation Thermometry

A **physics-informed machine-learning** pipeline that classifies granitic rocks
as **I-type**, **S-type**, or **A-type** using Zircon Saturation Thermometry
(ZST)-derived temperatures together with petrological indices, confound-aware
process flags, and (optionally) isotopic tracers.

The design deliberately bakes the geology in as engineered features and
structural constraints, and reserves the ML layer for the nonlinear,
high-dimensional pattern recognition that fixed 2-D discrimination diagrams
cannot capture.

> This project operationalises the research synthesis in the two source
> documents (the *ZST Comprehensive Study Guide* and *Pixie* design brief). See
> [docs/LITERATURE.md](docs/LITERATURE.md) for the reviewed literature and
> [docs/MODEL_DESIGN.md](docs/MODEL_DESIGN.md) for the scheme rationale.

## Why this is novel

There is no widely-published model that uses **T_Zr itself — with its
uncertainty and geological caveat flags — as an explicit engineered feature set**
for I/S/A classification. Existing ML work uses raw trace elements; existing ZST
work is descriptive. This project bridges the two.

## Pipeline (Stages 0–6 + validation)

```
raw geochemistry
  0  QA/QC & harmonisation      qaqc.apply_qaqc          (SiO2 55–78, totals 98.5–101.5, LOI)
  1  Label assignment           labeling                 (literature 'gold' or rule-engine 'weak')
  2  Calibration router         calibrations             (Boehnke / Gervasoni / Crisp by ASI & PA)
  3  Physics-informed features  features.build_feature_table
        • indices: M, ASI, MALI, PA, G, optical basicity, FeOt/MgO, Ga/Al
        • thermometry: T_Zr (4 calibrations) + MC uncertainty + Ti-in-zircon + T_Zr−TiT gap
        • REE anomalies: Ce/Ce*, Eu/Eu* (chondrite-normalised)
        • ratios: Nb/Ta, Th/U, U/Yb, Zr/Hf, Rb/Sr, K2O/Na2O, Hf, Sr, Ba
        • process flags: ZSI, inheritance risk, SiO2-bin, redox Fe2O3/FeO
        • zircon populations: TiT/eHf/d18O medians, spreads, age range, inherited fraction
        • secular: age_Ma (deep-time robustness); isotopes (optional)
  4  Ensemble classifier        model                    (XGBoost default; optional GBT+MLP soft-vote)
  5  Rule-consistency layer      model.apply_rule_consistency (symmetric HFSE/peraluminous penalty)
  6  Output                      pipeline.predict_with_caveats
        label + probabilities + T_Zr ± uncertainty + entropy/margin + Hybrid & caveat flags
  V  Validation                 model.spatial_cross_validate (terrane-grouped CV)
```

## Install

```powershell
# from the project root (BTP), with the .venv already created
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`xgboost`, `lightgbm`, and `shap` are optional — the pipeline auto-falls back to
scikit-learn's `HistGradientBoostingClassifier` and permutation importance if
they are not installed.

## Run the demo

```powershell
python scripts/run_demo.py
```

This generates synthetic I/S/A granites and runs the entire pipeline end-to-end
(QA/QC → features → spatial CV → model → caveats), so you can confirm the install
before wiring in real data.

## Use with real data

```python
from zst_classifier.datasets import load_csv, datasets_table
from zst_classifier.pipeline import run_pipeline, predict_with_caveats

print(datasets_table())          # registry of GEOROC/GGGOD/GRANITE2017/...

df = load_csv("data/raw/gggod.csv", column_map={"Zr_ppm": "Zr", "SIO2": "SiO2"})
result = run_pipeline(df, label_col="true_label", group_col="terrane")
print(result.cv.macro_f1)
out = predict_with_caveats(result.model, result.features)
```

See [docs/DATASETS.md](docs/DATASETS.md) for every benchmark dataset, access
links, and the labelling strategy.

## Validate on real data

The classifier is validated on **759,102 real, I/S/A-labelled** granitoid
analyses from Gard et al. (2019, CC BY 4.0), whose `sia_scheme` column provides
ground-truth labels:

```powershell
python scripts/download_gard2019.py    # fetch + build labelled benchmark (~460 MB download)
python scripts/validate_gard2019.py    # physics check + spatial CV + ablation
```

Result (terrane-grouped 5× spatial CV, 45k stratified subsample): **macro-F1
0.960**; ablation **raw-oxides 0.898 → physics-informed 0.960 (+0.062)**. See
[docs/MODEL_DESIGN.md](docs/MODEL_DESIGN.md) for the full table and caveats.

### Train once, classify anything (no retraining)

```powershell
python scripts/train_and_save.py            # train on Gard+GGGOD (SMOTE), save artifacts/zst_model.joblib
python scripts/classify.py new_data.csv     # classify any CSV with the saved model
python scripts/run_all_validation.py        # regenerate every validation table
```

## Project layout

```
BTP/
  src/zst_classifier/
    constants.py     chemistry constants (oxide masses, optical basicity)
    indices.py       petrological indices (M, ASI, MALI, PA, G, Lambda, ...)
    calibrations.py  ZST calibrations (Watson-Harrison, Boehnke, Gervasoni, Crisp) + Ti-in-zircon
    qaqc.py          data harmonisation / QA-QC filtering
    features.py      physics-informed feature engineering + MC uncertainty
    labeling.py      rule-engine weak labels with confidence weights
    model.py         ensemble classifier, spatial CV, rule-consistency, importances
    datasets.py      dataset registry + CSV harmonisation loader
    synth.py         synthetic granite generator (demo/tests)
    pipeline.py      end-to-end orchestration
  scripts/run_demo.py
  tests/             pytest suite
  docs/              literature, model design, datasets
```

## Tests

```powershell
pytest
```

## Caveat

Calibration coefficients (Watson-Harrison 1983, Boehnke 2013, Gervasoni 2016,
Crisp & Berry 2022) have been **verified against the primary-source PDFs** and
match the published forms — see the verification note in
`docs/MODEL_DESIGN.md`. The 350 ppm Whalen A-type threshold follows the standard
literature form.
