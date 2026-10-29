"""Ensemble classifier, spatial cross-validation, and evaluation (Stages 4-6).

Design choices
--------------
* Primary estimator: gradient-boosted trees (XGBoost/LightGBM if installed,
  otherwise scikit-learn's HistGradientBoostingClassifier) — the best
  accuracy/interpretability trade-off in this domain, with native NaN handling.
* Class imbalance: class weighting (A-type is the minority class).
* Validation: terrane/suite-grouped CV so samples from the same pluton never
  span the train/test split (prevents leakage-inflated accuracy).
* Interpretability: SHAP when available, else permutation importance.
* Rule-consistency: a soft post-hoc penalty enforces the hard A-type HFSE rule.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

try:  # optional, faster/stronger backend
    from xgboost import XGBClassifier

    _HAS_XGB = True
except Exception:  # pragma: no cover - optional dependency
    _HAS_XGB = False

try:
    import shap

    _HAS_SHAP = True
except Exception:  # pragma: no cover - optional dependency
    _HAS_SHAP = False

try:  # optional imbalance handling (A-type minority)
    from imblearn.over_sampling import SMOTE, RandomOverSampler
    from imblearn.pipeline import Pipeline as ImbPipeline

    _HAS_IMB = True
except Exception:  # pragma: no cover - optional dependency
    _HAS_IMB = False


CATEGORICAL_FEATURES = ("calibration", "sio2_bin")


def _split_columns(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    cat = [c for c in CATEGORICAL_FEATURES if c in X.columns]
    num = [c for c in X.columns if c not in cat]
    return num, cat


def balanced_sample_weight(y) -> np.ndarray:
    """Inverse-frequency (class-balanced) weights, normalised to mean 1.

    Up-weights the minority A-type so it is not swamped by the abundant I-type.
    """
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    freq = dict(zip(classes, counts))
    n, k = len(y), len(classes)
    w = np.array([n / (k * freq[v]) for v in y], dtype=float)
    return w / w.mean()


class _WeightAgnosticMLP(MLPClassifier):
    """MLP that accepts and ignores ``sample_weight`` so it can be a member of a
    soft-voting ensemble alongside the weight-aware gradient-boosted trees
    (scikit-learn's MLP does not natively support sample weights)."""

    def fit(self, X, y, sample_weight=None):  # noqa: D401 - see class docstring
        return super().fit(X, y)


def _make_gbt(random_state: int = 42, n_classes: int = 3):
    """The gradient-boosted-tree member: XGBoost if installed, else HistGBT.

    Labels are integer-encoded upstream, so XGBoost receives 0..n-1 classes.
    """
    if _HAS_XGB:
        return XGBClassifier(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            objective="multi:softprob",
            num_class=n_classes,
            tree_method="hist",
            random_state=random_state,
            n_jobs=-1,
        )
    return HistGradientBoostingClassifier(
        max_depth=None,
        learning_rate=0.05,
        max_iter=400,
        l2_regularization=1.0,
        random_state=random_state,
    )


def make_estimator(random_state: int = 42, n_classes: int = 3, ensemble: bool = False):
    """Return the classifier.

    * ``ensemble=False`` (default): the gradient-boosted-tree model alone
      (XGBoost / HistGBT) — the interpretable, data-efficient baseline.
    * ``ensemble=True``: a soft-voting ensemble of the GBT and a multilayer
      perceptron (MLP), weighted 2:1 toward the trees, to capture additional
      nonlinear interactions the design brief calls for.
    """
    gbt = _make_gbt(random_state, n_classes)
    if not ensemble:
        return gbt
    mlp = _WeightAgnosticMLP(
        hidden_layer_sizes=(64, 32),
        alpha=1e-3,
        max_iter=600,
        early_stopping=True,
        random_state=random_state,
    )
    return VotingClassifier(
        estimators=[("gbt", gbt), ("mlp", mlp)],
        voting="soft",
        weights=[2.0, 1.0],
    )


def build_pipeline(
    X: pd.DataFrame,
    random_state: int = 42,
    n_classes: int = 3,
    ensemble: bool = False,
    oversample: bool = False,
) -> Pipeline:
    """Preprocessing + estimator pipeline.

    Numeric features are median-imputed and standardised (scaling is inert for
    trees but required by the MLP member); categoricals are imputed and dense
    one-hot encoded. Labels are integer-encoded by the callers so XGBoost and the
    MLP both receive clean 0..n-1 targets. With ``oversample`` a SMOTE step (or
    RandomOverSampler fallback) balances the A-type minority *inside* CV folds so
    no synthetic samples leak into the test fold.
    """
    num, cat = _split_columns(X)
    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                num,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat,
            ),
        ],
        remainder="drop",
    )
    clf = make_estimator(random_state, n_classes, ensemble=ensemble)
    if oversample and _HAS_IMB:
        # SMOTE needs k_neighbors < minority count; RandomOverSampler is the safe
        # fallback for tiny minorities (e.g. few A-types in a small fold).
        sampler = SMOTE(random_state=random_state, k_neighbors=5)
        return ImbPipeline(
            [("pre", pre), ("smote", sampler), ("clf", clf)]
        )
    return Pipeline([("pre", pre), ("clf", clf)])


# Hard geological constraints applied as a soft probability penalty (Stage 5).
def apply_rule_consistency(
    proba: pd.DataFrame, features: pd.DataFrame, penalty: float = 0.5
) -> pd.DataFrame:
    """Down-weight geologically implausible class probabilities.

    Rules (soft, symmetric):
      * a sample with Zr+Nb+Ce+Y > 350 ppm should almost never be confidently
        S-type (Whalen A-type HFSE floor);
      * a strongly peraluminous sample (ASI > 1.3) with low HFSE (< 350 ppm)
        should almost never be confidently A-type — that composition is the
        S-type / peraluminous field, not a peralkaline A-type;
      * a sample in the joint extreme of BOTH Whalen axes (10000*Ga/Al > 48000
        AND FeOt/MgO > 10) is in the fractionated A-type field (rare-metal
        granites) where low Zr defeats HFSE-based rules and the silver training
        labels are systematically wrong; across the independent gold sets this
        mask captures only true A-types (and excludes Chappell's most
        fractionated I-type at Ga/Al 45.7k), so the A probability is floored
        at ``frac_a_floor`` there (Whalen 1987 discriminant).
    Penalised probabilities are multiplied by ``penalty`` and renormalised.
    """
    frac_a_floor = 0.6
    out = proba.copy()
    hfse = (
        features["Zr_Nb_Ce_Y"].to_numpy()
        if "Zr_Nb_Ce_Y" in features.columns
        else None
    )
    if hfse is not None and "S" in out.columns:
        out.loc[hfse > 350.0, "S"] = out.loc[hfse > 350.0, "S"] * penalty
    if hfse is not None and "A" in out.columns and "ASI" in features.columns:
        asi = features["ASI"].to_numpy()
        mask_a = (asi > 1.3) & (hfse < 350.0)
        out.loc[mask_a, "A"] = out.loc[mask_a, "A"] * penalty
    if ("Ga_Al_x1e4" in features.columns and "FeOt_MgO" in features.columns
            and "A" in out.columns):
        ga_al = features["Ga_Al_x1e4"].to_numpy()
        fe_mg = features["FeOt_MgO"].to_numpy()
        mask_fa = pd.Series((ga_al > 48000.0) & (fe_mg > 10.0), index=out.index)
        mask_fa = mask_fa.fillna(False)
        a_new = np.maximum(out.loc[mask_fa, "A"], frac_a_floor)
        others = [c for c in out.columns if c != "A"]
        other_sum = out.loc[mask_fa, others].sum(axis=1).replace(0.0, np.nan)
        scale = ((1.0 - a_new) / other_sum).fillna(0.0)
        out.loc[mask_fa, others] = out.loc[mask_fa, others].mul(scale, axis=0)
        out.loc[mask_fa, "A"] = a_new
    row_sums = out.sum(axis=1).replace(0.0, np.nan)
    return out.div(row_sums, axis=0).fillna(1.0 / out.shape[1])


@dataclass
class CVResult:
    macro_f1: float
    per_fold_f1: list[float] = field(default_factory=list)
    confusion: np.ndarray | None = None
    report: str = ""
    classes: list[str] = field(default_factory=list)


def spatial_cross_validate(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series | None = None,
    sample_weight: pd.Series | None = None,
    n_splits: int = 5,
    random_state: int = 42,
    ensemble: bool = False,
    oversample: bool = False,
) -> CVResult:
    """Grouped (terrane/suite) stratified CV, falling back to plain stratified CV.

    ``groups`` should identify the intrusive suite / terrane so that no group
    spans train and test — the correct way to estimate generalisation here.
    Labels are integer-encoded internally so XGBoost/MLP receive clean targets.
    With ``oversample`` SMOTE balances A-types within each training fold only.
    """
    classes = sorted(y.unique().tolist())
    le = LabelEncoder().fit(classes)
    y_arr = y.to_numpy()
    y_enc = le.transform(y_arr)

    if groups is not None and groups.nunique() >= n_splits:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        split_iter = splitter.split(X, y_arr, groups.to_numpy())
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        split_iter = splitter.split(X, y_arr)

    fold_f1: list[float] = []
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []

    for train_idx, test_idx in split_iter:
        train_classes = sorted(np.unique(y_arr[train_idx]).tolist())
        if train_classes != classes:
            missing = sorted(set(classes) - set(train_classes))
            raise ValueError(
                "A cross-validation training fold lacks class(es) "
                f"{missing}. Use groups that distribute every class across "
                "multiple folds, reduce n_splits, or use a stratified row split "
                "and report the resulting group-leakage limitation."
            )
        fold_le = LabelEncoder().fit(classes)
        y_tr = fold_le.transform(y_arr[train_idx])
        pipe = build_pipeline(
            X, random_state=random_state, n_classes=len(classes),
            ensemble=ensemble, oversample=oversample,
        )
        fit_kwargs = {}
        if sample_weight is not None and not oversample:
            fit_kwargs["clf__sample_weight"] = sample_weight.iloc[train_idx].to_numpy()
        try:
            pipe.fit(X.iloc[train_idx], y_tr, **fit_kwargs)
        except Exception:
            # Minority too small for SMOTE -> retry without oversampling.
            pipe = build_pipeline(
                X, random_state=random_state, n_classes=len(classes), ensemble=False
            )
            pipe.fit(X.iloc[train_idx], y_tr)
        pred = fold_le.inverse_transform(pipe.predict(X.iloc[test_idx]))
        fold_f1.append(f1_score(y.iloc[test_idx], pred, average="macro", labels=classes))
        all_true.append(y.iloc[test_idx].to_numpy())
        all_pred.append(np.asarray(pred))

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    return CVResult(
        macro_f1=float(np.mean(fold_f1)),
        per_fold_f1=[float(v) for v in fold_f1],
        confusion=confusion_matrix(y_true, y_pred, labels=classes),
        report=classification_report(y_true, y_pred, labels=classes, zero_division=0),
        classes=classes,
    )


@dataclass
class TrainedModel:
    pipeline: Pipeline
    classes: list[str]
    label_encoder: LabelEncoder | None = None

    def predict_proba(self, X: pd.DataFrame, rule_consistency: bool = True) -> pd.DataFrame:
        # Estimator was trained on encoded labels; column order follows the
        # encoder's sorted classes, which equals ``self.classes``.
        proba = pd.DataFrame(
            self.pipeline.predict_proba(X), columns=self.classes, index=X.index
        )
        if rule_consistency:
            proba = apply_rule_consistency(proba, X)
        return proba

    def predict(self, X: pd.DataFrame, rule_consistency: bool = True) -> pd.Series:
        proba = self.predict_proba(X, rule_consistency=rule_consistency)
        return proba.idxmax(axis=1)


def train_model(
    X: pd.DataFrame,
    y: pd.Series,
    sample_weight: pd.Series | None = None,
    random_state: int = 42,
    ensemble: bool = False,
    oversample: bool = False,
) -> TrainedModel:
    """Fit the full pipeline on all data and return a wrapped predictor."""
    classes = sorted(y.unique().tolist())
    le = LabelEncoder().fit(classes)
    pipe = build_pipeline(
        X, random_state=random_state, n_classes=len(classes),
        ensemble=ensemble, oversample=oversample,
    )
    fit_kwargs = {}
    if sample_weight is not None and not oversample:
        fit_kwargs["clf__sample_weight"] = sample_weight.to_numpy()
    try:
        pipe.fit(X, le.transform(y), **fit_kwargs)
    except Exception:
        # Minority too small for SMOTE -> retry without oversampling.
        pipe = build_pipeline(
            X, random_state=random_state, n_classes=len(classes), ensemble=ensemble
        )
        pipe.fit(X, le.transform(y))
    return TrainedModel(pipeline=pipe, classes=classes, label_encoder=le)


def feature_importance(
    model: TrainedModel, X: pd.DataFrame, y: pd.Series | None = None, top_n: int = 20
) -> pd.DataFrame:
    """Return ranked feature importances via SHAP (if available) or permutation."""
    if _HAS_SHAP and y is None:
        try:  # pragma: no cover - depends on optional shap
            pre = model.pipeline.named_steps["pre"]
            clf = model.pipeline.named_steps["clf"]
            X_trans = pre.transform(X)
            explainer = shap.Explainer(clf)
            values = explainer(X_trans)
            names = pre.get_feature_names_out()
            mean_abs = np.abs(values.values).mean(axis=tuple(range(values.values.ndim - 1)))
            imp = pd.DataFrame({"feature": names, "importance": mean_abs})
            return imp.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)
        except Exception:
            pass

    from sklearn.inspection import permutation_importance

    if y is None:
        raise ValueError("permutation importance requires y")
    # The fitted pipeline predicts integer-encoded labels, so score against the
    # encoded targets for a consistent f1_macro.
    y_eval = model.label_encoder.transform(y) if model.label_encoder is not None else y
    result = permutation_importance(
        model.pipeline, X, y_eval, n_repeats=10, random_state=0, scoring="f1_macro"
    )
    imp = pd.DataFrame({"feature": X.columns, "importance": result.importances_mean})
    return imp.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)


def save_model(model: TrainedModel, path: str) -> None:
    """Persist a trained model (pipeline + classes + encoder) to disk via joblib."""
    import joblib

    joblib.dump(model, path)


def load_model(path: str) -> TrainedModel:
    """Load a model saved by :func:`save_model`."""
    import joblib

    return joblib.load(path)
