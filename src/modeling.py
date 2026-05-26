"""Predictive models for claim probability and severity (task 4).

This module exposes a small, reusable toolkit for risk-based pricing:

* :func:`engineer_features`    — feature engineering (vehicle age, policy
  duration, derived flags) on the cleaned parquet.
* :func:`build_preprocessor`   — sklearn ``ColumnTransformer`` that one-hot
  encodes categoricals and median-imputes numerics.
* :func:`train_test_split_by_time` — time-aware train/test split (last
  ``holdout_frac`` of months held out).
* :func:`fit_severity_models`  — fits Linear Regression, Random Forest, and
  XGBoost on ``TotalClaims`` for policies where ``HasClaim == 1`` and returns
  a comparison frame plus the trained pipelines.
* :func:`fit_classification_models` — same three algorithms on the binary
  ``HasClaim`` target with class balancing.
* :func:`shap_top_features`    — top-N SHAP features for a fitted tree model.
* :func:`expected_premium`     — combines P(claim) × E[severity | claim] with
  the expense loading and profit margin into a recommended premium.

Models intentionally use modest hyperparameters: this is an evidence base
for pricing decisions, not a production tuned model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, mean_squared_error, precision_score,
    r2_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

NUMERIC_FEATURES: tuple[str, ...] = (
    "RegistrationYear", "Cylinders", "cubiccapacity", "kilowatts",
    "NumberOfDoors", "CustomValueEstimate", "SumInsured",
    "CalculatedPremiumPerTerm", "CapitalOutstanding",
    "VehicleAge", "PolicyMonthIndex",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "IsVATRegistered", "Citizenship", "LegalType", "MaritalStatus", "Gender",
    "Province", "VehicleType", "make", "bodytype", "AlarmImmobiliser",
    "TrackingDevice", "NewVehicle", "WrittenOff", "Rebuilt", "Converted",
    "CrossBorder", "TermFrequency", "ExcessSelected", "CoverCategory",
    "CoverType", "CoverGroup", "Section", "Product",
)


@dataclass
class ModelArtifact:
    """Container for a fitted pipeline and its evaluation metrics."""

    name: str
    pipeline: Pipeline
    feature_names: list[str]
    metrics: dict[str, float] = field(default_factory=dict)


def engineer_features(df: pd.DataFrame, *, reference_year: int = 2015) -> pd.DataFrame:
    """Add ``VehicleAge`` and ``PolicyMonthIndex`` derived features.

    Both features are useful for pricing: vehicle age proxies depreciation
    and theft risk, while the policy-month index lets time-based models
    pick up seasonality and book-level trend.
    """
    out = df.copy()
    if "RegistrationYear" in out.columns:
        out["VehicleAge"] = (reference_year - out["RegistrationYear"]).clip(lower=0)
    if "TransactionMonth" in out.columns:
        ts = pd.to_datetime(out["TransactionMonth"])
        out["PolicyMonthIndex"] = (
            (ts.dt.year - ts.dt.year.min()) * 12 + ts.dt.month
        )
    return out


def select_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Pick the numeric and categorical feature columns that are actually present."""
    num = [c for c in NUMERIC_FEATURES if c in df.columns]
    cat = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    return num, cat


def build_preprocessor(numeric: Iterable[str], categorical: Iterable[str]) -> ColumnTransformer:
    """Median-impute numerics, one-hot encode categoricals (sparse output)."""
    return ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), list(numeric)),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=True),
                list(categorical),
            ),
        ],
        sparse_threshold=1.0,
    )


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

def train_test_split_by_time(
    df: pd.DataFrame,
    *,
    date_col: str = "TransactionMonth",
    holdout_frac: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Time-aware split — the most recent ``holdout_frac`` of months is the test set."""
    months = np.sort(pd.to_datetime(df[date_col]).dt.to_period("M").unique())
    cut = months[int(np.ceil(len(months) * (1 - holdout_frac)))]
    period = pd.to_datetime(df[date_col]).dt.to_period("M")
    train = df[period < cut]
    test = df[period >= cut]
    return train, test


# ---------------------------------------------------------------------------
# Severity models — regress TotalClaims | HasClaim == 1
# ---------------------------------------------------------------------------

def _try_import_xgb_regressor():
    try:
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.07,
            subsample=0.9, colsample_bytree=0.9, n_jobs=-1, random_state=0,
            tree_method="hist", verbosity=0,
        )
    except ImportError:
        return None


def _try_import_xgb_classifier():
    try:
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.07,
            subsample=0.9, colsample_bytree=0.9, n_jobs=-1, random_state=0,
            tree_method="hist", eval_metric="logloss", verbosity=0,
        )
    except ImportError:
        return None


def _regression_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(np.mean(np.abs(y_true - y_pred))),
    }


def _classification_metrics(y_true, y_pred, y_proba=None) -> dict[str, float]:
    metrics = {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_proba is not None and len(np.unique(y_true)) > 1:
        metrics["ROC_AUC"] = float(roc_auc_score(y_true, y_proba))
    return metrics


def fit_severity_models(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    target: str = "TotalClaims",
    log_transform: bool = True,
) -> tuple[pd.DataFrame, dict[str, ModelArtifact]]:
    """Fit LR / RF / XGB on claim-severity (TotalClaims where HasClaim==1).

    ``log_transform`` predicts ``log1p(TotalClaims)`` and exponentiates back —
    the target is heavy-tailed, so log-space modelling stabilises variance
    and is the standard for severity.
    """
    train = train[train["HasClaim"] == 1].copy()
    test = test[test["HasClaim"] == 1].copy()
    num, cat = select_feature_columns(train)
    X_train, X_test = train[num + cat], test[num + cat]

    def _wrap(y: np.ndarray) -> np.ndarray:
        return np.log1p(y) if log_transform else y

    def _unwrap(p: np.ndarray) -> np.ndarray:
        return np.expm1(p) if log_transform else p

    y_train = _wrap(train[target].to_numpy(dtype=float))
    y_test_raw = test[target].to_numpy(dtype=float)

    models: dict[str, object] = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(
            n_estimators=200, max_depth=12, n_jobs=-1, random_state=0,
        ),
    }
    xgb = _try_import_xgb_regressor()
    if xgb is not None:
        models["XGBoost"] = xgb

    pre = build_preprocessor(num, cat)
    artifacts: dict[str, ModelArtifact] = {}
    rows = []
    for name, estimator in models.items():
        pipe = Pipeline([("pre", pre), ("est", estimator)])
        pipe.fit(X_train, y_train)
        preds = _unwrap(np.asarray(pipe.predict(X_test)))
        preds = np.clip(preds, 0, None)
        metrics = _regression_metrics(y_test_raw, preds)
        artifacts[name] = ModelArtifact(name, pipe, num + cat, metrics)
        rows.append({"model": name, "n_train": len(X_train), "n_test": len(X_test), **metrics})
    return pd.DataFrame(rows).sort_values("RMSE"), artifacts


# ---------------------------------------------------------------------------
# Probability-of-claim models — classify HasClaim
# ---------------------------------------------------------------------------

def fit_classification_models(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    target: str = "HasClaim",
    decision_threshold: float = 0.5,
) -> tuple[pd.DataFrame, dict[str, ModelArtifact]]:
    """Fit LR / RF / XGB classifiers on ``HasClaim``.

    Severe class imbalance (~0.28% positives) means accuracy is uninformative;
    the comparison table includes precision, recall, F1, and ROC-AUC.
    """
    num, cat = select_feature_columns(train)
    X_train, X_test = train[num + cat], test[num + cat]
    y_train = train[target].to_numpy().astype(int)
    y_test = test[target].to_numpy().astype(int)
    pos_weight = (len(y_train) - y_train.sum()) / max(y_train.sum(), 1)

    models: dict[str, object] = {
        "LogisticRegression": LogisticRegression(
            max_iter=400, class_weight="balanced", n_jobs=-1, solver="lbfgs",
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=12, n_jobs=-1, random_state=0,
            class_weight="balanced",
        ),
    }
    xgb = _try_import_xgb_classifier()
    if xgb is not None:
        xgb.set_params(scale_pos_weight=pos_weight)
        models["XGBoost"] = xgb

    pre = build_preprocessor(num, cat)
    artifacts: dict[str, ModelArtifact] = {}
    rows = []
    for name, estimator in models.items():
        pipe = Pipeline([("pre", pre), ("est", estimator)])
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= decision_threshold).astype(int)
        metrics = _classification_metrics(y_test, pred, proba)
        artifacts[name] = ModelArtifact(name, pipe, num + cat, metrics)
        rows.append({"model": name, "n_train": len(X_train), "n_test": len(X_test), **metrics})
    return pd.DataFrame(rows).sort_values("ROC_AUC", ascending=False), artifacts


# ---------------------------------------------------------------------------
# SHAP feature importance for tree models
# ---------------------------------------------------------------------------

def _expanded_feature_names(artifact: ModelArtifact) -> list[str]:
    """Recover post-preprocessing column names from the ColumnTransformer."""
    pre: ColumnTransformer = artifact.pipeline.named_steps["pre"]
    names: list[str] = []
    for trans_name, trans, cols in pre.transformers_:
        if trans_name == "num":
            names.extend(cols)
        elif trans_name == "cat":
            ohe: OneHotEncoder = trans
            names.extend(ohe.get_feature_names_out(cols).tolist())
    return names


def shap_top_features(
    artifact: ModelArtifact,
    X: pd.DataFrame,
    *,
    n_top: int = 10,
    sample: int = 2_000,
    random_state: int = 0,
) -> pd.DataFrame:
    """Compute mean absolute SHAP value per feature for a tree-based model.

    Restricted to RandomForest / XGBoost (TreeExplainer); raises for linear
    models because TreeExplainer cannot interpret them.
    """
    import shap

    est = artifact.pipeline.named_steps["est"]
    pre = artifact.pipeline.named_steps["pre"]
    if sample and len(X) > sample:
        X = X.sample(n=sample, random_state=random_state)
    X_t = pre.transform(X)
    if hasattr(X_t, "toarray"):
        X_t = X_t.toarray()
    explainer = shap.TreeExplainer(est)
    shap_values = explainer.shap_values(X_t)
    if isinstance(shap_values, list):  # classification: list[ndarray]
        shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    if shap_values.ndim == 3:
        shap_values = shap_values[..., -1]
    names = _expanded_feature_names(artifact)
    mean_abs = np.abs(shap_values).mean(axis=0)
    return (
        pd.DataFrame({"feature": names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .head(n_top)
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Pricing
# ---------------------------------------------------------------------------

def expected_premium(
    p_claim: np.ndarray,
    severity_pred: np.ndarray,
    *,
    expense_loading: float = 0.15,
    profit_margin: float = 0.10,
) -> np.ndarray:
    """Combine claim probability and severity into a recommended premium.

    ``Premium = (P(claim) × Predicted Severity) × (1 + expense_loading + profit_margin)``
    """
    expected_loss = np.asarray(p_claim) * np.asarray(severity_pred)
    return expected_loss * (1 + expense_loading + profit_margin)
