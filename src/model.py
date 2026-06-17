"""
Baseline and XGBoost models for the video game sales prediction project.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb


# ---------------------------------------------------------------------------
# Baseline
# ---------------------------------------------------------------------------

def train_naive_baseline(X_train: pd.DataFrame, y_train: pd.Series) -> DummyRegressor:
    """Predict the training-set median for every sample — a simple floor."""
    model = DummyRegressor(strategy="median")
    model.fit(X_train, y_train)
    return model


def train_ridge_baseline(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Linear ridge regression as a stronger baseline."""
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=1.0)),
    ])
    pipe.fit(X_train, y_train)
    return pipe


# ---------------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------------

DEFAULT_XGB_PARAMS = {
    "n_estimators": 500,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "base_score": 0.5,  # explicit value keeps plain-float format; XGBoost 2.x auto-inferred format breaks older SHAP
    "random_state": 42,
    "n_jobs": -1,
    "early_stopping_rounds": 50,
    "eval_metric": "rmse",
}


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    params: dict | None = None,
) -> xgb.XGBRegressor:
    """
    Train an XGBoost regressor with early stopping on the validation set.
    params overrides DEFAULT_XGB_PARAMS keys.
    """
    p = {**DEFAULT_XGB_PARAMS, **(params or {})}
    model = xgb.XGBRegressor(**p)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    return model


def tune_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: int = 3,
) -> xgb.XGBRegressor:
    """
    Light grid search over the most impactful XGBoost hyperparameters.
    Kept narrow on purpose — this project's value is in the narrative, not tuning.
    """
    param_grid = {
        "max_depth": [4, 6],
        "learning_rate": [0.05, 0.1],
        "n_estimators": [300, 500],
    }
    base = xgb.XGBRegressor(
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        eval_metric="rmse",
    )
    gs = GridSearchCV(base, param_grid, cv=cv, scoring="neg_root_mean_squared_error", verbose=1)
    gs.fit(X_train, y_train)
    print("Best params:", gs.best_params_)
    return gs.best_estimator_


# ---------------------------------------------------------------------------
# SHAP analysis
# ---------------------------------------------------------------------------

def compute_shap_values(model: xgb.XGBRegressor, X: pd.DataFrame):
    """
    Return a shap.Explanation object for the given model and feature matrix.
    Uses shap.Explainer (not TreeExplainer directly) to avoid the
    base_score format incompatibility between shap and newer XGBoost versions.
    """
    import shap
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X)
    return shap_values


def shap_feature_importance(model: xgb.XGBRegressor, X: pd.DataFrame) -> pd.DataFrame:
    """
    Compute mean |SHAP| per feature and return a sorted DataFrame.
    This is the centrepiece of the article's argument.
    """
    shap_values = compute_shap_values(model, X)
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    importance = pd.DataFrame({
        "feature": X.columns,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    return importance
