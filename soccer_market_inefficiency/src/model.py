"""
Model training — Logistic Regression baseline and XGBoost main model
with walk-forward (expanding-window) validation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.feature_engineering import FEATURE_COLS


@dataclass
class WalkForwardSplit:
    """One fold of walk-forward validation."""
    train_seasons: list[str]
    val_season: str
    train_idx: np.ndarray = field(repr=False)
    val_idx: np.ndarray = field(repr=False)


# ======================================================================
# Splitting
# ======================================================================

def get_walk_forward_splits(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> list[WalkForwardSplit]:
    """Build walk-forward folds: train on all seasons before *val_season*,
    validate on *val_season*.  Only seasons >= ``walk_forward_start`` are
    used as validation folds."""
    all_seasons: list[str] = sorted(df["Season"].unique())
    wf_start: str = config.get("seasons", {}).get("walk_forward_start", all_seasons[2])

    splits: list[WalkForwardSplit] = []
    for val_season in all_seasons:
        if val_season < wf_start:
            continue
        train_seasons = [s for s in all_seasons if s < val_season]
        if not train_seasons:
            continue
        train_idx = df[df["Season"].isin(train_seasons)].index.values
        val_idx = df[df["Season"] == val_season].index.values
        splits.append(WalkForwardSplit(train_seasons, val_season, train_idx, val_idx))

    return splits


# ======================================================================
# Model factories
# ======================================================================

def train_logistic(
    X: pd.DataFrame,
    y: pd.Series,
    config: dict[str, Any] | None = None,
) -> Pipeline:
    """Fit a Logistic Regression with standard scaling."""
    cfg = (config or {}).get("model", {}).get("logistic", {})
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            C=cfg.get("C", 1.0),
            max_iter=cfg.get("max_iter", 1000),
            solver="lbfgs",
        )),
    ])
    pipe.fit(X, y)
    return pipe


def train_xgboost(
    X: pd.DataFrame,
    y: pd.Series,
    config: dict[str, Any] | None = None,
) -> XGBClassifier:
    """Fit an XGBoost classifier using config hyperparameters."""
    cfg = (config or {}).get("model", {}).get("xgboost", {})
    model = XGBClassifier(
        n_estimators=cfg.get("n_estimators", 300),
        max_depth=cfg.get("max_depth", 4),
        learning_rate=cfg.get("learning_rate", 0.05),
        subsample=cfg.get("subsample", 0.8),
        colsample_bytree=cfg.get("colsample_bytree", 0.8),
        min_child_weight=cfg.get("min_child_weight", 5),
        reg_alpha=cfg.get("reg_alpha", 0.1),
        reg_lambda=cfg.get("reg_lambda", 1.0),
        eval_metric=cfg.get("eval_metric", "logloss"),
        use_label_encoder=False,
        verbosity=0,
        random_state=42,
    )
    model.fit(X, y)
    return model


# ======================================================================
# Walk-forward prediction
# ======================================================================

def walk_forward_predict(
    df: pd.DataFrame,
    feature_cols: list[str],
    config: dict[str, Any],
    model_type: str = "xgboost",
) -> pd.DataFrame:
    """
    Run walk-forward validation, returning a DataFrame with out-of-sample
    predicted probabilities for every validation fold.

    Parameters
    ----------
    df : feature-enriched DataFrame (must include *feature_cols* and ``HomeWin``).
    feature_cols : list of column names to use as features.
    config : full configuration dict.
    model_type : ``'xgboost'`` or ``'logistic'``.

    Returns
    -------
    Copy of *df* restricted to validation rows, with an added ``pred_prob``
    column and ``model_type`` column.
    """
    splits = get_walk_forward_splits(df, config)
    results: list[pd.DataFrame] = []

    for split in splits:
        X_train = df.loc[split.train_idx, feature_cols]
        y_train = df.loc[split.train_idx, "HomeWin"]
        X_val = df.loc[split.val_idx, feature_cols]

        if model_type == "logistic":
            model = train_logistic(X_train, y_train, config)
        else:
            model = train_xgboost(X_train, y_train, config)

        probs = model.predict_proba(X_val)[:, 1]

        fold_df = df.loc[split.val_idx].copy()
        fold_df["pred_prob"] = probs
        fold_df["model_type"] = model_type
        fold_df["val_season"] = split.val_season
        results.append(fold_df)

    return pd.concat(results, ignore_index=True)
