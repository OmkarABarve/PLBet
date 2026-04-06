"""
Prediction uncertainty via bootstrap ensemble.

Resamples the training set N times, fits a model on each resample, and
collects predicted probabilities to derive percentile-based confidence
intervals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.calibration import IsotonicCalibrator


@dataclass
class UncertaintyResult:
    """Container for bootstrap uncertainty outputs."""
    mean: np.ndarray
    lower: np.ndarray     # 5th percentile by default
    upper: np.ndarray     # 95th percentile by default


class UncertaintyEstimator:
    """Bootstrap-based uncertainty estimator around an XGBoost model."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        calibrator: IsotonicCalibrator | None = None,
    ) -> None:
        cfg = (config or {}).get("uncertainty", {})
        self.n_bootstrap: int = cfg.get("n_bootstrap", 200)
        self.confidence: float = cfg.get("confidence_level", 0.90)
        self.model_cfg: dict = (config or {}).get("model", {}).get("xgboost", {})
        self.calibrator = calibrator

        self._lower_pct = (1.0 - self.confidence) / 2.0 * 100
        self._upper_pct = (1.0 + self.confidence) / 2.0 * 100

    def _make_model(self) -> XGBClassifier:
        return XGBClassifier(
            n_estimators=self.model_cfg.get("n_estimators", 300),
            max_depth=self.model_cfg.get("max_depth", 4),
            learning_rate=self.model_cfg.get("learning_rate", 0.05),
            subsample=self.model_cfg.get("subsample", 0.8),
            colsample_bytree=self.model_cfg.get("colsample_bytree", 0.8),
            min_child_weight=self.model_cfg.get("min_child_weight", 5),
            reg_alpha=self.model_cfg.get("reg_alpha", 0.1),
            reg_lambda=self.model_cfg.get("reg_lambda", 1.0),
            eval_metric="logloss",
            use_label_encoder=False,
            verbosity=0,
        )

    def predict(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        X_pred: pd.DataFrame | np.ndarray,
    ) -> UncertaintyResult:
        """Run bootstrap and return mean / lower / upper probabilities."""
        X_tr = np.asarray(X_train)
        y_tr = np.asarray(y_train)
        X_p = np.asarray(X_pred)
        n_train = len(X_tr)
        rng = np.random.RandomState(42)

        all_preds = np.zeros((self.n_bootstrap, len(X_p)))
        for i in range(self.n_bootstrap):
            idx = rng.choice(n_train, size=n_train, replace=True)
            model = self._make_model()
            model.set_params(random_state=rng.randint(0, 2**31))
            model.fit(X_tr[idx], y_tr[idx])
            preds = model.predict_proba(X_p)[:, 1]

            if self.calibrator is not None:
                preds = self.calibrator.transform(preds)

            all_preds[i] = preds

        return UncertaintyResult(
            mean=all_preds.mean(axis=0),
            lower=np.percentile(all_preds, self._lower_pct, axis=0),
            upper=np.percentile(all_preds, self._upper_pct, axis=0),
        )


def bootstrap_uncertainty(
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    X_pred: pd.DataFrame | np.ndarray,
    config: dict[str, Any] | None = None,
    calibrator: IsotonicCalibrator | None = None,
) -> UncertaintyResult:
    """Convenience functional API for bootstrap uncertainty."""
    estimator = UncertaintyEstimator(config=config, calibrator=calibrator)
    return estimator.predict(X_train, y_train, X_pred)
