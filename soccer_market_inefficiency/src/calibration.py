"""
Probability calibration — isotonic regression, reliability curves, scoring.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss


# ======================================================================
# Calibrator
# ======================================================================

class IsotonicCalibrator:
    """Thin wrapper around ``sklearn.isotonic.IsotonicRegression``."""

    def __init__(self) -> None:
        self._ir = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")

    def fit(self, y_true: np.ndarray, y_prob: np.ndarray) -> "IsotonicCalibrator":
        self._ir.fit(y_prob, y_true)
        return self

    def transform(self, y_prob: np.ndarray) -> np.ndarray:
        return self._ir.transform(y_prob)


def calibrate_isotonic(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> IsotonicCalibrator:
    """Fit and return an isotonic calibrator."""
    return IsotonicCalibrator().fit(y_true, y_prob)


def apply_calibration(
    y_prob: np.ndarray,
    calibrator: IsotonicCalibrator,
) -> np.ndarray:
    """Apply a fitted calibrator to raw predicted probabilities."""
    return calibrator.transform(y_prob)


# ======================================================================
# Reliability / calibration metrics
# ======================================================================

def reliability_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a reliability (calibration) curve.

    Returns
    -------
    bin_centers : mean predicted probability in each bin
    fraction_pos : observed fraction of positives in each bin
    bin_counts : number of samples per bin
    """
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers: list[float] = []
    fraction_pos: list[float] = []
    counts: list[int] = []

    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        n = mask.sum()
        counts.append(int(n))
        if n == 0:
            bin_centers.append((lo + hi) / 2)
            fraction_pos.append(np.nan)
        else:
            bin_centers.append(float(y_prob[mask].mean()))
            fraction_pos.append(float(y_true[mask].mean()))

    return np.array(bin_centers), np.array(fraction_pos), np.array(counts)


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Brier score (lower is better)."""
    return float(brier_score_loss(y_true, y_prob))


def calibration_report(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Return a dictionary summarising calibration quality."""
    centers, frac, counts = reliability_curve(y_true, y_prob, n_bins)
    valid = ~np.isnan(frac)
    errors = np.abs(centers[valid] - frac[valid])
    weights = counts[valid] / counts[valid].sum()

    return {
        "brier_score": brier_score(y_true, y_prob),
        "ece": float(np.average(errors, weights=weights)),   # expected cal. error
        "mce": float(errors.max()) if len(errors) else 0.0,  # max cal. error
        "n_bins": n_bins,
        "bin_centers": centers.tolist(),
        "fraction_positives": frac.tolist(),
        "bin_counts": counts.tolist(),
    }


# ======================================================================
# Plotting
# ======================================================================

def plot_reliability(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    title: str = "Reliability Diagram",
    n_bins: int = 10,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Draw a reliability diagram with a perfectly-calibrated reference line."""
    centers, frac, _ = reliability_curve(y_true, y_prob, n_bins)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))

    ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
    ax.plot(centers, frac, "s-", label="Model")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    return ax
