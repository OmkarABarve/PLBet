"""
Evaluation metrics and reporting for backtest results.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from src.backtester import BacktestResult


# ======================================================================
# Metrics
# ======================================================================

def compute_metrics(result: BacktestResult) -> dict[str, Any]:
    """Derive a comprehensive metrics dictionary from backtest results."""
    bets = result.bets
    if bets.empty:
        return {"total_bets": 0, "note": "No bets selected."}

    wins = (bets["HomeWin"] == 1).sum()
    total = len(bets)
    roi = bets["pnl"].sum() / (total * result.stake) * 100

    # Longest losing streak
    is_loss = (bets["pnl"] < 0).astype(int)
    streaks = is_loss.groupby((is_loss != is_loss.shift()).cumsum()).cumsum()
    longest_losing = int(streaks.max())

    # Max drawdown on bankroll curve
    curve = result.bankroll_curve.values
    running_max = np.maximum.accumulate(curve)
    drawdown = (running_max - curve) / running_max
    max_drawdown = float(drawdown.max()) * 100

    metrics: dict[str, Any] = {
        "total_bets": total,
        "wins": int(wins),
        "hit_rate": round(wins / total * 100, 2),
        "roi_pct": round(roi, 2),
        "total_pnl": round(float(bets["pnl"].sum()), 2),
        "longest_losing_streak": longest_losing,
        "max_drawdown_pct": round(max_drawdown, 2),
        "avg_selected_edge": round(float(bets["predicted_edge"].mean()) * 100, 2),
        "avg_adjusted_edge": round(float(bets["adjusted_edge"].mean()) * 100, 2),
    }

    # Closing-line value edge (if available)
    if "clv_edge" in bets.columns and bets["clv_edge"].notna().any():
        metrics["avg_clv_edge"] = round(
            float(bets["clv_edge"].dropna().mean()) * 100, 2
        )

    # Edge decay by month
    if "Date" in bets.columns:
        bets_m = bets.copy()
        bets_m["month"] = bets_m["Date"].dt.to_period("M").astype(str)
        monthly = bets_m.groupby("month").agg(
            n_bets=("pnl", "count"),
            roi=("pnl", lambda s: s.sum() / (len(s) * result.stake) * 100),
        ).round(2)
        metrics["edge_decay_by_month"] = monthly.to_dict("index")

    # Calibration drift (rolling Brier in 50-bet windows)
    if "pred_mean" in bets.columns:
        window = min(50, total)
        rolling_brier: list[float] = []
        for i in range(window, total + 1):
            chunk = bets.iloc[i - window : i]
            rolling_brier.append(
                brier_score_loss(chunk["HomeWin"], chunk["pred_mean"])
            )
        metrics["calibration_drift"] = [round(b, 4) for b in rolling_brier]

    return metrics


# ======================================================================
# Plotting
# ======================================================================

def plot_bankroll_curve(
    result: BacktestResult,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plot cumulative bankroll over bet number."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 5))
    ax.plot(result.bankroll_curve.values, linewidth=1.5)
    ax.axhline(result.initial_bankroll, color="grey", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Bet number")
    ax.set_ylabel("Bankroll (units)")
    ax.set_title("Cumulative Bankroll")
    ax.grid(alpha=0.3)
    return ax


# ======================================================================
# Console report
# ======================================================================

def print_report(metrics: dict[str, Any]) -> None:
    """Pretty-print backtest metrics to stdout."""
    print("\n" + "=" * 55)
    print("  BACKTEST REPORT")
    print("=" * 55)
    for key, val in metrics.items():
        if key in ("edge_decay_by_month", "calibration_drift"):
            continue
        print(f"  {key:30s} : {val}")

    if "edge_decay_by_month" in metrics:
        print("\n  --- Edge Decay by Month ---")
        for month, vals in metrics["edge_decay_by_month"].items():
            print(f"    {month}  bets={vals['n_bets']}  ROI={vals['roi']:.1f}%")

    print("=" * 55 + "\n")
