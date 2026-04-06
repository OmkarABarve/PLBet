"""
Bet signal generator — edge calculation and weekly selection cap.

Decision rule:
    recommend only if  lower_bound > market_implied_home + min_edge_threshold

At most ``max_bets_per_week`` bets per ISO calendar week, ranked by
uncertainty-adjusted edge.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_edge(
    lower_bound: pd.Series | np.ndarray,
    market_implied: pd.Series | np.ndarray,
    threshold: float = 0.03,
) -> pd.Series:
    """Return the adjusted edge (may be negative — means no signal)."""
    return pd.Series(
        np.asarray(lower_bound) - np.asarray(market_implied) - threshold,
        name="adjusted_edge",
    )


def generate_signals(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """
    Annotate DataFrame with bet-signal columns and enforce weekly cap.

    Required incoming columns
    -------------------------
    * ``pred_lower``  — 5th-percentile calibrated probability
    * ``pred_mean``   — mean calibrated probability
    * ``pred_upper``  — 95th-percentile calibrated probability
    * ``market_implied_home``
    * ``AvgOdds_H``
    * ``YearWeek`` (ISO year-week string, e.g. ``"2024-W12"``)

    Added columns
    -------------
    * ``adjusted_edge``
    * ``is_candidate`` (bool)
    * ``week_rank`` (int, 1-based within candidates of that week)
    * ``selected`` (bool — True for top N per week)
    * ``predicted_edge`` (raw mean - market implied)
    """
    cfg = (config or {}).get("signal", {})
    threshold: float = cfg.get("min_edge_threshold", 0.03)
    max_bets: int = cfg.get("max_bets_per_week", 2)

    df = df.copy()

    df["adjusted_edge"] = compute_edge(
        df["pred_lower"], df["market_implied_home"], threshold
    )
    df["predicted_edge"] = df["pred_mean"] - df["market_implied_home"]
    df["is_candidate"] = df["adjusted_edge"] > 0

    # Rank candidates within each calendar week (descending edge).
    df["week_rank"] = (
        df[df["is_candidate"]]
        .groupby("YearWeek")["adjusted_edge"]
        .rank(method="first", ascending=False)
    )
    df["week_rank"] = df["week_rank"].fillna(0).astype(int)
    df["selected"] = df["is_candidate"] & (df["week_rank"] <= max_bets)

    return df
