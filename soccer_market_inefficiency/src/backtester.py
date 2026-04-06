"""
Backtester — flat-stake simulation over selected bets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    """Container for backtest outputs."""
    bets: pd.DataFrame                # one row per selected bet
    bankroll_curve: pd.Series         # cumulative bankroll indexed by bet number
    initial_bankroll: float
    stake: float


def run_backtest(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> BacktestResult:
    """
    Simulate a flat-stake betting strategy on *selected* rows.

    Parameters
    ----------
    df : DataFrame from ``signal_generator.generate_signals`` — must contain
         ``selected``, ``AvgOdds_H``, ``HomeWin``, and metadata columns.
    config : full project config dict.

    Returns
    -------
    BacktestResult with bet-level records and a bankroll curve.
    """
    cfg = (config or {}).get("backtest", {})
    stake: float = cfg.get("stake", 1.0)
    initial_bankroll: float = cfg.get("initial_bankroll", 100.0)

    bets = df[df["selected"]].copy().sort_values("Date").reset_index(drop=True)

    if bets.empty:
        return BacktestResult(
            bets=bets,
            bankroll_curve=pd.Series([initial_bankroll], dtype=float),
            initial_bankroll=initial_bankroll,
            stake=stake,
        )

    # Per-bet P&L
    bets["pnl"] = np.where(
        bets["HomeWin"] == 1,
        (bets["AvgOdds_H"] - 1.0) * stake,   # win
        -stake,                                 # loss
    )
    bets["cumulative_pnl"] = bets["pnl"].cumsum()
    bets["bankroll"] = initial_bankroll + bets["cumulative_pnl"]

    # Closing-line value (if available)
    if "CloseOdds_H" in bets.columns:
        from src.odds_utils import implied_prob, normalize_overround
        raw_h = implied_prob(bets["CloseOdds_H"])
        raw_d = implied_prob(bets["CloseOdds_D"])
        raw_a = implied_prob(bets["CloseOdds_A"])
        close_impl_h, _, _ = normalize_overround(raw_h, raw_d, raw_a)
        bets["close_implied_home"] = close_impl_h
        bets["clv_edge"] = bets["market_implied_home"] - bets["close_implied_home"]
    else:
        bets["close_implied_home"] = np.nan
        bets["clv_edge"] = np.nan

    bankroll_curve = pd.concat(
        [pd.Series([initial_bankroll]), bets["bankroll"]],
        ignore_index=True,
    )

    return BacktestResult(
        bets=bets,
        bankroll_curve=bankroll_curve,
        initial_bankroll=initial_bankroll,
        stake=stake,
    )
