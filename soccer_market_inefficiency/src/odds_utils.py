"""
Bookmaker odds utilities — implied probabilities, overround, CLV.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def implied_prob(odds: float | pd.Series) -> float | pd.Series:
    """Convert decimal odds to raw implied probability (``1 / odds``)."""
    return 1.0 / odds


def normalize_overround(
    prob_h: float | pd.Series,
    prob_d: float | pd.Series,
    prob_a: float | pd.Series,
) -> tuple[float | pd.Series, float | pd.Series, float | pd.Series]:
    """Scale three raw implied probabilities so they sum to 1."""
    total = prob_h + prob_d + prob_a
    return prob_h / total, prob_d / total, prob_a / total


def closing_line_movement(
    avg_odds: float | pd.Series,
    close_odds: float | pd.Series,
) -> float | pd.Series:
    """Percentage change from opening (average) to closing odds.

    Positive value → odds shortened (more money on that outcome).
    """
    return (avg_odds - close_odds) / avg_odds


def add_market_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach market-derived columns to the DataFrame.

    Adds
    ----
    * ``market_implied_home`` — overround-normalised home-win probability
    * ``overround`` — raw bookmaker margin
    * ``clv`` — closing-line movement on the home-win price
    """
    df = df.copy()

    raw_h = implied_prob(df["AvgOdds_H"])
    raw_d = implied_prob(df["AvgOdds_D"])
    raw_a = implied_prob(df["AvgOdds_A"])

    df["overround"] = raw_h + raw_d + raw_a
    norm_h, _, _ = normalize_overround(raw_h, raw_d, raw_a)
    df["market_implied_home"] = norm_h

    if "CloseOdds_H" in df.columns:
        df["clv"] = closing_line_movement(df["AvgOdds_H"], df["CloseOdds_H"])
    else:
        df["clv"] = 0.0

    return df
