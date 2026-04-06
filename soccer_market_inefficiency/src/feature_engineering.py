"""
Feature engineering — rolling team form, strength metrics, and market features.

Every feature is **leakage-safe**: only data from strictly prior matches is used.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.elo import build_elo_features
from src.odds_utils import add_market_features

# Columns produced by this module that the model will consume.
FEATURE_COLS: list[str] = [
    "home_rolling_gd_5",
    "away_rolling_gd_5",
    "home_rolling_sot_diff_5",
    "away_rolling_sot_diff_5",
    "home_rolling_home_form_5",
    "away_rolling_away_form_5",
    "home_rolling_win_pct_5",
    "away_rolling_win_pct_5",
    "home_rest_days",
    "away_rest_days",
    "elo_diff",
    "home_elo",
    "away_elo",
    "season_points_diff",
    "season_gd_diff",
    "market_implied_home",
    "overround",
    "clv",
]


# ======================================================================
# Internal helpers — per-team rolling stats
# ======================================================================

def _points_for_result(result: str, is_home: bool) -> int:
    """Return points earned by the team from its perspective."""
    if result == "H":
        return 3 if is_home else 0
    if result == "A":
        return 0 if is_home else 3
    return 1  # draw


def _win_flag(result: str, is_home: bool) -> int:
    if result == "H" and is_home:
        return 1
    if result == "A" and not is_home:
        return 1
    return 0


def _build_team_history(df: pd.DataFrame) -> pd.DataFrame:
    """Create a long-format table with one row per team-match, adding
    per-team perspective columns (goal diff, SOT diff, points, win flag,
    venue flag)."""
    rows: list[dict] = []
    for idx, r in df.iterrows():
        base = {"match_idx": idx, "Date": r["Date"], "Season": r["Season"]}

        rows.append({
            **base,
            "team": r["Home"],
            "is_home": True,
            "gd": r["HomeGoals"] - r["AwayGoals"],
            "sot_diff": r["HomeShotsOT"] - r["AwayShotsOT"],
            "points": _points_for_result(r["Result"], is_home=True),
            "win": _win_flag(r["Result"], is_home=True),
        })
        rows.append({
            **base,
            "team": r["Away"],
            "is_home": False,
            "gd": r["AwayGoals"] - r["HomeGoals"],
            "sot_diff": r["AwayShotsOT"] - r["HomeShotsOT"],
            "points": _points_for_result(r["Result"], is_home=False),
            "win": _win_flag(r["Result"], is_home=False),
        })

    th = pd.DataFrame(rows)
    th = th.sort_values(["team", "Date", "match_idx"]).reset_index(drop=True)
    return th


def _rolling_team_features(
    th: pd.DataFrame,
    window: int = 5,
) -> pd.DataFrame:
    """Compute rolling (shifted) features per team from team-history table.

    Returns columns keyed on ``(match_idx, team)`` so they can be joined
    back to the main DataFrame for home and away separately.
    """
    grouped = th.groupby("team")

    # .shift(1) ensures we only use *previous* matches (leakage-safe).
    th["prev_gd"] = grouped["gd"].shift(1)
    th["prev_sot_diff"] = grouped["sot_diff"].shift(1)
    th["prev_points"] = grouped["points"].shift(1)
    th["prev_win"] = grouped["win"].shift(1)

    rolling = grouped[["prev_gd", "prev_sot_diff", "prev_points", "prev_win"]]

    th["rolling_gd_5"] = rolling["prev_gd"].transform(
        lambda s: s.rolling(window, min_periods=1).sum()
    )
    th["rolling_sot_diff_5"] = rolling["prev_sot_diff"].transform(
        lambda s: s.rolling(window, min_periods=1).sum()
    )
    th["rolling_win_pct_5"] = rolling["prev_win"].transform(
        lambda s: s.rolling(window, min_periods=1).mean()
    )

    # Venue-specific form: home form uses only home matches, away form only away.
    home_mask = th["is_home"]
    away_mask = ~th["is_home"]

    th["rolling_home_form_5"] = np.nan
    th["rolling_away_form_5"] = np.nan

    for team, grp in grouped:
        home_idx = grp.index[grp["is_home"]]
        away_idx = grp.index[~grp["is_home"]]

        if len(home_idx):
            shifted = th.loc[home_idx, "points"].shift(1)
            th.loc[home_idx, "rolling_home_form_5"] = (
                shifted.rolling(window, min_periods=1).sum()
            )
        if len(away_idx):
            shifted = th.loc[away_idx, "points"].shift(1)
            th.loc[away_idx, "rolling_away_form_5"] = (
                shifted.rolling(window, min_periods=1).sum()
            )

    # Rest days
    th["prev_date"] = grouped["Date"].shift(1)
    th["rest_days"] = (th["Date"] - th["prev_date"]).dt.days

    return th


def _season_cumulative(th: pd.DataFrame) -> pd.DataFrame:
    """Season-to-date cumulative goal difference and points (shifted)."""
    grouped = th.groupby(["team", "Season"])
    th["season_cum_gd"] = grouped["gd"].transform(lambda s: s.shift(1).cumsum())
    th["season_cum_pts"] = grouped["points"].transform(lambda s: s.shift(1).cumsum())
    th["season_cum_gd"] = th["season_cum_gd"].fillna(0)
    th["season_cum_pts"] = th["season_cum_pts"].fillna(0)
    return th


# ======================================================================
# Public API
# ======================================================================

def build_features(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """
    Master feature-building function.

    Parameters
    ----------
    df : DataFrame
        Output of ``preprocessing.preprocess`` — must be sorted by Date and
        contain ``Home``, ``Away``, ``Result``, goal/shot columns, and odds.
    config : dict, optional
        Full config dict (reads ``features.rolling_window``, ``elo.*``).

    Returns
    -------
    DataFrame with all original columns plus engineered features listed in
    ``FEATURE_COLS``.
    """
    cfg = config or {}
    window = cfg.get("features", {}).get("rolling_window", 5)

    # --- Elo ratings (pre-match, leakage-safe) ---
    df = build_elo_features(df, cfg)

    # --- Market features ---
    df = add_market_features(df)

    # --- Team history rolling features ---
    th = _build_team_history(df)
    th = _rolling_team_features(th, window=window)
    th = _season_cumulative(th)

    # Pivot back: separate home and away rows, then join to main df.
    home_feats = (
        th[th["is_home"]]
        .set_index("match_idx")[
            [
                "rolling_gd_5", "rolling_sot_diff_5",
                "rolling_home_form_5", "rolling_win_pct_5",
                "rest_days", "season_cum_gd", "season_cum_pts",
            ]
        ]
        .rename(columns=lambda c: f"home_{c}")
    )
    away_feats = (
        th[~th["is_home"]]
        .set_index("match_idx")[
            [
                "rolling_gd_5", "rolling_sot_diff_5",
                "rolling_away_form_5", "rolling_win_pct_5",
                "rest_days", "season_cum_gd", "season_cum_pts",
            ]
        ]
        .rename(columns=lambda c: f"away_{c}")
    )

    df = df.join(home_feats).join(away_feats)

    # Composite strength features
    df["season_points_diff"] = df["home_season_cum_pts"] - df["away_season_cum_pts"]
    df["season_gd_diff"] = df["home_season_cum_gd"] - df["away_season_cum_gd"]

    # Fill early-season NaNs with 0 (teams with < window prior matches).
    for col in FEATURE_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(0.0)

    return df
