"""
Data loader — reads config and the unified EPL CSV.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

EXPECTED_COLUMNS = [
    "Season", "Date", "Home", "Away", "Result",
    "HomeGoals", "AwayGoals",
    "HomeShots", "AwayShots", "HomeShotsOT", "AwayShotsOT",
    "HomeCorners", "AwayCorners",
    "AvgOdds_H", "AvgOdds_D", "AvgOdds_A",
]

CLOSE_ODDS_COLUMNS = ["CloseOdds_H", "CloseOdds_D", "CloseOdds_A"]
AVG_ODDS_COLUMNS = ["AvgOdds_H", "AvgOdds_D", "AvgOdds_A"]


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    """Read YAML configuration file and return as dict."""
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_unified_csv(
    path: str | Path,
    *,
    validate: bool = True,
) -> pd.DataFrame:
    """
    Load the pre-built unified.csv produced by the normalisation notebook.

    Steps
    -----
    1. Read CSV.
    2. Parse *Date* to ``datetime`` (day-first format).
    3. Sort chronologically, then by Season for same-date stability.
    4. Fill missing closing-odds columns with the corresponding average odds.
    5. Optionally validate that all expected columns are present.
    """
    df = pd.read_csv(path)

    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df = df.sort_values(["Date", "Season"]).reset_index(drop=True)

    for close_col, avg_col in zip(CLOSE_ODDS_COLUMNS, AVG_ODDS_COLUMNS):
        if close_col not in df.columns:
            df[close_col] = df[avg_col]
        else:
            df[close_col] = df[close_col].fillna(df[avg_col])

    if validate:
        _validate_columns(df)

    return df


def _validate_columns(df: pd.DataFrame) -> None:
    """Raise if any expected column is missing."""
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Unified CSV is missing columns: {missing}")
