"""
Preprocessing — target encoding, team-name normalisation, calendar columns.
"""

from __future__ import annotations

import pandas as pd

# Canonical team-name mapping.  Keys that already equal their value are
# included for explicitness; only genuine aliases need the mapping.
TEAM_NAME_MAP: dict[str, str] = {
    "Nott'm Forest": "Nottingham Forest",
    "Man United": "Man United",
    "Man City": "Man City",
    "Sheffield United": "Sheffield United",
    "West Ham": "West Ham",
    "West Brom": "West Brom",
    "Crystal Palace": "Crystal Palace",
    "Aston Villa": "Aston Villa",
}


def normalize_team_names(df: pd.DataFrame) -> pd.DataFrame:
    """Replace known abbreviations / punctuation variants with canonical names."""
    df = df.copy()
    df["Home"] = df["Home"].replace(TEAM_NAME_MAP)
    df["Away"] = df["Away"].replace(TEAM_NAME_MAP)
    return df


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Add binary ``HomeWin`` target column (1 if Result == 'H', else 0)."""
    df = df.copy()
    df["HomeWin"] = (df["Result"] == "H").astype(int)
    return df


def add_calendar_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Append ISO calendar-week, day-of-week, and year columns."""
    df = df.copy()
    df["Year"] = df["Date"].dt.year
    df["DayOfWeek"] = df["Date"].dt.dayofweek          # 0=Mon … 6=Sun
    df["ISOWeek"] = df["Date"].dt.isocalendar().week.astype(int)
    df["YearWeek"] = (
        df["Date"].dt.isocalendar().year.astype(str)
        + "-W"
        + df["ISOWeek"].astype(str).str.zfill(2)
    )
    return df


def validate_no_nulls(
    df: pd.DataFrame,
    columns: list[str] | None = None,
) -> None:
    """Raise ``ValueError`` if any of *columns* contain nulls."""
    columns = columns or [
        "Date", "Home", "Away", "Result",
        "HomeGoals", "AwayGoals",
        "AvgOdds_H", "AvgOdds_D", "AvgOdds_A",
    ]
    nulls = {c: int(df[c].isna().sum()) for c in columns if df[c].isna().any()}
    if nulls:
        raise ValueError(f"Null values detected: {nulls}")


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full preprocessing pipeline in order."""
    df = normalize_team_names(df)
    df = add_target(df)
    df = add_calendar_columns(df)
    validate_no_nulls(df)
    return df
