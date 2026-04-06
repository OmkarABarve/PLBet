"""
Dynamic Elo rating system for EPL teams.

Ratings are recorded *before* each match so they can be used as pre-match
features without data leakage.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


class EloRatingSystem:
    """Incremental Elo tracker with configurable K-factor and home advantage."""

    def __init__(
        self,
        k_factor: float = 20.0,
        initial_rating: float = 1500.0,
        home_advantage: float = 50.0,
    ) -> None:
        self.k_factor = k_factor
        self.initial_rating = initial_rating
        self.home_advantage = home_advantage
        self._ratings: dict[str, float] = {}

    # ------------------------------------------------------------------
    # public helpers
    # ------------------------------------------------------------------
    def get_rating(self, team: str) -> float:
        return self._ratings.get(team, self.initial_rating)

    def get_ratings(self) -> dict[str, float]:
        return dict(self._ratings)

    # ------------------------------------------------------------------
    # core maths
    # ------------------------------------------------------------------
    @staticmethod
    def _expected(rating_a: float, rating_b: float) -> float:
        """Standard logistic expected-score formula."""
        return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))

    def _actual_score(self, result: str) -> tuple[float, float]:
        """Convert match result to (home_score, away_score)."""
        if result == "H":
            return 1.0, 0.0
        if result == "A":
            return 0.0, 1.0
        return 0.5, 0.5  # draw

    def update(
        self,
        home: str,
        away: str,
        result: str,
    ) -> tuple[float, float]:
        """
        Process one match and return the *updated* ratings.

        Parameters
        ----------
        home, away : team names
        result : one of ``'H'``, ``'D'``, ``'A'``

        Returns
        -------
        (new_home_elo, new_away_elo)
        """
        r_home = self.get_rating(home) + self.home_advantage
        r_away = self.get_rating(away)

        exp_home = self._expected(r_home, r_away)
        exp_away = 1.0 - exp_home

        actual_home, actual_away = self._actual_score(result)

        new_home = self.get_rating(home) + self.k_factor * (actual_home - exp_home)
        new_away = self.get_rating(away) + self.k_factor * (actual_away - exp_away)

        self._ratings[home] = new_home
        self._ratings[away] = new_away
        return new_home, new_away

    # ------------------------------------------------------------------
    # batch computation
    # ------------------------------------------------------------------
    def compute_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Walk through ``df`` (must be sorted chronologically) and attach
        **pre-match** Elo columns.

        Returns a copy with ``home_elo``, ``away_elo``, ``elo_diff`` added.
        """
        df = df.copy()
        home_elos: list[float] = []
        away_elos: list[float] = []

        for _, row in df.iterrows():
            h_elo = self.get_rating(row["Home"])
            a_elo = self.get_rating(row["Away"])
            home_elos.append(h_elo)
            away_elos.append(a_elo)
            self.update(row["Home"], row["Away"], row["Result"])

        df["home_elo"] = home_elos
        df["away_elo"] = away_elos
        df["elo_diff"] = df["home_elo"] - df["away_elo"]
        return df


def build_elo_features(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Convenience wrapper that reads Elo params from *config* and returns
    the DataFrame enriched with Elo columns."""
    cfg = (config or {}).get("elo", {})
    elo = EloRatingSystem(
        k_factor=cfg.get("k_factor", 20),
        initial_rating=cfg.get("initial_rating", 1500),
        home_advantage=cfg.get("home_advantage", 50),
    )
    return elo.compute_all(df)
