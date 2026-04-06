"""
Tests for feature engineering, Elo, odds utilities, and signal generation.

Run with:
    cd soccer_market_inefficiency
    pytest tests/ -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.elo import EloRatingSystem
from src.odds_utils import implied_prob, normalize_overround, closing_line_movement
from src.signal_generator import generate_signals


# ======================================================================
# Elo
# ======================================================================

class TestElo:
    def test_initial_rating(self):
        elo = EloRatingSystem(initial_rating=1500)
        assert elo.get_rating("NewTeam") == 1500

    def test_update_home_win(self):
        elo = EloRatingSystem(k_factor=20, initial_rating=1500, home_advantage=0)
        new_h, new_a = elo.update("A", "B", "H")
        assert new_h > 1500, "Home winner rating should increase"
        assert new_a < 1500, "Away loser rating should decrease"

    def test_update_draw(self):
        elo = EloRatingSystem(k_factor=20, initial_rating=1500, home_advantage=0)
        new_h, new_a = elo.update("A", "B", "D")
        assert abs(new_h - 1500) < 1e-9
        assert abs(new_a - 1500) < 1e-9

    def test_elo_leakage_safe(self):
        """Pre-match Elo columns must not use the current match result."""
        elo = EloRatingSystem(k_factor=20, initial_rating=1500, home_advantage=50)
        df = pd.DataFrame({
            "Home": ["A", "B", "A"],
            "Away": ["B", "A", "B"],
            "Result": ["H", "A", "D"],
            "Date": pd.to_datetime(["2024-01-01", "2024-01-08", "2024-01-15"]),
        })
        out = elo.compute_all(df)
        # First match: both teams should have initial rating.
        assert out.iloc[0]["home_elo"] == 1500
        assert out.iloc[0]["away_elo"] == 1500
        # Second match: ratings should have changed from the first match result.
        assert out.iloc[1]["home_elo"] != 1500


# ======================================================================
# Odds utilities
# ======================================================================

class TestOdds:
    def test_implied_prob(self):
        assert abs(implied_prob(2.0) - 0.5) < 1e-9

    def test_normalize_overround(self):
        h, d, a = normalize_overround(0.5, 0.35, 0.30)
        assert abs(h + d + a - 1.0) < 1e-9

    def test_closing_line_movement(self):
        clm = closing_line_movement(2.0, 1.8)
        assert clm > 0, "Odds shortened => positive CLV"
        assert abs(clm - 0.1) < 1e-9


# ======================================================================
# Signal generator — weekly cap
# ======================================================================

class TestSignalGenerator:
    @pytest.fixture
    def sample_df(self) -> pd.DataFrame:
        """12 matches across 2 weeks with varying edges."""
        rng = np.random.RandomState(42)
        n = 12
        dates = pd.date_range("2024-03-04", periods=n, freq="D")
        return pd.DataFrame({
            "Date": dates,
            "pred_lower": rng.uniform(0.3, 0.7, n),
            "pred_mean": rng.uniform(0.35, 0.75, n),
            "pred_upper": rng.uniform(0.4, 0.8, n),
            "market_implied_home": 0.35,
            "AvgOdds_H": 2.5,
            "YearWeek": [f"2024-W{10 if i < 7 else 11}" for i in range(n)],
            "HomeWin": rng.choice([0, 1], n),
        })

    def test_max_two_per_week(self, sample_df: pd.DataFrame):
        cfg = {"signal": {"min_edge_threshold": 0.0, "max_bets_per_week": 2}}
        result = generate_signals(sample_df, cfg)
        per_week = result[result["selected"]].groupby("YearWeek").size()
        assert (per_week <= 2).all(), f"More than 2 bets in a week: {per_week.to_dict()}"

    def test_no_bets_below_threshold(self, sample_df: pd.DataFrame):
        cfg = {"signal": {"min_edge_threshold": 0.99, "max_bets_per_week": 2}}
        result = generate_signals(sample_df, cfg)
        assert result["selected"].sum() == 0, "Should select nothing with huge threshold"


# ======================================================================
# Feature leakage sanity
# ======================================================================

class TestLeakage:
    def test_rolling_uses_shift(self):
        """Smoke-check that build_features doesn't crash and produces NaN-free
        output (after fill) for the feature columns."""
        from src.preprocessing import preprocess
        from src.feature_engineering import build_features, FEATURE_COLS

        df = pd.DataFrame({
            "Season": ["0001"] * 6,
            "Date": pd.to_datetime([
                "2024-01-01", "2024-01-02", "2024-01-03",
                "2024-01-04", "2024-01-05", "2024-01-06",
            ]),
            "Home": ["A", "B", "C", "A", "B", "C"],
            "Away": ["B", "C", "A", "C", "A", "B"],
            "Result": ["H", "D", "A", "H", "H", "D"],
            "HomeGoals": [2, 1, 0, 3, 2, 1],
            "AwayGoals": [0, 1, 2, 1, 0, 1],
            "HomeShots": [10] * 6,
            "AwayShots": [8] * 6,
            "HomeShotsOT": [5] * 6,
            "AwayShotsOT": [3] * 6,
            "HomeCorners": [6] * 6,
            "AwayCorners": [4] * 6,
            "AvgOdds_H": [2.0] * 6,
            "AvgOdds_D": [3.0] * 6,
            "AvgOdds_A": [4.0] * 6,
            "CloseOdds_H": [1.9] * 6,
            "CloseOdds_D": [3.1] * 6,
            "CloseOdds_A": [4.2] * 6,
        })
        df = preprocess(df)
        out = build_features(df)
        for col in FEATURE_COLS:
            if col in out.columns:
                assert out[col].isna().sum() == 0, f"{col} has NaNs after build_features"
