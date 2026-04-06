"""
Live Odds Comparison — Streamlit app.

Run with:
    cd soccer_market_inefficiency
    streamlit run app/live_odds_compare.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Ensure src/ is importable.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_loader import load_config, load_unified_csv
from src.preprocessing import preprocess
from src.feature_engineering import build_features, FEATURE_COLS
from src.odds_utils import implied_prob, normalize_overround
from src.uncertainty import UncertaintyEstimator

TEAMS = [
    "Arsenal", "Aston Villa", "Bournemouth", "Brentford", "Brighton",
    "Burnley", "Chelsea", "Crystal Palace", "Everton", "Fulham",
    "Ipswich", "Leeds", "Leicester", "Liverpool", "Luton",
    "Man City", "Man United", "Newcastle", "Norwich",
    "Nottingham Forest", "Sheffield United", "Southampton",
    "Sunderland", "Tottenham", "Watford", "West Brom", "West Ham", "Wolves",
]

CONFIG_PATH = ROOT / "config.yaml"
ARTIFACT_DIR = ROOT / "data" / "processed"


@st.cache_resource
def _load_artifacts():
    """Load the trained model, calibrator, and full feature-enriched data."""
    config = load_config(CONFIG_PATH)
    model = joblib.load(ARTIFACT_DIR / "xgb_model.pkl")
    cal_path = ARTIFACT_DIR / "calibrator.pkl"
    calibrator = joblib.load(cal_path) if cal_path.exists() else None

    df = load_unified_csv(config["data"]["unified_csv"])
    df = preprocess(df)
    df = build_features(df, config)
    return model, calibrator, config, df


def _latest_team_features(df: pd.DataFrame, team: str, n: int = 5) -> pd.Series:
    """Extract the most recent rolling-feature row for a team."""
    mask_home = df["Home"] == team
    mask_away = df["Away"] == team
    team_rows = df[mask_home | mask_away].sort_values("Date")
    if team_rows.empty:
        return pd.Series(dtype=float)
    return team_rows.iloc[-1]


def main() -> None:
    st.set_page_config(page_title="EPL Live Odds Comparator", layout="centered")
    st.title("EPL Live Odds Comparator")
    st.caption("Compare model prediction vs bookmaker odds in real time.")

    # --- Sidebar inputs ---
    st.sidebar.header("Match Input")
    home = st.sidebar.selectbox("Home team", TEAMS, index=TEAMS.index("Liverpool"))
    away = st.sidebar.selectbox("Away team", TEAMS, index=TEAMS.index("Arsenal"))
    odds_h = st.sidebar.number_input("Bookmaker odds (Home win)", 1.01, 50.0, 2.10, 0.01)
    odds_d = st.sidebar.number_input("Bookmaker odds (Draw)", 1.01, 50.0, 3.40, 0.01)
    odds_a = st.sidebar.number_input("Bookmaker odds (Away win)", 1.01, 50.0, 3.50, 0.01)

    if home == away:
        st.warning("Home and away teams must be different.")
        return

    model, calibrator, config, df = _load_artifacts()
    available = [c for c in FEATURE_COLS if c in df.columns]

    # Build a synthetic feature row from each team's latest stats.
    last_home = _latest_team_features(df, home)
    last_away = _latest_team_features(df, away)

    if last_home.empty or last_away.empty:
        st.error("Not enough historical data for one of the selected teams.")
        return

    feature_row = {}
    for c in available:
        if c in last_home.index:
            feature_row[c] = last_home[c]
        elif c in last_away.index:
            feature_row[c] = last_away[c]
        else:
            feature_row[c] = 0.0

    # Override market features with user-input odds.
    raw_h, raw_d, raw_a = 1 / odds_h, 1 / odds_d, 1 / odds_a
    norm_h, _, _ = normalize_overround(raw_h, raw_d, raw_a)
    feature_row["market_implied_home"] = norm_h
    feature_row["overround"] = raw_h + raw_d + raw_a
    feature_row["clv"] = 0.0

    X_input = pd.DataFrame([feature_row])[available]

    # --- Point prediction ---
    raw_prob = float(model.predict_proba(X_input)[:, 1][0])
    cal_prob = float(calibrator.transform(np.array([raw_prob]))[0]) if calibrator else raw_prob

    # --- Uncertainty ---
    threshold = config.get("signal", {}).get("min_edge_threshold", 0.03)

    # Quick lightweight bootstrap (use fewer iterations for live latency).
    live_cfg = {**config}
    live_cfg.setdefault("uncertainty", {})["n_bootstrap"] = 50
    unc_est = UncertaintyEstimator(config=live_cfg, calibrator=calibrator)

    # For live use we need a training set — use all data as proxy.
    X_all = df[available].dropna()
    y_all = df.loc[X_all.index, "HomeWin"]
    unc = unc_est.predict(X_all, y_all, X_input)

    pred_mean = float(unc.mean[0])
    pred_lower = float(unc.lower[0])
    pred_upper = float(unc.upper[0])
    implied = norm_h
    edge = pred_lower - implied - threshold

    # --- Display ---
    st.subheader(f"{home}  vs  {away}")
    col1, col2, col3 = st.columns(3)
    col1.metric("Model prob (mean)", f"{pred_mean:.1%}")
    col2.metric("Implied prob", f"{implied:.1%}")
    col3.metric("Adjusted edge", f"{edge:+.1%}")

    st.markdown(f"**Uncertainty band:** {pred_lower:.1%} — {pred_upper:.1%}")

    if edge > 0:
        st.success(
            f"**BET recommended.**  The model's conservative lower bound "
            f"({pred_lower:.1%}) exceeds the market implied probability "
            f"({implied:.1%}) by more than the {threshold:.0%} safety margin."
        )
    else:
        st.error(
            f"**No bet.**  The model's lower bound ({pred_lower:.1%}) does not "
            f"clear the market implied probability ({implied:.1%}) plus the "
            f"{threshold:.0%} threshold."
        )

    with st.expander("Detailed breakdown"):
        st.write({
            "raw_model_prob": round(raw_prob, 4),
            "calibrated_prob": round(cal_prob, 4),
            "bootstrap_mean": round(pred_mean, 4),
            "bootstrap_lower_5pct": round(pred_lower, 4),
            "bootstrap_upper_95pct": round(pred_upper, 4),
            "market_implied_home": round(implied, 4),
            "overround": round(feature_row["overround"], 4),
            "adjusted_edge": round(edge, 4),
            "threshold": threshold,
        })


if __name__ == "__main__":
    main()
