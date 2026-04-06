# Soccer Market Inefficiency Detection

Predict true home-win probability for English Premier League matches using
historical stats and bookmaker odds, then surface bets where the model's
**conservative lower bound** exceeds market-implied probability.

---

## Quick start

```bash
cd soccer_market_inefficiency
pip install -r requirements.txt
```

### 1. Data

Place the unified CSV (produced by the normalisation notebook) so that
`../unified.csv` is reachable from the project root, or edit `config.yaml →
data.unified_csv` to point to the correct path.

The CSV is built from Football-Data.co.uk EPL season files (`E0-*.csv`).
Download them from <https://www.football-data.co.uk/englandm.php>.

### 2. Train + backtest

```bash
python main.py                  # uses config.yaml
python main.py --config path/to/config.yaml
```

This runs the full pipeline:

1. Load & preprocess data
2. Build leakage-safe features (rolling form, Elo, market baseline)
3. Walk-forward XGBoost + Logistic Regression predictions
4. Isotonic calibration
5. Bootstrap uncertainty estimation
6. Signal generation (max 2 bets / week)
7. Flat-stake backtest
8. Evaluation report + plots

Artifacts are saved to `data/processed/`.

### 3. Run the Streamlit app

```bash
streamlit run app/live_odds_compare.py
```

Enter home/away teams and bookmaker odds to see the model's probability,
uncertainty band, and a bet / no-bet recommendation.

### 4. Run tests

```bash
pytest tests/ -v
```

---

## Project structure

```
soccer_market_inefficiency/
├── config.yaml              # all tunable parameters
├── main.py                  # end-to-end pipeline
├── requirements.txt
│
├── src/
│   ├── data_loader.py       # read unified CSV & config
│   ├── preprocessing.py     # target, team names, calendar cols
│   ├── feature_engineering.py  # rolling form, Elo, market features
│   ├── elo.py               # dynamic Elo rating system
│   ├── odds_utils.py        # implied prob, overround, CLV
│   ├── model.py             # Logistic + XGBoost, walk-forward
│   ├── calibration.py       # isotonic calibration, reliability curve
│   ├── uncertainty.py       # bootstrap ensemble confidence intervals
│   ├── signal_generator.py  # edge calc, weekly bet cap
│   ├── backtester.py        # flat-stake simulation
│   └── evaluation.py        # metrics, plots, report
│
├── app/
│   └── live_odds_compare.py # Streamlit live odds comparator
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_backtest_analysis.ipynb
│
├── tests/
│   └── test_features.py
│
└── data/
    ├── raw/
    ├── processed/           # model artifacts, predictions, plots
    └── live/
```

---

## Features

### Team form (rolling window = 5)

| Feature | Description |
|---------|-------------|
| `rolling_gd_5` | Sum of goal differences over last 5 matches |
| `rolling_sot_diff_5` | Shots-on-target difference, last 5 |
| `rolling_home_form_5` | Points earned in last 5 **home** matches |
| `rolling_away_form_5` | Points earned in last 5 **away** matches |
| `rolling_win_pct_5` | Win percentage over last 5 matches |
| `rest_days` | Calendar days since team's previous match |

### Team strength

| Feature | Description |
|---------|-------------|
| `elo_diff` | Pre-match Elo rating difference (home − away) |
| `season_points_diff` | Cumulative league-table points difference |
| `season_gd_diff` | Cumulative season goal-difference gap |

### Market baseline

| Feature | Description |
|---------|-------------|
| `market_implied_home` | Overround-normalised implied home probability |
| `overround` | Raw bookmaker margin (sum of 1/odds) |
| `clv` | Closing-line movement on the home price |

All features are **leakage-safe** — they use only data from strictly prior
matches (team histories are shifted by one row before computing rolling
aggregates).

---

## Calibration methodology

Raw XGBoost probabilities are post-processed with **isotonic regression**
fitted on the first walk-forward validation fold, then applied to all
subsequent folds.  Quality is measured by:

- **Brier score** — mean squared error of probabilities
- **ECE** (Expected Calibration Error) — weighted average bin-level deviation
- **MCE** (Maximum Calibration Error) — worst-bin deviation
- **Reliability diagram** — visual comparison vs perfect calibration

---

## Uncertainty & risk logic

A **bootstrap ensemble** (default 200 resamples) is trained per walk-forward
fold.  For each match the system returns:

- Mean predicted probability
- 5th-percentile lower bound
- 95th-percentile upper bound

A bet is recommended **only if**:

```
lower_bound  >  market_implied_home  +  min_edge_threshold  (default 0.03)
```

This ensures the model is confident even in its pessimistic scenario.  At most
**2 bets per calendar week** are selected, ranked by the uncertainty-adjusted
edge.

---

## Configuration

All parameters live in `config.yaml`:

- `features.rolling_window` — look-back window for rolling stats
- `elo.k_factor / initial_rating / home_advantage` — Elo system tuning
- `model.xgboost.*` — XGBoost hyperparameters
- `uncertainty.n_bootstrap` — number of bootstrap iterations
- `signal.min_edge_threshold` — minimum edge required to signal a bet
- `signal.max_bets_per_week` — weekly bet cap
- `backtest.stake / initial_bankroll` — simulation parameters
