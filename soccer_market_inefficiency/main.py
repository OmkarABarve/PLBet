"""
Soccer Market Inefficiency Detection — end-to-end pipeline.

Usage:
    python main.py                  # uses config.yaml in the same directory
    python main.py --config path/to/config.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Ensure src/ is importable when running from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data_loader import load_config, load_unified_csv
from src.preprocessing import preprocess
from src.feature_engineering import build_features, FEATURE_COLS
from src.model import walk_forward_predict, get_walk_forward_splits, train_xgboost
from src.calibration import (
    calibrate_isotonic,
    apply_calibration,
    calibration_report,
    plot_reliability,
)
from src.uncertainty import bootstrap_uncertainty
from src.signal_generator import generate_signals
from src.backtester import run_backtest
from src.evaluation import compute_metrics, plot_bankroll_curve, print_report


def main(config_path: str = "config.yaml") -> None:
    # ------------------------------------------------------------------
    # 1. Configuration
    # ------------------------------------------------------------------
    config = load_config(config_path)
    artifact_dir = Path(config["data"]["model_artifact_dir"])
    artifact_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 2. Load & preprocess
    # ------------------------------------------------------------------
    print("[1/9] Loading data …")
    df = load_unified_csv(config["data"]["unified_csv"])
    df = preprocess(df)
    print(f"       {len(df)} matches loaded, seasons: {sorted(df['Season'].unique())}")

    # ------------------------------------------------------------------
    # 3. Feature engineering
    # ------------------------------------------------------------------
    print("[2/9] Building features …")
    df = build_features(df, config)

    available_features = [c for c in FEATURE_COLS if c in df.columns]
    print(f"       {len(available_features)} features ready")

    # ------------------------------------------------------------------
    # 4. Walk-forward predictions (XGBoost + Logistic baseline)
    # ------------------------------------------------------------------
    print("[3/9] Walk-forward XGBoost …")
    xgb_results = walk_forward_predict(df, available_features, config, model_type="xgboost")

    print("[4/9] Walk-forward Logistic baseline …")
    lr_results = walk_forward_predict(df, available_features, config, model_type="logistic")

    # Use XGBoost results as the primary pipeline going forward.
    pred_df = xgb_results.copy()

    # ------------------------------------------------------------------
    # 5. Calibration
    # ------------------------------------------------------------------
    print("[5/9] Calibrating probabilities …")
    splits = get_walk_forward_splits(df, config)
    if len(splits) >= 2:
        # Fit calibrator on first validation fold, apply to rest.
        cal_fold = pred_df[pred_df["val_season"] == splits[0].val_season]
        calibrator = calibrate_isotonic(
            cal_fold["HomeWin"].values,
            cal_fold["pred_prob"].values,
        )
        pred_df["pred_calibrated"] = apply_calibration(
            pred_df["pred_prob"].values, calibrator
        )
    else:
        calibrator = None
        pred_df["pred_calibrated"] = pred_df["pred_prob"]

    report = calibration_report(
        pred_df["HomeWin"].values, pred_df["pred_calibrated"].values
    )
    print(f"       Brier={report['brier_score']:.4f}  ECE={report['ece']:.4f}")

    # ------------------------------------------------------------------
    # 6. Uncertainty estimation
    # ------------------------------------------------------------------
    print("[6/9] Bootstrap uncertainty estimation …")
    all_lower, all_mean, all_upper = [], [], []

    for split in splits:
        fold_mask = pred_df["val_season"] == split.val_season
        fold_val = pred_df[fold_mask]
        if fold_val.empty:
            continue

        X_train = df.loc[split.train_idx, available_features]
        y_train = df.loc[split.train_idx, "HomeWin"]
        X_val = fold_val[available_features]

        unc = bootstrap_uncertainty(
            X_train, y_train, X_val,
            config=config,
            calibrator=calibrator,
        )
        all_mean.append(unc.mean)
        all_lower.append(unc.lower)
        all_upper.append(unc.upper)

    pred_df["pred_mean"] = np.concatenate(all_mean)
    pred_df["pred_lower"] = np.concatenate(all_lower)
    pred_df["pred_upper"] = np.concatenate(all_upper)

    # ------------------------------------------------------------------
    # 7. Signal generation
    # ------------------------------------------------------------------
    print("[7/9] Generating bet signals …")
    pred_df = generate_signals(pred_df, config)
    n_selected = pred_df["selected"].sum()
    print(f"       {n_selected} bets selected across "
          f"{pred_df[pred_df['selected']]['YearWeek'].nunique()} weeks")

    # ------------------------------------------------------------------
    # 8. Backtest
    # ------------------------------------------------------------------
    print("[8/9] Running backtest …")
    bt = run_backtest(pred_df, config)

    # ------------------------------------------------------------------
    # 9. Evaluation & reporting
    # ------------------------------------------------------------------
    print("[9/9] Evaluating …")
    metrics = compute_metrics(bt)
    print_report(metrics)

    # Save artifacts
    pred_df.to_csv(artifact_dir / "predictions.csv", index=False)
    bt.bets.to_csv(artifact_dir / "backtest_bets.csv", index=False)
    if calibrator is not None:
        joblib.dump(calibrator, artifact_dir / "calibrator.pkl")

    # Save a final XGBoost model trained on all available data before the
    # last validation season (useful for the Streamlit app).
    if splits:
        last_split = splits[-1]
        final_model = train_xgboost(
            df.loc[last_split.train_idx, available_features],
            df.loc[last_split.train_idx, "HomeWin"],
            config,
        )
        joblib.dump(final_model, artifact_dir / "xgb_model.pkl")
        print(f"\n  Artifacts saved to {artifact_dir.resolve()}/")

    # Quick plots (non-blocking)
    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        plot_reliability(
            pred_df["HomeWin"].values,
            pred_df["pred_calibrated"].values,
            title="Calibration — XGBoost",
            ax=axes[0],
        )
        plot_bankroll_curve(bt, ax=axes[1])
        fig.tight_layout()
        fig.savefig(artifact_dir / "summary_plots.png", dpi=150)
        print(f"  Plots saved to {artifact_dir.resolve()}/summary_plots.png")
        plt.close(fig)
    except Exception as exc:
        print(f"  (plotting skipped: {exc})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Soccer market inefficiency pipeline")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    main(args.config)
