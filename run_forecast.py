"""
Entry point — train Naive + Holt-Winters + LightGBM Quantile, evaluate on holdout.

Generates synthetic demand → feature engineering → 78w train / 26w test split →
fit 3 models → forecast 26 weeks → evaluate (MAE/MAPE + P80 interval coverage).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_engineering import FEATURE_COLUMNS, create_features
from src.forecast_evaluator import coverage_rate, mae, mape, pinball_loss, rmse
from src.forecasting_models import (
    HoltWintersForecaster,
    LightGBMQuantileForecaster,
    NaiveForecaster,
)
from src.synthetic_timeseries import generate_demand_history

TEST_WEEKS = 26


def main() -> None:
    project_root = Path(__file__).resolve().parent
    data_dir = project_root / "data"
    export_dir = project_root / "exports"
    data_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    print("Generating synthetic demand history (50 SKUs, 104 weeks)...")
    demand = generate_demand_history()
    demand_path = data_dir / "demand_history.csv"
    demand.to_csv(demand_path, index=False)
    print(f"  Saved: {demand_path}")

    print("\nEngineering features (lag/rolling/cyclical/price)...")
    featured = create_features(demand)
    print(f"  Features: {len(FEATURE_COLUMNS)} columns")

    # Split: last 26 weeks = test
    max_week = featured["week_index"].max()
    train_cutoff = max_week - TEST_WEEKS
    train_data = featured[featured["week_index"] <= train_cutoff].dropna(subset=FEATURE_COLUMNS)
    test_data = featured[featured["week_index"] > train_cutoff].copy()

    print(f"  Train: {len(train_data):,} rows (weeks 0-{train_cutoff})")
    print(f"  Test:  {len(test_data):,} rows (weeks {train_cutoff + 1}-{max_week})")

    # --- Train models ---
    print("\nTraining LightGBM Quantile Forecaster (P10/P50/P90)...")
    lgb_model = LightGBMQuantileForecaster(n_estimators=200, learning_rate=0.05, max_depth=6)
    lgb_model.fit(train_data, train_data["demand"], FEATURE_COLUMNS)

    print("\nGenerating forecasts...")
    results = []
    for sku in demand["sku_id"].unique():
        sku_train = featured[(featured["sku_id"] == sku) & (featured["week_index"] <= train_cutoff)]["demand"]
        sku_test_data = test_data[test_data["sku_id"] == sku].sort_values("week_index").copy()

        if len(sku_test_data) == 0 or sku_test_data[FEATURE_COLUMNS].isna().any().any():
            # Skip if features have NaN (early SKUs)
            sku_test_data = sku_test_data.dropna(subset=FEATURE_COLUMNS)
            if len(sku_test_data) == 0:
                continue

        actual = sku_test_data["demand"].values

        # Baselines
        naive_pred = NaiveForecaster().fit(sku_train).predict(len(actual))
        hw_pred = HoltWintersForecaster().fit(sku_train).predict(len(actual))

        # LightGBM Quantile
        lgb_predictions = lgb_model.predict(sku_test_data)
        p10 = lgb_predictions[0.1]
        p50 = lgb_predictions[0.5]
        p90 = lgb_predictions[0.9]

        for i in range(len(actual)):
            results.append({
                "sku_id": sku,
                "week_index": int(sku_test_data["week_index"].iloc[i]),
                "actual": float(actual[i]),
                "naive": float(naive_pred[i]) if i < len(naive_pred) else None,
                "holt_winters": float(hw_pred[i]) if i < len(hw_pred) else None,
                "lgb_p10": float(p10[i]),
                "lgb_p50": float(p50[i]),
                "lgb_p90": float(p90[i]),
            })

    forecast_df = pd.DataFrame(results)
    forecast_path = export_dir / "forecast_with_intervals.csv"
    forecast_df.to_csv(forecast_path, index=False)
    print(f"  Forecasts: {forecast_path}")

    # --- Evaluate ---
    actual_arr = forecast_df["actual"].values
    naive_arr = forecast_df["naive"].values
    hw_arr = forecast_df["holt_winters"].values
    p10_arr = forecast_df["lgb_p10"].values
    p50_arr = forecast_df["lgb_p50"].values
    p90_arr = forecast_df["lgb_p90"].values

    summary = pd.DataFrame([
        {"method": "Naive (lag-1)", "MAE": mae(actual_arr, naive_arr),
         "RMSE": rmse(actual_arr, naive_arr), "MAPE": mape(actual_arr, naive_arr),
         "P10_pinball": None, "P90_pinball": None, "P80_coverage": None},
        {"method": "Holt-Winters", "MAE": mae(actual_arr, hw_arr),
         "RMSE": rmse(actual_arr, hw_arr), "MAPE": mape(actual_arr, hw_arr),
         "P10_pinball": None, "P90_pinball": None, "P80_coverage": None},
        {"method": "LightGBM P50", "MAE": mae(actual_arr, p50_arr),
         "RMSE": rmse(actual_arr, p50_arr), "MAPE": mape(actual_arr, p50_arr),
         "P10_pinball": pinball_loss(actual_arr, p10_arr, 0.1),
         "P90_pinball": pinball_loss(actual_arr, p90_arr, 0.9),
         "P80_coverage": coverage_rate(actual_arr, p10_arr, p90_arr)},
    ]).round(3)

    summary_path = export_dir / "model_benchmark_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"  Benchmark summary: {summary_path}")

    print("\n" + "=" * 80)
    print("BENCHMARK SUMMARY (lower MAE/MAPE = better; P80 coverage ideal ~80%)")
    print("=" * 80)
    print(summary.to_string(index=False))
    print("=" * 80)

    # Per-SKU summary (top 5 best, top 5 worst by MAPE on LGB)
    per_sku = (
        forecast_df.groupby("sku_id")
        .apply(lambda g: pd.Series({
            "mae_lgb_p50": mae(g["actual"].values, g["lgb_p50"].values),
            "mape_lgb_p50": mape(g["actual"].values, g["lgb_p50"].values),
            "p80_coverage": coverage_rate(g["actual"].values, g["lgb_p10"].values, g["lgb_p90"].values),
        }))
        .reset_index()
        .sort_values("mape_lgb_p50")
    )
    per_sku_path = export_dir / "per_sku_evaluation.csv"
    per_sku.to_csv(per_sku_path, index=False)
    print(f"\nPer-SKU evaluation: {per_sku_path}")
    print(f"  Best 5 (lowest MAPE): {per_sku.head(5)['sku_id'].tolist()}")
    print(f"  Worst 5 (highest MAPE): {per_sku.tail(5)['sku_id'].tolist()}")
    print(f"  Average P80 coverage: {per_sku['p80_coverage'].mean():.1f}% (ideal ~80%)")


if __name__ == "__main__":
    main()
