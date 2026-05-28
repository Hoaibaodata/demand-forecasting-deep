"""
Feature engineering for ML forecasting.

Creates:
- Lag features: demand[t-1], [t-2], [t-4], [t-13], [t-52]
- Rolling statistics: mean, std over 4w/13w windows
- Calendar features: week_of_year (cyclical), month (cyclical), is_holiday, is_promo
- Price features: current price, price relative to rolling avg (proxy for promo effect)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAG_WEEKS = [1, 2, 4, 8, 13, 26, 52]
ROLLING_WINDOWS = [4, 13]


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add ML-ready features to demand DataFrame.

    Input columns required: sku_id, week_index, demand, price, is_promo, is_holiday, week_of_year
    Output: input columns + lag_X, rolling_mean_Xw, rolling_std_Xw, cyclical encodings.
    """
    df = df.sort_values(["sku_id", "week_index"]).copy()

    # Lag features
    for lag in LAG_WEEKS:
        df[f"demand_lag_{lag}"] = df.groupby("sku_id")["demand"].shift(lag)

    # Rolling statistics (use shift(1) to avoid leakage — predict using past info only)
    for window in ROLLING_WINDOWS:
        df[f"demand_rolling_mean_{window}w"] = (
            df.groupby("sku_id")["demand"].shift(1).rolling(window, min_periods=1).mean().reset_index(level=0, drop=True)
        )
        df[f"demand_rolling_std_{window}w"] = (
            df.groupby("sku_id")["demand"].shift(1).rolling(window, min_periods=1).std().reset_index(level=0, drop=True)
        )

    # Cyclical encoding for week_of_year and month
    df["woy_sin"] = np.sin(2 * np.pi * df["week_of_year"] / 52)
    df["woy_cos"] = np.cos(2 * np.pi * df["week_of_year"] / 52)

    # Price relative to rolling 13-week avg (captures promo)
    df["price_rolling_13w"] = (
        df.groupby("sku_id")["price"].shift(1).rolling(13, min_periods=1).mean().reset_index(level=0, drop=True)
    )
    df["price_ratio"] = df["price"] / df["price_rolling_13w"]

    # Convert booleans to int for ML
    df["is_promo"] = df["is_promo"].astype(int)
    df["is_holiday"] = df["is_holiday"].astype(int)

    return df


FEATURE_COLUMNS = [
    "demand_lag_1", "demand_lag_2", "demand_lag_4", "demand_lag_8",
    "demand_lag_13", "demand_lag_26", "demand_lag_52",
    "demand_rolling_mean_4w", "demand_rolling_std_4w",
    "demand_rolling_mean_13w", "demand_rolling_std_13w",
    "woy_sin", "woy_cos",
    "price", "price_ratio",
    "is_promo", "is_holiday",
]
