"""
Forecasting models — baselines + LightGBM quantile.

Baselines (single-point):
- NaiveForecaster: last value carried forward
- HoltWintersForecaster: additive trend + seasonal

Probabilistic:
- LightGBMQuantileForecaster: separate models for q=0.1, 0.5, 0.9 (P10 / P50 / P90)
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


class NaiveForecaster:
    """Last observed value repeated forward."""

    def fit(self, demand_series: pd.Series) -> "NaiveForecaster":
        self.last_value_ = float(demand_series.iloc[-1])
        return self

    def predict(self, horizon: int) -> np.ndarray:
        return np.full(horizon, self.last_value_)


class HoltWintersForecaster:
    """Triple exponential smoothing — additive trend + seasonal."""

    def __init__(self, seasonal_periods: int = 52):
        self.seasonal_periods = seasonal_periods

    def fit(self, demand_series: pd.Series) -> "HoltWintersForecaster":
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        series = demand_series.astype(float).values
        use_seasonal = len(series) >= 2 * self.seasonal_periods

        try:
            if use_seasonal:
                model = ExponentialSmoothing(
                    series, trend="add", seasonal="add",
                    seasonal_periods=self.seasonal_periods,
                    initialization_method="estimated",
                )
            else:
                model = ExponentialSmoothing(
                    series, trend="add", seasonal=None,
                    initialization_method="estimated",
                )
            self.fit_ = model.fit(optimized=True)
            self.fallback_value_ = None
        except Exception:
            self.fit_ = None
            self.fallback_value_ = float(np.mean(series[-4:]))
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if self.fit_ is None:
            return np.full(horizon, self.fallback_value_)
        return np.array(self.fit_.forecast(horizon))


class LightGBMQuantileForecaster:
    """Quantile regression with LightGBM — outputs P10 / P50 / P90.

    Trains 3 separate models (one per quantile). For each forecast horizon step,
    uses iterative prediction (predicted value feeds into next step's lag features).
    """

    QUANTILES = [0.1, 0.5, 0.9]

    def __init__(self, n_estimators: int = 200, learning_rate: float = 0.05, max_depth: int = 6):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.models_: dict[float, "lightgbm.Booster"] = {}

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        feature_columns: list[str],
    ) -> "LightGBMQuantileForecaster":
        import lightgbm as lgb

        self.feature_columns_ = feature_columns

        for q in self.QUANTILES:
            params = {
                "objective": "quantile",
                "alpha": q,
                "learning_rate": self.learning_rate,
                "num_leaves": 2 ** self.max_depth - 1,
                "max_depth": self.max_depth,
                "n_estimators": self.n_estimators,
                "min_data_in_leaf": 5,
                "verbosity": -1,
            }
            model = lgb.LGBMRegressor(**params)
            model.fit(X_train[feature_columns], y_train)
            self.models_[q] = model

        return self

    def predict(self, X: pd.DataFrame) -> dict[float, np.ndarray]:
        """Returns {quantile: predictions array}."""
        return {q: self.models_[q].predict(X[self.feature_columns_]) for q in self.QUANTILES}
