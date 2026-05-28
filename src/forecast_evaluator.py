"""Forecast evaluation metrics."""
from __future__ import annotations

import numpy as np


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - predicted)))


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    actual_arr = np.asarray(actual, dtype=float)
    predicted_arr = np.asarray(predicted, dtype=float)
    mask = actual_arr > 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((actual_arr[mask] - predicted_arr[mask]) / actual_arr[mask])) * 100)


def coverage_rate(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """% of actual values that fall within [lower, upper] interval."""
    inside = (actual >= lower) & (actual <= upper)
    return float(np.mean(inside) * 100)


def pinball_loss(actual: np.ndarray, predicted: np.ndarray, quantile: float) -> float:
    """Pinball loss for quantile predictions. Lower is better."""
    diff = actual - predicted
    return float(np.mean(np.where(diff >= 0, quantile * diff, (quantile - 1) * diff)))
