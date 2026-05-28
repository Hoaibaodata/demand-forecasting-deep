"""
Synthetic time series generator for demand forecasting demo.

Generates realistic SKU demand with:
- Base level + linear trend + yearly seasonality
- Random noise (Gaussian)
- Random promo spikes (~5% of weeks)
- External features (price, holiday flag)

Each SKU has 104 weeks (2 years) of weekly data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_SEED = 42
NUM_SKUS = 50
NUM_WEEKS = 104


def generate_demand_history(
    num_skus: int = NUM_SKUS,
    num_weeks: int = NUM_WEEKS,
    start_date: str = "2024-01-01",
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Generate SKU × week × demand with realistic structure."""
    rng = np.random.default_rng(seed)
    rows = []
    weeks = pd.date_range(start=start_date, periods=num_weeks, freq="W-MON")

    for s in range(1, num_skus + 1):
        sku_id = f"SKU{s:04d}"
        # Base level varies by SKU
        base_level = float(rng.uniform(50, 500))
        # Small linear trend (positive or negative)
        trend_rate = float(rng.normal(0, 0.5))
        # Seasonality amplitude (some SKU highly seasonal, some not)
        seasonality_amp = float(rng.uniform(0, 0.3))
        # Noise level
        noise_pct = float(rng.uniform(0.05, 0.20))
        # Base price
        base_price = float(rng.uniform(5, 50))
        # Promo intensity for this SKU
        promo_lift = float(rng.uniform(1.2, 2.5))
        promo_prob_per_week = float(rng.uniform(0.02, 0.10))

        for w in range(num_weeks):
            week_date = weeks[w]
            # Time index
            t = w
            # Cosine seasonality (peak at week 0 of year, trough mid-year)
            week_of_year = week_date.isocalendar().week
            season = seasonality_amp * np.cos(2 * np.pi * week_of_year / 52)

            base = base_level + trend_rate * t
            seasonal_demand = base * (1 + season)

            # Promo flag and lift
            is_promo = rng.random() < promo_prob_per_week
            current_price = base_price if not is_promo else base_price * 0.75  # 25% discount
            promo_multiplier = promo_lift if is_promo else 1.0

            # Holiday flag (random ~10% of weeks)
            is_holiday = (week_of_year in [1, 26, 52]) or (rng.random() < 0.05)
            holiday_lift = 1.4 if is_holiday else 1.0

            # Noise
            noise_factor = 1.0 + rng.normal(0, noise_pct)

            # Final demand
            demand = max(0, seasonal_demand * promo_multiplier * holiday_lift * noise_factor)

            rows.append({
                "sku_id": sku_id,
                "week_start_date": week_date,
                "week_index": w,
                "week_of_year": int(week_of_year),
                "demand": round(demand, 1),
                "price": round(current_price, 2),
                "is_promo": is_promo,
                "is_holiday": is_holiday,
            })

    return pd.DataFrame(rows)
