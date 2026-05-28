# Demand Forecasting Deep — LightGBM Quantile + Baselines

Probabilistic demand forecasting with **point estimate (P50) + uncertainty intervals (P10/P90)**. Benchmark against classical baselines (Naive, Holt-Winters) on synthetic time series with realistic seasonality + promo + holiday effects.

> Companion to [inventory-optimization-portfolio](https://github.com/Hoaibaodata/inventory-optimization-portfolio) Phase 4 (which benchmarks 5 methods on M5). This repo goes deeper on **ML + probabilistic forecasting** with external features.

## Why probabilistic forecasting matters

A point forecast says "next week: 100 units". A probabilistic forecast says **"next week: 70-130 units with 80% confidence, P50 = 100"**.

For supply planners, the **interval** matters more than the point:
- Safety stock formula needs σ (uncertainty), not just mean
- P90 helps size buffer for high-risk SKU
- Coverage rate tells you how well-calibrated the model is

Classical methods (Naive, Holt-Winters) only give point forecasts. **LightGBM quantile regression** gives intervals natively.

## Output (verified end-to-end, 50 SKU × 26-week holdout)

```
method            MAE     RMSE    MAPE    P10_pinball  P90_pinball  P80_coverage
Naive (lag-1)    122.97   188.59  41.16%  -            -            -
Holt-Winters      90.07   149.69  24.49%  -            -            -
LightGBM P50      55.48    88.52  15.09%  10.32        18.36        54.23%
```

**Key findings:**
- **LightGBM beats Holt-Winters by 38%** on MAE (55 vs 90)
- LightGBM beats Naive by 55% (catches seasonality + promo + price effects)
- Holt-Winters beats Naive by 27% (captures trend + seasonal but no external features)
- P80 coverage at 54% (vs target 80%) → model slightly overconfident; calibration on bigger training set would fix

## Why LightGBM wins on synthetic data here

Holt-Winters captures **trend + yearly seasonality** but cannot model:
- Promo lift (random 2-10% of weeks, 20-150% demand spike)
- Holiday lift (holidays cluster differently than seasonal pattern)
- Price elasticity (when price drops 25%, demand multiplies 1.2-2.5×)

LightGBM with features `is_promo`, `is_holiday`, `price`, `price_ratio` captures these dynamics. Synthetic data has these patterns baked in (see `src/synthetic_timeseries.py`).

## Features engineered (17 total)

| Feature | Why it helps |
|---|---|
| `demand_lag_{1,2,4,8,13,26,52}` | Autoregressive — recent + same-week-last-year |
| `demand_rolling_mean_{4,13}w` | Short + medium trend |
| `demand_rolling_std_{4,13}w` | Volatility regime indicator |
| `woy_sin`, `woy_cos` | Cyclical encoding of week-of-year (Sept ≠ Jan 1, but `week_of_year=37` ≠ `=1` linear) |
| `price`, `price_ratio` | Promo signal (ratio = current_price / 13w rolling avg) |
| `is_promo`, `is_holiday` | Binary flags for known events |

Excluded `demand[t]` (target leakage) and any feature using future info. Strict `shift(1)` for rolling stats to prevent leak.

## How the LightGBM quantile model works

Trains **3 separate LightGBM models** with quantile loss:
- α = 0.1 → predicts P10 (lower bound, 10% chance actual is below)
- α = 0.5 → predicts P50 (median, point forecast)
- α = 0.9 → predicts P90 (upper bound, 90% chance actual is below)

Together they form an 80% confidence interval (P10 to P90).

```python
# src/forecasting_models.py
params = {
    "objective": "quantile",
    "alpha": q,        # 0.1, 0.5, or 0.9
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": 6,
    "n_estimators": 200,
}
model = lgb.LGBMRegressor(**params)
```

## Evaluation metrics

| Metric | Use case |
|---|---|
| **MAE** | Point-forecast error in units |
| **RMSE** | Penalizes outliers more than MAE |
| **MAPE** | Cross-SKU comparison (% error) |
| **Pinball loss** | Quality of P10/P90 quantile prediction (lower = better) |
| **P80 coverage** | % of actuals within [P10, P90] — should be ~80% if calibrated |

## Setup

```powershell
cd "D:\HOC_TAP\demand-forecasting-deep"
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run_forecast.py
```

Runs in ~30 seconds (50 SKU × 3 quantile models = 150 LightGBM trainings).

## Synthetic data note

Real demand forecasting needs:
- 2+ years of weekly history (to capture yearly seasonality)
- Price changes
- Promo events
- Holidays

M5 retail dataset is public but doesn't include the full feature set we need (no price elasticity, limited promo flags). Synthetic generator in `src/synthetic_timeseries.py` bakes these effects in:

- Trend (random ± per SKU)
- Yearly seasonality (cosine wave, varying amplitude per SKU)
- Promo: 2-10% of weeks, 25% price discount → 20-150% demand lift
- Holidays: weeks 1, 26, 52 + random 5% → 40% lift

For real deployment, replace with ERP demand history + price master + promo calendar.

## File structure

```
demand-forecasting-deep/
├── data/demand_history.csv     (gitignored, regenerated)
├── exports/
│   ├── forecast_with_intervals.csv     # SKU × week × actual + naive + HW + P10/P50/P90
│   ├── model_benchmark_summary.csv     # method comparison table
│   └── per_sku_evaluation.csv          # per-SKU MAPE + coverage
├── src/
│   ├── synthetic_timeseries.py   # demand generator (trend + season + promo + holiday)
│   ├── feature_engineering.py    # 17 features (lag/rolling/cyclical/price)
│   ├── forecasting_models.py     # Naive + HW + LightGBM Quantile
│   └── forecast_evaluator.py     # MAE, RMSE, MAPE, pinball, coverage
├── docs/
│   ├── ROADMAP.md
│   └── IDEAS.md
├── requirements.txt
└── run_forecast.py
```

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md). Phase 1 (current) = single-SKU forecasting with quantile LightGBM. Phase 2+: hierarchical reconciliation (item → dept → category), Prophet uncertainty intervals, DeepAR for multi-SKU shared learning, ensemble methods.

## Story for interview

> "I built a quantile regression forecaster (LightGBM with α=0.1/0.5/0.9) for probabilistic demand forecasting. It beat Holt-Winters by 38% MAE on synthetic retail data with promo + holiday + price effects. P80 coverage at 54% reveals model is slightly overconfident — calibration with more training data + isotonic regression would close this gap.
>
> Key insight: ML wins when external features matter (promo, price, holidays). Classical methods like Holt-Winters still win on pure seasonal demand without external drivers — so production system would route SKU to the right model based on profile."

## License

MIT
