# Demand Forecasting — Tech Ideas

## Intermittent demand — Croston's method
M5 has many "long tail" SKU with 0 sales in many weeks. Standard methods (MA, Holt-Winters) fail. **Croston's method** is the industry-standard for intermittent demand:
- Estimate average demand size when sales occur
- Estimate average inter-demand interval
- Forecast = size / interval

## Sparse demand smoothing — TSB
Teunter-Syntetos-Babai improvement on Croston: incorporates updated probability when demand is 0.

## External features that move forecast (M5-applicable)
1. **Price changes** — price elasticity ε. demand = base × (price/avg_price)^ε
2. **SNAP days** (Supplemental Nutrition Assistance Program) — M5 has flags
3. **Major events** — Easter, Christmas, July 4 (calendar.csv has event columns)
4. **Day of week** — daily demand varies 20-40% by day

## Probabilistic forecast
Single-point forecast (mean only) is insufficient for safety stock calc.
Need: P10, P50, P90 quantiles. Methods:
- Prophet `yhat_lower`, `yhat_upper` (uncertainty intervals)
- Quantile regression with LightGBM (objective="quantile", alpha=0.1/0.5/0.9)
- DeepAR (built-in probabilistic)

## Cold-start
New SKU with <13 weeks history. Approaches:
- Borrow from similar SKU (same item_id different store, or same dept_id)
- Bayesian shrinkage toward category prior
- Cluster SKU by attributes, use cluster forecast

## Hierarchical reconciliation
Forecasts at item level and dept level often don't sum. MinT (Minimum Trace) reconciliation projects forecasts onto coherent space.
Reference: Hyndman & Athanasopoulos "Forecasting: Principles and Practice" Chapter 11.

## Production lessons (link to MRP-INSIGHTS)
- Recruit-friendly insight: "Holt-Winters won the benchmark on stratified sample but Prophet wins on long-history high-value SKU. Use ensemble routing by SKU profile."
