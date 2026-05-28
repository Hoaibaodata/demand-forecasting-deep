# Demand Forecasting Deep — Roadmap

## Phase 1: Scale-up infrastructure
- Polars or Dask backend for 30K+ SKU
- Parallel SKU forecasting (joblib / dask.distributed)
- Output schema compatible with inventory-optimization-portfolio (`weekly_demand.csv`)

## Phase 2: External features
- Price elasticity estimation (PED model)
- Promo flag + lift quantification
- Holiday calendar (M5 has `event_name_1`, `event_name_2`)
- Weather (optional — needs API)

## Phase 3: Hierarchical forecasting
- Item → Dept → Cat → State hierarchy
- Reconciliation methods: bottom-up, top-down, MinT
- Compare hierarchical accuracy vs bottom-up

## Phase 4: ML + DL ensemble
- LightGBM with lag features + external regressors
- DeepAR via GluonTS
- Ensemble: weighted average of top-N
- Blended stacking with meta-learner

## Phase 5: Production wrapper
- CLI: `forecast --sku=X --horizon=8`
- Streamlit demo dashboard
- MLflow tracking of experiments
