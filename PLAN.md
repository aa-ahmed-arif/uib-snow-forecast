# PLAN — UIB snow-cover forecasting

Work proceeds through these phases **in order**. After each phase, update
`PROGRESS.md`. Do not start a phase before the previous one is finished and
approved.

| Phase | Name | Scope |
|-------|------|-------|
| 0 | **Scaffold** *(done)* | Repo layout, `config.yaml`, GEE helpers, smoke test |
| 1 | **Zones** | UIB outline, sub-basins, elevation bands, zone image (no snow data) |
| 2 | **Snow extraction** | MODIS Terra + Aqua monthly SCF per zone |
| 3 | **Drivers** | TerraClimate, CHIRPS, ERA5-Land, terrain per zone |
| 4 | **Panel + preprocessing + EDA** | Assemble panel, clean/impute, exploratory analysis |
| 5 | **Features, splits, baselines, leakage tests** | Feature build, CV splits, persistence/climatology baselines, no-leakage tests |
| 6 | **Models + Optuna tuning** | Ridge, RF, XGBoost, SVR (+ optional LSTM), hyperparameter tuning |
| 7 | **Evaluation + comparison** | Metrics vs. baselines, model comparison tables/figures |
| 8 | **SHAP + trend map** | Feature attribution, spatial trend mapping |
| 9 | **Streamlit scenario twin** | Interactive setup-D scenario app |
