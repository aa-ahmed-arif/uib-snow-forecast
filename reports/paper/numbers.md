# Numbers for the paper (each with its source)

## Study area / zones
- UIB area 203,879 km^2; 11 sub-basins; 42 zones (basin x band), 38 with trend series.
  Source: `reports/tables/zone_table.csv`, PROGRESS Phase 1.
- GEE compute used ~36 of 150 EECU-h (snow 30.35, drivers 1.69, pixel trend 3.95).
  Source: PROGRESS Phases 2/3/8.3, `test_run_log.csv`, task logs.

## Baselines & CV (headline set) — `cv_model_vs_baseline_pooled.csv`
- Damped-anomaly CV RMSE by lead: 0.1024 / 0.1158 / 0.1187.
- Best CV model SVR, overall headline RMSE 0.1063 vs damped 0.1125.

## Test (2019-2024, headline) — `test_results_pooled.csv`
- Overall RMSE: damped 0.1096 (best forecast),
  ensemble 0.1104, xgb 0.1112,
  svr 0.1158, D-twin 0.0852.
- Significance: no model beats damped at any lead (CIs span 0); SVR significantly worse at h=2 (DM p=0.022).
  Source: `test_significance.csv`.

## Trends
- Zone: only 2 of (38 zones x {annual,MAM,JJA}) raw p<0.05; 0 survive BH-FDR. Source: `trends.csv`, `zone_trend_map.png`.
- Pixel (UIB, 247k px): median Sen's slope -0.0003 SCF/yr, 60.9% negative; Kendall p-band degenerate (significance not tested).
  Source: `data/interim/pixel_trend.npy`, PROGRESS 8.3.

## SHAP (% of mean|SHAP|) — `shap_importance_by_band.csv`
- Setup-F: snow 58%, temperature 12%, SWE 10%. Setup-D: temperature 36%, snow 25%, precip 21%.
- tc_swe share of B5 importance: F 6.7%, D 3.5%.

## Scenario twin — `scenario_*.csv`
- Monotonicity 18.8% (>10%); monotone adopted (CV 0.0774->0.0785, LOYO 0.0775->0.0784, within 2%).
- Extrapolation 11.8% at +1C / 27.3% at +2C. Heatmap all-years vs 2001-2018 corr 0.92.
- dSCF per degC by band (bootstrap median): B1 -0.0087, B5 -0.0239.
- UIB SCA change at +1C: Jan -7571 km^2 (peak loss), Aug -2299 km^2 (min).
- Plausibility: sensitivity largest in coldest/high zone-months (unphysical); physical only near/above 0C. Source: PROGRESS 9.1.
