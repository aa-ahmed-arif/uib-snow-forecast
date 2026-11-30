# Forecasting Snow Cover in the Upper Indus Basin

Monthly snow-cover fraction (SCF) is forecast per zone (sub-basin × elevation band),
1–3 months ahead, across the Upper Indus Basin (UIB) for 2001–2024. Tuned
Ridge / Random Forest / XGBoost / SVR models — and their ensemble — are compared
against persistence, climatology and a damped-anomaly baseline on a held-out
2019–2024 test set. The headline finding is a cautionary one: the models'
cross-validation edge does **not** generalise.

SCF for a zone-month is snow pixel-days / valid pixel-days; `valid_frac` is valid /
total pixel-days; a zone-month is `low_quality` when `valid_frac < 0.30` **or**
`cov_frac < 0.5`, and low-quality SCF is imputed (never a training target, never
scored). The UIB covers **203,879 km²** (sum of the sub-basin polygons; the 500 m
zone-pixel area is 203,508 km²) across 11 sub-basins and 42 zones.

## Headline result

Test RMSE on the held-out 2019–2024 headline set (lower is better):

| Lead | Climatology | Damped anomaly | Ensemble | XGBoost | D-twin\* |
|-----:|:-----------:|:--------------:|:--------:|:-------:|:--------:|
| h = 1 | 0.114 | 0.100 | **0.095** | 0.098 | _0.079_ |
| h = 2 | 0.114 | **0.114** | 0.117 | 0.118 | _0.089_ |
| h = 3 | 0.114 | **0.115** | 0.117 | 0.117 | _0.087_ |

\*The Setup-D "twin" uses the observed target-month weather, which is unavailable at
forecast time, so it is an upper bound given a perfect weather forecast, not a forecast
method.

**Takeaway.** No machine-learning model reliably beats the physically grounded
damped-anomaly baseline out-of-sample: the models add value only at h = 1 and the edge
is not statistically significant (6 test years, limited power). The Optuna search
overfit the 2014–2018 cross-validation block — a result confirmed independently by
leave-one-year-out. The scenario twin is a **descriptive** warming-sensitivity model,
**not a climate projection**.

![UIB study area](reports/figures/uib_zones_map.png)

## Repository layout

```
gee/              Earth Engine scripts: zoning, snow + driver extraction, pixel trend
src/              Analysis & modelling (preprocess, features, splits, baselines,
                  models, evaluation, scenario twin, figure/table builders)
app/              Streamlit scenario-twin explorer
notebooks/        01_eda (exploratory), 02_results (read-only results tour)
tests/            Pytest suite (test_no_leakage.py must pass)
data/processed/   Model-ready panel + frozen test predictions (tracked)
data/interim/     Intermediate GEE exports / arrays (large/binary items git-ignored)
data/README.md    Dataset guide: file list, definitions, full column dictionary
reports/figures/  300 dpi PNG figures (IEEE column width 3.5 in)
reports/tables/   Result tables (CSV)
reports/paper/    Paper kit: renamed figures, LaTeX tables, numbers.md, figures.md
models/           Trained model bundles (git-ignored; see "Models and data" below)
config.yaml       All paths, dates and thresholds
HOW_TO_RUN.md     Setup + full pipeline, with the real CLI flags
```

## Data sources and attribution

All datasets are accessed through the Google Earth Engine (GEE) catalogue. They remain
under their providers' terms; cite and attribute as below.

| Dataset | GEE id | Reference / attribution |
|---|---|---|
| [MODIS MOD10A1/MYD10A1 v6.1](https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MOD10A1) | `MODIS/061/MOD10A1`, `MODIS/061/MYD10A1` | Hall & Riggs, NSIDC. Courtesy NASA NSIDC DAAC. |
| [TerraClimate](https://developers.google.com/earth-engine/datasets/catalog/IDAHO_EPSCOR_TERRACLIMATE) | `IDAHO_EPSCOR/TERRACLIMATE` | Abatzoglou et al. (2018), *Sci. Data*. |
| [CHIRPS Daily v2.0](https://developers.google.com/earth-engine/datasets/catalog/UCSB-CHG_CHIRPS_DAILY) | `UCSB-CHG/CHIRPS/DAILY` | Funk et al. (2015), *Sci. Data*. |
| [ERA5-Land Monthly Aggregated](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_MONTHLY_AGGR) | `ECMWF/ERA5_LAND/MONTHLY_AGGR` | Muñoz-Sabater (2019). Generated using Copernicus Climate Change Service information. |
| [SRTM GL1 v003](https://developers.google.com/earth-engine/datasets/catalog/USGS_SRTMGL1_003) | `USGS/SRTMGL1_003` | Farr et al. (2007), *Rev. Geophys.* |
| [HydroBASINS (HydroSHEDS v1)](https://developers.google.com/earth-engine/datasets/catalog/WWF_HydroSHEDS_v1_Basins_hybas_6) | `WWF/HydroSHEDS/v1/Basins/hybas_6` | Lehner & Grill (2013). HydroSHEDS, World Wildlife Fund. |

## Evaluation protocol (fixed before testing)

The test protocol was pre-registered and locked before any 2019–2024 prediction. The
test was run **once**, on 2026-11-29 at commit `e432e161`
(`reports/tables/test_run_log.csv`).

- **Test = target years 2019–2024**, scored once; no retuning, feature selection or
  model choice after seeing the test set. Climatology, scalers and encoders are fit on
  training years only, inside each fold.
- **Eight methods scored:** persistence, climatology, damped anomaly, Ridge, RF,
  XGBoost, SVR, and the pre-declared **ENSEMBLE** (mean of the four tuned models,
  clipped [0,1]). The **Setup-D XGBoost twin** is reported separately as a diagnostic
  upper bound (it sees target-month weather, so it is not a forecast).
- **Rows:** the identical common eligible set (target + every method's prediction
  finite) per lead × band × season; the **headline set** is all eligible rows except
  band-1 Apr–Sep (near-zero variance there makes NSE unstable).
- **Metrics:** RMSE, MAE, R² (squared Pearson), bias, NSE, and skill vs climatology
  and vs damped anomaly — overall and by lead × band × season.
- **Significance (each model vs damped, per lead):** a moving-block bootstrap over
  test years (block length 2, 1000 resamples, 95% CI on ΔRMSE) and a Diebold–Mariano
  test on squared-error loss (Newey–West lag h−1, Harvey–Leybourne–Newbold correction).
  Both are reported; power is limited by only six test years.
- **Two bug fixes were logged during the single run, neither of which changes any
  number:** XGBoost predictions cast float32→float64 before column assignment; a `Δ`
  glyph replaced in a Windows cp1252 console print.

## Known limitations

- **Pangong Tso closed drainage kept.** HydroBASINS marks Pangong Tso's level-6 unit
  as `ENDO = 0` (routed to the Indus), so it was retained; the UIB therefore includes
  some closed-drainage area that does not actually reach Tarbela. Separately, the 1 km
  vectorisation produced a few boundary-sliver zone ids, which were filtered out.
- **No purge gap at the 2018/2019 boundary.** Training targets run to Dec 2018, which
  is after the origin month of some early-2019 test forecasts at h = 2–3 — there is no
  h-month gap between the last train target and the first test origins. The expected
  effect is negligible, but the boundary is not purged.
- **TerraClimate SWE drift in band 5.** TC SWE is much higher than ERA5 at altitude
  and non-stationary, so SWE-derived features in band 5 are treated with caution. This
  mainly affects the **Setup-F forecast models'** band-5 inputs (`tc_swe` is ~6.7% of
  band-5 mean|SHAP| in Setup F vs ~3.5% in Setup D), not primarily the twin.
- **Twin winter sensitivity is statistical, not physical.** The scenario twin's
  dSCF/°C is largest in the coldest, highest zone-months — the opposite of a physical
  melt response (which peaks near 0 °C). It is interpretable only in the melt regime;
  deep-winter sensitivity is a learned statistical association. The twin is
  **descriptive, not a climate projection**.
- **Pixel-trend significance not tested.** The per-pixel Kendall p-value band came back
  degenerate on export, so only the Sen's slope (not significance) is reported for the
  1 km pixel map.

## GEE compute

Earth Engine use is a small fraction of the 150 EECU-hour noncommercial budget
(`reports/tables/gee_costs.csv`). Every export was tested on one month or one year
before any full-period run, and full exports were not repeated.

| Stage | EECU-hours |
|---|---|
| Snow extraction | ~30.35 |
| Drivers | ~1.69 |
| Pixel Sen's-slope trend | ~3.95 |
| **Total** | **~36 of 150** |

## Models and data

Trained model bundles (`models/*.joblib`) are **not** in git. Download
`uib-models-v1.zip` from the [`v1.0-models` release](https://github.com/aa-ahmed-arif/uib-snow-forecast/releases/tag/v1.0-models)
and unzip it into `models/`:

```
https://github.com/aa-ahmed-arif/uib-snow-forecast/releases/download/v1.0-models/uib-models-v1.zip
# unzip to models/  (F_{ridge,rf,xgb,svr}_h{1,2,3}.joblib,
#                    D_xgb_h{1,2,3}.joblib, D_xgb_h1_scenario.joblib)
```

The bundles were saved with Python 3.12, scikit-learn 1.9.1 and xgboost 3.4.1; load them
in a matching environment (`requirements.txt`).

**Dataset:** the `data/` folder of this repository — raw GEE zone-month exports, the
processed panel, frozen test predictions and zone geometries. See
[`data/README.md`](data/README.md) for the column dictionary and definitions.

## Running it

See **[HOW_TO_RUN.md](HOW_TO_RUN.md)** for setup, the full pipeline (with the real CLI
flags, GEE / models markers and approximate cost), the reporting-only rebuild commands,
and the Streamlit scenario-twin app.

## AI assistance

Code in this repository was developed with assistance from Claude Code (Anthropic).
