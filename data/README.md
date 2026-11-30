# Dataset — UIB monthly zone panel (2001–2024)

This folder holds the data behind *Forecasting Snow Cover in the Upper Indus Basin*:
raw Google Earth Engine (GEE) zone-month exports, the processed model-ready panel, the
frozen test predictions, and the zone geometries. This file is a standalone guide for a
reader who has not seen the code — what each file is, how it was produced, and what
every column means.

## What the dataset is

The study area is the **Upper Indus Basin (UIB)** upstream of Tarbela, partitioned into
**zones**. A zone is one *sub-basin × elevation band*:

- **11 sub-basins** — HydroBASINS (HydroSHEDS v1) level-6 units, with closed-drainage
  (ENDO = 2) units dropped and units below 7,500 km² merged downstream.
- **5 elevation bands** — from SRTM, with edges **0 / 3000 / 4000 / 5000 / 6000 /
  9000 m**. Band *b* covers `[edge[b-1], edge[b])`: band 1 = 0–3000 m, band 2 =
  3000–4000, band 3 = 4000–5000, band 4 = 5000–6000, band 5 = 6000–9000 m.

Of the 55 possible combinations, **42 zones are populated**. **38 are used for
modelling**; the four smallest — zone ids **25, 32, 55, 115** (< 200 pixels each) —
they are extracted and kept in the raw files and the panel (`in_model = False`), but are
excluded from the EDA, the trend analysis and all modelling (features are built only
from `in_model` zones).

Each zone carries a **monthly** record for **2001–2024** (288 months). Everything is
extracted on the MODIS 500 m grid through GEE.

- `zone_id` = `basin_index * 10 + band_index` (e.g. basin 1 band 1 → 11; basin 11 band
  5 → 115).
- **Train years** are 2001–2018; the **test set** is 2019–2024 (held out, scored once).

## Files

| File | Rows | Produced by | Contents |
|---|---|---|---|
| `data/raw/snow_<year>.csv` | 504 (42 zones × 12 months) | `gee/02_extract_snow.py` | Monthly MODIS snow-cover aggregates per zone for one year. |
| `data/raw/drivers_<year>.csv` | 504 | `gee/03_extract_drivers.py` | Monthly climate + terrain drivers per zone for one year (TerraClimate, CHIRPS, ERA5-Land, SRTM). |
| `data/processed/panel.csv` | 12,096 (42 × 288) | `src/preprocess.py` | The full zone × month panel: snow + drivers joined on the complete grid, with quality flags, anomalies and imputed SCF/FSC. CSV and Parquet are identical. |
| `data/processed/panel.parquet` | 12,096 | `src/preprocess.py` | Parquet copy of `panel.csv` (used by the modelling code). |
| `data/processed/test_predictions.parquet` | 7,392 | `src/predictions.py` | The frozen 2019–2024 test rows (per lead) with engineered features, per-method predictions and eligibility flags. |
| `data/interim/zones.geojson` | 42 features | `gee/vectorise_zones.py` | Zone polygons (for the zone trend choropleth). |
| `data/interim/uib_subbasins.geojson` | 11 features | `gee/01_build_zones.py` | Sub-basin outlines (map context). |
| `data/interim/uib_zones_map_base.png` | — | `src/study_area_map.py` (cache) | Pristine GEE-rendered study-area raster, cached so the map rebuilds without re-calling Earth Engine. |

Large/binary interim arrays (`*.npy`, raw per-year assets) are git-ignored; the tracked
files above are everything needed to rebuild the figures, tables and test metrics.

## Definitions

- **SCF (snow-cover fraction)** = snow pixel-days / valid pixel-days for the zone-month,
  a dimensionless 0–1 value. A pixel-day is *snow* when it is valid **and**
  `NDSI_Snow_Cover ≥ 40`; *valid* when `NDSI_Snow_Cover` is unmasked **and**
  `NDSI_Snow_Cover_Basic_QA ≤ 2`. Terra (MOD10A1) is the base sensor; Aqua (MYD10A1)
  fills Terra-invalid pixel-days from **2002-07-04** onward (when Aqua came online).
- **valid_frac** = valid pixel-days / total pixel-days (cloud/quality coverage of the
  zone-month).
- **cov_frac** = covered pixels / zone pixels, where a pixel is *covered* if it had ≥ 3
  valid days that month (spatial completeness).
- **low_quality** rule: a zone-month is `low_quality` when `valid_frac < 0.30` **or**
  `cov_frac < 0.5`. Low-quality SCF/FSC is **imputed** (see below) — it is **never a
  training target and never scored**, though an imputed value may serve as a lagged
  *input* feature (with its imputed flag alongside).
- **scf_imputed** = 1 when the row was imputed (i.e. `low_quality`), else 0.
  **impute_method** records how: `""` (not imputed), `interp` (linear interpolation
  across a single-month gap within the zone), `climatology` (the zone's 2001–2018
  good-month mean for that calendar month, used when ≥ 5 good years exist), or
  `band_fallback` (the band-pooled 2001–2018 climatology when the zone has too few good
  years).
- **FSC (fractional snow cover)** = mean per-pixel fractional snow cover over valid
  pixel-days, `clamp(-0.01 + 1.45 × NDSI/100, 0, 1)`.
- **zone_id** = `basin_index * 10 + band_index`. **Band edges**: 0 / 3000 / 4000 / 5000
  / 6000 / 9000 m (band *b* = `[edge[b-1], edge[b])`).

## Column dictionary — `data/raw/snow_<year>.csv`

Daily per-pixel 0/1 bands (snow, valid, …) are summed over the month to **pixel-days**.

| Column | Unit | Meaning |
|---|---|---|
| `zone_id` | — | Zone identifier (`basin_index*10 + band_index`). |
| `year` | — | Calendar year. |
| `month` | 1–12 | Calendar month. |
| `snow_px_days` | pixel-days | Snow pixel-days (valid **and** NDSI ≥ 40), summed over the month. |
| `valid_px_days` | pixel-days | Valid (cloud-free, QA-passing) pixel-days, Terra + Aqua fill. |
| `total_px_days` | pixel-days | Maximum possible pixel-days = zone pixels × days in month. |
| `scf` | 0–1 | Snow-cover fraction = `snow_px_days / valid_px_days`. |
| `valid_frac` | 0–1 | `valid_px_days / total_px_days`. |
| `n_terra_days` | pixel-days | Valid pixel-days contributed by Terra (MOD10A1). |
| `n_aqua_fill_days` | pixel-days | Valid pixel-days filled from Aqua (MYD10A1) where Terra was invalid. |
| `aqua_available` | 0/1 | 1 if any Aqua images existed for the month (≈ from 2002-07). |
| `covered_px` | pixels | Number of zone pixels with ≥ 3 valid days in the month. |
| `cov_frac` | 0–1 | `covered_px / n_pixels` (spatial coverage). |
| `fsc_px_days` | pixel-days | Fractional-snow-cover summed over valid pixel-days (dropped from the panel). |
| `fsc` | 0–1 | Mean fractional snow cover = `fsc_px_days / valid_px_days`. |
| `snow_terra_px_days` | pixel-days | Terra-only snow pixel-days. |
| `valid_terra_px_days` | pixel-days | Terra-only valid pixel-days. |
| `scf_terra` | 0–1 | Terra-only SCF = `snow_terra_px_days / valid_terra_px_days`. |
| `n_terra_images` | count | Number of Terra daily images in the month. |
| `n_aqua_images` | count | Number of Aqua daily images in the month. |

## Column dictionary — `data/raw/drivers_<year>.csv`

TerraClimate `tmmx`/`tmmn` are rescaled (×0.1) to °C on export; precip/SWE are in mm.

| Column | Unit | Meaning |
|---|---|---|
| `zone_id`, `year`, `month` | — | Zone and calendar keys (as above). |
| `tmmx_c` | °C | TerraClimate monthly maximum 2 m temperature. |
| `tmmn_c` | °C | TerraClimate monthly minimum 2 m temperature. |
| `tc_pr_mm` | mm | TerraClimate monthly precipitation. |
| `tc_swe_mm` | mm | TerraClimate snow water equivalent. |
| `chirps_pr_mm` | mm | CHIRPS daily precipitation summed to the month. |
| `era5_t2m_c` | °C | ERA5-Land monthly mean 2 m air temperature. |
| `era5_snowfall_mm` | mm w.e. | ERA5-Land monthly snowfall (water equivalent). |
| `era5_swe_mm` | mm | ERA5-Land snow water equivalent. |
| `era5_tp_mm` | mm | ERA5-Land total precipitation. |
| `elev_mean` | m | Mean SRTM elevation of the zone. |
| `elev_std` | m | Std. dev. of SRTM elevation within the zone. |
| `slope_mean` | degrees | Mean SRTM slope. |
| `northness` | −1…1 | `cos(aspect)` (terrain orientation, +1 = due north). |
| `eastness` | −1…1 | `sin(aspect)` (+1 = due east). |

## Column dictionary — `data/processed/panel.csv`

The panel joins snow + drivers on the full 42 × 288 grid, then adds metadata, derived
temperature, anomalies, quality flags and imputed SCF/FSC. Columns carried through from
the raw files keep the meanings above; the table below lists **every** panel column.

| Column | Unit | Meaning |
|---|---|---|
| `zone_id`, `year`, `month` | — | Zone and calendar keys. |
| `snow_px_days`, `valid_px_days`, `total_px_days` | pixel-days | As in the snow CSV. |
| `scf` | 0–1 | Snow-cover fraction — **imputed** on low-quality rows (raw value in `scf_raw`). |
| `valid_frac` | 0–1 | `valid_px_days / total_px_days`. |
| `n_terra_days`, `n_aqua_fill_days` | pixel-days | Terra valid / Aqua-filled pixel-days. |
| `aqua_available` | 0/1 | Aqua present that month. |
| `covered_px` | pixels | Pixels with ≥ 3 valid days. |
| `cov_frac` | 0–1 | `covered_px / n_pixels`. |
| `fsc` | 0–1 | Mean fractional snow cover — **imputed** on low-quality rows (`fsc_raw` keeps the original). |
| `snow_terra_px_days`, `valid_terra_px_days` | pixel-days | Terra-only snow / valid. |
| `scf_terra` | 0–1 | Terra-only SCF. |
| `n_terra_images`, `n_aqua_images` | count | Daily image counts. |
| `tmmx_c`, `tmmn_c` | °C | TerraClimate max / min temperature. |
| `tc_pr_mm`, `tc_swe_mm` | mm | TerraClimate precipitation / SWE. |
| `chirps_pr_mm` | mm | CHIRPS monthly precipitation. |
| `era5_t2m_c` | °C | ERA5-Land 2 m temperature. |
| `era5_snowfall_mm` | mm w.e. | ERA5-Land snowfall. |
| `era5_swe_mm`, `era5_tp_mm` | mm | ERA5-Land SWE / total precipitation. |
| `elev_mean`, `elev_std` | m | Zone mean / std elevation. |
| `slope_mean` | degrees | Zone mean slope. |
| `northness`, `eastness` | −1…1 | Terrain orientation. |
| `basin_index` | 1–11 | Sub-basin index. |
| `band_index` | 1–5 | Elevation-band index. |
| `n_pixels` | count | Number of 500 m pixels in the zone. |
| `area_km2` | km² | Zone area (pixel count × pixel area). |
| `name` | — | Sub-basin name (e.g. "Hunza-Gilgit"). |
| `in_model` | bool | True if the zone is used for modelling (False for zones 25, 32, 55, 115). |
| `date` | date | First of the zone-month (`year`-`month`-01). |
| `tc_tmean_c` | °C | Mean TerraClimate temperature = `(tmmx_c + tmmn_c) / 2`. |
| `era5_t2m_anom` | °C | `era5_t2m_c` minus the zone's 2001–2018 mean for that calendar month. |
| `tc_tmean_anom` | °C | `tc_tmean_c` minus the zone's 2001–2018 mean for that calendar month. |
| `fail_valid` | bool | `valid_frac < 0.30`. |
| `fail_cov` | bool | `cov_frac < 0.5`. |
| `low_quality` | bool | `fail_valid OR fail_cov` — triggers imputation. |
| `scf_raw` | 0–1 | Original SCF before imputation (NaN/raw where low-quality). |
| `fsc_raw` | 0–1 | Original FSC before imputation. |
| `scf_imputed` | 0/1 | 1 if the row's SCF/FSC was imputed (= `low_quality`). |
| `impute_method` | — | `""`, `interp`, `climatology`, or `band_fallback` (see Definitions). |

`data/processed/panel.parquet` is a byte-faithful Parquet copy of the same columns.

### `data/processed/test_predictions.parquet`

This is the frozen 2019–2024 test file (7,392 rows = eligible target rows across leads
h = 1–3). It contains all `panel.csv` columns **plus** the engineered model features
(lags `scf_l1`/`scf_l2`, 3-month means, water-year cumulatives `*_wycum`, positive
degree-months `pdm_*`, seasonal `sin_month`/`cos_month`, one-hot `basin_*`, interaction
terms, etc.), the forecast bookkeeping (`lead`, `target`, `target_date`,
`eligible`, `headline`), and one prediction column per method:
`pred_persistence`, `pred_climatology`, `pred_damped_anomaly`, `pred_ridge`,
`pred_rf`, `pred_xgb`, `pred_svr`, `pred_ensemble`, and `pred_dxgb` (the Setup-D
diagnostic twin). These are read by the evaluation and figure scripts; they are **not**
refit from this file. See the paper and `src/features.py` for the full feature
derivation.

## Source datasets and attribution

All inputs are accessed through the Google Earth Engine catalogue and remain under their
providers' terms; cite and attribute as below.

| Dataset | GEE id | Reference / attribution |
|---|---|---|
| MODIS MOD10A1 / MYD10A1 v6.1 | `MODIS/061/MOD10A1`, `MODIS/061/MYD10A1` | Hall & Riggs, NSIDC. Courtesy NASA NSIDC DAAC. |
| TerraClimate | `IDAHO_EPSCOR/TERRACLIMATE` | Abatzoglou et al. (2018), *Sci. Data*. |
| CHIRPS Daily v2.0 | `UCSB-CHG/CHIRPS/DAILY` | Funk et al. (2015), *Sci. Data*. |
| ERA5-Land Monthly Aggregated | `ECMWF/ERA5_LAND/MONTHLY_AGGR` | Muñoz-Sabater (2019). Generated using Copernicus Climate Change Service information. |
| SRTM GL1 v003 | `USGS/SRTMGL1_003` | Farr et al. (2007), *Rev. Geophys.* |
| HydroBASINS (HydroSHEDS v1) | `WWF/HydroSHEDS/v1/Basins/hybas_6` | Lehner & Grill (2013). HydroSHEDS, World Wildlife Fund. |

## How to cite

If you use this dataset, please cite the repository:

> *Forecasting Snow Cover in the Upper Indus Basin.*
> https://github.com/aa-ahmed-arif/uib-snow-forecast

and attribute each source dataset to its provider as listed above.
