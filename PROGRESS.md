# PROGRESS

_Last updated: 2026-11-29_

## 1. Current status
**Phase 6 — Models + Optuna tuning (CV) — COMPLETE** (see §1 Phase 6 block below).
All four tuned Setup-F models beat the damped baseline on CV; SVR best at every
lead. Test set still untouched — awaiting sign-off for the final 2019–2024 run.

**Phase 1 — Zones — COMPLETE** (see §§2–5). UIB delineated upstream of Tarbela,
2 endorheic units dropped, sub-basins merged + named, zone image on the MOD10A1
grid, both assets exported & verified.

**Phase 2 — Snow extraction — COMPLETE.** All **24 years (2001–2024)** exported
(SUCCEEDED), read back to `data/raw/snow_<Y>.csv` (504 rows × 20 cols each).
**Cost: 109,253 EECU-s = 30.35 EECU-h.** MODIS outages + low-coverage months in §5.

**Phase 3 — Drivers — COMPLETE.** All **24 years (2001–2024)** exported
(SUCCEEDED), read back to `data/raw/drivers_<Y>.csv` (504 rows × 17 cols each).
**Cost: 6,095 EECU-s = 1.69 EECU-h.** `gee/03_extract_drivers.py`: monthly zone
means (TerraClimate / CHIRPS / ERA5-Land) + static SRTM terrain. Dataset coverage
verified (TerraClimate → 2024-12, CHIRPS → 2026-09, ERA5-Land → 2026-10; all cover
2001–2024). Sanity (2010): temp falls with band (both products); precip 0–300
mm/mo; SWE in mm, high at B4–B5 (perennial glaciers). Note for modelling: ERA5 SWE
≫ TerraClimate SWE at mid elevations (real product difference); TerraClimate vs
ERA5 t2m differ by resolution/model — both retained.

**Phase 4 — Panel + preprocessing + EDA — COMPLETE.** `data/processed/panel.parquet`
(+ `.csv`): **12,096 rows (42 zones × 288 months) × 50 cols**, snow + drivers +
zone metadata + terrain + anomalies, `in_model` flag. QC gate triggered (10.7%
`low_quality`, valid_frac<0.30, winter/high-band) — **you chose to keep
min_valid_frac=0.30 and proceed.** Imputed 1,298 SCF/FSC rows (632 interp, 261
zone-climatology, **405 band-fallback**; climatology from 2001–2018 good months
only — leakage-tested). EDA notebook executed; 7 figures + `summary_stats.csv`,
`quality_report.csv`, `missingness_report.csv`, `trends.csv`. `pytest -q` → 8
passed.

### Phase 4 — EDA findings (paper paragraph)
1. SCF has a strong elevation–season structure: band-5 (>6000 m) peaks at **0.86
   in April** and stays ≥0.54 through the August minimum, while band-1 (<3000 m)
   holds snow only Dec–Feb (**Jan 0.27**) and is ~0 May–Oct.
2. SCF tracks modelled snow water equivalent (**r=0.62** with ERA5 SWE) but is
   essentially uncorrelated with same-month precipitation (**r=0.02** CHIRPS) and
   only weakly anti-correlated with the ERA5 temperature anomaly (**r=−0.13**) —
   i.e. it reflects accumulated/persistent pack, not instantaneous flux.
3. Quality degrades in winter at altitude: **10.7% of zone-months (1,298)** fall
   below valid_frac 0.30 and were imputed, 90% in Nov–Mar and **60% in band 5**,
   producing an artefactual winter dip in observed band-5 SCF (**Jan 0.35 vs April
   0.86**) from MODIS cloud/illumination limits, not real melt.
4. The Terra+Aqua fill adds **14.5%** of all valid pixel-days yet shifts monthly
   SCF by only **0.006** on average (r=1.00 Terra-only vs filled) — more coverage,
   no bias.
5. FSC and SCF are near-identical at the monthly-zone scale (**r=0.999**, mean
   FSC−SCF = 0.009), carrying the same signal — **FSC is dropped to an ablation
   feature; the column is kept.**
6. **No detectable trend** in snow cover over 2001–2024: only **5 of 190**
   zone-season Mann-Kendall tests are significant at α=0.05 — **below the ~9.5
   expected by chance** — **none survive Benjamini-Hochberg FDR** correction (min
   adjusted p = 0.98); the 24-year record is short for trend detection.

**Phase 5 — Features, splits, baselines, leakage tests — COMPLETE.**
- **Features** (`src/features.py`): rows = in_model zone × origin t × lead h∈{1,2,3},
  target scf(t+h); **32,832 rows, 88.3% eligible**. Setup F = **58** features
  (snow lags+flags, calendar, temp value/anomaly/degree-months, precip + water-year
  cumulative, SWE+Δ, terrain, basin one-hot, interactions). Setup D (twin-only) =
  **68** (adds target-month temp/precip, never target-month SWE/snowfall). Input
  anomalies use the fixed 2001–2018 baseline; `FoldClimatology` adds target
  climatology + `y_anom` fit on train-fold good months only.
- **Splits** (`src/splits.py`): test = targets 2019–2024 (untouched); CV =
  expanding-window year-blocked, val 2014–2018 each trained on earlier years;
  LOYO helper (drop Y and Y+1) for Phase 7. Eligible rows/lead: ~7,200 train,
  2,051 cv-val, 2,464 test.
- **Baselines** (`src/baselines.py`, headline-set test RMSE): persistence
  0.16/0.26/0.33 (h=1/2/3), climatology **0.114** (flat), **damped anomaly
  0.100/0.113/0.115 — best**. Damped beats persistence by ~69–85% skill and
  climatology by **+17% in Oct–Mar at h=1**, ≈0 in the Apr–Sep melt season. ρ
  (per lead×band, LS, clipped [0,1]) falls with lead, rises with band (B5
  0.52→0.12). CV≈test (no overfit). → `reports/tables/baselines.csv`,
  `rho_by_lead_band.csv`.
- **Common evaluation set (fix):** `clim_origin`/`clim_target` fall back to band
  climatology when a zone-month has <5 good years, so all methods (baselines now,
  models in Phase 6) are scored on the **identical row set** per lead×band×season
  (n equal in every group — tested). Metrics: **R² = squared Pearson**, **NSE =
  1 − SSE/SS_obs**. **Headline set = all eligible rows except B1 Apr-Sep**
  (near-zero variance → unstable NSE); reported but flagged `headline=False`.
- **Leakage** (`tests/test_no_leakage.py` + `tests/test_baselines.py`): future
  perturbation leaves Setup-F features unchanged (0 diffs); no test target in any
  fold; fold climatology varies and excludes years ≥ val/test; F has no
  target-month climate, D does; ineligible targets never trained/evaluated; equal
  scored rows across methods. `pytest -q` → **16 passed**.
- **Noted (accepted):** Phase 4 imputation climatology used 2001–2018, so imputed
  INPUT values inside CV folds carry slight information from later train years —
  acceptable for tuning; the 2019–2024 test set is clean.

**Phase 6 — ML models + Optuna tuning (CV only) — COMPLETE; TEST UNTOUCHED.**
- **Design** (`src/models.py`): one study per model × lead (h=1,2,3), Setup F,
  pooled over `in_model` zones. Pipeline `SimpleImputer(median)→StandardScaler→est`
  fit inside each fold; predictions clipped to [0,1]. Target an Optuna categorical
  {`y`, `y_anom`+clim}. TPE sampler **seed 42**, objective = mean per-fold val RMSE
  on the 5 expanding CV folds (val 2014–2018) over **all common eligible rows**;
  headline set used for reporting only. Budget 50 trials/model/lead (Ridge 20);
  **SVR cut to 25 at the timing gate** (O(n²) RBF; fewer trials, no row subsample).
  XGBoost early-stops on an inner-train tail (last train year), `best_iteration`
  recorded and averaged over folds for the final refit.
- **CV skill — pooled headline-set RMSE** (val 2014–2018, n=1,931/lead), best per
  row in **bold**:

  | h | persist | clim | damped | ridge | rf | xgb | **svr** |
  |---|---|---|---|---|---|---|---|
  | 1 | 0.1510 | 0.1191 | 0.1024 | 0.1002 | 0.0942 | 0.0909 | **0.0886** |
  | 2 | 0.2458 | 0.1191 | 0.1158 | 0.1134 | 0.1127 | 0.1139 | **0.1118** |
  | 3 | 0.3151 | 0.1191 | 0.1187 | 0.1166 | 0.1174 | 0.1168 | **0.1164** |
  | all | 0.2467 | 0.1191 | 0.1125 | 0.1103 | 0.1086 | 0.1078 | **0.1063** |

  **All four tuned models beat the damped-anomaly baseline at every lead**, SVR
  best overall. Margin over damped shrinks with lead (SVR: **−13.5%** RMSE at h=1,
  −3.5% h=2, −1.9% h=3) — beyond ~1 month SCF is largely climatology + damped
  persistence. Gains concentrate in the **Oct–Mar transition and high bands**
  (e.g. B5 Oct–Mar h=1: SVR 0.088 vs damped 0.125, −30%); in the Apr–Sep melt
  season models ≈ damped (both NSE > 0.95).
- **Target ablation** (`target_ablation.csv`): `y` wins at **h=1** for every model
  (e.g. XGB 0.0874 vs anom 0.0959); `y_anom`+clim wins at **h=2,3** by a clear
  margin (Ridge h=2 0.108 anom vs 0.123 `y`), confirming the value of carrying both.
- **Setup-D XGBoost twin** (CV only, diagnostic — sees target-month temp/precip):
  RMSE **0.0772 / 0.0862 / 0.0878** vs Setup-F XGB 0.0874 / 0.1087 / 0.1112 — large
  gains at h=2,3, quantifying how much skill lives in the target-month climate the
  forecast setup cannot see. Twin only; never used for the forecast scenario.
- **No overfit signals**; per-fold RMSE stable across 2014–2018 (`cv_results.csv`).
  15 models refit on TRAIN_POOL (2001–2018) → `models/*.joblib` (gitignored).
  → `reports/tables/best_params.csv`, `cv_results.csv`, `target_ablation.csv`,
  `optuna_trials.csv`, `cv_model_vs_baseline_{pooled,by_group}.csv`.
- **STOPPED after CV per CLAUDE.md** — the 2019–2024 test set has **not** been
  touched; final test run awaits sign-off.

### Phase 2 — 2010 test results (schema FINAL)
- Asset `…/uib/snow_2010` (TABLE, 504 rows = 42 zones × 12 months); task
  `ZB3HX6NHTR7HRRQ7A7C3PXWH`, COMPLETED, **4,583 EECU-s (~1.27 EECU-h)**, 133 s.
- Earlier attempts (now superseded): v1 failed on `null geometry` but still ran
  (**3,165 EECU-s wasted**); v2 fixed geometry (cache hit, 0.65 EECU-s) but had
  the 11-column schema. Total 2010 spend so far ≈ **2.2 EECU-h**.
- **Final 20 columns** (`data/raw/snow_2010.csv`):
  `zone_id, year, month, snow_px_days, valid_px_days, total_px_days, scf,
  valid_frac, n_terra_days, n_aqua_fill_days, aqua_available, covered_px,
  cov_frac, fsc_px_days, fsc, snow_terra_px_days, valid_terra_px_days, scf_terra,
  n_terra_images, n_aqua_images`. (`covered_px` = pixels with ≥3 valid days;
  `fsc` = clamp(-0.01 + 1.45·NDSI/100, 0, 1); `*_terra` = Terra-only pre-fill;
  `n_*_images` = daily images present, an outage flag.)
- Sanity: 12×42 complete; within-basin SCF increases with band (Jan & Aug);
  `n_terra_days + n_aqua_fill_days = valid_px_days`; `total_px_days / days =
  zone pixels`; `fsc ≤ 1`; `n_*_images` = calendar days (no 2010 outages);
  `aqua_available=1` all months; no null SCF.

**Final zone numbers:** UIB **203,879 km²**, **11 sub-basins**. Areas (km²):
b1 27,369 · b2 10,495 · b3 11,721 · b4 14,268 · b5 14,874 · b6 30,266 ·
b7 61,187 (13 units) · b8 4,817 · b9 9,669 · b10 10,418 · b11 8,795.

**Sub-basin names:** 1 Hunza-Gilgit · 2 Suru-Dras (Kargil) · 3 Indus-Leh ·
4 Shyok-Nubra · 5 Zanskar · 6 Upper Indus (Ladakh-Tibet) · 7 Indus main stem
(Skardu-Kohistan) · 8 Tarbela outlet · 9 Tibetan headwaters N · 10 Tibetan
headwaters central · 11 Senge Zangbo source (Gar).

## 2. Files created / changed
- **gee/02_extract_snow.py** — Phase 2 script. `--years <Y>` builds daily
  Terra+Aqua-fill → monthly per-zone pixel-day totals (one grouped sum reducer,
  tileScale 4, on the MODIS grid) and exports one table per year to
  `…/uib/snow_<Y>`. `--readback <Y>` reads the asset → `data/raw/snow_<Y>.csv` +
  prints SCF-by-band / valid_frac-by-month. Features carry a placeholder point
  geometry (non-spatial table).
- **data/raw/snow_2010.csv** — 2010 monthly SCF per zone (504 rows × 20 cols,
  final schema; see §1).
- **gee/03_extract_drivers.py** — Phase 3 script. Monthly zone means (one grouped
  mean reducer on the MODIS grid) for TerraClimate / CHIRPS / ERA5-Land, plus
  static SRTM terrain; `--years` exports `…/uib/drivers_<Y>`, `--readback` →
  `data/raw/drivers_<Y>.csv` (17 cols).
- **data/raw/drivers_2010.csv** — 2010 monthly drivers per zone (504 rows).
- **config.yaml** — added `datasets.modis_snow_aqua` (MYD10A1) and Phase 3 driver
  datasets (`terraclimate`, `chirps`, `era5_land_monthly`).
- **gee/01_build_zones.py** — Phase 1 script. Modes: `--scan-levels`, default
  build (diagnostics + saves, no exports), `--start-exports`. Builds merged
  sub-basins (with `apply_exclusions()` + orphan guard, names, areas), zone image
  on the MOD10A1 grid, diagnostics, and the matplotlib figure (Agg, 300 dpi,
  3.5 in). `hybas_ids` stored as a comma-separated string (asset-safe).
- **gee/zone_checks.py** — read-only sanity checks (point-in-polygon + per-basin
  elevation/band composition).
- **scripts/check_dlls.py** — isolated-subprocess smoke test of the scientific
  stack (numpy/pandas/pyarrow/sklearn/xgboost/shap/optuna/matplotlib/seaborn/
  plotly/streamlit/pymannkendall/geemap).
- **config.yaml** — zoning block (`min_subbasin_area_km2 7500`,
  `subbasin_count_target [8,12]`, `subbasin_count_max 14`), `exclude_hybas_ids`
  (endorheic units), `exclude_zones` (rule-derived, see §3), `subbasin_names`,
  `datasets:` (hybas pattern, MOD10A1, SRTM) and `assets:` (under `…/uib/`).
- **data/interim/uib_subbasins.geojson** — 11 sub-basins with `basin_index`,
  `name`, `hybas_ids` (string), `n_units`, `root_hybas_id`, `area_km2`.
- **reports/tables/zone_table.csv** — 42 zones: `zone_id, basin_index,
  band_index, n_pixels, area_km2, below_min`.
- **reports/tables/subbasin_elevation_bands.csv** — per-basin min/mean/max
  elevation and % area per band B1–B5.
- **reports/tables/point_in_polygon_check.csv** — 13 towns vs. sub-basins.
- **reports/tables/endorheic_units.csv** — every UIB level-6 unit with HYBAS_ID,
  ENDO, SUB_AREA, merged basin_index.
- **reports/figures/uib_zones_map.png** — sub-basin outlines over elevation
  bands, 300 dpi, 3.5 in.
- **src/preprocess.py** — builds the panel, quality flags (10% gate),
  imputation (interp / 2001–2018 climatology / band fallback), anomalies.
- **src/eda.py** — EDA logic (summary stats, seasonal cycle, heatmaps, corr,
  missingness, TC-vs-ERA5, Mann-Kendall + Sen trends).
- **notebooks/02_eda.ipynb** — short, calls `src/`; executed in place.
- **data/processed/panel.parquet** (+ **panel.csv**) — the zone×month panel.
- **tests/test_panel.py** — 12,096 rows, unique keys, scf∈[0,1], no-leakage
  climatology, imputed count matches report.
- **reports/tables/** — `quality_report.csv`, `missingness_report.csv`,
  `summary_stats.csv`, `trends.csv`.
- **reports/figures/eda_*.png** — 7 EDA figures (300 dpi, 3.5 in; heatmap NaN=grey).
- **src/features.py** — Setup F/D feature rows + `FoldClimatology` (fit-on-train).
- **src/splits.py** — test / expanding-CV / LOYO splits by target date.
- **src/baselines.py** — persistence, climatology, damped-anomaly baselines + run.
- **src/evaluate.py** — RMSE/MAE/R²/bias/NSE + skill scores, grouped metrics.
- **tests/test_no_leakage.py** — 5 leakage tests (required by CLAUDE.md).
- **reports/tables/baselines.csv**, **rho_by_lead_band.csv**.
- **.gitignore / config.yaml** — raw CSVs tracked; driver datasets +
  `target_exclusions` added. **CLAUDE.md** — imputed-target / B5-winter rules.

## 3. Checks passed / failed
- **Build (level 6, 7500 km² merge, 2 endorheic units excluded)** — **11
  sub-basins**, UIB **203,879 km²**. Clean end to end.
- **Zone diagnostics** — 42 zones. **4 zones below `min_zone_pixels` (200):**
  `25, 32, 55, 115`. `exclude_zones` is derived from this rule (n_pixels < 200 in
  `zone_table.csv`).
- **Point-in-polygon** — **12/13 as expected** (all 7 INSIDE correct; 5/6
  OUTSIDE). The 1 deviation is **Pangong Tso → basin 3**, kept by decision (§5).
- **Elevation / band composition** — table saved; confirms the map's "solid
  band-1 west of basin 7" is **real, not a rendering bug** (§5).
- **Environment** (`scripts/check_dlls.py`) — **13/13 OK**, matplotlib included.
- `pytest -q` → **16 passed** (ee_utils, panel, leakage, baselines; current suite).
- **Exports — both COMPLETED & verified** (`ee.data.getAsset`):
  - `uib_zones` → IMAGE (task `6ITGAOETNCBZLYIUHTQKJ747`, **~1,503 EECU-s ≈
    0.42 EECU-h**).
  - `uib_subbasins` → TABLE, 11 features (task `3G2ARHV3LNU3YXRL2NTJXN2W`,
    **1.5 EECU-s**). First relaunch FAILED (`invalid type List<Long>` on
    `hybas_ids`); fixed to a comma-separated string and re-run.

## 4. Next step
**Final test run (2019–2024) — awaiting sign-off.** Phase 6 CV is complete and the
test set is still clean. On approval: load `models/F_{ridge,rf,xgb,svr}_h{1,2,3}`
(refit on 2001–2018) and the three baselines, predict the 2019–2024 targets once,
and report test metrics on the identical common/headline row set (overall and by
lead×band×season). Then Phase 7 — evaluation + comparison, LOYO. No further GEE
compute (≈ **32 EECU-h** of 150 used).

## 5. Decisions / limitations to know
- **Level / threshold (rule #3).** Level scan after 1500 km² merge: L5→3, L6→25,
  L7→48 — none in the 8–12 target. A threshold sweep → **Level 6 + 7500 km²
  merge → 11 sub-basins**, locked in `config.yaml`.
- **Endorheic exclusion.** Dropped the 2 ENDO=2 units (`4060053320`,
  `4060056520`, 4,406 km²) from basin 7 (`exclude_hybas_ids`); verified nothing
  drains into them. Basin 7 → 61,187 km², UIB → 203,879 km², still 11 sub-basins.
- **KNOWN LIMITATION — Pangong Tso kept.** Pangong Tso sits in basin 3, which
  HydroBASINS marks **ENDO=0** (routed to the Indus). By decision we follow
  HydroBASINS and keep it, so the UIB includes some Pangong closed-drainage area
  that physically does not reach Tarbela. The point-in-polygon check reports this
  as the deliberate 1/13 deviation.
- **`exclude_zones` is rule-derived** = zones with `n_pixels < min_zone_pixels` in
  `zone_table.csv`; currently `[25, 32, 55, 115]`. Regenerate when the zone table
  changes. (Zone 105 jitters around 200; it is currently 212 px → not excluded.)
- **Basin 7 "solid band-1 west" — real, not rendering.** Basin 7 spans
  min 429 m → max 8405 m (band split ~23/24/34/18/1 %). Its western lobe is the
  low Indus valley toward Besham/Tarbela (genuinely < 3000 m). Basin 8 (Tarbela
  outlet) is 99 % band 1.
- **MODIS outages 2001–2024 (image count < days in month): 12 month-gaps**, but
  the Terra+Aqua fill compensates all but one. Image gaps: 2001-06 (T 15/30),
  2001-07 (T 29/31), 2002-03 (T 23/31), 2002-04 (T 29/30), 2002-07/08/09 (Aqua
  launch), 2003-12 (T 24/31), 2008-12 (T 29/31), 2016-02 (T 20/29), 2022-04
  (A 14/30), 2022-10 (T 19/31).
  - **Only 2001-06 is genuinely under-observed** (pre-Aqua, no fill) →
    **valid_frac 0.25 < min_valid_frac 0.30**. Flagged low_quality and imputed in
    Phase 4 (done).
  - Every other gap has the complementary sensor full, so valid_frac stays normal
    (e.g. 2022-10 Terra 19/31 but Aqua full → 0.688; 2003-12 → 0.456). The fill
    works as designed.
- **Low-coverage months are mostly WINTER CLOUD, not outages.** UIB-wide
  `valid_frac < 0.30` occurs in 9 months (2001-2024): 2001-06 (outage) plus
  2005-02, 2008-01, 2011-02, 2012-02, 2013-02, 2017-01, 2019-02, 2020-01 — all
  deep-winter Jan/Feb with heavy cloud despite full imagery. Handled by Phase 4's
  per-zone `min_valid_frac` / `scf_imputed` rule (done).
- **B5 winter decision + target rules (Phase 5+).** Diagnosis: the B5 Jan dip is
  in the observed data (not imputation), driven by very low winter valid_frac
  (Jan 0.19, Feb 0.16) and concentrated in the arid eastern basins (3,6,9,10,11);
  western Karakoram B5 is high or unobserved. **Decision: option (b)** — exclude
  **B5 Dec-Feb** as a training target and from metrics (input-only). General rule:
  **imputed SCF is never a target/evaluated, but may be a lagged input with its
  flag.** Both encoded in `config.yaml target_exclusions` and CLAUDE.md.
- **One FAILED snow_2010 task (1 s) is expected** — it was a duplicate launched
  with the 2007–2024 batch over the already-existing `snow_2010` asset; it failed
  instantly at validation (no compute). The real snow_2010 asset is intact.
- **`data/raw/*.csv` are committed** (48 files, ~6.5 MB) so the raw snow/driver
  data lives in the repo; `.venv`, caches, `*.joblib` stay ignored.
- **matplotlib — RESOLVED.** The earlier Agg-DLL block was Smart App Control
  (CodeIntegrity `VerifiedAndReputableDesktop`), now off; the Pillow workaround
  was removed and the figure is matplotlib-rendered.
