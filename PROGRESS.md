# PROGRESS

_Last updated: 2026-11-29_

## 1. Current status
**Phase 8 — explainability + trend maps — COMPLETE. Phase 9 — scenario twin —
COMPLETE** (monotone twin adopted, tables/figures, Streamlit app, tests). Phase 8:
SHAP, zone + pixel SCF-trend maps (see §1b). Phase 9: Setup-D XGB warming-sensitivity
twin + app (see §1c). `pytest -q` → **19 passed**.

**Phase 7 — Final test + diagnostics — COMPLETE** (test run once; bias diagnostic;
LOYO cross-check). Key result: the CV ranking did **not** generalise — **no ML model
reliably beats the damped-anomaly baseline** on the 2019–2024 test (SVR, the CV
winner, overfit worst), and **LOYO confirms** ML ≈ damped on genuinely untouched
years 2003–2013 (its edge sits in the 2014–2018 tuning years). ML helps only at h=1
(~5%, not significant). A bias diagnostic shows a real but minor warm-season
under-prediction mechanism. Damped is the recommended forecast; Setup-D XGB twin
remains strong (diagnostic only).

**Phase 6 — Models + Optuna tuning (CV) — COMPLETE** (see §1 Phase 6 block below).
All four tuned Setup-F models beat the damped baseline on CV; SVR best at every
lead — but this advantage did not hold out-of-sample (Phase 7).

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
- **Setup-D XGBoost twin** (CV only, diagnostic — sees target-month temp/precip),
  on the **same headline common rows** as the table above: RMSE **0.0801 / 0.0899 /
  0.0916** vs Setup-F XGB **0.0909 / 0.1139 / 0.1168** — D is 12/21/22% better at
  h=1/2/3, quantifying how much skill lives in the target-month climate the forecast
  setup cannot see (the gap widens with lead, as expected). Twin only; never used
  for the forecast scenario. (`best_params.csv` lists the Optuna objective instead —
  mean per-fold RMSE on *all* common eligible rows: F XGB 0.0874/0.1087/0.1112,
  D XGB 0.0772/0.0862/0.0878 — a different, non-headline row basis.)
- **No overfit signals**; per-fold RMSE stable across 2014–2018 (`cv_results.csv`).
  15 models refit on TRAIN_POOL (2001–2018) → `models/*.joblib` (gitignored).
  → `reports/tables/best_params.csv`, `cv_results.csv`, `target_ablation.csv`,
  `optuna_trials.csv`, `cv_model_vs_baseline_{pooled,by_group}.csv`.
- **STOPPED after CV per CLAUDE.md** — the 2019–2024 test set has **not** been
  touched; final test run awaits sign-off.

### Phase 7 — Final-test PRE-REGISTRATION (declared before touching test data)
_Written 2026-11-29, before any 2019–2024 prediction. Locks the test protocol so
nothing below is chosen after seeing test results._
- **Methods scored on test (8):** persistence, climatology, damped anomaly, Ridge,
  RF, XGBoost, SVR, and **ENSEMBLE = mean of the 4 tuned models' predictions
  (Ridge+RF+XGB+SVR), clipped [0,1]** — declared now, not after the fact. The
  **Setup-D XGBoost twin** is reported **separately** as a diagnostic (it sees
  target-month climate; not a forecast method).
- **Models:** loaded from `models/F_{model}_h{1,2,3}.joblib`, already refit on
  TRAIN_POOL 2001–2018. **No retuning after seeing test.** Bug fixes allowed only
  if logged in this file.
- **Rows:** the **identical common eligible set** (target + every method's
  prediction finite) per lead×band×season; **headline set** (all eligible except
  B1 Apr–Sep) for headline numbers.
- **Metrics:** RMSE, MAE, R² (squared Pearson), bias, NSE, and skill scores
  **SS vs climatology** and **SS vs damped anomaly** — overall and by
  lead×band×season.
- **Significance (each forecast model vs damped anomaly, per lead):**
  (a) **moving-block bootstrap over test YEARS** — block length 2, 1000 resamples,
  circular blocks, 95% percentile CI on **ΔRMSE** (model − damped; negative favors
  the model); (b) **Diebold–Mariano** test on squared-error loss differentials
  (monthly-mean series, Newey–West lag = h−1, Harvey–Leybourne–Newbold small-sample
  correction, two-sided p). Both reported; power is limited by only 6 test years.
- **Outputs:** `reports/tables/test_results_pooled.csv`,
  `test_results_by_group.csv`, `test_significance.csv`, and an append-only
  `test_run_log.csv` (timestamp, git commit, methods, n rows). **Figures** (300 dpi,
  3.5 in): RMSE-vs-lead (all methods); SS-vs-damped heatmap (band×lead) for the best
  model; observed-vs-predicted 2019–2024 for 3 representative zones (low/mid/high
  band) at h=1. Plus a **CV-vs-test** per-model overfit check.

### Phase 7 — Final-test RESULTS (run once, 2026-11-29, commit `e432e161`)
`src/final_eval.py`, `test_run_log.csv` (1 row, n=7,392 common rows). **Protocol
followed exactly as pre-registered; no retuning.** Two bug fixes, logged: (i) cast
XGBoost predictions float32→float64 before column assignment; (ii) replaced a `Δ`
glyph in a console print (Windows cp1252) — neither changes any number.

- **Test pooled headline RMSE** (val→test is out-of-sample; best genuine forecast
  per row in **bold**; D-twin is diagnostic, not a forecast):

  | h | persist | clim | damped | ridge | rf | xgb | svr | ensemble | _D-twin_ |
  |---|---|---|---|---|---|---|---|---|---|
  | 1 | 0.1637 | 0.1141 | 0.1001 | 0.1082 | 0.0956 | 0.0977 | 0.1034 | **0.0950** | _0.0793_ |
  | 2 | 0.2620 | 0.1141 | **0.1135** | 0.1146 | 0.1200 | 0.1177 | 0.1251 | 0.1174 | _0.0891_ |
  | 3 | 0.3297 | 0.1141 | **0.1146** | 0.1164 | 0.1207 | 0.1170 | 0.1178 | 0.1172 | _0.0869_ |
  | all | 0.2609 | 0.1141 | **0.1096** | 0.1131 | 0.1127 | 0.1112 | 0.1158 | 0.1104 | _0.0852_ |

  (ensemble = mean of the 4 tuned models, as pre-declared; ensemble h=1 0.0950 is
  the best forecast cell at that lead.)
- **HEADLINE FINDING — the CV ranking did not generalise.** On the held-out
  2019–2024 test, **no ML model reliably beats the damped-anomaly baseline overall**
  (damped 0.1096 is the best genuine forecast; ensemble 0.1104 and XGB 0.1112 tie
  it; **SVR, the CV winner, is the worst ML at 0.1158**). ML adds value **only at
  h=1**, where RF 0.0956 / ensemble 0.0950 / XGB 0.0977 beat damped 0.1001 (~5%);
  at h=2,3 the damped baseline is best. The h=1 edge is **not statistically
  significant** (below).
- **Overfit check (overall headline RMSE, CV→test):** baselines are stable or
  improve out-of-sample; every ML model degrades, SVR most —
  clim 0.1191→0.1141, damped 0.1125→**0.1096**; ridge 0.1103→0.1131 (+0.0028),
  rf 0.1086→0.1127 (+0.0041), xgb 0.1078→0.1112 (+0.0034), **svr 0.1063→0.1158
  (+0.0095)**. The Optuna search overfit the 2014–2018 CV block; the physically
  grounded damped baseline generalised better. (Note the test period is harder:
  persistence 0.2467→0.2609.)
- **Significance vs damped (`test_significance.csv`; moving-block bootstrap over
  6 test years + Diebold–Mariano):** **no model significantly beats damped at any
  lead** — the only negative ΔRMSE cases (RF/XGB/ensemble at h=1) have 95% CIs that
  include 0 (DM p≈0.42–0.77). Several models are **significantly worse** than damped
  at longer leads: SVR h=2 ΔRMSE +0.012, CI [0.004, 0.016], DM p=0.022; RF h=2,3
  CI excludes 0 (DM p≈0.06). With only 6 test years, power is limited — stated
  up front in the pre-registration.
- **Setup-D XGB twin** generalises well (0.0852 all, 0.079/0.089/0.087) —
  target-month climate carries large, real skill; reserved for the Setup-D scenario
  twin only.
- **Figures** (`reports/figures/`, 300 dpi, 3.5 in): `test_rmse_vs_lead.png`,
  `test_ss_vs_damped_heatmap.png` (SVR band×lead — mostly ≤0 vs damped, confirming
  the overfit), `test_timeseries_zones.png` (zones picked by max h=1 coverage per
  band). Tables: `test_results_pooled.csv`, `test_results_by_group.csv`,
  `test_significance.csv`.
- **Takeaway for the paper:** the damped-anomaly baseline is the recommended
  operational forecast; ML offers only marginal, non-significant gains at 1-month
  lead (best via the ensemble/RF, not SVR). This is a clean, honest negative-ish
  result and a textbook CV-overfitting cautionary tale, not a bug.

### Phase 7 — Bias diagnostic (explanatory; no model changes)
`scratchpad` script → `reports/tables/test_bias_diagnostic.csv` (3 sections) +
`reports/figures/test_bias_diagnostic.png`. Hypothesis tested: ML learned an
absolute-temperature → SCF relation, so warmer test years pushed predictions down
while observed SCF did not fall. **Verdict: confirmed in direction, but a minor
mechanism.**
- **Warm shift is real and melt-season-concentrated.** Test (2019–2024) vs train
  (2001–2018) origin-month ERA5 t2m anomaly, Apr–Sep: **+0.46/0.67/0.80/0.78/0.91 °C**
  for B1–B5; Oct–Mar is flat to slightly cooler (−0.13 … +0.06). So the warming the
  models see is in the melt season.
- **ML errors track the warm anomaly; baselines don't.** corr(test error, origin
  ERA5 t2m anomaly) on headline rows: ML **negative** (SVR −0.083, ensemble −0.067,
  RF −0.064, ridge −0.063, XGB −0.049) → they under-predict SCF in warm-anomaly
  months; climatology **+0.14**, damped **+0.02** (anomaly-based, immune).
- **In the warmest origin-anomaly decile (top 10%, n=697), climatology
  over-predicts (+0.03) while ML under-predicts (−0.01 to −0.04, SVR worst);
  damped is neutral (+0.006).** ML over-reacts to warmth, climatology ignores it,
  the damped anomaly sits in between — the cleanest statement of the mechanism.
- **Negative test bias, SVR worst.** Pooled headline bias (pred−obs): SVR **−0.0173**,
  ensemble −0.0080, XGB −0.0071, RF −0.0045, ridge −0.0031; baselines ≈0 (clim
  −0.003, damped −0.002, persistence −0.0015).
- **But magnitude is small.** Bias² is only ~**2%** of SVR's test MSE
  (0.0173²/0.1158²); the hypothesised temperature mechanism is **directionally
  correct but explains a small fraction of the RMSE gap**. The dominant cause of the
  CV→test reversal remains **variance / overfitting** (SVR especially), not this
  bias. Figure: (a) warm shift by band, (b) mean test error rising-then-falling with
  origin t-anomaly for ML while flat for baselines.

### Phase 7 — LOYO cross-check (pre-registered) — CONFIRMS the test finding
`src/loyo.py` → `reports/tables/loyo_results.csv` +
`reports/figures/loyo_drmse_by_year.png`. Each year Y∈2003–2018 held out (train =
2001–2018 minus {Y, Y+1}), models refit with **fixed tuned hyperparameters** (no
retuning), scored on headline rows. (Same cp1252 `Δ` print glyph fixed in-source;
the 16-year compute itself succeeded and was not re-run.) **ΔRMSE vs damped
(negative = model better), mean across years:**

  | group | model | h=1 | h=2 | h=3 |
  |---|---|---|---|---|
  | **untouched 2003–2013** | ensemble | −0.0010 | −0.0010 | +0.0002 |
  |  | svr | −0.0014 | +0.0005 | +0.0005 |
  |  | xgb | +0.0015 | −0.0002 | +0.0006 |
  |  | rf | +0.0027 | +0.0018 | +0.0028 |
  |  | ridge | +0.0107 | +0.0003 | +0.0003 |
  | **tuning 2014–2018** _(optimistic)_ | ensemble | −0.0121 | −0.0034 | −0.0015 |
  |  | svr | −0.0119 | −0.0032 | −0.0017 |
  |  | xgb | −0.0092 | −0.0009 | −0.0002 |
  |  | rf | −0.0081 | −0.0017 | +0.0003 |

- **The ML "skill" is concentrated in the tuning years.** On the 5 years the
  hyperparameters were chosen on (2014–2018), every model beats damped at h=1
  (ensemble/SVR ≈ −0.012); on the 11 **genuinely untouched** years (2003–2013) the
  models are **statistically indistinguishable from damped** — mean ΔRMSE within
  ±1 SD of 0, and the share of years each beats damped is ~coin-flip (h=1: ridge
  9%, rf 27%, xgb 36%, svr 45%, ensemble 55%; h=2: 45–64%).
- **This independently corroborates the 2019–2024 test result** from a second,
  internal angle: the Optuna CV advantage was optimistic/overfit to 2014–2018, and
  on years the search never influenced, ML ≈ the damped baseline. Even the
  tuning-year edge is ~1% of RMSE with across-year SD ≥ the mean. Figure: per-year
  ΔRMSE, one panel per lead, tuning window shaded.

## 1b. Phase 8 — explainability + trend maps
**Phase 8.1 — SHAP (`src/explain.py`, TreeExplainer, test rows, no fitting).**
Explains Setup-F XGB h=1 and the Setup-D twin XGB h=1. Outputs: beeswarm (top 15),
mean|SHAP| by feature family × band (`shap_importance_by_band.csv` + grouped-bar
figures), dependence plots (F: origin SWE; D: target-month temp anomaly), B5 tc_swe
share. Findings:
- **The Setup-F forecast model is, mechanically, a persistence model.** Snow-state
  features are **58%** of total mean|SHAP| (vs temperature 12%, SWE 10%, calendar 8%,
  precip 6%, terrain 5%, basin 1%) — ~5× the next family — which is exactly why it
  cannot beat the damped-anomaly baseline: it does little more than the baseline.
- **The Setup-D twin's extra skill is temperature-driven.** Target-month temperature
  is the **top family at 36%** (above snow state 25%, precip 21%, terrain 8%, SWE 6%)
  — confirming the twin's advantage comes from information the forecast setup
  structurally cannot have (target-month climate).
- **The non-stationary `tc_swe` is a minor contributor**, only **6.7%** of total
  B5 |SHAP| in F (3.5% in D), so its +342 mm train→test drift biases B5 predictions
  modestly rather than dominating them — the overfitting story does not hinge on it.
- **Dependence plots** show the physically expected monotone relations the beeswarm
  implies: F SCF increases with origin-month SWE (saturating); D SCF anomaly falls
  as target-month temperature rises (the melt response the forecast model lacks).

**Phase 8.2 — Zone SCF-trend choropleth (no new GEE extraction).** `src/trend_maps.py`
renders annual / MAM / JJA Sen's-slope-per-zone maps from `trends.csv`, over per-zone
polygons vectorised once from the `uib_zones` asset (`gee/vectorise_zones.py`,
reduceToVectors @1 km → `data/interim/zones.geojson`, 53 valid zones; 1 km resampling
produced a few boundary-sliver ids with band>5 that were filtered out; geometries
dissolved + simplified, only the 11 sub-basin borders drawn for context, hatch made
visible). Zones with raw p<0.05 are hatched. **Result: only 2 zone-period cells
(annual/MAM/JJA) are raw
p<0.05 and NONE survive BH-FDR** — the no-trend finding holds spatially; there is no
coherent region of significant gain or loss. → `reports/figures/zone_trend_map.png`
(double-column).

**Phase 8.3 — Pixel-level SCF trend map (GEE): full job RUN.**
Cost test (year 2010, task `GSTN2QFSKHQBCT2FDEVEUZHE`): 460 EECU-s = 0.128 EECU-h/yr
→ projected ~3.1 EECU-h. **Full job RUN and APPROVED** (`gee/pixel_trend_full.py`,
task `4TSCCI6N2GXG36V7PSP3SH57`): per-pixel Mar–Sep mean SCF 2001–2024 at 1 km
(masked where a season has <40 valid pixel-days, and <16 valid years),
`ee.Reducer.sensSlope` for the trend. **Actual cost 14,216 EECU-s = 3.95 EECU-h**
(≈36 of 150 EECU-h total used). Result exported to asset, downloaded as NPY
(`data/interim/pixel_trend.npy`), rendered to `reports/figures/pixel_trend_map.png`
over the 11 sub-basin outlines; cost-test asset deleted.
- **Kendall `tau` is informative (−0.91…+0.92) but the exported `p-value` band came
  back all-zero on the NPY download, so pixel significance is NOT tested** (slope/tau
  only; stated in the figure).
- **Within the UIB (247k valid 1 km pixels): median Sen's slope −0.0003 SCF yr⁻¹,
  60.9% of pixels negative, median tau −0.07** — a faint, spatially diffuse decline
  with no significant structure, fully consistent with the zone-level no-trend
  result. (MODIS extends beyond the basin; the map is masked to the UIB polygon.)

## 1c. Phase 9 — warming-sensitivity scenario twin (`src/scenario.py`)
**Descriptive, not a forecast/projection.** Setup-D XGB h=1, refit on **all 2001–2024**
with fixed hyperparameters (no tuning/selection/early-stopping). The reported twin
**skill — test RMSE 0.085 — is from the 2001–2018 model** (Phase 7); this all-years
model is for the sensitivity surface only. Scenario = shift ONLY target-month TC + ERA5
temperatures by ΔT∈{0,0.5,1,1.5,2} °C, recompute all 7 temperature-derived features
(`tgt_tc_tmean/tmax/tmin`, `tgt_era5_t2m`, both anoms shift by ΔT; `tgt_pdm_tc_fwd`
recomputed as `clip(Tmean+ΔT,0)`); snow/SWE/precip/origin-month inputs held observed.
- **Monotonicity:** 18.8% of rows show SCF *rising* with +2 °C (unphysical; B1 35%,
  B4 9%). **>10% → trained the monotone variant** (`monotone_constraints=−1` on all 7
  temp features), evaluated on **CV + LOYO only**: CV RMSE 0.0774→**0.0785**, LOYO
  0.0775→**0.0784** (both +~1.3%, within the 2% tolerance) → **monotone ADOPTED** as
  the scenario model (`models/D_xgb_h1_scenario.joblib`). The `test_scenario.py`
  monotone test confirms it never increases SCF with ΔT.
- **Extrapolation:** 11.8% of rows at +1 °C / 27.3% at +2 °C have target-month T+ΔT
  beyond that zone-month's 2001–2024 range (trees flatten there) — flagged in the app.
- **Robustness:** all-years vs 2001–2018 ΔSCF/°C heatmaps agree (corr **0.92**,
  max|Δ| 0.019).
- **Sensitivity (ΔSCF per °C, bootstrap 5–95%):** B1 −0.009 [−0.010,−0.008], B2 −0.016,
  B3 −0.016, B4 −0.023, B5 **−0.024** [−0.027,−0.021] — high bands lose the most snow
  per degree; spreads are tight.
- **UIB snow-covered-area change** (ΔSCF × zone area, by target month): losses peak in
  winter (Jan **−7,571 km²** at +1 °C, −13,567 at +2 °C) and are smallest in late
  summer (Aug −2,299 / −3,747 km²); ~linear in ΔT.
- **App** (`app/streamlit_app.py`): sub-basin/year/target-month/ΔT controls; baseline
  vs scenario SCF per band (bootstrap error bars), zone ΔSCF map, region SCA change
  (km²), extrapolation badge, "not a projection" banner; joblib load, no training.
- Outputs: `reports/tables/scenario_{monotonicity,extrapolation,dSCF_per_degC_allyears,
  dSCF_per_degC_2001_2018,sca_change_by_month,bootstrap_spread}.csv`,
  `reports/figures/scenario_{dSCF_heatmap,sca_change}.png`. **`pytest -q` → 19 passed.**

**Phase 9.1 — twin physical-plausibility diagnostic (report only).** ΔSCF/°C vs
climatological target-month TC Tmean, per zone×month, coloured by band
(`reports/figures/scenario_sensitivity_vs_tmean.png`). Mean ΔSCF/°C by Tmean bin
(monotone / unconstrained): **Tmean<−8 °C −0.028 / −0.022; −8…+4 °C −0.022 / −0.017;
>+4 °C −0.008 / −0.005.**
- **The surface does NOT show the physical signature** (a peak near 0 °C fading well
  below freezing). Sensitivity is instead **largest in the coldest, high-elevation
  zone-months and smallest in the warmest** — the opposite of a melt response.
- **Not a winter precip confound:** warm DJF months are **not** drier — corr(ERA5
  t2m anom, CHIRPS precip anom) = **−0.02**, corr(·, ERA5 snowfall anom) = **+0.14**;
  only shoulder/summer months show warm = less snowfall (JJA −0.34, SON −0.34). So
  the deep-winter sensitivity is a learned statistical T-anomaly↔SCF association, not
  a mechanism.
- **The monotone constraint enlarges magnitudes** in every bin (it removes offsetting
  positive responses, leaving a uniformly steeper negative surface) — this is what the
  constraint changes relative to the unconstrained twin.
- **VERDICT:** physically interpretable only in the **melt regime** (near- and
  above-0 °C, low bands), where the small, floored sensitivity is consistent with a
  melt limit. The large **deep-winter / high-band** sensitivity is a **statistical
  association** (sub-melt temperatures where +1 °C cannot physically remove snow, and
  no winter warm↔dry confound) — report it as indicative, not mechanistic.
  Figure `reports/figures/scenario_sensitivity_vs_tmean.png`.

**Phase 9.2 — app polish + paper kit.** App: year shown as integer (default 2010),
dissolved/simplified zone geometry (no internal lines), one-line extrapolation-badge
note under the chart. **Paper kit** in `reports/paper/` (no new analysis): `numbers.md`
(every quoted number + source file), `figures.md` (14 figures renamed fig01–fig14 in
paper order, each with a factual caption, all 300 dpi, IEEE single/double width noted),
and seven booktabs LaTeX tables — `tab_datasets`, `tab_hyperparams`, `tab_cv`,
`tab_test`, `tab_significance`, `tab_loyo`, `tab_scenario`.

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
- **src/models.py** — Phase 6 Optuna tuning (studies, CV, refit, ablation).
- **src/final_eval.py** — Phase 7 one-shot test: loads saved models, predicts
  2019–2024, metrics + moving-block bootstrap + Diebold–Mariano, 3 figures, run log.
- **src/loyo.py** — Phase 7 LOYO cross-check: refit (fixed hyperparameters) per
  held-out year 2003–2018 (drop Y, Y+1), ΔRMSE vs damped by year/group → figure.
- **reports/tables/test_bias_diagnostic.csv**, **loyo_results.csv**;
  **reports/figures/test_bias_diagnostic.png**, **loyo_drmse_by_year.png**.
- **src/explain.py** — Phase 8 SHAP (TreeExplainer) for F/D XGB h=1; beeswarm,
  family×band importance, dependence plots. → `shap_importance_by_band.csv` + 6 figs.
- **gee/vectorise_zones.py** — one-off zone-image → `data/interim/zones.geojson`.
- **src/trend_maps.py** — annual/MAM/JJA Sen's-slope zone choropleth.
  → `reports/figures/zone_trend_map.png`.
- **gee/pixel_trend_costtest.py** — 1-year EECU cost test for the pixel Sen's-slope map.
- **gee/pixel_trend_full.py** — full 2001–2024 per-pixel Sen's-slope job (batch export
  → NPY download → figure). → `data/interim/pixel_trend.npy`,
  `reports/figures/pixel_trend_map.png`.
- **src/scenario.py** — Phase 9 scenario twin (refit all-years, ΔT perturbation,
  monotonicity/extrapolation, monotone CV/LOYO decision, bootstrap, heatmap + SCA).
  → `models/D_xgb_h1_scenario.joblib`, `scenario_*.csv`, `scenario_*.png`.
- **app/streamlit_app.py** — interactive warming-sensitivity explorer (joblib, no
  training). **tests/test_scenario.py** — ΔT=0 exactness, temp-only change, monotone.
- **README.md** — Phase 9 scenario/app run instructions added.
- **reports/paper/** — paper kit: `numbers.md`, `figures.md`, `figures/fig01–fig14`,
  and 7 booktabs LaTeX tables (`tab_*.tex`). Built from existing tables/figures.
- **reports/figures/scenario_sensitivity_vs_tmean.png** — ΔSCF/°C vs target-month
  Tmean (Phase 9.1 plausibility diagnostic).
- **reports/tables/** — `best_params.csv`, `cv_results.csv`, `target_ablation.csv`,
  `optuna_trials.csv`, `cv_model_vs_baseline_{pooled,by_group}.csv`,
  `test_results_{pooled,by_group}.csv`, `test_significance.csv`, `test_run_log.csv`.
- **reports/figures/** — `test_rmse_vs_lead.png`, `test_ss_vs_damped_heatmap.png`,
  `test_timeseries_zones.png` (300 dpi, 3.5 in).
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
**Phases 7–8 DONE; Phase 9 (scenario twin) IN PROGRESS.** Modelling story settled:
damped-anomaly is the recommended forecast; ML gains are marginal/non-significant and
CV-overfit (test + LOYO). Phase 8 added SHAP + zone/pixel trend maps. GEE spend now
**≈ 36 EECU-h of 150** (pixel Sen's-slope job 3.95 EECU-h). **Phase 9 DONE:** Setup-D
XGB warming-sensitivity twin (h=1, monotone variant adopted), refit on all 2001–2024
with fixed hyperparameters (descriptive — reported twin skill 0.085 is from the
2001–2018 model); monotonicity/extrapolation checks, bootstrap spread, ΔSCF/°C heatmap,
UIB snow-covered-area change, and a Streamlit app (`app/streamlit_app.py`). The
2019–2024 test set is spent — no retuning without a fresh design. **Remaining:** paper
write-up (figures/tables are all generated) and any final polish you direct.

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
- **NON-STATIONARY INPUT — TerraClimate SWE in B5.** `tc_swe_mm` in band 5 drifts
  **+342 mm** (test 2019–2024 vs train 2001–2018; +339 in Oct–Mar), because
  TerraClimate's bucket model keeps accumulating perennial high-altitude snow rather
  than tracking melt — an unphysical upward drift, not a climate signal. ERA5 SWE in
  B5 is stable (+6/+15 mm) and TC SWE in B4 actually *falls* (−34 mm), so the drift
  is specific to TC's B5 accumulation. Any B5 model leaning on `tc_swe` inherits a
  train→test distribution shift; its importance is quantified in the Phase 8 SHAP
  step (B5 share of `tc_swe`).
- **One FAILED snow_2010 task (1 s) is expected** — it was a duplicate launched
  with the 2007–2024 batch over the already-existing `snow_2010` asset; it failed
  instantly at validation (no compute). The real snow_2010 asset is intact.
- **`data/raw/*.csv` are committed** (48 files, ~6.5 MB) so the raw snow/driver
  data lives in the repo; `.venv`, caches, `*.joblib` stay ignored.
- **matplotlib — RESOLVED.** The earlier Agg-DLL block was Smart App Control
  (CodeIntegrity `VerifiedAndReputableDesktop`), now off; the Pillow workaround
  was removed and the figure is matplotlib-rendered.
