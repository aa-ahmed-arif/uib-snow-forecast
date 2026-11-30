# How to run

Setup, then the full pipeline in order with the real CLI flags. Commands are
PowerShell (Windows, Python 3.12). Steps marked **[GEE]** need Earth Engine auth and
consume compute; steps marked **[models/]** need the downloaded model bundles (see
`README.md` → *Models and data*). Approximate times are for a laptop.

## Setup

```powershell
cd "path\to\uib-snow-forecast"
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
pip install -r requirements.txt
earthengine authenticate               # one-time; only needed for the [GEE] steps
pytest -q
```

`requirements.txt` lists only the packages the code imports, pinned to the versions
used in development. The GEE Cloud project id is `uib-snow-forecast` (`config.yaml`).

## GEE test-first rule

GEE compute is limited (≈36 of the 150 EECU-hour noncommercial budget for the whole
project). **Always export one month or one year first, confirm it, then run the full
range. Do not re-run a full export once it exists.** The snow and driver extractors
split cleanly into an export pass (`--years`) and a read-back pass (`--readback`), so
you can launch a batch, wait for the Earth Engine tasks to finish, then read them in.

## Pipeline

| # | Command | Needs | ≈ time / cost |
|---|---|---|---|
| 1a | `python gee/01_build_zones.py` | [GEE] | builds sub-basins + bands, prints the zone table; minutes |
| 1b | `python gee/01_build_zones.py --start-exports` | [GEE] | launches the zone image + polygon exports (`--scan-levels` only prints a HydroBASINS level scan) |
| 2a | `python gee/02_extract_snow.py --years 2010` | [GEE] | **test one year first**; launches one export task |
| 2b | `python gee/02_extract_snow.py --readback 2010` | [GEE] | reads that year's finished asset into `data/raw` + prints a summary |
| 2c | `python gee/02_extract_snow.py --years "$((2001..2024) -join ',')"` then `--readback "$((2001..2024) -join ',')"` | [GEE] | full batch export (the PowerShell `-join` builds the comma-separated year list); ≈30 EECU-h total |
| 3 | `python gee/03_extract_drivers.py --years 2010` / `--readback 2010`, then `--years "$((2001..2024) -join ',')"` / `--readback "$((2001..2024) -join ',')"` | [GEE] | same `--years`/`--readback` syntax; ≈1.7 EECU-h total |
| 4 | `python src/preprocess.py --force` | interim exports | builds the panel + imputes; the 10% quality gate trips at **10.7%**, so `--force` is required (use `--report-only` to see the gate without writing) | 
| 5 | `jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb` | panel | EDA figures + `summary_stats.csv`, `trends.csv`; ~1 min |
| 6 | `python src/baselines.py` | panel | persistence / climatology / damped-anomaly baselines; <1 min |
| 7 | `python src/models.py --full` | panel | Optuna CV search; writes `models/*.joblib` + `best_params.csv`; ~20-40 min (`--timing` / `--trials N` for a quick probe) |
| 8 | `python src/cv_compare.py` | panel, best params | CV model-vs-baseline tables (refits the CV folds); a few min |
| 9 | `python src/final_eval.py` | [models/] | the single pre-registered 2019-2024 test; **run once** (it appends to `test_run_log.csv` and spends the test set); ~1-2 min |
| 10 | `python src/predictions.py` | [models/] | writes `data/processed/test_predictions.parquet`; ~1 min |
| 11 | `python src/bias_diagnostic.py` | predictions | bias table + figure; <1 min |
| 12 | `python src/loyo.py` | panel, best params | leave-one-year-out (refits per held-out year, fixed hyperparameters); a few min |
| 13 | `python src/explain.py` | [models/] | SHAP importances + beeswarms; ~1-2 min |
| 14 | `python src/trend_maps.py` | trends, zone polygons | zone Sen's-slope choropleth; <1 min |
| 15 | `python gee/pixel_trend_full.py` then `python src/render_pixel.py` | [GEE] then arrays | per-pixel Sen's slope (test with `gee/pixel_trend_costtest.py` first); ≈3.95 EECU-h, then <1 min |
| 16 | `python src/scenario.py` | panel, best params | fits the Setup-D warming-sensitivity twin + tables/figures |
| 17 | `python src/plausibility.py` | panel, twin | twin plausibility diagnostic (refits the unconstrained twin **in memory only**) |
| 18 | `python src/posthoc_metrics.py` | predictions | post-hoc anomaly R² / signed correlation |
| 19 | `python src/study_area_map.py` | fig01 raster | composites the elevation-band legend onto the study-area map |
| 20 | `python src/paper_kit.py` | tables + figures | assembles `reports/paper/` (renamed figures, LaTeX tables, `numbers.md`) |

## Reporting-only rebuilds (no refit, no GEE)

These re-read committed results / frozen predictions and never fit a model or call
Earth Engine — safe to run any time:

```powershell
python src/predictions.py          # all methods' frozen test predictions -> parquet (needs models/)
python src/bias_diagnostic.py
python src/plausibility.py
python src/posthoc_metrics.py
python src/test_figures.py          # test RMSE / skill / timeseries figures
python src/loyo_figure.py
python src/scenario_figures.py
python src/study_area_map.py
python src/render_pixel.py          # needs the git-ignored pixel-trend .npy arrays
python src/paper_kit.py
```

## Scenario-twin app

```powershell
python src/scenario.py                 # build the twin, tables, figures (needs models/)
streamlit run app/streamlit_app.py     # interactive warming-sensitivity explorer
```

The app loads the saved twin with `joblib` and does **no training**. It flags
extrapolation (target-month T + ΔT beyond the 2001-2024 range) and always shows the
"not a climate projection" banner.
