# Forecasting Snow Cover in the Upper Indus Basin (GEE + ML)

Data Science course project. Forecast monthly snow-cover fraction (SCF) per zone
(sub-basin × elevation band) 1–3 months ahead in the Upper Indus Basin,
2001–2024. Ridge / RF / XGBoost / SVR (+ optional LSTM) are compared against
persistence and climatology baselines.

## Repository layout

```
gee/              Earth Engine helpers (config + init)
data/raw/         Raw exports (git-ignored content; .gitkeep tracked)
data/interim/     Intermediate processing artefacts
data/processed/   Model-ready tables
src/              Analysis & modelling code
notebooks/        Exploratory notebooks
app/              Scenario-twin / demo app
tests/            Pytest suite (test_no_leakage.py must pass)
reports/figures/  300 dpi PNG figures (IEEE column width 3.5 in)
reports/tables/   Result tables
config.yaml       All paths, dates and thresholds
```

## Setup (Windows / PowerShell)

1. **Clone and enter the repo**

   ```powershell
   cd "path\to\uib-snow-forecast"
   ```

2. **Create and activate the virtual environment** (Python 3.12)

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   > If activation is blocked, allow scripts for the current user:
   > `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

3. **Install dependencies**

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Authenticate Earth Engine** (one-time; opens a browser)

   ```powershell
   earthengine authenticate
   ```

   The GEE Cloud project id is `uib-snow-forecast` (set in `config.yaml`).

5. **Verify the setup**

   ```powershell
   pytest -q
   ```

## Usage

```python
from gee.ee_utils import load_config, init_ee

cfg = load_config()      # reads config.yaml at the repo root
init_ee(cfg)             # ee.Initialize(project=cfg["gee_project"])
```

## Scenario twin + app (Phase 9)

A **descriptive** warming-sensitivity twin (Setup-D XGBoost, h=1) — **not a climate
projection**. It shifts only the *target-month* TerraClimate + ERA5 temperatures by
ΔT, recomputes every temperature-derived feature, and reads the change in predicted
snow-cover fraction, holding snowpack / SWE / precip / origin-month inputs at their
observed values. The twin is refit on all 2001–2024 with fixed hyperparameters (the
reported twin *skill*, test RMSE 0.085, is from the 2001–2018 model).

```powershell
# 1. Build the scenario twin, tables and figures (writes models/D_xgb_h1_scenario.joblib,
#    reports/tables/scenario_*.csv, reports/figures/scenario_*.png). Needs the zone
#    polygons (data/interim/zones.geojson from gee/vectorise_zones.py).
python src/scenario.py

# 2. Launch the interactive explorer (sub-basin / year / target month / ΔT slider)
streamlit run app/streamlit_app.py
```

The app loads the saved model with `joblib` and does **no training**. It flags
extrapolation (target-month T + ΔT beyond the 2001–2024 observed range) and always
shows the "not a climate projection" banner.

## Project rules

See [CLAUDE.md](CLAUDE.md) for the hard rules (no leakage, train-only fitting,
2019–2024 held-out test set, GEE compute limits, `random_state=42`, etc.).
