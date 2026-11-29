# UIB snow-cover forecasting — project rules

## Goal
Forecast monthly snow-cover fraction (SCF) per zone (sub-basin x elevation band)
1-3 months ahead in the Upper Indus Basin, 2001-2024. Compare Ridge, RF, XGBoost,
SVR (+ optional LSTM) against persistence and climatology baselines.

## Environment
- Windows, PowerShell terminal, Python 3.12 in .venv (activate: .\.venv\Scripts\Activate.ps1)
- GEE Cloud project id: uib-snow-forecast (noncommercial, Community tier, 150 EECU-hour limit)
- Already authenticated with `earthengine authenticate`.

## Hard rules (never break)
- No leakage: features for origin month t use only data up to and including t.
- Climatology, scalers and encoders are fit on training years only, inside each fold.
- Test set = 2019-2024. Do not use it for tuning, feature selection or early stopping.
- Imputed SCF (scf_imputed == 1) is never a training TARGET and never evaluated;
  it MAY appear as a lagged INPUT feature, with its imputed flag as a feature.
- Band-5 (>6000 m) targets in Dec-Feb are excluded as targets and from metrics
  (winter under-sampling); still usable as inputs. See config target_exclusions.
- Setup F (forecast) vs setup D (diagnostic, sees target-month climate) are separate;
  only setup D powers the scenario twin.
- All paths/dates/thresholds come from config.yaml, never hard-coded.
- Set random_state=42 everywhere.
- GEE compute is limited: always test on 1 month or 1 year before any full-period run,
  and never re-run a full export unless I ask.

## Conventions
- pandas, scikit-learn Pipelines, type hints, docstrings.
- GEE: Python API only, ee.Initialize(project=cfg["gee_project"]); exports via
  Export.table.toDrive for anything over 100 images; scale=500, tileScale=4.
- Figures: matplotlib, 300 dpi PNG to reports/figures, IEEE column width 3.5 in.
- Run `pytest -q` after changing src/; tests/test_no_leakage.py must pass.

## Before coding
For any task touching more than one file, propose a short plan first and wait.
Follow the phases in PLAN.md in order; after each phase update PROGRESS.md.