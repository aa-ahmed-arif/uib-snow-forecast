# PROGRESS

_Last updated: 2026-11-29_

## 1. Phase just finished
**Phase 0 — Repo scaffolding & configuration** (plus a round of pre–Phase-1
fixes). Set up the project skeleton, central config, Earth Engine helpers, a
smoke test, and the phase plan. No analysis, feature, or modelling code written
yet.

## 2. Files created / changed
- **Folders** (with `.gitkeep` in the ones meant to stay empty):
  `gee/`, `data/raw/`, `data/interim/`, `data/processed/`, `src/`, `notebooks/`,
  `app/`, `tests/`, `reports/figures/`, `reports/tables/`
- **config.yaml** — all paths/dates/thresholds: `gee_project`, study period
  2001-01..2024-12, `test_start` 2019-01, elevation band edges
  `[0,3000,4000,5000,6000,9000]`, `ndsi_threshold` 40, `min_valid_frac` 0.3,
  `min_zone_pixels` 200, `tarbela_point [72.70, 34.09]`, `hydrobasins_level` 6,
  `random_state` 42
- **gee/ee_utils.py** — `load_config()` and `init_ee(cfg)`
- **gee/__init__.py**, **src/__init__.py**, **tests/__init__.py** — package markers
- **tests/test_ee_utils.py** — config-loading + `init_ee` smoke test
- **README.md** — updated with Windows/PowerShell setup steps + repo layout
- **PLAN.md** — new; the full phase list (0–9), source of truth for phase order
- **CLAUDE.md** — added: "Follow the phases in PLAN.md in order; after each phase
  update PROGRESS.md."
- **requirements.txt** — re-encoded from UTF-16 to UTF-8 (contents unchanged)
- **.gitignore** — `data/raw/` kept via `.gitkeep` (`data/raw/*` +
  `!data/raw/.gitkeep`); added `.pytest_cache/`

## 3. Checks passed / failed
- `pytest -q` → **2 passed, 0 failed**
  - `test_load_config_has_expected_keys` — passed
  - `test_init_ee_calls_initialize_with_project` — passed (uses a stub `ee`)
- **Live Earth Engine check — PASSED.** Ran
  `load_config` → `init_ee` → `ee.Image('USGS/SRTMGL1_003').bandNames().getInfo()`,
  which returned `['elevation']`. Confirms real `ee.Initialize` + `.getInfo()`
  round-trip works with the authenticated `uib-snow-forecast` project.
- No linting/type-checking gate run this phase.

## 4. Next phase
**Phase 1 — Zones.** Build the UIB outline, sub-basins (HydroBASINS level 6),
elevation bands, and the zone image. **No snow data in this phase.**
Reminder from the project rules: test on **1 month / 1 year first**, never run a
full export without explicit approval.

## 5. Errors / decisions to know
- **requirements.txt was UTF-16, now UTF-8.** Contents unchanged; it already
  contains `pyyaml==6.0.4` (plus `earthengine-api`, `xgboost`, `scikit-learn`,
  etc.), so no packages needed adding.
- **Live EE connection now verified** (see §3) — the earlier "not yet tested
  live" caveat is resolved.
- **`.gitignore` changed** from `data/raw/` to `data/raw/*` + `!data/raw/.gitkeep`
  so the empty folder is tracked while raw exports remain ignored; also ignores
  `.pytest_cache/`.
- **Nothing is committed yet** — all changes are staged/working-tree only, left
  for your review.
