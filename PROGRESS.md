# PROGRESS

_Last updated: 2026-11-29_

## 1. Phase just finished
**Phase 1 — Zones — COMPLETE.** (sub-basin × elevation band on the MODIS grid).
UIB delineated upstream of Tarbela, 2 endorheic units dropped, sub-basins merged
and named, zone image rasterised on the MOD10A1 grid, diagnostics + figure +
local artefacts produced, and both assets exported & verified. **No MODIS snow /
time-series data** (that is Phase 2).

**Final zone numbers:** UIB **203,879 km²**, **11 sub-basins**. Areas (km²):
b1 27,369 · b2 10,495 · b3 11,721 · b4 14,268 · b5 14,874 · b6 30,266 ·
b7 61,187 (13 units) · b8 4,817 · b9 9,669 · b10 10,418 · b11 8,795.

**Sub-basin names:** 1 Hunza-Gilgit · 2 Suru-Dras (Kargil) · 3 Indus-Leh ·
4 Shyok-Nubra · 5 Zanskar · 6 Upper Indus (Ladakh-Tibet) · 7 Indus main stem
(Skardu-Kohistan) · 8 Tarbela outlet · 9 Tibetan headwaters N · 10 Tibetan
headwaters central · 11 Senge Zangbo source (Gar).

## 2. Files created / changed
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
- `pytest -q` → **2 passed, 0 failed**.
- **Exports — both COMPLETED & verified** (`ee.data.getAsset`):
  - `uib_zones` → IMAGE (task `6ITGAOETNCBZLYIUHTQKJ747`, **~1,503 EECU-s ≈
    0.42 EECU-h**).
  - `uib_subbasins` → TABLE, 11 features (task `3G2ARHV3LNU3YXRL2NTJXN2W`,
    **1.5 EECU-s**). First relaunch FAILED (`invalid type List<Long>` on
    `hybas_ids`); fixed to a comma-separated string and re-run.

## 4. Next phase
**Phase 2 — Snow extraction** (MODIS Terra + Aqua monthly SCF per zone).
Wait for `uib_subbasins` to reach COMPLETED (uib_zones already done), then Phase 2
reads `…/assets/uib/uib_subbasins` and `…/assets/uib/uib_zones`. Rules still
apply: test on 1 month / 1 year before any full run.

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
- **matplotlib — RESOLVED.** The earlier Agg-DLL block was Smart App Control
  (CodeIntegrity `VerifiedAndReputableDesktop`), now off; the Pillow workaround
  was removed and the figure is matplotlib-rendered.
