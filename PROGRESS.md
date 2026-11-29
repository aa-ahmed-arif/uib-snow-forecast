# PROGRESS

_Last updated: 2026-11-29_

## 1. Phase just finished
**Phase 1 — Zones** (sub-basin × elevation band on the MODIS grid). UIB
delineated upstream of Tarbela, sub-basins merged, zone image rasterised on the
MOD10A1 grid, diagnostics + figure + local artefacts produced. **No MODIS snow /
time-series data** (that is Phase 2). Asset exports are built but **not yet
launched** (gated behind `--start-exports`).

## 2. Files created / changed
- **gee/01_build_zones.py** — Phase 1 script. Modes: `--scan-levels` (level
  comparison), default build (diagnostics + saves, no exports), `--start-exports`.
  Figure renders with **matplotlib** (Agg, 300 dpi, 3.5 in).
- **scripts/check_dlls.py** — isolated-subprocess smoke test of the scientific
  stack (numpy/pandas/pyarrow/sklearn/xgboost/shap/optuna/matplotlib/seaborn/
  plotly/streamlit/pymannkendall/geemap).
- **gee/zone_checks.py** — read-only Phase-1 sanity checks (point-in-polygon +
  per-basin elevation/band composition). Writes two tables below.
- **reports/tables/point_in_polygon_check.csv** — 13 towns vs. sub-basins.
- **reports/tables/subbasin_elevation_bands.csv** — per-basin min/mean/max
  elevation and % area in each band B1–B5.
- **config.yaml** — added `min_subbasin_area_km2` (now **7500**),
  `subbasin_count_target [8,12]`, `subbasin_count_max 14`, `exclude_zones`
  (`[25,32,55,105,115]`), a `datasets:` block (hybas pattern, MOD10A1, SRTM) and
  an `assets:` block (export ids).
- **data/interim/uib_subbasins.geojson** — 11 merged sub-basins with
  `basin_index`, `hybas_ids`, `root_hybas_id`, `area_km2`.
- **reports/tables/zone_table.csv** — 42 zones: `zone_id, basin_index,
  band_index, n_pixels, area_km2, below_min`.
- **reports/figures/uib_zones_map.png** — sub-basin outlines over elevation
  bands, 300 dpi, 3.5 in wide.

## 3. Checks passed / failed
- **Level scan (gate, rule #3)** — levels 5/6/7 compared; see §5. Default merge
  (1500 km²) gave **25** sub-basins at level 6, over the cap of 14 → stopped and
  asked rather than deciding silently.
- **Build (level 6, 7500 km² merge)** — **11 sub-basins**, UIB area
  **208,286 km²**. Ran clean end to end.
- **Zone diagnostics** — 42 zones. **5 zones below `min_zone_pixels` (200):**
  `25, 32, 55, 105, 115` (all are tiny band-5 / sliver cells).
- **Environment check** (`scripts/check_dlls.py`) — **13/13 OK**, matplotlib
  included. Smart App Control was the cause of the earlier DLL block and is now
  off; figure re-rendered with matplotlib.
- `pytest -q` → **2 passed, 0 failed**.
- **Exports FAILED** (tasks `W3OXWNH6WYMTT4CXYBIVPDZI`, `EATA3A4BAR2MDOMPRD3MEXQV`):
  `Asset 'projects/uib-snow-forecast/assets' does not exist`. The Cloud project's
  asset root was never created (fresh project). Fix proposed, **awaiting OK**
  before relaunch (see §5).
- **Point-in-polygon** — **12/13 as expected**. 6/6 OUTSIDE-expected towns and
  6/7 INSIDE-expected towns correct (Gilgit→1, Hunza→1, Skardu→7, Kargil→2,
  Leh→6, Padum→5, Besham→7). **1 flag:** Pangong Tso (78.75, 33.85), expected
  OUTSIDE, falls in **basin 3** — see §5.
- **Elevation / band composition** per basin computed (table saved). Confirms the
  map's "solid band-1 west of basin 7" is **real, not a rendering bug** (see §5).

## 4. Next phase
**Phase 2 — Snow extraction** (MODIS Terra + Aqua monthly SCF per zone).
**Blocked:** the two Phase-1 assets must export successfully first, which needs
the asset-root fix in §5 (awaiting OK). Rules still apply: test on 1 month /
1 year before any full run.

## 5. Errors / decisions to know
- **Sub-basin level/threshold decision (rule #3).** Level scan after 1500 km²
  merge: **L5 → 3**, **L6 → 25**, **L7 → 48**. None hit the 8–12 target at the
  default threshold, so I surfaced it. A threshold sweep gave the in-range
  options; **you chose Level 6 + 7500 km² merge → 11 sub-basins**, now locked in
  `config.yaml`.
- **matplotlib — RESOLVED.** The earlier Agg-DLL block was **Smart App Control**
  (CodeIntegrity policy `VerifiedAndReputableDesktop`); it has been turned off.
  `scripts/check_dlls.py` confirms the full stack loads (13/13), and the Phase-1
  figure is now matplotlib-rendered per the CLAUDE.md convention. The Pillow
  workaround has been removed.
- **5 small zones — DECISION.** `25, 32, 55, 105, 115` are **kept** in the zone
  image and in Phase 2 SCF extraction, but recorded in `config.yaml`
  (`exclude_zones`) as **excluded from modelling**.
- **Export failure — fix pending OK.** Asset exports failed because
  `projects/uib-snow-forecast/assets` does not exist (fresh Cloud project, asset
  store never initialised). Proposed: (1) create folder
  `projects/uib-snow-forecast/assets/uib` via `ee.data.createAsset`, (2) repoint
  `config.yaml` assets to `…/assets/uib/uib_subbasins` and `…/assets/uib/uib_zones`,
  (3) relaunch. **Not yet executed — awaiting the go-ahead.**
- **Pangong Tso inside the UIB (decision needed).** The endorheic Pangong Tso
  lake point classifies into basin 3. Cause: HydroBASINS level 6 routes that
  sub-basin toward the Indus (no special-casing of the closed lake), so the
  upstream `NEXT_DOWN` traversal legitimately collected it. Hydrologically its
  water does not reach Tarbela. **Options:** keep as-is (follow HydroBASINS), or
  exclude the endorheic Pangong catchment from the UIB. Awaiting your call.
- **Basin 7 "solid band-1 west" — real, not rendering.** Basin 7 spans
  min 429 m → max 8405 m; band split 21/22/36/20/1 % (B1–B5). Its western lobe is
  the low Indus valley toward Besham/Tarbela (genuinely < 3000 m), but only ~21 %
  of the basin is band 1. Basin 8 (Tarbela outlet) is 99 % band 1, as expected.
- **Thumbnail fix.** `getThumbURL` 400'd when the display image carried a
  `.reproject(MODIS)`; the figure background now uses native SRTM (the *zone
  image* that gets exported is still on the exact MOD10A1 grid).
- **Nothing committed** — working tree only.