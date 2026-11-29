# PROGRESS

_Last updated: 2026-11-29_

## 1. Current status
**Phase 1 — Zones — COMPLETE** (see §§2–5). UIB delineated upstream of Tarbela,
2 endorheic units dropped, sub-basins merged + named, zone image on the MOD10A1
grid, both assets exported & verified.

**Phase 2 — Snow extraction — IN PROGRESS.** Script + final schema done; 2010
validated. **Batch 1 (2001–2006) COMPLETED, read back** to `data/raw/snow_<Y>.csv`
(504 rows each). EECU-s: 2001 2,679 · 2002 3,803 · 2003 4,952 · 2004 4,754 ·
2005 4,680 · 2006 5,036 → **7.20 EECU-h** (2001–02 lower: Terra-only pre-Aqua).
**2007–2024 not launched.** MODIS outages found (see §5).

**Phase 3 — Drivers — SCRIPT READY, 2010 TESTED.** `gee/03_extract_drivers.py`
written; `drivers_2010` exported (task `2WNYRSWGAKHSPWHVOTAD3U47`, COMPLETED,
**240 EECU-s ≈ 0.07 EECU-h**, 71 s) and read back to `data/raw/drivers_2010.csv`
(504 rows × 17 cols). Terrain is constant per zone across months; ERA5 t2m shows
a clean seasonal cycle. Full period NOT run. **Caveat:** TerraClimate coverage
ends ~2022–23, so 2023–2024 will have missing TerraClimate months to handle.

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

## 4. Next step
**Finish Phase 2** — after you review the 2010 results, extract the remaining
years (2001–2024) with `--years …`. Note Aqua starts 2002-07-04, so 2001–mid-2002
is Terra-only (`aqua_available=0`, `n_aqua_fill_days=0`). Each year ≈ 1.3 EECU-h
of fresh compute (2010 final run: 4,583 EECU-s). Then Phase 3 (drivers).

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
- **MODIS outages 2001–2006 (image counts < days in month).**
  - **2001-06: Terra 15/30** (safe-mode outage, ~Jun 15–Jul 2 2001) + 2001-07 −2.
    Pre-Aqua, so NO fill → **valid_frac 0.25 < min_valid_frac 0.30** (normal June
    ≈ 0.66). **Most severe; flag/impute 2001-06 in Phase 4.**
  - **2002-03: Terra 23/31** (−8), also pre-Aqua → reduced valid_frac; 2002-04 −1.
  - **2003-12: Terra 24/31** (−7) but **Aqua full → fully filled**, valid_frac
    0.456 ≈ normal (0.477). Confirms the Terra+Aqua fill works.
  - Early-Aqua gaps: 2002-07 Aqua 26 (launch month), 2002-08 Aqua 24/31 (−7),
    2002-09 −1 — Terra full those months, so valid_frac unaffected.
  - 2004–2006: no gaps (every month = calendar days).
- **matplotlib — RESOLVED.** The earlier Agg-DLL block was Smart App Control
  (CodeIntegrity `VerifiedAndReputableDesktop`), now off; the Pillow workaround
  was removed and the figure is matplotlib-rendered.
