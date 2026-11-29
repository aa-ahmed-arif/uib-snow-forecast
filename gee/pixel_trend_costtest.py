"""Phase 8 (optional) — 1-YEAR COST TEST for a pixel-level SCF trend map.

Builds ONE year's Mar-Sep mean SCF at 1 km over the UIB (same Terra+Aqua daily
snow logic as Phase 2), exports it as a batch task, waits, and reads the task's
real EECU usage. Projects the full 2001-2024 per-pixel Sen's-slope job as
per_year_EECU x 24 (the sensSlope reduction adds minor overhead on top).

This does NOT run the full job. Reports the projection against the 25 EECU-h budget.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

import ee  # noqa: E402

import importlib.util as _ilu  # noqa: E402
from gee.ee_utils import init_ee, load_config  # noqa: E402

# load 02_extract_snow.py (numeric module name -> import by path)
_snow_path = _REPO / "gee" / "02_extract_snow.py"
_spec = _ilu.spec_from_file_location("snow02", _snow_path)
snow = _ilu.module_from_spec(_spec); _spec.loader.exec_module(snow)

TEST_YEAR = 2010        # full-coverage year (no MODIS outages)
SCALE = 1000


def season_scf(cfg, terra, aqua, year: int) -> ee.Image:
    """Per-pixel Mar-Sep mean SCF = snow-days / valid-days over Mar 1 - Sep 30."""
    thr = float(cfg["ndsi_threshold"])
    start = ee.Date.fromYMD(year, 3, 1)
    end = ee.Date.fromYMD(year, 10, 1)
    n = end.difference(start, "day")
    offs = ee.List.sequence(0, n.subtract(1))
    daily = ee.ImageCollection(offs.map(
        lambda o: snow._daily_image(cfg, terra, aqua, start.advance(o, "day"), thr)
        .select(["snow", "valid"])))
    s = daily.sum()
    return s.select("snow").divide(s.select("valid")).rename("scf").toFloat()


def main() -> None:
    cfg = load_config()
    init_ee(cfg)
    terra, aqua = snow._collections(cfg)
    zone, uib, proj = snow._zone_and_uib(cfg)

    img = season_scf(cfg, terra, aqua, TEST_YEAR).updateMask(zone.mask()).clip(uib)
    aid = f"{cfg['assets']['folder']}/pixel_scf_costtest_{TEST_YEAR}"
    task = ee.batch.Export.image.toAsset(
        image=img, description=f"pixel_scf_costtest_{TEST_YEAR}", assetId=aid,
        region=uib, scale=SCALE, crs=proj.crs().getInfo(), maxPixels=int(1e13))
    task.start()
    print(f"launched cost test (year {TEST_YEAR}, {SCALE} m) -> {aid} (task {task.id})",
          flush=True)

    # poll to completion
    deadline = time.time() + 20 * 60
    while time.time() < deadline:
        st = task.status()
        state = st.get("state")
        if state in ("COMPLETED", "FAILED", "CANCELLED"):
            break
        time.sleep(20)
    st = task.status()
    state = st.get("state")
    print(f"task state: {state}", flush=True)
    if state != "COMPLETED":
        print(f"  not completed: {st.get('error_message', st)}")
        return

    eecu_s = st.get("batch_eecu_usage_seconds")
    print(f"  EECU-seconds (1 year, Mar-Sep, 1 km): {eecu_s}")
    if eecu_s:
        per_h = eecu_s / 3600.0
        full = per_h * 24
        print(f"  per-year  : {per_h:.3f} EECU-h")
        print(f"  PROJECTED FULL JOB (x24 years, +sensSlope overhead): "
              f"~{full:.1f} EECU-h")
        print(f"  budget 25 EECU-h -> {'WITHIN' if full <= 25 else 'OVER'} budget")
    print(f"\nNOTE: the cost-test asset {aid} can be deleted; the full Sen's-slope "
          f"job was NOT run (awaiting approval).")


if __name__ == "__main__":
    main()
