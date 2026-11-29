"""Phase 3 — monthly climate/terrain drivers per zone, on the uib_zones grid.

Monthly zone MEANS (one grouped-mean reducer on the MODIS grid, tileScale=4) for:
  * TerraClimate  : tmmx, tmmn (x0.1 -> degC), pr (mm), swe (mm)
  * CHIRPS        : monthly sum of daily precipitation (mm)
  * ERA5-Land MONTHLY_AGGR: temperature_2m (->degC), snowfall_sum (->mm),
    snow_depth_water_equivalent (->mm), total_precipitation_sum (->mm)
Plus STATIC per-zone terrain from SRTM (computed once): mean/std elevation,
mean slope, northness (cos aspect), eastness (sin aspect) — attached to every row.

Exports one table per year to .../uib/drivers_<YEAR>.

Usage (from repo root, .venv active):
    python gee/03_extract_drivers.py --years 2010      # launch export(s)
    python gee/03_extract_drivers.py --readback 2010   # asset -> data/raw/drivers_<Y>.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

import ee  # noqa: E402

from gee.ee_utils import init_ee, load_config  # noqa: E402

# Time-varying driver bands, in the fixed order used by the grouped reducer.
_DRIVER_BANDS = [
    "tmmx_c", "tmmn_c", "tc_pr_mm", "tc_swe_mm",
    "chirps_pr_mm",
    "era5_t2m_c", "era5_snowfall_mm", "era5_swe_mm", "era5_tp_mm",
]
_TERRAIN_KEYS = ["elev_mean", "elev_std", "slope_mean", "northness", "eastness"]


def _zone_and_uib(cfg: dict[str, Any]) -> tuple[ee.Image, ee.Geometry, ee.Projection]:
    zone = ee.Image(cfg["assets"]["zones"]).select("zone_id")
    uib = ee.FeatureCollection(cfg["assets"]["subbasins"]).geometry()
    return zone, uib, zone.projection()


# --------------------------------------------------------------------------- #
# Static terrain (computed once, attached to every monthly row)
# --------------------------------------------------------------------------- #
def terrain_image(cfg: dict[str, Any], proj: ee.Projection) -> ee.Image:
    """SRTM-derived terrain on the MODIS grid: elev, slope, northness, eastness."""
    srtm = ee.Image(cfg["datasets"]["srtm"]).select("elevation")
    elev = srtm.reduceResolution(ee.Reducer.mean(), maxPixels=1024).reproject(proj).rename("elev")
    slope = ee.Terrain.slope(srtm).rename("slope")
    aspect_rad = ee.Terrain.aspect(srtm).multiply(3.141592653589793 / 180.0)
    northness = aspect_rad.cos().rename("northness")
    eastness = aspect_rad.sin().rename("eastness")
    return elev.addBands([slope, northness, eastness])


def terrain_dict(cfg: dict[str, Any], zone: ee.Image, uib: ee.Geometry,
                 proj: ee.Projection) -> ee.Dictionary:
    """Per-zone static terrain as a server-side ee.Dictionary keyed by zone_id string.

    One getInfo at launch (static data) -> rebuilt as an ee.Dictionary so the
    per-year export stays server-side.
    """
    terr = terrain_image(cfg, proj)
    stack = terr.addBands(zone.rename("zone_id"))
    # Mean of [elev, slope, northness, eastness] + stdDev of all; group by zone_id (band 4).
    reducer = ee.Reducer.mean().combine(ee.Reducer.stdDev(), sharedInputs=True)
    res = stack.reduceRegion(
        reducer=reducer.repeat(4).group(groupField=4, groupName="zone_id"),
        geometry=uib, crs=proj, scale=proj.nominalScale(), tileScale=4, maxPixels=int(1e13),
    ).get("groups").getInfo()

    out: dict[str, dict[str, float]] = {}
    for g in res:
        means = g["mean"]   # [elev, slope, northness, eastness]
        stds = g["stdDev"]
        out[str(int(g["zone_id"]))] = {
            "elev_mean": means[0], "elev_std": stds[0],
            "slope_mean": means[1], "northness": means[2], "eastness": means[3],
        }
    return ee.Dictionary(out)


# --------------------------------------------------------------------------- #
# Monthly drivers
# --------------------------------------------------------------------------- #
def _driver_image(cfg: dict[str, Any], mstart: ee.Date, mend: ee.Date) -> ee.Image:
    """Stack of the time-varying driver bands for one month (units normalised)."""
    tc = ee.ImageCollection(cfg["datasets"]["terraclimate"]).filterDate(mstart, mend).first()
    tmmx = tc.select("tmmx").multiply(0.1).rename("tmmx_c")
    tmmn = tc.select("tmmn").multiply(0.1).rename("tmmn_c")
    tc_pr = tc.select("pr").rename("tc_pr_mm")
    tc_swe = tc.select("swe").rename("tc_swe_mm")

    chirps = (ee.ImageCollection(cfg["datasets"]["chirps"]).filterDate(mstart, mend)
              .select("precipitation").sum().rename("chirps_pr_mm"))

    era5 = ee.ImageCollection(cfg["datasets"]["era5_land_monthly"]).filterDate(mstart, mend).first()
    era5_t = era5.select("temperature_2m").subtract(273.15).rename("era5_t2m_c")
    era5_sf = era5.select("snowfall_sum").multiply(1000).rename("era5_snowfall_mm")
    era5_swe = era5.select("snow_depth_water_equivalent").multiply(1000).rename("era5_swe_mm")
    era5_tp = era5.select("total_precipitation_sum").multiply(1000).rename("era5_tp_mm")

    return ee.Image.cat([tmmx, tmmn, tc_pr, tc_swe, chirps,
                         era5_t, era5_sf, era5_swe, era5_tp]).rename(_DRIVER_BANDS)


def month_fc(cfg: dict[str, Any], zone: ee.Image, uib: ee.Geometry, proj: ee.Projection,
             terr: ee.Dictionary, year: int, month: int) -> ee.FeatureCollection:
    """Per-zone monthly driver means + static terrain for one month."""
    mstart = ee.Date.fromYMD(year, month, 1)
    mend = mstart.advance(1, "month")
    placeholder = ee.Geometry.Point(cfg["tarbela_point"])

    drivers = _driver_image(cfg, mstart, mend)
    n = len(_DRIVER_BANDS)
    stack = drivers.addBands(zone.rename("zone_id"))
    grouped = ee.List(
        stack.reduceRegion(
            reducer=ee.Reducer.mean().repeat(n).group(groupField=n, groupName="zone_id"),
            geometry=uib, crs=proj, scale=proj.nominalScale(), tileScale=4, maxPixels=int(1e13),
        ).get("groups")
    )

    def to_feature(g: ee.ComputedObject) -> ee.Feature:
        g = ee.Dictionary(g)
        means = ee.List(g.get("mean"))
        zid = ee.Number(g.get("zone_id")).toInt()
        props = ee.Dictionary({"zone_id": zid, "year": year, "month": month})
        for i, name in enumerate(_DRIVER_BANDS):
            props = props.set(name, means.get(i))
        t = ee.Dictionary(terr.get(zid.format("%d")))
        for k in _TERRAIN_KEYS:
            props = props.set(k, t.get(k))
        return ee.Feature(placeholder, props)

    return ee.FeatureCollection(grouped.map(to_feature))


def year_fc(cfg: dict[str, Any], zone: ee.Image, uib: ee.Geometry, proj: ee.Projection,
            terr: ee.Dictionary, year: int) -> ee.FeatureCollection:
    months = ee.List.sequence(1, 12)
    return ee.FeatureCollection(
        months.map(lambda m: month_fc(cfg, zone, uib, proj, terr, year, ee.Number(m).toInt()))
    ).flatten()


def _drivers_asset(cfg: dict[str, Any], year: int) -> str:
    return f"{cfg['assets']['folder']}/drivers_{year}"


# --------------------------------------------------------------------------- #
# Read-back
# --------------------------------------------------------------------------- #
_COLUMNS = ["zone_id", "year", "month"] + _DRIVER_BANDS + _TERRAIN_KEYS


def readback(cfg: dict[str, Any], year: int) -> None:
    aid = _drivers_asset(cfg, year)
    info = ee.FeatureCollection(aid).getInfo()
    rows = [f["properties"] for f in info["features"]]
    rows.sort(key=lambda r: (r["month"], r["zone_id"]))
    out = _REPO_ROOT / "data" / "raw" / f"drivers_{year}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c) for c in _COLUMNS})
    print(f"saved {out}  ({len(rows)} rows)")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def _parse_years(s: str) -> list[int]:
    return [int(x) for x in s.replace(",", " ").split()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 — monthly drivers per zone.")
    parser.add_argument("--years", type=_parse_years, help="years to extract & export")
    parser.add_argument("--readback", type=_parse_years, help="years to read into data/raw")
    args = parser.parse_args()
    if not args.years and not args.readback:
        parser.error("pass --years (to export) and/or --readback (to read results)")

    cfg = load_config()
    init_ee(cfg)
    zone, uib, proj = _zone_and_uib(cfg)

    if args.years:
        terr = terrain_dict(cfg, zone, uib, proj)  # one getInfo, reused for all years
        for year in args.years:
            fc = year_fc(cfg, zone, uib, proj, terr, year)
            aid = _drivers_asset(cfg, year)
            task = ee.batch.Export.table.toAsset(
                collection=fc, description=f"drivers_{year}", assetId=aid)
            task.start()
            print(f"launched drivers_{year} -> {aid}  (task {task.id})")

    for year in args.readback or []:
        readback(cfg, year)


if __name__ == "__main__":
    main()
