"""Phase 2 — monthly snow-cover fraction (SCF) per zone from MODIS MOD10A1/MYD10A1.

Daily, per pixel:
  * Terra (MOD10A1) is valid where NDSI_Snow_Cover is unmasked AND
    NDSI_Snow_Cover_Basic_QA <= 2.
  * Where Terra is invalid, fill from Aqua (MYD10A1) the same day (Aqua exists from
    2002-07-04; before that Terra only — detected per month).
  * snow = valid AND NDSI_Snow_Cover >= cfg["ndsi_threshold"].
  * Invalid pixels stay masked (0 contribution), never counted as no-snow.

Monthly, per pixel: snow_days, valid_days, terra_days, aqua_fill_days; total_days =
calendar days in the month. These are stacked with the uib_zones image and reduced
with ONE grouped sum over the UIB on the MODIS grid (tileScale=4) to per-zone
pixel-day totals, exported as one table per year.

Columns: zone_id, year, month, snow_px_days, valid_px_days, total_px_days,
scf (= snow/valid), valid_frac (= valid/total), n_terra_days, n_aqua_fill_days,
aqua_available.

Usage (from repo root, .venv active):
    python gee/02_extract_snow.py --years 2010            # launch export(s) to asset
    python gee/02_extract_snow.py --readback 2010         # read asset -> CSV + summary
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

_NDSI = "NDSI_Snow_Cover"
_QA = "NDSI_Snow_Cover_Basic_QA"
# Daily per-pixel bands (0/1 except fsc in [0,1]); summed to monthly pixel-days.
_DAILY_BANDS = ["snow", "valid", "terra", "aqua_fill", "fsc", "snow_terra"]


def _collections(cfg: dict[str, Any]) -> tuple[ee.ImageCollection, ee.ImageCollection]:
    terra = ee.ImageCollection(cfg["datasets"]["modis_snow"]).select([_NDSI, _QA])
    aqua = ee.ImageCollection(cfg["datasets"]["modis_snow_aqua"]).select([_NDSI, _QA])
    return terra, aqua


def _masked_day() -> ee.Image:
    """A fully-masked NDSI/QA image, used when a day has no tiles for a sensor."""
    return ee.Image.constant([0, 255]).rename([_NDSI, _QA]).updateMask(ee.Image.constant(0))


def _day_mosaic(col: ee.ImageCollection, day: ee.Date) -> ee.Image:
    """Mosaic a sensor's tiles for one day; fully-masked image if none that day."""
    cd = col.filterDate(day, day.advance(1, "day"))
    return ee.Image(ee.Algorithms.If(cd.size().gt(0), cd.mosaic(), _masked_day()))


def _daily_image(cfg: dict[str, Any], terra: ee.ImageCollection, aqua: ee.ImageCollection,
                 day: ee.Date, threshold: float) -> ee.Image:
    """Daily image with bands _DAILY_BANDS; Terra filled by Aqua where Terra invalid.

    fsc = fractional snow cover = clamp(-0.01 + 1.45*NDSI/100, 0, 1) on the NDSI of
    whichever sensor supplied the valid pixel (Terra preferred); 0 where invalid.
    snow_terra / terra are Terra-only (before Aqua fill).
    """
    t = _day_mosaic(terra, day)
    a = _day_mosaic(aqua, day)
    t_ndsi, t_qa = t.select(_NDSI), t.select(_QA)
    a_ndsi, a_qa = a.select(_NDSI), a.select(_QA)

    t_valid = t_ndsi.mask().And(t_qa.unmask(255).lte(2))
    a_valid = a_ndsi.mask().And(a_qa.unmask(255).lte(2))
    t_snow = t_valid.And(t_ndsi.unmask(0).gte(threshold))
    a_snow = a_valid.And(a_ndsi.unmask(0).gte(threshold))

    valid = t_valid.Or(a_valid)
    aqua_fill = t_valid.Not().And(a_valid)
    snow = t_snow.Or(t_valid.Not().And(a_snow))

    ndsi_used = t_ndsi.unmask(0).where(aqua_fill, a_ndsi.unmask(0))
    fsc = ndsi_used.multiply(1.45 / 100.0).add(-0.01).clamp(0, 1).multiply(valid)

    return ee.Image.cat([snow, valid, t_valid, aqua_fill, fsc, t_snow]).rename(_DAILY_BANDS).toFloat()


def month_fc(cfg: dict[str, Any], zone: ee.Image, uib: ee.Geometry, proj: ee.Projection,
             year: int, month: int) -> ee.FeatureCollection:
    """Per-zone pixel-day totals for one month as an ee.FeatureCollection."""
    terra, aqua = _collections(cfg)
    threshold = float(cfg["ndsi_threshold"])
    mstart = ee.Date.fromYMD(year, month, 1)
    mend = mstart.advance(1, "month")
    n_days = mend.difference(mstart, "day")
    terra_month = terra.filterBounds(uib).filterDate(mstart, mend)
    aqua_month = aqua.filterBounds(uib).filterDate(mstart, mend)
    n_terra_images = terra_month.size()
    n_aqua_images = aqua_month.size()
    aqua_available = n_aqua_images.gt(0)

    # Placeholder geometry: this is a non-spatial attribute table (keyed by
    # zone_id/year/month), but Export.table.toAsset rejects null-geometry features.
    placeholder = ee.Geometry.Point(cfg["tarbela_point"])

    offsets = ee.List.sequence(0, n_days.subtract(1))
    daily = ee.ImageCollection(
        offsets.map(lambda o: _daily_image(cfg, terra, aqua, mstart.advance(o, "day"), threshold))
    )
    monthly = daily.sum()  # per-pixel day counts for each of _DAILY_BANDS
    total = ee.Image.constant(n_days).toFloat().rename("total")
    covered = monthly.select("valid").gte(3).toFloat().rename("covered")  # per-pixel 0/1

    # Value bands (order fixed), zone_id last. ONE grouped sum over the MODIS grid.
    stack = monthly.addBands(total).addBands(covered).addBands(zone.rename("zone_id"))
    n_val = len(_DAILY_BANDS) + 2  # + total + covered
    grouped = ee.List(
        stack.reduceRegion(
            reducer=ee.Reducer.sum().repeat(n_val).group(groupField=n_val, groupName="zone_id"),
            geometry=uib, crs=proj, scale=proj.nominalScale(),
            tileScale=4, maxPixels=int(1e13),
        ).get("groups")
    )

    def to_feature(g: ee.ComputedObject) -> ee.Feature:
        g = ee.Dictionary(g)
        s = ee.List(g.get("sum"))
        snow = ee.Number(s.get(0))
        valid = ee.Number(s.get(1))
        terra_d = ee.Number(s.get(2))       # Terra-valid pixel-days (= valid_terra)
        aqua_d = ee.Number(s.get(3))         # Aqua-fill pixel-days
        fsc_d = ee.Number(s.get(4))          # FSC pixel-days (valid only)
        snow_terra_d = ee.Number(s.get(5))   # Terra-only snow pixel-days
        total_d = ee.Number(s.get(6))
        covered_d = ee.Number(s.get(7))
        n_pixels = total_d.divide(n_days)
        scf = ee.Algorithms.If(valid.gt(0), snow.divide(valid), None)
        fsc = ee.Algorithms.If(valid.gt(0), fsc_d.divide(valid), None)
        scf_terra = ee.Algorithms.If(terra_d.gt(0), snow_terra_d.divide(terra_d), None)
        return ee.Feature(placeholder, {
            "zone_id": g.get("zone_id"),
            "year": year, "month": month,
            "snow_px_days": snow, "valid_px_days": valid, "total_px_days": total_d,
            "scf": scf, "valid_frac": valid.divide(total_d),
            "n_terra_days": terra_d, "n_aqua_fill_days": aqua_d,
            "aqua_available": aqua_available,
            "covered_px": covered_d, "cov_frac": covered_d.divide(n_pixels),
            "fsc_px_days": fsc_d, "fsc": fsc,
            "snow_terra_px_days": snow_terra_d, "valid_terra_px_days": terra_d,
            "scf_terra": scf_terra,
            "n_terra_images": n_terra_images, "n_aqua_images": n_aqua_images,
        })

    return ee.FeatureCollection(grouped.map(to_feature))


def year_fc(cfg: dict[str, Any], zone: ee.Image, uib: ee.Geometry, proj: ee.Projection,
            year: int) -> ee.FeatureCollection:
    """All 12 months stacked into one FeatureCollection for a year."""
    months = ee.List.sequence(1, 12)
    return ee.FeatureCollection(
        months.map(lambda m: month_fc(cfg, zone, uib, proj, year, ee.Number(m).toInt()))
    ).flatten()


def _snow_asset(cfg: dict[str, Any], year: int) -> str:
    return f"{cfg['assets']['folder']}/snow_{year}"


def _zone_and_uib(cfg: dict[str, Any]) -> tuple[ee.Image, ee.Geometry, ee.Projection]:
    zone = ee.Image(cfg["assets"]["zones"]).select("zone_id")
    uib = ee.FeatureCollection(cfg["assets"]["subbasins"]).geometry()
    return zone, uib, zone.projection()


# --------------------------------------------------------------------------- #
# Read-back + summary
# --------------------------------------------------------------------------- #
_COLUMNS = ["zone_id", "year", "month",
            "snow_px_days", "valid_px_days", "total_px_days", "scf", "valid_frac",
            "n_terra_days", "n_aqua_fill_days", "aqua_available",
            "covered_px", "cov_frac", "fsc_px_days", "fsc",
            "snow_terra_px_days", "valid_terra_px_days", "scf_terra",
            "n_terra_images", "n_aqua_images"]


def readback(cfg: dict[str, Any], year: int) -> None:
    """Read the exported asset, save data/raw/snow_<year>.csv, print a summary."""
    aid = _snow_asset(cfg, year)
    info = ee.FeatureCollection(aid).getInfo()
    rows = [f["properties"] for f in info["features"]]
    rows.sort(key=lambda r: (r["month"], r["zone_id"]))

    out = _REPO_ROOT / "data" / "raw" / f"snow_{year}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c) for c in _COLUMNS})
    print(f"saved {out}  ({len(rows)} rows)")

    # SCF by elevation band (zone_id % 10) per month, pixel-day weighted.
    bands = sorted({r["zone_id"] % 10 for r in rows})
    print("\nSCF by band per month (pixel-day weighted; blank = no valid obs):")
    print("  month " + " ".join(f"   B{b}" for b in bands) + "   valid_frac")
    for m in range(1, 13):
        mr = [r for r in rows if r["month"] == m]
        if not mr:
            continue
        cells = []
        for b in bands:
            br = [r for r in mr if r["zone_id"] % 10 == b]
            snow = sum(r["snow_px_days"] for r in br)
            valid = sum(r["valid_px_days"] for r in br)
            cells.append(f"{snow / valid:5.2f}" if valid else "    .")
        tot_valid = sum(r["valid_px_days"] for r in mr)
        tot_total = sum(r["total_px_days"] for r in mr)
        vf = tot_valid / tot_total if tot_total else 0.0
        print(f"  {m:>5} " + " ".join(cells) + f"   {vf:6.3f}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def _parse_years(s: str) -> list[int]:
    return [int(x) for x in s.replace(",", " ").split()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 — monthly SCF per zone.")
    parser.add_argument("--years", type=_parse_years,
                        help="years to extract & export, e.g. '2010' or '2003,2004'")
    parser.add_argument("--readback", type=_parse_years,
                        help="years whose exported asset to read into data/raw + summary")
    args = parser.parse_args()
    if not args.years and not args.readback:
        parser.error("pass --years (to export) and/or --readback (to read results)")

    cfg = load_config()
    init_ee(cfg)
    zone, uib, proj = _zone_and_uib(cfg)

    for year in args.years or []:
        fc = year_fc(cfg, zone, uib, proj, year)
        aid = _snow_asset(cfg, year)
        task = ee.batch.Export.table.toAsset(
            collection=fc, description=f"snow_{year}", assetId=aid)
        task.start()
        print(f"launched snow_{year} -> {aid}  (task {task.id})")

    for year in args.readback or []:
        readback(cfg, year)


if __name__ == "__main__":
    main()
