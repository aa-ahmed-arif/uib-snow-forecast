"""Phase 1 sanity checks (light, read-only, NO exports).

1. Point-in-polygon: classify known towns against the UIB sub-basins.
2. Per sub-basin elevation (min/mean/max on the MODIS-grid elevation that drives
   banding) and % of area in each elevation band B1-B5 (from the zone table).

Writes:
    reports/tables/point_in_polygon_check.csv
    reports/tables/subbasin_elevation_bands.csv

Run (from repo root, .venv active):
    python gee/zone_checks.py
"""

from __future__ import annotations

import csv
import importlib.util
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

import ee  # noqa: E402

from gee.ee_utils import init_ee, load_config  # noqa: E402


def _load_phase1():
    """Import the digit-prefixed Phase-1 module (not a normal import name)."""
    spec = importlib.util.spec_from_file_location(
        "build_zones", _REPO_ROOT / "gee" / "01_build_zones.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# (name, lon, lat, expected) — expected is "INSIDE" or "OUTSIDE".
TEST_POINTS: list[tuple[str, float, float, str]] = [
    ("Gilgit", 74.31, 35.92, "INSIDE"),
    ("Karimabad-Hunza", 74.66, 36.32, "INSIDE"),
    ("Skardu", 75.55, 35.30, "INSIDE"),
    ("Kargil", 76.13, 34.55, "INSIDE"),
    ("Leh", 77.58, 34.16, "INSIDE"),
    ("Padum-Zanskar", 76.88, 33.47, "INSIDE"),
    ("Besham", 72.88, 34.93, "INSIDE"),
    ("Muzaffarabad", 73.47, 34.37, "OUTSIDE"),
    ("Naran-Kaghan", 73.65, 34.91, "OUTSIDE"),
    ("Srinagar", 74.80, 34.08, "OUTSIDE"),
    ("Mingora-Swat", 72.36, 34.78, "OUTSIDE"),
    ("Chitral", 71.79, 35.85, "OUTSIDE"),
    ("Pangong Tso", 78.75, 33.85, "OUTSIDE"),
]


def point_in_polygon(subbasins: ee.FeatureCollection) -> list[dict[str, Any]]:
    """Classify each test point to a basin_index or OUTSIDE (one getInfo)."""
    feats = []
    for name, lon, lat, expected in TEST_POINTS:
        pt = ee.Geometry.Point([lon, lat])
        hit = subbasins.filterBounds(pt)
        idx = ee.Algorithms.If(hit.size().gt(0), hit.first().get("basin_index"), -1)
        feats.append(ee.Feature(None, {"name": name, "basin_index": idx}))
    res = ee.FeatureCollection(feats).reduceColumns(
        ee.Reducer.toList(2), ["name", "basin_index"]
    ).getInfo()["list"]
    got = {n: int(i) for n, i in res}

    rows: list[dict[str, Any]] = []
    for name, lon, lat, expected in TEST_POINTS:
        bi = got[name]
        result = "OUTSIDE" if bi < 0 else f"basin {bi}"
        is_inside = bi >= 0
        ok = (is_inside and expected == "INSIDE") or (not is_inside and expected == "OUTSIDE")
        rows.append({
            "name": name, "lon": lon, "lat": lat,
            "expected": expected, "basin_index": ("" if bi < 0 else bi),
            "result": result, "pass": ok,
        })
    return rows


def elevation_band_stats(
    cfg: dict[str, Any], subbasins: ee.FeatureCollection, bz, zone_table_path: Path
) -> list[dict[str, Any]]:
    """Per-basin min/mean/max elevation + % area per band (B1..B5)."""
    proj = bz.modis_projection(cfg)
    srtm = ee.Image(cfg["datasets"]["srtm"]).select("elevation")
    elev = srtm.reduceResolution(ee.Reducer.mean(), maxPixels=1024).reproject(proj)

    reducer = ee.Reducer.minMax().combine(ee.Reducer.mean(), sharedInputs=True)
    stats = elev.reduceRegions(
        collection=subbasins, reducer=reducer,
        scale=proj.nominalScale(), tileScale=4,
    ).getInfo()
    elev_by_basin = {
        int(f["properties"]["basin_index"]): f["properties"] for f in stats["features"]
    }

    # Band area % from the zone table (already on the MODIS grid).
    n_bands = len(cfg["elevation_band_edges"]) - 1
    area = defaultdict(lambda: defaultdict(float))  # basin -> band -> km2
    with zone_table_path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            b = int(r["basin_index"])
            band = int(r["band_index"])
            area[b][band] += float(r["area_km2"])

    rows: list[dict[str, Any]] = []
    for b in sorted(area):
        total = sum(area[b].values())
        p = elev_by_basin.get(b, {})
        row: dict[str, Any] = {
            "basin_index": b,
            "area_km2": round(total, 1),
            "elev_min": round(p.get("min", float("nan")), 1),
            "elev_mean": round(p.get("mean", float("nan")), 1),
            "elev_max": round(p.get("max", float("nan")), 1),
        }
        for band in range(1, n_bands + 1):
            row[f"pct_B{band}"] = round(100.0 * area[b].get(band, 0.0) / total, 1)
        rows.append(row)
    return rows


def _save_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    cfg = load_config()
    init_ee(cfg)
    bz = _load_phase1()
    subbasins, _ = bz.build_subbasins(cfg, cfg["hydrobasins_level"])

    # --- Check 2: point-in-polygon ---
    pip_rows = point_in_polygon(subbasins)
    pip_path = _REPO_ROOT / "reports" / "tables" / "point_in_polygon_check.csv"
    _save_csv(pip_rows, pip_path)
    print("Point-in-polygon check:")
    print(f"  {'point':<16} {'expected':>8} {'result':>9}  {'ok'}")
    for r in pip_rows:
        print(f"  {r['name']:<16} {r['expected']:>8} {r['result']:>9}  "
              f"{'PASS' if r['pass'] else 'FAIL'}")
    n_fail = sum(1 for r in pip_rows if not r["pass"])
    print(f"  -> {len(pip_rows) - n_fail}/{len(pip_rows)} as expected"
          + (f"  ({n_fail} FAIL)" if n_fail else ""))

    # --- Check 3: elevation + band composition ---
    zone_table_path = _REPO_ROOT / "reports" / "tables" / "zone_table.csv"
    eb_rows = elevation_band_stats(cfg, subbasins, bz, zone_table_path)
    eb_path = _REPO_ROOT / "reports" / "tables" / "subbasin_elevation_bands.csv"
    _save_csv(eb_rows, eb_path)
    n_bands = len(cfg["elevation_band_edges"]) - 1
    print("\nElevation + band composition per sub-basin "
          "(elev on the ~463 m MODIS grid that drives banding):")
    hdr = (f"  {'b':>2} {'min':>5} {'mean':>5} {'max':>5}  "
           + " ".join(f"%B{i}" for i in range(1, n_bands + 1)))
    print(hdr)
    for r in eb_rows:
        pcts = " ".join(f"{r[f'pct_B{i}']:>4.0f}" for i in range(1, n_bands + 1))
        print(f"  {r['basin_index']:>2} {r['elev_min']:>5.0f} {r['elev_mean']:>5.0f} "
              f"{r['elev_max']:>5.0f}  {pcts}")

    print(f"\nSaved:\n  {pip_path}\n  {eb_path}")


if __name__ == "__main__":
    main()
