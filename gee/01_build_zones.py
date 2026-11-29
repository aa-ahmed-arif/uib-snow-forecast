"""Phase 1 — Build UIB zones (sub-basin x elevation band) on the MODIS grid.

This phase is topology + zoning only: NO MODIS snow / time-series processing.
It delineates the Upper Indus Basin upstream of Tarbela, builds merged
sub-basins, rasterises zones onto the MOD10A1 grid, reports diagnostics, saves
local artefacts, draws a map, and (optionally) launches two asset exports.

Usage (from repo root, with .venv active):
    python gee/01_build_zones.py --scan-levels     # compare HydroBASINS 5/6/7 only
    python gee/01_build_zones.py                    # build + diagnostics + PNG + local saves
    python gee/01_build_zones.py --start-exports    # also launch the two asset exports

All paths / thresholds come from config.yaml.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.request
from collections import defaultdict, deque
from io import BytesIO
from pathlib import Path
from typing import Any

# Make the repo root importable (this file lives in gee/, name starts with a digit).
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

import ee  # noqa: E402

from gee.ee_utils import init_ee, load_config  # noqa: E402

_MAX_ERROR = 30  # metres, for server-side geometry ops
_BAND_PALETTE = ["#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61", "#d7191c"]


# --------------------------------------------------------------------------- #
# Topology helpers (attribute-only; client-side graph work on tiny tables)
# --------------------------------------------------------------------------- #
def hybas_id(cfg: dict[str, Any], level: int) -> str:
    """Asset id for a HydroBASINS level."""
    return cfg["datasets"]["hybas_pattern"].format(level=level)


def outlet_and_system(cfg: dict[str, Any], level: int) -> tuple[int, int]:
    """Return (HYBAS_ID, MAIN_BAS) of the basin containing tarbela_point."""
    fc = ee.FeatureCollection(hybas_id(cfg, level))
    pt = ee.Geometry.Point(cfg["tarbela_point"])
    basin = ee.Feature(fc.filterBounds(pt).first())
    info = basin.toDictionary(["HYBAS_ID", "MAIN_BAS"]).getInfo()
    return int(info["HYBAS_ID"]), int(info["MAIN_BAS"])


def system_attrs(cfg: dict[str, Any], level: int, main_bas: int) -> tuple[list[int], list[int], list[float]]:
    """Pull (HYBAS_ID, NEXT_DOWN, SUB_AREA) for the whole river system, no geometry."""
    fc = ee.FeatureCollection(hybas_id(cfg, level)).filter(ee.Filter.eq("MAIN_BAS", main_bas))
    res = fc.reduceColumns(
        ee.Reducer.toList().repeat(3), ["HYBAS_ID", "NEXT_DOWN", "SUB_AREA"]
    ).getInfo()["list"]
    ids = [int(x) for x in res[0]]
    nxt = [int(x) for x in res[1]]
    area = [float(x) for x in res[2]]
    return ids, nxt, area


def upstream_set(outlet_id: int, ids: list[int], nxt: list[int]) -> set[int]:
    """All basins upstream of (and including) the outlet, via reverse NEXT_DOWN."""
    children: dict[int, list[int]] = defaultdict(list)
    for i, d in zip(ids, nxt):
        children[d].append(i)
    collected = {outlet_id}
    dq = deque([outlet_id])
    while dq:
        cur = dq.popleft()
        for child in children.get(cur, []):
            if child not in collected:
                collected.add(child)
                dq.append(child)
    return collected


def merge_downstream(
    members: set[int],
    area: dict[int, float],
    nxt: dict[int, int],
    outlet_id: int,
    threshold: float,
) -> dict[int, int]:
    """Map each basin to its group root: follow NEXT_DOWN until area >= threshold.

    A basin already >= threshold maps to itself. Small basins cascade downstream
    (within the UIB set) until they reach a basin >= threshold or the outlet.
    """
    def resolve(start: int) -> int:
        cur = start
        seen: set[int] = set()
        while (
            area.get(cur, 0.0) < threshold
            and cur != outlet_id
            and nxt.get(cur) in members
            and cur not in seen
        ):
            seen.add(cur)
            cur = nxt[cur]
        return cur

    return {i: resolve(i) for i in members}


def apply_exclusions(cfg: dict[str, Any], members: set[int], nxt_map: dict[int, int]) -> set[int]:
    """Drop `exclude_hybas_ids` from the UIB set (e.g. endorheic units).

    Raises if a retained unit drains *into* an excluded one, which would orphan it.
    """
    excl = {int(x) for x in (cfg.get("exclude_hybas_ids") or [])} & members
    if not excl:
        return members
    orphaned = [i for i in members if i not in excl and nxt_map.get(i) in excl]
    if orphaned:
        raise ValueError(
            f"Cannot exclude {sorted(excl)}: units {orphaned} drain into them "
            f"(would be orphaned). Re-check exclude_hybas_ids."
        )
    return members - excl


def level_summary(cfg: dict[str, Any], level: int, threshold: float) -> dict[str, int]:
    """Raw and post-merge UIB sub-basin counts at one HydroBASINS level."""
    outlet_id, main_bas = outlet_and_system(cfg, level)
    ids, nxt, area = system_attrs(cfg, level, main_bas)
    members = upstream_set(outlet_id, ids, nxt)
    nxt_map = {i: d for i, d in zip(ids, nxt)}
    members = apply_exclusions(cfg, members, nxt_map)
    area_map = {i: a for i, a in zip(ids, area)}
    mapping = merge_downstream(members, area_map, nxt_map, outlet_id, threshold)
    return {"raw": len(members), "merged": len(set(mapping.values()))}


def scan_levels(cfg: dict[str, Any], levels: list[int]) -> None:
    """Print raw and post-merge sub-basin counts for several levels."""
    threshold = float(cfg["min_subbasin_area_km2"])
    lo, hi = cfg["subbasin_count_target"]
    cap = cfg["subbasin_count_max"]
    print(f"\nHydroBASINS level scan  (merge threshold = {threshold:.0f} km^2, "
          f"target {lo}-{hi}, cap {cap})")
    print(f"  {'level':>5} | {'raw basins':>10} | {'after merge':>11}")
    print("  " + "-" * 32)
    for lv in levels:
        s = level_summary(cfg, lv, threshold)
        print(f"  {lv:>5} | {s['raw']:>10} | {s['merged']:>11}")
    print()


# --------------------------------------------------------------------------- #
# Build (chosen level)
# --------------------------------------------------------------------------- #
def build_subbasins(cfg: dict[str, Any], level: int) -> tuple[ee.FeatureCollection, dict[str, Any]]:
    """Build the merged sub-basin FeatureCollection and a small meta dict."""
    threshold = float(cfg["min_subbasin_area_km2"])
    outlet_id, main_bas = outlet_and_system(cfg, level)
    ids, nxt, area = system_attrs(cfg, level, main_bas)
    members = upstream_set(outlet_id, ids, nxt)
    nxt_map = {i: d for i, d in zip(ids, nxt)}
    members = apply_exclusions(cfg, members, nxt_map)
    area_map = {i: a for i, a in zip(ids, area)}
    mapping = merge_downstream(members, area_map, nxt_map, outlet_id, threshold)

    roots = sorted(set(mapping.values()))
    root_index = {r: k + 1 for k, r in enumerate(roots)}

    src = ee.FeatureCollection(hybas_id(cfg, level)).filter(
        ee.Filter.inList("HYBAS_ID", list(members))
    )

    names = {int(k): v for k, v in (cfg.get("subbasin_names") or {}).items()}

    features: list[ee.Feature] = []
    for r in roots:
        member_ids = sorted(i for i, root in mapping.items() if root == r)
        grp = src.filter(ee.Filter.inList("HYBAS_ID", member_ids))
        geom = grp.geometry(_MAX_ERROR)  # dissolved union of the group
        bi = root_index[r]
        feat = ee.Feature(
            geom,
            {
                "basin_index": bi,
                "name": names.get(bi, ""),
                "root_hybas_id": r,
                # comma-separated string: the asset-table encoder rejects List<Long>.
                "hybas_ids": ",".join(str(i) for i in member_ids),
                "n_units": len(member_ids),
                "area_km2": geom.area(_MAX_ERROR).divide(1e6),
            },
        )
        features.append(feat)

    subbasins = ee.FeatureCollection(features)
    meta = {"level": level, "outlet_hybas_id": outlet_id, "main_bas": main_bas,
            "n_raw": len(members), "n_subbasins": len(roots)}
    return subbasins, meta


def modis_projection(cfg: dict[str, Any]) -> ee.Projection:
    """Projection of the MOD10A1 NDSI_Snow_Cover grid (zones are built on this)."""
    img = ee.ImageCollection(cfg["datasets"]["modis_snow"]).first()
    return img.select("NDSI_Snow_Cover").projection()


def build_zone_image(cfg: dict[str, Any], subbasins: ee.FeatureCollection, proj: ee.Projection) -> ee.Image:
    """Rasterise zone_id = basin_index*10 + band_index on the MODIS grid, UIB-masked."""
    edges = cfg["elevation_band_edges"]
    inner = edges[1:-1]

    srtm = ee.Image(cfg["datasets"]["srtm"]).select("elevation")
    elev = srtm.reduceResolution(ee.Reducer.mean(), maxPixels=1024).reproject(proj)

    band = ee.Image(1)
    for e in inner:
        band = band.add(elev.gte(e))
    band = band.rename("band_index").toInt()

    basin_img = (
        subbasins.reduceToImage(["basin_index"], ee.Reducer.first())
        .reproject(proj)
        .rename("basin_index")
        .toInt()
    )

    uib = subbasins.geometry(_MAX_ERROR)
    zone = basin_img.multiply(10).add(band).rename("zone_id").toInt()
    # Keep only pixels that have a basin and lie inside the UIB outline (no zone 0).
    zone = zone.updateMask(basin_img.mask()).updateMask(band.mask()).clip(uib)
    return zone


def zone_diagnostics(
    cfg: dict[str, Any], zone: ee.Image, uib: ee.Geometry, proj: ee.Projection
) -> list[dict[str, Any]]:
    """Per-zone pixel count and true area (summed pixelArea), as a list of rows."""
    scale = proj.nominalScale()
    counts = zone.reduceRegion(
        reducer=ee.Reducer.frequencyHistogram(),
        geometry=uib, crs=proj, scale=scale, maxPixels=int(1e13), tileScale=4,
    ).get("zone_id").getInfo()

    area_groups = (
        ee.Image.pixelArea().addBands(zone).reduceRegion(
            reducer=ee.Reducer.sum().group(groupField=1, groupName="zone_id"),
            geometry=uib, crs=proj, scale=scale, maxPixels=int(1e13), tileScale=4,
        ).get("groups").getInfo()
    )
    area_by_zone = {int(g["zone_id"]): float(g["sum"]) / 1e6 for g in area_groups}

    min_pixels = cfg["min_zone_pixels"]
    rows: list[dict[str, Any]] = []
    for zid_str, n in sorted(counts.items(), key=lambda kv: int(float(kv[0]))):
        zid = int(float(zid_str))
        n = int(round(n))
        rows.append({
            "zone_id": zid,
            "basin_index": zid // 10,
            "band_index": zid % 10,
            "n_pixels": n,
            "area_km2": round(area_by_zone.get(zid, 0.0), 2),
            "below_min": n < min_pixels,
        })
    return rows


# --------------------------------------------------------------------------- #
# Local artefacts
# --------------------------------------------------------------------------- #
def save_geojson(subbasins: ee.FeatureCollection, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    gj = subbasins.getInfo()
    path.write_text(json.dumps(gj), encoding="utf-8")


def save_zone_table(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["zone_id", "basin_index", "band_index", "n_pixels", "area_km2", "below_min"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def save_map(
    cfg: dict[str, Any], subbasins_geojson_path: Path, uib: ee.Geometry, proj: ee.Projection,
    out_path: Path,
) -> None:
    """Elevation-band background (coarse thumbnail) with sub-basin outlines on top.

    matplotlib (Agg), 300 dpi PNG at IEEE single-column width (3.5 in).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image

    # Display-only background: native SRTM (no reproject to the MODIS grid, which
    # breaks the lon/lat thumbnail request). EE downsamples for the thumbnail.
    edges = cfg["elevation_band_edges"]
    inner = edges[1:-1]
    srtm = ee.Image(cfg["datasets"]["srtm"]).select("elevation")
    band = ee.Image(1)
    for e in inner:
        band = band.add(srtm.gte(e))
    band = band.clip(uib)

    bounds = uib.bounds().coordinates().get(0).getInfo()
    xs = [p[0] for p in bounds]
    ys = [p[1] for p in bounds]
    west, east, south, north = min(xs), max(xs), min(ys), max(ys)

    px_w = int(round(3.5 * 300))  # 3.5 in @ 300 dpi
    vis = band.visualize(min=1, max=len(inner) + 1, palette=_BAND_PALETTE)
    url = vis.getThumbURL({"region": bounds, "dimensions": px_w, "format": "png"})
    with urllib.request.urlopen(url) as resp:  # noqa: S310 (GEE-signed URL)
        bg = np.asarray(Image.open(BytesIO(resp.read())).convert("RGBA"))

    gj = json.loads(subbasins_geojson_path.read_text(encoding="utf-8"))

    fig, ax = plt.subplots(figsize=(3.5, 3.5 * (north - south) / (east - west)))
    ax.imshow(bg, extent=[west, east, south, north], origin="upper")
    for feat in gj["features"]:
        for ring in _iter_rings(feat["geometry"]):
            rx = [p[0] for p in ring]
            ry = [p[1] for p in ring]
            ax.plot(rx, ry, color="black", linewidth=0.5)
    for feat in gj["features"]:
        ring = next(_iter_rings(feat["geometry"]))
        cx = sum(p[0] for p in ring) / len(ring)
        cy = sum(p[1] for p in ring) / len(ring)
        ax.text(cx, cy, str(feat["properties"]["basin_index"]),
                fontsize=6, ha="center", va="center", color="black",
                bbox={"boxstyle": "circle,pad=0.2", "fc": "white", "ec": "black",
                      "lw": 0.4, "alpha": 0.85})

    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    ax.set_xlabel("Longitude", fontsize=7)
    ax.set_ylabel("Latitude", fontsize=7)
    ax.set_title("UIB sub-basins over elevation bands", fontsize=8)
    ax.tick_params(labelsize=6)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _iter_rings(geometry: dict[str, Any]):
    t = geometry["type"]
    coords = geometry["coordinates"]
    if t == "Polygon":
        yield from coords
    elif t == "MultiPolygon":
        for poly in coords:
            yield from poly


# --------------------------------------------------------------------------- #
# Exports
# --------------------------------------------------------------------------- #
def start_exports(cfg: dict[str, Any], subbasins: ee.FeatureCollection, zone: ee.Image,
                  uib: ee.Geometry, proj: ee.Projection) -> None:
    """Launch the two asset-export batch tasks (MODIS grid for the image)."""
    proj_info = proj.getInfo()
    t1 = ee.batch.Export.table.toAsset(
        collection=subbasins, description="uib_subbasins",
        assetId=cfg["assets"]["subbasins"],
    )
    t2 = ee.batch.Export.image.toAsset(
        image=zone, description="uib_zones", assetId=cfg["assets"]["zones"],
        region=uib.bounds(), crs=proj_info["crs"], crsTransform=proj_info["transform"],
        maxPixels=int(1e13),
    )
    t1.start(); t2.start()
    print(f"  started export: {cfg['assets']['subbasins']}  (task {t1.id})")
    print(f"  started export: {cfg['assets']['zones']}  (task {t2.id})")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 — build UIB zones.")
    parser.add_argument("--scan-levels", action="store_true",
                        help="only print basin counts at levels 5/6/7 and exit")
    parser.add_argument("--start-exports", action="store_true",
                        help="launch the two asset exports (off by default)")
    args = parser.parse_args()

    cfg = load_config()
    init_ee(cfg)

    if args.scan_levels:
        scan_levels(cfg, [5, 6, 7])
        return

    level = cfg["hydrobasins_level"]
    cap = cfg["subbasin_count_max"]
    lo, hi = cfg["subbasin_count_target"]

    subbasins, meta = build_subbasins(cfg, level)
    n = meta["n_subbasins"]
    print(f"\nLevel {level}: {meta['n_raw']} raw UIB basins -> {n} sub-basins after merge.")
    if n > cap:
        print(f"  ** {n} exceeds the cap of {cap}; stopping before building zones.")
        print(f"  ** Consider HydroBASINS level 5 or a higher merge threshold. **")
        return
    if not (lo <= n <= hi):
        print(f"  (note: {n} is outside the target {lo}-{hi} but within the cap {cap}.)")

    proj = modis_projection(cfg)
    uib = subbasins.geometry(_MAX_ERROR)
    zone = build_zone_image(cfg, subbasins, proj)

    uib_area = uib.area(_MAX_ERROR).divide(1e6).getInfo()
    print(f"UIB total area: {uib_area:,.0f} km^2   |   sub-basins: {n}")

    geojson_path = _REPO_ROOT / "data" / "interim" / "uib_subbasins.geojson"
    table_path = _REPO_ROOT / "reports" / "tables" / "zone_table.csv"
    fig_path = _REPO_ROOT / "reports" / "figures" / "uib_zones_map.png"

    save_geojson(subbasins, geojson_path)
    rows = zone_diagnostics(cfg, zone, uib, proj)
    save_zone_table(rows, table_path)

    print(f"\nPer-zone table ({len(rows)} zones):")
    print(f"  {'zone_id':>7} {'basin':>5} {'band':>4} {'n_pixels':>9} {'area_km2':>10}  below_min")
    for r in rows:
        flag = "  <-- below" if r["below_min"] else ""
        print(f"  {r['zone_id']:>7} {r['basin_index']:>5} {r['band_index']:>4} "
              f"{r['n_pixels']:>9} {r['area_km2']:>10,.1f}{flag}")
    below = [r["zone_id"] for r in rows if r["below_min"]]
    print(f"\nZones below min_zone_pixels ({cfg['min_zone_pixels']}): "
          f"{below if below else 'none'}")

    save_map(cfg, geojson_path, uib, proj, fig_path)
    print(f"\nSaved:\n  {geojson_path}\n  {table_path}\n  {fig_path}")

    if args.start_exports:
        print("\nLaunching asset exports:")
        start_exports(cfg, subbasins, zone, uib, proj)
    else:
        print("\nExports NOT started (pass --start-exports to launch them).")


if __name__ == "__main__":
    main()
