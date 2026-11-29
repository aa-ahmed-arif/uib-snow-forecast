"""Phase 8 — one-off vectorisation of the uib_zones image to per-zone polygons.

Cheap: reduceToVectors at 1 km, then a server-side dissolve to ONE (multi)polygon
per zone_id, downloaded in a single getInfo with 1 km geometry simplification.
Writes data/interim/zones.geojson. No time-series export, no Drive task.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

from gee.ee_utils import init_ee, load_config  # noqa: E402


def main() -> None:
    import ee
    cfg = load_config()
    init_ee(cfg)

    zone = ee.Image(cfg["assets"]["zones"]).select("zone_id").toInt()
    region = ee.FeatureCollection(cfg["assets"]["subbasins"]).geometry()

    vectors = zone.reduceToVectors(
        reducer=ee.Reducer.countEvery(), geometry=region, scale=1000,
        geometryType="polygon", eightConnected=True, labelProperty="zone_id",
        maxPixels=1e10, bestEffort=True, tileScale=4)

    n_raw = vectors.size().getInfo()
    print(f"reduceToVectors produced {n_raw} raw polygons at 1 km", flush=True)

    # one getInfo per zone (sequential -> avoids "too many concurrent aggregations")
    zone_ids = sorted(int(z) for z in vectors.aggregate_array("zone_id")
                      .distinct().getInfo())
    features = []
    for z in zone_ids:
        geom = vectors.filter(ee.Filter.eq("zone_id", z)).geometry(maxError=1000)
        g = geom.getInfo()
        features.append({"type": "Feature", "geometry": g,
                         "properties": {"zone_id": z, "basin_index": z // 10,
                                        "band_index": z % 10}})
        print(f"  zone {z} done", flush=True)

    gj = {"type": "FeatureCollection", "features": features}
    out = _REPO / "data" / "interim" / "zones.geojson"
    out.write_text(json.dumps(gj), encoding="utf-8")
    print(f"saved {len(features)} zone polygons -> {out}")


if __name__ == "__main__":
    main()
