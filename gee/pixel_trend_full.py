"""Phase 8.3 (APPROVED) — full per-pixel Mar-Sep SCF trend, 1 km, 2001-2024.

Per pixel per year: Mar-Sep mean SCF = snow-days/valid-days (masked where the season
has < MIN_VALID valid pixel-days). ee.Reducer.sensSlope over year->SCF gives the
trend slope; pixels with < MIN_YEARS valid years are masked. If
ee.Reducer.kendallsCorrelation exposes a p-value it is exported too, else pixel
significance is reported as NOT tested.

Runs the trend as a batch Export to asset (to read real EECU), downloads the result
locally as NPY (getDownloadURL), renders reports/figures/pixel_trend_map.png with the
11 sub-basin outlines, deletes the cost-test asset, and reports EECU.
"""
from __future__ import annotations

import importlib.util as _ilu
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

import ee  # noqa: E402

from gee.ee_utils import init_ee, load_config  # noqa: E402

_spec = _ilu.spec_from_file_location("snow02", _REPO / "gee" / "02_extract_snow.py")
snow = _ilu.module_from_spec(_spec); _spec.loader.exec_module(snow)

YEARS = list(range(2001, 2025))
SCALE = 1000
MIN_VALID = 40          # min valid pixel-days in Mar-Sep for a year to count
MIN_YEARS = 16          # min valid years for a pixel to get a slope
_RESULT = "projects/uib-snow-forecast/assets/uib/pixel_scf_trend_2001_2024"
_COSTTEST = "projects/uib-snow-forecast/assets/uib/pixel_scf_costtest_2010"


def season_scf_vdays(cfg, terra, aqua, year):
    thr = float(cfg["ndsi_threshold"])
    start = ee.Date.fromYMD(year, 3, 1)
    end = ee.Date.fromYMD(year, 10, 1)
    n = end.difference(start, "day")
    offs = ee.List.sequence(0, n.subtract(1))
    daily = ee.ImageCollection(offs.map(
        lambda o: snow._daily_image(cfg, terra, aqua, start.advance(o, "day"), thr)
        .select(["snow", "valid"])))
    s = daily.sum()
    vdays = s.select("valid").rename("vdays")
    scf = s.select("snow").divide(vdays).rename("scf")
    return scf.updateMask(vdays.gte(MIN_VALID)), vdays


def build_trend(cfg, zone):
    terra, aqua = snow._collections(cfg)
    imgs = []
    for y in YEARS:
        scf, _ = season_scf_vdays(cfg, terra, aqua, y)
        xy = (ee.Image.constant(y).toFloat().rename("year")
              .addBands(scf).updateMask(scf.mask()))
        imgs.append(xy)
    ic = ee.ImageCollection(imgs)
    slope = ic.reduce(ee.Reducer.sensSlope())            # 'slope','offset'
    n_years = ic.select("scf").count().rename("n_years")
    out = slope.select("slope").addBands(n_years).updateMask(n_years.gte(MIN_YEARS))

    pval_band = None
    try:
        kc = ic.reduce(ee.Reducer.kendallsCorrelation(2))
        kbands = kc.bandNames().getInfo()
        print(f"  kendallsCorrelation bands: {kbands}", flush=True)
        tau = [b for b in kbands if "tau" in b.lower()]
        pv = [b for b in kbands if "p" in b.lower() and "value" in b.lower()]
        if tau:
            out = out.addBands(kc.select(tau[0]).rename("tau"))
        if pv:
            out = out.addBands(kc.select(pv[0]).rename("pval"))
            pval_band = "pval"
    except Exception as e:                               # noqa: BLE001
        print(f"  kendallsCorrelation unavailable: {e}", flush=True)
    return out.updateMask(zone.mask()), pval_band


def _poll(task):
    deadline = time.time() + 40 * 60
    while time.time() < deadline:
        if task.status().get("state") in ("COMPLETED", "FAILED", "CANCELLED"):
            break
        time.sleep(30)
    return task.status()


def _download_npy(img, bands, region):
    url = img.getDownloadURL({"bands": bands, "region": region, "scale": SCALE,
                              "crs": "EPSG:4326", "format": "NPY"})
    with urllib.request.urlopen(url) as r:
        arr = np.load(io.BytesIO(r.read()), allow_pickle=True)
    return arr


def _subbasin_rings(subs):
    for f in subs["features"]:
        geom = f["geometry"]
        polys = ([geom["coordinates"][0]] if geom["type"] == "Polygon"
                 else [p[0] for p in geom["coordinates"]])
        for ring in polys:
            yield np.array(ring)


def _render(arr, extent, subs, pval_band):
    """Render the UIB-masked Sen's-slope map.

    MODIS data extend beyond the UIB and the NPY download fills masked pixels with 0
    (no mask carried), so we mask to (n_years>=MIN_YEARS) AND inside the UIB polygon.
    The exported Kendall p-value band returned all-zero on NPY download, so pixel
    significance is reported as NOT tested (slope/tau only).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Polygon as MplPoly
    from matplotlib.path import Path as MPath

    R, C = arr["slope"].shape
    lons = np.linspace(extent[0], extent[1], C)
    lats = np.linspace(extent[3], extent[2], R)       # origin='upper'
    lon, lat = np.meshgrid(lons, lats)
    pts = np.column_stack([lon.ravel(), lat.ravel()])
    inside = np.zeros(R * C, bool)
    for ring in _subbasin_rings(subs):
        inside |= MPath(ring).contains_points(pts)
    valid = (np.array(arr["n_years"], float) >= MIN_YEARS) & inside.reshape(R, C)

    slope = np.where(valid, np.array(arr["slope"], float), np.nan)
    v = np.nanpercentile(np.abs(slope), 98)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-v, vmax=v)
    fig, ax = plt.subplots(figsize=(3.5, 3.4), dpi=300)
    im = ax.imshow(slope, cmap="RdBu", norm=norm, extent=extent, origin="upper")
    for ring in _subbasin_rings(subs):
        ax.add_patch(MplPoly(ring, closed=True, fill=False, ec="0.3", lw=0.4))
    ax.set_xticks([]); ax.set_yticks([])
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Sen's slope (SCF yr$^{-1}$)", fontsize=7); cb.ax.tick_params(labelsize=6)
    ax.set_title("Mar-Sep SCF trend 2001-2024, 1 km\n"
                 "(Sen's slope; significance not tested)", fontsize=7)
    fig.tight_layout()
    fig.savefig(_REPO / "reports" / "figures" / "pixel_trend_map.png",
                bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    init_ee(cfg)
    zone = ee.Image(cfg["assets"]["zones"]).select("zone_id")
    uib = ee.FeatureCollection(cfg["assets"]["subbasins"]).geometry()

    trend, pval_band = build_trend(cfg, zone)
    task = ee.batch.Export.image.toAsset(
        image=trend, description="pixel_scf_trend_2001_2024", assetId=_RESULT,
        region=uib, scale=SCALE, crs="EPSG:4326", maxPixels=int(1e13))
    task.start()
    print(f"launched full trend -> {_RESULT} (task {task.id})", flush=True)

    st = _poll(task)
    print(f"task state: {st.get('state')}", flush=True)
    if st.get("state") != "COMPLETED":
        print(f"  FAILED: {st.get('error_message', st)}"); return
    eecu = st.get("batch_eecu_usage_seconds")
    print(f"  EECU-seconds (full job): {eecu}  = {eecu/3600:.3f} EECU-h", flush=True)

    # bring back locally from the exported asset
    res = ee.Image(_RESULT)
    bands = res.bandNames().getInfo()
    region = uib.bounds().getInfo()["coordinates"][0]
    xs = [c[0] for c in region]; ys = [c[1] for c in region]
    extent = [min(xs), max(xs), min(ys), max(ys)]
    arr = _download_npy(res, bands, uib.bounds())
    np.save(_REPO / "data" / "interim" / "pixel_trend.npy", arr)

    subs = json.loads((_REPO / "data" / "interim" / "uib_subbasins.geojson").read_text())
    _render(arr, extent, subs, pval_band)
    print("saved reports/figures/pixel_trend_map.png + data/interim/pixel_trend.npy",
          flush=True)

    try:
        ee.data.deleteAsset(_COSTTEST)
        print(f"deleted cost-test asset {_COSTTEST}", flush=True)
    except Exception as e:                               # noqa: BLE001
        print(f"could not delete cost-test asset: {e}", flush=True)


if __name__ == "__main__":
    main()
