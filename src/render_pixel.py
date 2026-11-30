"""Render reports/figures/pixel_trend_map.png from the local pixel-trend arrays.

Local only: reads data/interim/pixel_trend.npy + uib_pixel_mask.npy + the sub-basin
geojson (no GEE, no model). The per-pixel Mar-Sep Sen's slope was exported once by
gee/pixel_trend_full.py; MODIS pixels extend past the basin and the Kendall p-value
band came back degenerate, so pixels are masked to n_years>=16 inside the UIB polygon
and significance is not tested. The .npy inputs are git-ignored (regenerate the
export with gee/pixel_trend_full.py if absent).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Polygon as MplPoly  # noqa: E402

_REPO = Path(__file__).resolve().parent.parent
_INTERIM = _REPO / "data" / "interim"
MIN_YEARS = 16


def main() -> None:
    arr = np.load(_INTERIM / "pixel_trend.npy", allow_pickle=True)
    subs = json.loads((_INTERIM / "uib_subbasins.geojson").read_text())
    valid = np.load(_INTERIM / "uib_pixel_mask.npy")   # n_years>=16 & inside UIB
    slope = np.array(arr["slope"], float)
    tau = np.array(arr["tau"], float)

    nv = int(valid.sum())
    print(f"UIB valid pixels: {nv}")
    print(f"slope: mean {np.mean(slope[valid]):+.5f}  median {np.median(slope[valid]):+.5f} SCF/yr")
    print(f"pct slope<0: {100 * np.mean(slope[valid] < 0):.1f}% ; tau median {np.median(tau[valid]):+.3f}")
    print("Kendall p-value band returned all-zero on export -> pixel significance NOT tested")

    # Durable summary for the paper (numbers.md reads this; the .npy stay git-ignored).
    import pandas as pd
    summary = pd.DataFrame(
        {"metric": ["n_pixels", "median_sens_slope_scf_per_yr",
                    "pct_pixels_negative", "median_tau"],
         "value": [nv,
                   round(float(np.median(slope[valid])), 5),
                   round(100 * float(np.mean(slope[valid] < 0)), 1),
                   round(float(np.median(tau[valid])), 3)]})
    summary.to_csv(_REPO / "reports" / "tables" / "pixel_trend_summary.csv", index=False)

    allxy = np.vstack([np.array(c[0]) if f["geometry"]["type"] == "Polygon"
                       else np.vstack([np.array(pp[0]) for pp in f["geometry"]["coordinates"]])
                       for f in subs["features"] for c in [f["geometry"]["coordinates"]]])
    extent = [allxy[:, 0].min(), allxy[:, 0].max(), allxy[:, 1].min(), allxy[:, 1].max()]

    slope_m = np.where(valid, slope, np.nan)
    v = np.nanpercentile(np.abs(slope_m), 98)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-v, vmax=v)
    fig, ax = plt.subplots(figsize=(3.5, 3.4), dpi=300)
    im = ax.imshow(slope_m, cmap="RdBu", norm=norm, extent=extent, origin="upper")
    for f in subs["features"]:
        g = f["geometry"]
        polys = ([g["coordinates"][0]] if g["type"] == "Polygon"
                 else [pp[0] for pp in g["coordinates"]])
        for ring in polys:
            ax.add_patch(MplPoly(np.array(ring), closed=True, fill=False, ec="0.3", lw=0.4))
    ax.set_xticks([]); ax.set_yticks([])
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Sen's slope (SCF yr$^{-1}$)", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    # no in-figure title (IEEE: the caption carries it; significance caveat in figures.md)
    fig.tight_layout()
    fig.savefig(_REPO / "reports" / "figures" / "pixel_trend_map.png", bbox_inches="tight")
    plt.close(fig)
    print("saved reports/figures/pixel_trend_map.png")


if __name__ == "__main__":
    main()
