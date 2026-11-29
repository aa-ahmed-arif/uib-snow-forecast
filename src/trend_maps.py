"""Phase 8 — zone-level SCF trend choropleth (no new GEE extraction).

Reads Sen's slopes from reports/tables/trends.csv and the one-off per-zone polygons
in data/interim/zones.geojson (from gee/vectorise_zones.py). Draws annual / MAM /
JJA choropleths of Sen's slope per zone, hatches zones with raw p<0.05, and notes
in the caption that NONE survive Benjamini-Hochberg FDR.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

_FIGS = _REPO / "reports" / "figures"
_INTERIM = _REPO / "data" / "interim"
PERIODS = ["annual", "MAM", "JJA"]


def _rings(geom: dict):
    """Exterior rings of a (Multi)Polygon as lists of (lon, lat)."""
    t = geom["type"]
    if t == "Polygon":
        return [geom["coordinates"][0]]
    if t == "MultiPolygon":
        return [poly[0] for poly in geom["coordinates"]]
    return []


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Polygon as MplPoly

    zones = json.loads((_INTERIM / "zones.geojson").read_text())
    subs = json.loads((_INTERIM / "uib_subbasins.geojson").read_text())
    tr = pd.read_csv(_REPO / "reports" / "tables" / "trends.csv")

    vmax = float(np.nanmax(np.abs(
        tr[tr["period"].isin(PERIODS)]["sen_slope_per_yr"])))
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
    cmap = plt.cm.RdBu

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), dpi=300)
    n_sig_total = 0
    for ax, period in zip(axes, PERIODS):
        slope = dict(zip(tr[tr["period"] == period]["zone_id"],
                         tr[tr["period"] == period]["sen_slope_per_yr"]))
        sig = dict(zip(tr[tr["period"] == period]["zone_id"],
                       tr[tr["period"] == period]["significant"]))
        # sub-basin outlines for context
        for f in subs["features"]:
            for ring in _rings(f["geometry"]):
                ax.add_patch(MplPoly(np.array(ring), closed=True, fill=False,
                                     ec="0.7", lw=0.3, zorder=1))
        patches, colors, sigpatches = [], [], []
        for f in zones["features"]:
            z = f["properties"]["zone_id"]
            for ring in _rings(f["geometry"]):
                xy = np.array(ring)
                if z in slope:
                    patches.append(MplPoly(xy, closed=True))
                    colors.append(slope[z])
                    if bool(sig.get(z, False)):
                        sigpatches.append(MplPoly(xy, closed=True))
                else:
                    ax.add_patch(MplPoly(xy, closed=True, fc="0.9", ec="0.6",
                                         lw=0.2, zorder=2))
        pc = PatchCollection(patches, cmap=cmap, norm=norm, ec="0.4", lw=0.2, zorder=3)
        pc.set_array(np.array(colors))
        ax.add_collection(pc)
        if sigpatches:
            ax.add_collection(PatchCollection(
                sigpatches, facecolor="none", hatch="////", ec="k", lw=0.0, zorder=4))
        n_sig = int(sum(bool(v) for v in sig.values()))
        n_sig_total += n_sig
        ax.set_title(f"{period}  (p<0.05: {n_sig})", fontsize=7)
        ax.set_aspect("equal"); ax.axis("off")
        ax.autoscale_view()

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
    cb = fig.colorbar(sm, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("Sen's slope (SCF yr$^{-1}$)", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    fig.suptitle("Per-zone SCF trend 2001-2024 (hatched = raw p<0.05; "
                 "NONE survive BH-FDR)", fontsize=7.5, y=0.98)
    fig.savefig(_FIGS / "zone_trend_map.png", bbox_inches="tight")
    plt.close(fig)
    print(f"saved zone_trend_map.png; hatched (raw p<0.05) across 3 periods: "
          f"{n_sig_total}; FDR-significant: "
          f"{int(tr[tr['period'].isin(PERIODS)]['significant_fdr'].sum())}")


if __name__ == "__main__":
    main()
