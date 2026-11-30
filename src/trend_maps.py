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


def _simplify(zones: dict, tol: float = 0.01) -> dict:
    """Dissolve each zone to one geometry and simplify (needs shapely; else no-op)."""
    try:
        from shapely.geometry import mapping, shape
        from shapely.ops import unary_union
    except Exception:                       # noqa: BLE001
        return zones
    for f in zones["features"]:
        g = unary_union(shape(f["geometry"])).simplify(tol, preserve_topology=True)
        f["geometry"] = mapping(g)
    return zones


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Polygon as MplPoly

    plt.rcParams["hatch.linewidth"] = 0.7
    zones = _simplify(json.loads((_INTERIM / "zones.geojson").read_text()))
    subs = json.loads((_INTERIM / "uib_subbasins.geojson").read_text())
    tr = pd.read_csv(_REPO / "reports" / "tables" / "trends.csv")

    # symmetric scale clipped at the 98th percentile of |slope| (~+/-0.005) so a few
    # extreme zones do not wash out the map; TwoSlopeNorm clamps the tails.
    vmax = float(np.nanpercentile(np.abs(
        tr[tr["period"].isin(PERIODS)]["sen_slope_per_yr"]), 98))
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
    cmap = plt.cm.RdBu

    # shared extent from the sub-basin outlines (all panels aligned)
    allxy = np.vstack([np.array(r) for f in subs["features"]
                       for r in _rings(f["geometry"])])
    xlim = (allxy[:, 0].min(), allxy[:, 0].max())
    ylim = (allxy[:, 1].min(), allxy[:, 1].max())

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), dpi=300)
    n_sig_total = 0
    for ax, period in zip(axes, PERIODS):
        slope = dict(zip(tr[tr["period"] == period]["zone_id"],
                         tr[tr["period"] == period]["sen_slope_per_yr"]))
        sig = dict(zip(tr[tr["period"] == period]["zone_id"],
                       tr[tr["period"] == period]["significant"]))
        patches, colors, sigpatches = [], [], []
        for f in zones["features"]:
            z = f["properties"]["zone_id"]
            if z not in slope:              # only the 38 trend zones are drawn
                continue
            for ring in _rings(f["geometry"]):
                patches.append(MplPoly(np.array(ring), closed=True))
                colors.append(slope[z])
                if bool(sig.get(z, False)):
                    sigpatches.append(MplPoly(np.array(ring), closed=True))
        pc = PatchCollection(patches, cmap=cmap, norm=norm, ec="none", zorder=2)
        pc.set_array(np.array(colors))
        ax.add_collection(pc)
        if sigpatches:                      # clearly visible dark hatch
            ax.add_collection(PatchCollection(
                sigpatches, facecolor="none", hatch="///", ec="k", lw=0.0,
                zorder=4))
        # only the 11 sub-basin borders for context (thin grey)
        for f in subs["features"]:
            for ring in _rings(f["geometry"]):
                ax.add_patch(MplPoly(np.array(ring), closed=True, fill=False,
                                     ec="0.6", lw=0.35, zorder=3))
        n_sig = int(sum(bool(v) for v in sig.values()))
        n_sig_total += n_sig
        ax.set_title(f"{period}  (raw p<0.05: {n_sig})", fontsize=7)
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        ax.set_aspect("equal"); ax.axis("off")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
    # dedicated horizontal colorbar axis in the reserved bottom margin, so it never
    # overlaps any map panel
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.22, wspace=0.03)
    cax = fig.add_axes([0.30, 0.10, 0.40, 0.045])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("Sen's slope (SCF yr$^{-1}$)", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    fig.savefig(_FIGS / "zone_trend_map.png", bbox_inches="tight")
    plt.close(fig)
    print(f"saved zone_trend_map.png; hatched (raw p<0.05) across 3 periods: "
          f"{n_sig_total}; FDR-significant: "
          f"{int(tr[tr['period'].isin(PERIODS)]['significant_fdr'].sum())}")


if __name__ == "__main__":
    main()
