"""Phase 9 — UIB snow-cover warming-sensitivity explorer (Streamlit).

Descriptive twin, NOT a climate projection. Loads the saved Setup-D h=1 scenario
model (joblib) and shows how next month's snow cover would respond to a warmer target
month, given the observed snowpack. No training happens in the app.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yaml

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

from src import scenario  # noqa: E402
from src.preprocess import load_panel  # noqa: E402
from src.trend_maps import _simplify  # noqa: E402

st.set_page_config(page_title="UIB snow warming sensitivity", layout="wide")
LABEL = ("Model sensitivity of next month's snow cover to a warmer month, given "
         "current snowpack — NOT a climate projection.")


@st.cache_resource
def _load():
    panel = load_panel()
    twin = scenario.load_scenario_twin(panel)
    rows = scenario.rows_for(panel, twin)
    zones = _simplify(json.loads((_REPO / "data" / "interim" / "zones.geojson").read_text()))
    zt = pd.read_csv(_REPO / "reports" / "tables" / "zone_table.csv")
    areas = dict(zip(zt["zone_id"], zt["area_km2"]))
    boot = pd.read_csv(_REPO / "reports" / "tables" / "scenario_bootstrap_spread.csv")
    cfg = yaml.safe_load((_REPO / "config.yaml").read_text())
    names = cfg.get("subbasin_names", {})
    names = {int(k): v for k, v in names.items()} if isinstance(names, dict) \
        else {i + 1: n for i, n in enumerate(names)}
    # per zone×month training max target-month Tmean (for extrapolation flag)
    tmax = (rows.groupby(["zone_id", "target_month"])["tgt_tc_tmean"].max().to_dict())
    return panel, twin, rows, zones, areas, boot, names, tmax


def _rings(geom):
    if geom["type"] == "Polygon":
        return [geom["coordinates"][0]]
    return [p[0] for p in geom["coordinates"]]


panel, twin, rows, zones, areas, boot, names, tmax = _load()

st.title("UIB snow-cover warming sensitivity")
st.info(LABEL + ("  (monotone-constrained twin)" if twin.get("monotone") else ""))

# ---- sidebar ----
st.sidebar.header("Scenario")
region = st.sidebar.selectbox("Sub-basin", ["All UIB"] + [names[b] for b in sorted(names)])
yrs = sorted(int(y) for y in rows["target_year"].dropna().unique())
year = st.sidebar.selectbox("Year", yrs, index=(yrs.index(2010) if 2010 in yrs else 0))
month = st.sidebar.selectbox("Target month", list(range(1, 13)), index=3)
dT = st.sidebar.slider("Warming ΔT (°C)", 0.0, 3.0, 1.0, 0.5)

name_to_b = {v: k for k, v in names.items()}
sel = rows[(rows["target_year"] == year) & (rows["target_month"] == month)]
if region != "All UIB":
    sel = sel[sel["band_index"].notna() & ((sel["zone_id"] // 10) == name_to_b[region])]

if sel.empty:
    st.warning("No eligible zones for this selection (e.g. band-5 winter is excluded).")
    st.stop()

scf0 = scenario.predict_scf(twin, sel, 0.0)
scfd = scenario.predict_scf(twin, sel, dT)
dscf = scfd - scf0

# ---- extrapolation badge ----
over = np.array([(t + dT) > tmax.get((z, month), np.inf)
                 for z, t in zip(sel["zone_id"], sel["tgt_tc_tmean"])])
if over.mean() > 0:
    st.warning(f"⚠ Extrapolation: {over.mean():.0%} of selected zones have target-month "
               f"temperature + ΔT beyond the 2001–2024 observed range (trees flatten there).")

c1, c2 = st.columns(2)

# ---- baseline vs scenario per band (with bootstrap spread) ----
with c1:
    st.subheader("Baseline vs scenario SCF by band")
    import matplotlib.pyplot as plt
    df = pd.DataFrame({"band": sel["band_index"].to_numpy(), "b": scf0, "s": scfd})
    gb = df.groupby("band").mean()
    bspread = boot.set_index("band")
    fig, ax = plt.subplots(figsize=(4, 3))
    x = np.arange(len(gb)); w = 0.38
    ax.bar(x - w / 2, gb["b"], w, label="baseline", color="#4C72B0")
    # scenario error from bootstrap ΔSCF/°C spread scaled by ΔT
    lo = [(-(bspread.loc[b, "p50"] - bspread.loc[b, "p05"]) * dT) if b in bspread.index else 0
          for b in gb.index]
    hi = [((bspread.loc[b, "p95"] - bspread.loc[b, "p50"]) * dT) if b in bspread.index else 0
          for b in gb.index]
    ax.bar(x + w / 2, gb["s"], w, label=f"+{dT} °C", color="#C44E52",
           yerr=[np.abs(lo), np.abs(hi)], capsize=2)
    ax.set_xticks(x); ax.set_xticklabels([f"B{int(b)}" for b in gb.index])
    ax.set_ylabel("mean SCF"); ax.set_ylim(0, 1); ax.legend(frameon=False)
    st.pyplot(fig)
    st.caption("Error bars = bootstrap 5–95% ΔSCF/°C × ΔT. The extrapolation badge "
               "above flags when target-month temperature + ΔT leaves the 2001–2024 "
               "observed range for a zone-month, where the tree twin flattens and is "
               "least reliable.")

# ---- zone map coloured by ΔSCF ----
with c2:
    st.subheader("ΔSCF by zone")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Polygon as MplPoly
    zd = dict(zip(sel["zone_id"].to_numpy(), dscf))
    v = max(1e-4, float(np.nanmax(np.abs(list(zd.values())))) if zd else 1e-4)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-v, vmax=v)
    fig, ax = plt.subplots(figsize=(4, 3))
    patches, colors = [], []
    for f in zones["features"]:
        z = f["properties"]["zone_id"]
        if z not in zd:
            continue
        for ring in _rings(f["geometry"]):
            patches.append(MplPoly(np.array(ring), closed=True)); colors.append(zd[z])
    if patches:
        pc = PatchCollection(patches, cmap="RdBu", norm=norm, ec="0.5", lw=0.2)
        pc.set_array(np.array(colors)); ax.add_collection(pc)
        fig.colorbar(pc, ax=ax, fraction=0.04, label="ΔSCF")
    ax.autoscale_view(); ax.set_aspect("equal"); ax.axis("off")
    st.pyplot(fig)

# ---- UIB / region snow-covered-area change ----
area_series = sel["zone_id"].map(areas).to_numpy()
dsca = float(np.nansum(dscf * area_series))
st.metric(f"Snow-covered-area change ({region}, {year}-{month:02d}, +{dT} °C)",
          f"{dsca:,.0f} km²")
st.caption("ΔSCA = Σ zone (ΔSCF × zone area). " + LABEL)
