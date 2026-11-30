"""Phase 9 twin physical-plausibility diagnostic (report only; no model changes).

Compares dSCF-per-degC of the adopted monotone all-years twin against the
climatological target-month TerraClimate Tmean per zone x month, bins the mean
sensitivity by Tmean, and contrasts it with the UNCONSTRAINED all-years twin
(like-for-like) to separate the physically interpretable melt-regime response from
the deep-winter / high-band statistical association.

The monotone twin is loaded from models/D_xgb_h1_scenario.joblib (NOT refit). The
unconstrained twin is NOT saved on disk, so it is refit IN MEMORY ONLY with the same
fixed hyperparameters (seed 42, monotone=False); nothing is written to models/.

Outputs:
  reports/figures/scenario_sensitivity_vs_tmean.png
  reports/tables/scenario_sensitivity_bins.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

from src import scenario  # noqa: E402
from src.preprocess import load_panel  # noqa: E402

_TABLES = _REPO / "reports" / "tables"
_FIGS = _REPO / "reports" / "figures"

# Expected values from the original Phase 9.1 run (sanity gate).
_EXPECTED = {
    "monotone":      {"<-8C": -0.028, "-8..+4C": -0.022, ">+4C": -0.008},
    "unconstrained": {"<-8C": -0.022, "-8..+4C": -0.017, ">+4C": -0.005},
}
_BIN_TOL = 0.001


def _zone_month_dpd(panel, twin) -> pd.DataFrame:
    rows = scenario.rows_for(panel, twin)
    dpd = scenario.delta_per_degree(twin, rows)
    df = pd.DataFrame({"zone": rows["zone_id"].to_numpy(),
                       "band": rows["band_index"].to_numpy(),
                       "month": rows["target_month"].to_numpy(),
                       "tmean": rows["tgt_tc_tmean"].to_numpy(), "dpd": dpd})
    return df.groupby(["zone", "band", "month"]).agg(
        tmean=("tmean", "mean"), dpd=("dpd", "mean")).reset_index()


def _bins(g) -> dict[str, float]:
    masks = {"<-8C": g["tmean"] < -8,
             "-8..+4C": (g["tmean"] >= -8) & (g["tmean"] <= 4),
             ">+4C": g["tmean"] > 4}
    return {k: float(g.loc[m, "dpd"].mean()) for k, m in masks.items()}


def main() -> None:
    panel = load_panel()
    mono = scenario.load_scenario_twin(panel)                       # adopted twin
    unc = scenario.fit_twin(panel, scenario.ALL_YEARS, scenario.ALL_YEARS,
                            monotone=False)                         # in-memory only

    gm = _zone_month_dpd(panel, mono)
    gu = _zone_month_dpd(panel, unc)
    bm, bu = _bins(gm), _bins(gu)

    # ---- sanity gate against the original Phase 9.1 run ----
    mismatches = []
    for variant, got in (("monotone", bm), ("unconstrained", bu)):
        for binname, exp in _EXPECTED[variant].items():
            if abs(got[binname] - exp) > _BIN_TOL:
                mismatches.append(f"{variant} {binname}: got {got[binname]:+.4f}, "
                                  f"expected {exp:+.3f}")
    if mismatches:
        print("STOP: plausibility bin means do not match the original Phase 9.1 run:")
        for m in mismatches:
            print("  " + m)
        raise SystemExit(1)

    # ---- bins table ----
    rows = []
    for variant, b in (("monotone", bm), ("unconstrained", bu)):
        for binname in ("<-8C", "-8..+4C", ">+4C"):
            n = int(((gm if variant == "monotone" else gu)
                     .pipe(lambda g: (g["tmean"] < -8) if binname == "<-8C"
                           else ((g["tmean"] >= -8) & (g["tmean"] <= 4)) if binname == "-8..+4C"
                           else (g["tmean"] > 4))).sum())
            rows.append({"variant": variant, "tmean_bin": binname,
                         "mean_dSCF_per_degC": b[binname], "n_zone_months": n})
    bins_df = pd.DataFrame(rows)
    bins_df.round(4).to_csv(_TABLES / "scenario_sensitivity_bins.csv", index=False)

    # ---- seasonal temp vs precip / snowfall anomaly correlations (data) ----
    p = panel[panel["in_model"]].copy()
    for col in ("chirps_pr_mm", "era5_snowfall_mm"):
        clim = p.groupby(["zone_id", "month"])[col].transform("mean")
        p[col + "_anom"] = p[col] - clim
    seas = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
            6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
    p["season"] = p["month"].map(seas)

    # ---- figure (no in-figure title; caption carries it) ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.5, 2.8), dpi=300)
    cmap = plt.cm.viridis
    for b in (1, 2, 3, 4, 5):
        s = gm[gm["band"] == b]
        ax.scatter(s["tmean"], s["dpd"], s=8, color=cmap((b - 1) / 4), label=f"B{b}",
                   edgecolor="none", alpha=0.8)
    ax.axvline(0, color="0.5", lw=0.6, ls="--")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("clim. target-month TC Tmean (degC)", fontsize=7)
    ax.set_ylabel("dSCF per degC", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=5, frameon=False, ncol=5, columnspacing=0.8, handletextpad=0.2)
    fig.tight_layout()
    fig.savefig(_FIGS / "scenario_sensitivity_vs_tmean.png")
    plt.close(fig)

    # ---- console ----
    print("mean dSCF per degC by clim Tmean bin:")
    for variant, b in (("MONOTONE (adopted)", bm), ("UNCONSTRAINED", bu)):
        print(f"  {variant}: " + "  ".join(f"{k} {v:+.4f}" for k, v in b.items()))
    print("\nseasonal corr of ERA5 t2m anomaly with precip / snowfall anomaly:")
    print(f"  {'season':>6} {'corr(T,precip)':>15} {'corr(T,snowfall)':>17}")
    for s in ("DJF", "MAM", "JJA", "SON"):
        ss = p[p["season"] == s].dropna(subset=["era5_t2m_anom", "chirps_pr_mm_anom",
                                                "era5_snowfall_mm_anom"])
        rp = np.corrcoef(ss["era5_t2m_anom"], ss["chirps_pr_mm_anom"])[0, 1]
        rs = np.corrcoef(ss["era5_t2m_anom"], ss["era5_snowfall_mm_anom"])[0, 1]
        print(f"  {s:>6} {rp:>15.3f} {rs:>17.3f}")
    print("\nsaved scenario_sensitivity_vs_tmean.png + scenario_sensitivity_bins.csv")


if __name__ == "__main__":
    main()
