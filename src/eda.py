"""Phase 4 — EDA analysis functions (logic only; plotting lives in the notebook).

All analyses use in_model zones. SCF aggregates use observed (non-imputed) months
where that matters; trend series use the filled scf so the time series is regular.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pymannkendall as mk

DRIVER_COLS = ["tmmx_c", "tmmn_c", "tc_tmean_c", "tc_pr_mm", "tc_swe_mm",
               "chirps_pr_mm", "era5_t2m_c", "era5_snowfall_mm", "era5_swe_mm",
               "era5_tp_mm"]
SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}


def model_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """in_model zones only."""
    return panel[panel["in_model"]].copy()


def summary_stats(panel: pd.DataFrame) -> pd.DataFrame:
    """Describe SCF (observed only) and drivers for in_model zones."""
    m = model_panel(panel)
    obs = m[m["scf_imputed"] == 0]
    cols = {"scf (observed)": obs["scf"], "fsc (observed)": obs["fsc"]}
    for c in DRIVER_COLS:
        cols[c] = m[c]
    out = pd.DataFrame({k: v.describe() for k, v in cols.items()}).T
    return out[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]


def seasonal_cycle(panel: pd.DataFrame) -> pd.DataFrame:
    """Mean observed SCF by band x month-of-year (band as columns)."""
    m = model_panel(panel)
    obs = m[m["scf_imputed"] == 0]
    return obs.pivot_table(index="month", columns="band_index", values="scf", aggfunc="mean")


def scf_heatmap(panel: pd.DataFrame, band: int) -> pd.DataFrame:
    """year x month mean SCF (observed) for one elevation band."""
    m = model_panel(panel)
    obs = m[(m["scf_imputed"] == 0) & (m["band_index"] == band)]
    return obs.pivot_table(index="year", columns="month", values="scf", aggfunc="mean")


def corr_matrix(panel: pd.DataFrame) -> pd.DataFrame:
    """Correlation of observed SCF/FSC with drivers (in_model)."""
    m = model_panel(panel)
    obs = m[m["scf_imputed"] == 0]
    cols = ["scf", "fsc"] + DRIVER_COLS
    return obs[cols].corr()


def missingness_by_month(panel: pd.DataFrame) -> pd.Series:
    """Fraction of in_model zone-months imputed, by month-of-year."""
    m = model_panel(panel)
    return m.groupby("month")["scf_imputed"].mean()


def _seasonal_series(sub: pd.DataFrame, months: tuple[int, ...]) -> pd.Series:
    """Per-year mean filled SCF over the given months (regular series for MK)."""
    s = sub[sub["month"].isin(months)]
    return s.groupby("year")["scf"].mean()


def trends(panel: pd.DataFrame) -> pd.DataFrame:
    """Mann-Kendall + Sen's slope per in_model zone, annual and per season."""
    m = model_panel(panel)
    rows = []
    for zid, sub in m.groupby("zone_id"):
        band = int(zid % 10)
        series = {"annual": sub.groupby("year")["scf"].mean()}
        for name, months in SEASONS.items():
            series[name] = _seasonal_series(sub, months)
        for period, s in series.items():
            s = s.dropna()
            if len(s) < 10:
                continue
            r = mk.original_test(s.values)
            rows.append({
                "zone_id": int(zid), "band_index": band, "period": period,
                "n_years": len(s), "tau": r.Tau, "p_value": r.p,
                "sen_slope_per_yr": r.slope, "trend": r.trend,
                "significant": bool(r.p < 0.05),
            })
    return pd.DataFrame(rows)


def tc_vs_era5(panel: pd.DataFrame) -> pd.DataFrame:
    """Band means for the TerraClimate vs ERA5 comparison (temp, precip, SWE)."""
    m = model_panel(panel)
    g = m.groupby("band_index")
    return pd.DataFrame({
        "tc_tmean_c": g["tc_tmean_c"].mean(),
        "era5_t2m_c": g["era5_t2m_c"].mean(),
        "tc_pr_mm": g["tc_pr_mm"].mean(),
        "chirps_pr_mm": g["chirps_pr_mm"].mean(),
        "era5_tp_mm": g["era5_tp_mm"].mean(),
        "tc_swe_mm": g["tc_swe_mm"].mean(),
        "era5_swe_mm": g["era5_swe_mm"].mean(),
    })
