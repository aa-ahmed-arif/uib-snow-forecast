"""Phase 5 — feature construction for SCF forecasting (setups F and D).

Rows = in_model zone x origin month t x lead h in {1,2,3}; target y = scf(t+h).
Setup F (forecast): uses only data up to and including t. Setup D (diagnostic,
twin-only) = F + target-month temperature/precipitation (never target-month
SWE/snowfall — the twin perturbs temperature only).

Fold-dependent pieces (target climatology, y_anom) are added by `FoldClimatology`,
fit on training years/good months only — never here. Input temperature anomalies
use the fixed 2001-2018 panel baseline (documented, test-clean).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from gee.ee_utils import load_config  # noqa: E402

LEADS = (1, 2, 3)
_WINTER_MONTHS = (12, 1, 2)   # B5 target exclusion window
_EXCLUDE_BAND = 5
_MIN_GOOD_YEARS = 5           # zone-month climatology needs >= this many good years

# Feature columns created below (Setup F). Setup D adds the tgt_* columns.
FEATURES_F: list[str] = []   # filled by _register
_TGT_COLS: list[str] = []


def _register(cols: list[str], names: list[str]) -> None:
    for n in names:
        if n not in cols:
            cols.append(n)


# --------------------------------------------------------------------------- #
# Origin-time features (functions of data up to and including t)
# --------------------------------------------------------------------------- #
def _origin_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Add origin-time (t) features to a per-zone, date-sorted copy of the panel."""
    df = panel[panel["in_model"]].sort_values(["zone_id", "date"]).copy()
    g = df.groupby("zone_id", sort=False)
    feat: list[str] = []

    # --- snow state (filled scf as input; imputed flags kept) ---
    df["scf_t"] = df["scf"]
    df["scf_imp_t"] = df["scf_imputed"]
    df["scf_l1"] = g["scf"].shift(1)
    df["scf_l2"] = g["scf"].shift(2)
    df["scf_imp_l1"] = g["scf_imputed"].shift(1)
    df["scf_imp_l2"] = g["scf_imputed"].shift(2)
    df["scf_3m_mean"] = g["scf"].transform(lambda s: s.rolling(3).mean())
    df["scf_slope"] = (df["scf_t"] - df["scf_l2"]) / 2.0
    _register(feat, ["scf_t", "scf_imp_t", "scf_l1", "scf_l2",
                     "scf_imp_l1", "scf_imp_l2", "scf_3m_mean", "scf_slope"])

    # --- temperature (value + anomaly at t, t-1; positive degree-months t-2..t) ---
    for src in ("era5_t2m_c", "tc_tmean_c", "era5_t2m_anom", "tc_tmean_anom"):
        df[f"{src}_t"] = df[src]
        df[f"{src}_l1"] = g[src].shift(1)
        _register(feat, [f"{src}_t", f"{src}_l1"])
    df["pdm_era5_3m"] = g["era5_t2m_c"].transform(
        lambda s: s.clip(lower=0).rolling(3).sum())
    df["pdm_tc_3m"] = g["tc_tmean_c"].transform(
        lambda s: s.clip(lower=0).rolling(3).sum())
    _register(feat, ["pdm_era5_3m", "pdm_tc_3m"])

    # --- precipitation (t, 3-month sum, water-year cumulative since 1 Oct) ---
    df["wy"] = np.where(df["month"] >= 10, df["year"], df["year"] - 1)
    for src in ("chirps_pr_mm", "tc_pr_mm", "era5_tp_mm"):
        df[f"{src}_t"] = df[src]
        df[f"{src}_3m"] = g[src].transform(lambda s: s.rolling(3).sum())
        df[f"{src}_wycum"] = df.groupby(["zone_id", "wy"])[src].cumsum()
        _register(feat, [f"{src}_t", f"{src}_3m", f"{src}_wycum"])
    df["era5_snowfall_t"] = df["era5_snowfall_mm"]
    df["era5_snowfall_3m"] = g["era5_snowfall_mm"].transform(
        lambda s: s.rolling(3).sum())
    _register(feat, ["era5_snowfall_t", "era5_snowfall_3m"])

    # --- snowpack (SWE at t, change t-1 -> t) ---
    for src in ("era5_swe_mm", "tc_swe_mm"):
        df[f"{src}_t"] = df[src]
        df[f"{src}_d1"] = g[src].diff(1)
        _register(feat, [f"{src}_t", f"{src}_d1"])

    # --- static terrain + basin one-hot ---
    static = ["band_index", "elev_mean", "elev_std", "slope_mean",
              "northness", "eastness", "area_km2"]
    _register(feat, static)
    basins = sorted(df["basin_index"].unique())
    for b in basins:
        df[f"basin_{b}"] = (df["basin_index"] == b).astype(int)
        _register(feat, [f"basin_{b}"])

    # --- interactions ---
    df["int_tmean_elev"] = df["tc_tmean_c"] * df["elev_mean"]
    df["int_swe_tanom"] = df["era5_swe_mm"] * df["era5_t2m_anom"]
    _register(feat, ["int_tmean_elev", "int_swe_tanom"])

    global FEATURES_F
    FEATURES_F = feat
    return df


def _calendar(month: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({
        "sin_month": np.sin(2 * np.pi * month / 12),
        "cos_month": np.cos(2 * np.pi * month / 12),
        "months_since_oct": (month - 10) % 12,
    }, index=month.index)


# --------------------------------------------------------------------------- #
# Row table (origin x lead) with targets
# --------------------------------------------------------------------------- #
def make_rows(panel: pd.DataFrame, setup: str = "F") -> pd.DataFrame:
    """One row per (zone, origin t, lead h) with target scf(t+h) and features."""
    if setup not in ("F", "D"):
        raise ValueError("setup must be 'F' or 'D'")
    base = _origin_features(panel)
    g = base.groupby("zone_id", sort=False)

    out = []
    for h in LEADS:
        r = base.copy()
        r["lead"] = h
        r["target"] = g["scf"].shift(-h)
        r["target_imputed"] = g["scf_imputed"].shift(-h)
        r["target_date"] = g["date"].shift(-h)
        r["target_month"] = r["target_date"].dt.month
        r["target_year"] = r["target_date"].dt.year
        # same month last year relative to the target
        r["scf_tph12"] = g["scf"].shift(12 - h)
        r["scf_imp_tph12"] = g["scf_imputed"].shift(12 - h)

        cal = _calendar(r["target_month"])
        for c in cal.columns:
            r[c] = cal[c]

        if setup == "D":
            _add_diagnostic(r, g, h)
        out.append(r)

    rows = pd.concat(out, ignore_index=True)
    _register(FEATURES_F, ["scf_tph12", "scf_imp_tph12",
                           "sin_month", "cos_month", "months_since_oct"])

    band = rows["band_index"]
    rows["eligible"] = (
        rows["target"].notna()
        & (rows["target_imputed"] == 0)
        & ~((band == _EXCLUDE_BAND) & rows["target_month"].isin(_WINTER_MONTHS))
    )
    return rows


def _add_diagnostic(r: pd.DataFrame, g: Any, h: int) -> None:
    """Setup-D-only target-month temperature/precipitation (never SWE/snowfall)."""
    r["tgt_tc_tmean"] = g["tc_tmean_c"].shift(-h)
    r["tgt_tc_tmax"] = g["tmmx_c"].shift(-h)
    r["tgt_tc_tmin"] = g["tmmn_c"].shift(-h)
    r["tgt_tc_tmean_anom"] = g["tc_tmean_anom"].shift(-h)
    r["tgt_era5_t2m"] = g["era5_t2m_c"].shift(-h)
    r["tgt_era5_t2m_anom"] = g["era5_t2m_anom"].shift(-h)
    # positive degree-months over the forecast window t+1..t+h (perturbable forcing)
    pdm = sum(g["tc_tmean_c"].shift(-k).clip(lower=0) for k in range(1, h + 1))
    r["tgt_pdm_tc_fwd"] = pdm.values
    r["tgt_chirps_pr"] = g["chirps_pr_mm"].shift(-h)
    r["tgt_tc_pr"] = g["tc_pr_mm"].shift(-h)
    r["tgt_era5_tp"] = g["era5_tp_mm"].shift(-h)
    _register(_TGT_COLS, ["tgt_tc_tmean", "tgt_tc_tmax", "tgt_tc_tmin",
                          "tgt_tc_tmean_anom", "tgt_era5_t2m", "tgt_era5_t2m_anom",
                          "tgt_pdm_tc_fwd", "tgt_chirps_pr", "tgt_tc_pr", "tgt_era5_tp"])


def feature_columns(setup: str = "F") -> list[str]:
    """Feature column names for a setup (call after make_rows)."""
    if setup == "F":
        return list(FEATURES_F)
    return list(FEATURES_F) + list(_TGT_COLS)


# --------------------------------------------------------------------------- #
# Fold-dependent climatology (fit on train years / good months only)
# --------------------------------------------------------------------------- #
class FoldClimatology:
    """SCF climatology clim(zone, month) from training good months; adds y_anom.

    `fit` takes the PANEL and the fold's training target years so no test/val year
    information leaks in. A zone-month with fewer than MIN_GOOD_YEARS good years
    falls back to the band-pooled climatology (same rule as Phase 4 imputation),
    so clim_origin / clim_target are always available and every baseline/model is
    scored on an identical row set.
    """

    def __init__(self) -> None:
        self.zone_mean_: dict[tuple[int, int], float] = {}
        self.zone_count_: dict[tuple[int, int], int] = {}
        self.band_mean_: dict[tuple[int, int], float] = {}
        self.train_years_: tuple[int, ...] = ()

    def fit(self, panel: pd.DataFrame, train_years: list[int]) -> "FoldClimatology":
        self.train_years_ = tuple(sorted(train_years))
        good = panel[(panel["in_model"]) & (panel["scf_imputed"] == 0)
                     & (panel["year"].isin(train_years))]
        zc = good.groupby(["zone_id", "month"])["scf"].agg(["mean", "count"])
        self.zone_mean_ = zc["mean"].to_dict()
        self.zone_count_ = zc["count"].astype(int).to_dict()
        self.band_mean_ = good.groupby(["band_index", "month"])["scf"].mean().to_dict()
        return self

    def _lookup(self, zone: pd.Series, month: pd.Series) -> pd.Series:
        vals = []
        for z, m in zip(zone, month):
            if self.zone_count_.get((z, m), 0) >= _MIN_GOOD_YEARS and (z, m) in self.zone_mean_:
                vals.append(self.zone_mean_[(z, m)])
            else:
                vals.append(self.band_mean_.get((int(z) % 10, m), np.nan))
        return pd.Series(vals, index=zone.index)

    def transform(self, rows: pd.DataFrame) -> pd.DataFrame:
        rows = rows.copy()
        rows["clim_target"] = self._lookup(rows["zone_id"], rows["target_month"])
        rows["clim_origin"] = self._lookup(rows["zone_id"], rows["month"])
        rows["y_anom"] = rows["target"] - rows["clim_target"]
        return rows


if __name__ == "__main__":
    from src.preprocess import load_panel
    p = load_panel()
    rF = make_rows(p, "F")
    rD = make_rows(p, "D")
    print(f"rows F: {len(rF)}  eligible: {int(rF['eligible'].sum())}")
    print(f"features F: {len(feature_columns('F'))}  D: {len(feature_columns('D'))}")
    print("tgt cols:", _TGT_COLS)
