"""Phase 4 — build the zone x month panel, flag quality, impute low-quality SCF/FSC.

Outputs:
    data/processed/panel.parquet (+ panel.csv)
    reports/tables/quality_report.csv
    reports/tables/missingness_report.csv

Rules:
    * No leakage: climatology baselines use TRAIN years (2001-2018) only.
    * Test set 2019-2024 is never used to fit climatology/anomalies.
    * low_quality = (valid_frac < min_valid_frac) OR (cov_frac < 0.5).
    * Imputation: single-month gaps -> linear interp within the zone; longer gaps
      -> zone monthly climatology (2001-2018, good months). If a zone-month has
      < MIN_GOOD_YEARS good years, fall back to the band's pooled climatology.
    * Original kept in scf_raw/fsc_raw; scf_imputed=1 on imputed rows.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from gee.ee_utils import load_config  # noqa: E402

_CFG = load_config()
_START = int(str(_CFG["study_period"]["start"])[:4])    # 2001
_END = int(str(_CFG["study_period"]["end"])[:4])        # 2024
_TEST = int(str(_CFG["test_start"])[:4])                # 2019
_N_MONTHS = (_END - _START + 1) * 12                    # 288

TRAIN_YEARS = range(_START, _TEST)   # 2001-2018 inclusive (test = 2019-2024)
MIN_GOOD_YEARS = 5                # below this -> band-pooled climatology fallback
COV_FRAC_MIN = 0.5
GATE_FRAC = 0.10                  # stop if low_quality exceeds this share of rows

_SNOW_COLS = ["snow_px_days", "valid_px_days", "total_px_days", "scf", "valid_frac",
              "n_terra_days", "n_aqua_fill_days", "aqua_available", "covered_px",
              "cov_frac", "fsc", "snow_terra_px_days", "valid_terra_px_days",
              "scf_terra", "n_terra_images", "n_aqua_images"]
_DRIVER_COLS = ["tmmx_c", "tmmn_c", "tc_pr_mm", "tc_swe_mm", "chirps_pr_mm",
                "era5_t2m_c", "era5_snowfall_mm", "era5_swe_mm", "era5_tp_mm"]
_TERRAIN_COLS = ["elev_mean", "elev_std", "slope_mean", "northness", "eastness"]


# --------------------------------------------------------------------------- #
# Load & assemble
# --------------------------------------------------------------------------- #
def _read_years(prefix: str, years: range) -> pd.DataFrame:
    frames = []
    for y in years:
        p = _REPO_ROOT / "data" / "raw" / f"{prefix}_{y}.csv"
        frames.append(pd.read_csv(p))
    return pd.concat(frames, ignore_index=True)


def _zone_metadata(cfg: dict[str, Any]) -> pd.DataFrame:
    zt = pd.read_csv(_REPO_ROOT / "reports" / "tables" / "zone_table.csv")
    meta = zt[["zone_id", "basin_index", "band_index", "n_pixels", "area_km2"]].copy()
    names = {int(k): v for k, v in (cfg.get("subbasin_names") or {}).items()}
    meta["name"] = meta["basin_index"].map(names)
    return meta


def build_panel(cfg: dict[str, Any]) -> pd.DataFrame:
    """Full 42-zone x 288-month grid joined with snow, drivers, metadata, flags."""
    years = range(_START, _END + 1)
    snow = _read_years("snow", years)
    drivers = _read_years("drivers", years)

    keys = ["zone_id", "year", "month"]
    df = snow[keys + _SNOW_COLS].merge(
        drivers[keys + _DRIVER_COLS + _TERRAIN_COLS], on=keys, how="outer")

    # Full grid so any absent zone-month surfaces as NaN.
    zones = sorted(df["zone_id"].unique())
    grid = pd.MultiIndex.from_product(
        [zones, range(_START, _END + 1), range(1, 13)], names=keys).to_frame(index=False)
    df = grid.merge(df, on=keys, how="left")

    meta = _zone_metadata(cfg)
    df = df.merge(meta, on="zone_id", how="left")
    df["in_model"] = ~df["zone_id"].isin(cfg.get("exclude_zones") or [])
    df["date"] = pd.to_datetime(dict(year=df["year"], month=df["month"], day=1))

    # Derived temperature + anomalies vs each zone's 2001-2018 monthly mean.
    df["tc_tmean_c"] = (df["tmmx_c"] + df["tmmn_c"]) / 2.0
    df = _add_anomaly(df, "era5_t2m_c", "era5_t2m_anom")
    df = _add_anomaly(df, "tc_tmean_c", "tc_tmean_anom")

    # Quality flags.
    vmin = float(cfg["min_valid_frac"])
    df["fail_valid"] = df["valid_frac"] < vmin
    df["fail_cov"] = df["cov_frac"] < COV_FRAC_MIN
    df["low_quality"] = df["fail_valid"] | df["fail_cov"]
    return df.sort_values(["zone_id", "date"]).reset_index(drop=True)


def _add_anomaly(df: pd.DataFrame, col: str, out: str) -> pd.DataFrame:
    base = (df[df["year"].isin(TRAIN_YEARS)]
            .groupby(["zone_id", "month"])[col].mean().rename("_base"))
    df = df.merge(base, on=["zone_id", "month"], how="left")
    df[out] = df[col] - df["_base"]
    return df.drop(columns="_base")


# --------------------------------------------------------------------------- #
# Quality report + gate
# --------------------------------------------------------------------------- #
def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Counts failing (a) valid_frac, (b) cov_frac, (c) either, by month x band."""
    g = df.groupby(["month", "band_index"])
    rep = pd.DataFrame({
        "n_rows": g.size(),
        "fail_valid_frac": g["fail_valid"].sum(),
        "fail_cov_frac": g["fail_cov"].sum(),
        "fail_either": g["low_quality"].sum(),
    }).reset_index()
    return rep


# --------------------------------------------------------------------------- #
# Imputation
# --------------------------------------------------------------------------- #
def _climatologies(df: pd.DataFrame, col: str) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Zone (mean,count) and band-pooled climatology from 2001-2018 good months."""
    good = df[(~df["low_quality"]) & (df["year"].isin(TRAIN_YEARS))]
    zc = good.groupby(["zone_id", "month"])[col].agg(["mean", "count"])
    bc = good.groupby(["band_index", "month"])[col].mean()
    return zc["mean"], zc["count"], bc


def impute_column(df: pd.DataFrame, col: str) -> tuple[pd.Series, pd.Series]:
    """Return (filled values, method) for `col` over low_quality rows.

    method in {"", "interp", "climatology", "band_fallback"}.
    """
    zmean, zcount, bmean = _climatologies(df, col)
    filled = df[col].astype(float).copy()
    method = pd.Series("", index=df.index)

    for _, idx in df.groupby("zone_id").groups.items():
        sub = df.loc[idx].sort_values("date")
        lq = sub["low_quality"].to_numpy()
        s = sub[col].astype(float).where(~sub["low_quality"])
        # single-month gaps only (one consecutive NaN, no extrapolation at edges)
        interp = s.interpolate(method="linear", limit=1, limit_area="inside")
        for pos, ridx in enumerate(sub.index):
            if not lq[pos]:
                continue
            if pd.notna(interp.loc[ridx]):
                filled.loc[ridx] = interp.loc[ridx]
                method.loc[ridx] = "interp"
                continue
            zid = sub.loc[ridx, "zone_id"]
            mo = sub.loc[ridx, "month"]
            band = sub.loc[ridx, "band_index"]
            if zcount.get((zid, mo), 0) >= MIN_GOOD_YEARS and pd.notna(zmean.get((zid, mo))):
                filled.loc[ridx] = zmean[(zid, mo)]
                method.loc[ridx] = "climatology"
            else:
                filled.loc[ridx] = bmean.get((band, mo), np.nan)
                method.loc[ridx] = "band_fallback"
    return filled, method


def impute_panel(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Impute scf and fsc on low_quality rows; return (panel, missingness report)."""
    df = df.copy()
    df["scf_raw"] = df["scf"]
    df["fsc_raw"] = df["fsc"]

    scf_filled, scf_method = impute_column(df, "scf")
    fsc_filled, _ = impute_column(df, "fsc")
    df["scf"] = scf_filled
    df["fsc"] = fsc_filled
    df["scf_imputed"] = df["low_quality"].astype(int)
    df["impute_method"] = scf_method

    # Driver gaps (should be rare/none): report, fill by interp then train-year clim.
    driver_gaps = {c: int(df[c].isna().sum()) for c in _DRIVER_COLS if df[c].isna().any()}
    for c in driver_gaps:
        df[c] = _fill_driver(df, c)

    # Missingness report by month-of-year x band.
    rep = (df.assign(interp=(df["impute_method"] == "interp"),
                     clim=(df["impute_method"] == "climatology"),
                     bandfb=(df["impute_method"] == "band_fallback"))
           .groupby(["month", "band_index"])
           .agg(n_rows=("scf", "size"),
                n_imputed=("scf_imputed", "sum"),
                n_interp=("interp", "sum"),
                n_climatology=("clim", "sum"),
                n_band_fallback=("bandfb", "sum"))
           .reset_index())
    rep.attrs["driver_gaps"] = driver_gaps
    return df, rep


def _fill_driver(df: pd.DataFrame, col: str) -> pd.Series:
    good = df[df["year"].isin(TRAIN_YEARS)]
    clim = good.groupby(["zone_id", "month"])[col].mean()
    out = df[col].astype(float).copy()
    for _, idx in df.groupby("zone_id").groups.items():
        sub = df.loc[idx].sort_values("date")
        s = sub[col].astype(float).interpolate(method="linear", limit=1, limit_area="inside")
        for ridx in sub.index:
            if pd.isna(out.loc[ridx]):
                v = s.loc[ridx]
                if pd.isna(v):
                    v = clim.get((sub.loc[ridx, "zone_id"], sub.loc[ridx, "month"]), np.nan)
                out.loc[ridx] = v
    return out


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def load_panel() -> pd.DataFrame:
    """Load the saved processed panel (for the notebook / modelling)."""
    return pd.read_parquet(_REPO_ROOT / "data" / "processed" / "panel.parquet")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4 — build panel + impute.")
    parser.add_argument("--report-only", action="store_true",
                        help="print the quality report + gate check, do not save")
    parser.add_argument("--force", action="store_true",
                        help="proceed past the 10%% low_quality gate")
    args = parser.parse_args()

    cfg = load_config()
    df = build_panel(cfg)
    n = len(df)
    print(f"panel rows: {n}  (expect 42 x {_N_MONTHS} = {42 * _N_MONTHS})")

    rep = quality_report(df)
    tables = _REPO_ROOT / "reports" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    rep.to_csv(tables / "quality_report.csv", index=False)

    n_low = int(df["low_quality"].sum())
    frac = n_low / n
    print(f"low_quality rows: {n_low} ({frac:.1%})  "
          f"[fail_valid={int(df['fail_valid'].sum())}, fail_cov={int(df['fail_cov'].sum())}]")
    print("\nby month-of-year (fail_either):")
    moy = df.groupby("month")["low_quality"].agg(["size", "sum"])
    for m, row in moy.iterrows():
        print(f"  month {m:>2}: {int(row['sum']):>4} / {int(row['size'])}")
    print("\nby band (fail_either):")
    bnd = df.groupby("band_index")["low_quality"].agg(["size", "sum"])
    for b, row in bnd.iterrows():
        print(f"  band {b}: {int(row['sum']):>4} / {int(row['size'])}")

    if frac > GATE_FRAC and not args.force:
        print(f"\n** GATE: low_quality {frac:.1%} > {GATE_FRAC:.0%}. "
              f"Stopping before imputation. Review reports/tables/quality_report.csv "
              f"and re-run with --force once thresholds are confirmed. **")
        return
    if args.report_only:
        print("\n(report-only; not saving)")
        return

    df, miss = impute_panel(df)
    miss.to_csv(tables / "missingness_report.csv", index=False)
    fb = int(miss["n_band_fallback"].sum())
    print(f"\nimputed scf rows: {int(df['scf_imputed'].sum())}  "
          f"(interp={int(miss['n_interp'].sum())}, "
          f"climatology={int(miss['n_climatology'].sum())}, band_fallback={fb})")
    print(f"driver gaps: {miss.attrs.get('driver_gaps') or 'none'}")

    out = _REPO_ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "panel.parquet", index=False)
    df.to_csv(out / "panel.csv", index=False)
    print(f"saved {out / 'panel.parquet'} and panel.csv  ({len(df)} rows, {df.shape[1]} cols)")


if __name__ == "__main__":
    main()
