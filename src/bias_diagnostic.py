"""Phase 7 bias diagnostic (explanatory only; NO model changes).

Tests the hypothesis: the tuned ML models learned an absolute-temperature -> SCF
relation, so warmer 2019-2024 test years pushed their predictions DOWN, but observed
SCF did not decline -> negative test bias that the (anomaly-based) baselines avoid.

Reads the frozen predictions from ``data/processed/test_predictions.parquet`` (built
by ``src/predictions.py``); no re-prediction. Train/test driver distributions come
from the panel. Outputs reports/tables/test_bias_diagnostic.csv (3 sections) + one
figure.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

from src import splits  # noqa: E402
from src.predictions import load_predictions  # noqa: E402
from src.preprocess import load_panel  # noqa: E402

_TABLES = _REPO / "reports" / "tables"
_FIGS = _REPO / "reports" / "figures"
_MELT = [4, 5, 6, 7, 8, 9]
DRIVERS = {"era5_t2m_c": "ERA5 t2m degC", "tc_tmean_c": "TC tmean degC",
           "era5_t2m_anom": "ERA5 t2m anom", "tc_tmean_anom": "TC tmean anom",
           "era5_swe_mm": "ERA5 SWE mm", "tc_swe_mm": "TC SWE mm",
           "chirps_pr_mm": "CHIRPS pr mm", "tc_pr_mm": "TC pr mm",
           "era5_tp_mm": "ERA5 tp mm"}
ML = ["ridge", "rf", "xgb", "svr", "ensemble"]
METHODS_ERR = ["climatology", "damped_anomaly", "ridge", "rf", "xgb", "svr", "ensemble"]


def season_of(month):
    return np.where(pd.Series(month).isin([10, 11, 12, 1, 2, 3]), "Oct-Mar", "Apr-Sep")


def main() -> None:
    # ---- 1. train vs test driver distributions, per band x season -----------
    panel = load_panel()
    p = panel[panel["in_model"]].copy()
    p["season"] = season_of(p["month"])
    p["split"] = np.where(p["year"].isin(splits.TRAIN_POOL), "train",
                          np.where(p["year"].isin(splits.TEST_YEARS), "test", "other"))
    p = p[p["split"].isin(["train", "test"])]

    dist_rows = []
    for drv, label in DRIVERS.items():
        for (band, season), grp in p.groupby(["band_index", "season"]):
            tr = grp[grp["split"] == "train"][drv].mean()
            te = grp[grp["split"] == "test"][drv].mean()
            dist_rows.append({"section": "dist_shift", "driver": label, "band": band,
                              "season": season, "train_mean": tr, "test_mean": te,
                              "delta_test_minus_train": te - tr})
    dist = pd.DataFrame(dist_rows)

    # ---- 2. test frame: error vs origin-month ERA5 t2m anomaly --------------
    teF = load_predictions()
    hl = teF[~((teF["band_index"] == 1) & teF["target_month"].isin(_MELT))].copy()
    tanom = "era5_t2m_anom_t"

    corr_rows = []
    for m in METHODS_ERR:
        err = hl[f"pred_{m}"].to_numpy() - hl["target"].to_numpy()
        for lead in ["all", 1, 2, 3]:
            mk = np.ones(len(hl), bool) if lead == "all" else (hl["lead"] == lead).to_numpy()
            x = hl[tanom].to_numpy()[mk]
            e = err[mk]
            ok = np.isfinite(x) & np.isfinite(e)
            r = float(np.corrcoef(x[ok], e[ok])[0, 1]) if ok.sum() > 2 else np.nan
            corr_rows.append({"section": "err_vs_origin_tanom_corr", "method": m,
                              "lead": lead, "pearson_r": r, "n": int(ok.sum())})
    corr = pd.DataFrame(corr_rows)

    # ---- 3. pooled headline test bias per method x lead ---------------------
    bias_rows = []
    for m in METHODS_ERR + ["persistence"]:
        err = hl[f"pred_{m}"].to_numpy() - hl["target"].to_numpy()
        for lead in ["all", 1, 2, 3]:
            mk = np.ones(len(hl), bool) if lead == "all" else (hl["lead"] == lead).to_numpy()
            bias_rows.append({"section": "model_bias", "method": m, "lead": lead,
                              "bias": float(np.nanmean(err[mk]))})
    bias = pd.DataFrame(bias_rows)

    out = pd.concat([dist, corr, bias], ignore_index=True)
    out.round(4).to_csv(_TABLES / "test_bias_diagnostic.csv", index=False)

    # ---- figure: (a) warm shift by band, (b) mean error vs origin t-anom ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 4.4), dpi=300)

    dd = dist[dist["driver"] == "ERA5 t2m anom"].pivot(
        index="band", columns="season", values="delta_test_minus_train")
    x = np.arange(len(dd)); w = 0.38
    ax1.bar(x - w / 2, dd["Apr-Sep"], w, label="Apr-Sep", color="#C44E52")
    ax1.bar(x + w / 2, dd["Oct-Mar"], w, label="Oct-Mar", color="#4C72B0")
    ax1.set_xticks(x); ax1.set_xticklabels([f"B{int(b)}" for b in dd.index], fontsize=6)
    ax1.set_ylabel("test - train t2m anom (degC)", fontsize=6)
    ax1.axhline(0, color="k", lw=0.5); ax1.tick_params(labelsize=6)
    ax1.legend(fontsize=5, frameon=False, title="season", title_fontsize=5)
    ax1.text(0.02, 0.98, "(a)", transform=ax1.transAxes, fontsize=7, va="top", fontweight="bold")

    hlb = hl.dropna(subset=[tanom]).copy()
    hlb["bin"] = pd.qcut(hlb[tanom], 8, duplicates="drop")
    centers = hlb.groupby("bin", observed=True)[tanom].mean()
    cols = {"climatology": "0.4", "damped_anomaly": "k", "xgb": "#C44E52",
            "svr": "#8172B2", "ensemble": "#CCB974"}
    for m, c in cols.items():
        e = (hlb[f"pred_{m}"] - hlb["target"])
        mean_e = e.groupby(hlb["bin"], observed=True).mean()
        ax2.plot(centers.to_numpy(), mean_e.to_numpy(), "-o", ms=2.5, lw=1.1,
                 color=c, label=m)
    ax2.axhline(0, color="k", lw=0.5)
    ax2.set_xlabel("origin-month ERA5 t2m anomaly (degC)", fontsize=6)
    ax2.set_ylabel("mean test error (pred - obs)", fontsize=6)
    ax2.tick_params(labelsize=6); ax2.legend(fontsize=5, frameon=False, ncol=2)
    ax2.text(0.02, 0.98, "(b)", transform=ax2.transAxes, fontsize=7, va="top", fontweight="bold")
    fig.tight_layout(); fig.savefig(_FIGS / "test_bias_diagnostic.png"); plt.close(fig)

    # ---- console ----
    pd.set_option("display.width", 200, "display.max_columns", 20)
    print("=== train vs test ERA5 t2m anomaly (degC), by band x season ===")
    print(dist[dist["driver"] == "ERA5 t2m anom"].pivot_table(
        index="band", columns="season",
        values="delta_test_minus_train").round(3).to_string())
    print("\n=== corr(test error, origin ERA5 t2m anomaly), headline, lead=all ===")
    print(corr[corr["lead"] == "all"][["method", "pearson_r", "n"]].round(3).to_string(index=False))
    print("\n=== pooled headline test bias (pred - obs), lead=all ===")
    print(bias[bias["lead"] == "all"][["method", "bias"]].round(4).to_string(index=False))
    print("\nsaved test_bias_diagnostic.csv + test_bias_diagnostic.png")


if __name__ == "__main__":
    main()
