"""Phase 7 — FINAL TEST (2019-2024), run ONCE per the pre-registration.

Loads the tuned Setup-F models (refit on 2001-2018, in models/*.joblib), forms the
three baselines and the pre-declared ENSEMBLE (mean of the 4 tuned models), predicts
the untouched 2019-2024 targets, and reports metrics + significance on the identical
common / headline row set. The Setup-D XGBoost twin is reported separately.

No tuning, feature selection or model choice happens here — the protocol is fixed in
the pre-registration (README) before this file touches test data. random_state=42
throughout upstream.
"""
from __future__ import annotations

import datetime as dt
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

from src import baselines, evaluate, splits  # noqa: E402
from src.features import FoldClimatology, feature_columns, make_rows  # noqa: E402
from src.preprocess import load_panel  # noqa: E402

_TABLES = _REPO / "reports" / "tables"
_FIGS = _REPO / "reports" / "figures"
_MODELS = _REPO / "models"
MODEL_NAMES = ["ridge", "rf", "xgb", "svr"]
METHODS = ["persistence", "climatology", "damped_anomaly",
           "ridge", "rf", "xgb", "svr", "ensemble"]
_MELT = [4, 5, 6, 7, 8, 9]
BEST = "svr"            # CV-best forecast model (declared in pre-registration)


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
def predict_bundle(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    feats = bundle["feats"]
    if bundle["kind"] == "xgb":
        raw = bundle["model"].predict(bundle["imputer"].transform(df[feats]))
    else:
        raw = bundle["model"].predict(df[feats])
    raw = np.asarray(raw, dtype=float)          # xgb returns float32; unify to float64
    if bundle["target"] == "anom":
        raw = df["clim_target"].to_numpy() + raw
    return np.clip(raw, 0.0, 1.0)


def build_test_frame() -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Setup-F test rows with all predictions, plus Setup-D twin test rows."""
    panel = load_panel()
    fc = FoldClimatology().fit(panel, splits.TRAIN_POOL)

    rowsF = make_rows(panel, "F")           # populates FEATURES_F
    featsF = feature_columns("F")
    rF = fc.transform(rowsF)
    teF = rF[splits.test_mask(rF)].copy()
    trF = rF[splits.split_mask(rF, splits.TRAIN_POOL)]

    # baselines
    rho = baselines.fit_rho(trF)
    teF["pred_persistence"] = baselines.persistence(teF)
    teF["pred_climatology"] = baselines.climatology(teF)
    teF["pred_damped_anomaly"] = baselines.damped_anomaly(teF, rho)

    # tuned models (loaded from saved 2001-2018 refits)
    for m in MODEL_NAMES:
        teF[f"pred_{m}"] = np.nan
        for h in (1, 2, 3):
            b = joblib.load(_MODELS / f"F_{m}_h{h}.joblib")
            sub = teF[teF["lead"] == h]
            teF.loc[sub.index, f"pred_{m}"] = predict_bundle(b, sub)
    teF["pred_ensemble"] = np.clip(
        teF[[f"pred_{m}" for m in MODEL_NAMES]].mean(axis=1).to_numpy(), 0.0, 1.0)

    # Setup-D XGB twin
    rowsD = make_rows(panel, "D")
    featsD = feature_columns("D")
    rD = fc.transform(rowsD)
    teD = rD[splits.test_mask(rD)].copy()
    teD["pred_dxgb"] = np.nan
    for h in (1, 2, 3):
        b = joblib.load(_MODELS / f"D_xgb_h{h}.joblib")
        sub = teD[teD["lead"] == h]
        teD.loc[sub.index, "pred_dxgb"] = predict_bundle(b, sub)

    n_common = int(len(teF))
    return teF, teD, n_common


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _headline(df: pd.DataFrame) -> pd.DataFrame:
    return df[~((df["band_index"] == 1) & df["target_month"].isin(_MELT))]


def pooled_table(teF: pd.DataFrame, teD: pd.DataFrame) -> pd.DataFrame:
    """Overall + per-lead RMSE/MAE/R2/bias/NSE/SS on the headline set (+ all-rows)."""
    dmp = "pred_damped_anomaly"
    clm = "pred_climatology"
    rows = []
    for scope, sel in [("headline", _headline(teF)), ("all", teF)]:
        for lead in ["all", 1, 2, 3]:
            sub = sel if lead == "all" else sel[sel["lead"] == lead]
            y = sub["target"].to_numpy()
            mse_d = evaluate.metrics(y, sub[dmp].to_numpy())["mse"]
            mse_c = evaluate.metrics(y, sub[clm].to_numpy())["mse"]
            for m in METHODS:
                mt = evaluate.metrics(y, sub[f"pred_{m}"].to_numpy())
                rows.append({"scope": scope, "lead": lead, "method": m, "n": mt["n"],
                             "rmse": mt["rmse"], "mae": mt["mae"], "r2": mt["r2"],
                             "bias": mt["bias"], "nse": mt["nse"],
                             "ss_vs_climatology": evaluate.skill_score(mt["mse"], mse_c),
                             "ss_vs_damped": evaluate.skill_score(mt["mse"], mse_d)})
            # twin (headline/all, per lead) reported separately
            yD = teD if lead == "all" else teD[teD["lead"] == lead]
            if scope == "headline":
                yD = _headline(yD)
            yv = yD["target"].to_numpy()
            mtd = evaluate.metrics(yv, yD["pred_dxgb"].to_numpy())
            rows.append({"scope": scope, "lead": lead, "method": "D_xgb_twin",
                         "n": mtd["n"], "rmse": mtd["rmse"], "mae": mtd["mae"],
                         "r2": mtd["r2"], "bias": mtd["bias"], "nse": mtd["nse"],
                         "ss_vs_climatology": np.nan, "ss_vs_damped": np.nan})
    return pd.DataFrame(rows)


def by_group_table(teF: pd.DataFrame) -> pd.DataFrame:
    df = teF.copy()
    df["season"] = np.where(df["target_month"].isin([10, 11, 12, 1, 2, 3]),
                            "Oct-Mar", "Apr-Sep")
    dmp, clm, per = "pred_damped_anomaly", "pred_climatology", "pred_persistence"
    allp = [f"pred_{m}" for m in METHODS]
    out = []
    for (lead, band, season), grp in df.groupby(["lead", "band_index", "season"]):
        g = grp[evaluate.common_mask(grp, allp)]
        y = g["target"].to_numpy()
        mse_d = evaluate.metrics(y, g[dmp].to_numpy())["mse"]
        mse_c = evaluate.metrics(y, g[clm].to_numpy())["mse"]
        mse_p = evaluate.metrics(y, g[per].to_numpy())["mse"]
        for m in METHODS:
            mt = evaluate.metrics(y, g[f"pred_{m}"].to_numpy())
            out.append({"lead": lead, "band": band, "season": season, "method": m,
                        "headline": evaluate.is_headline(band, season),
                        **{k: mt[k] for k in ("n", "rmse", "mae", "r2", "bias", "nse")},
                        "ss_vs_persistence": evaluate.skill_score(mt["mse"], mse_p),
                        "ss_vs_climatology": evaluate.skill_score(mt["mse"], mse_c),
                        "ss_vs_damped": evaluate.skill_score(mt["mse"], mse_d)})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- #
# Significance: moving-block bootstrap over years + Diebold-Mariano
# --------------------------------------------------------------------------- #
def block_bootstrap_drmse(sub, pred_col, ref_col, n=1000, L=2, seed=42):
    rng = np.random.default_rng(seed)
    yr = sub["target_year"].to_numpy()
    y = sub["target"].to_numpy()
    e_m = (sub[pred_col].to_numpy() - y) ** 2
    e_r = (sub[ref_col].to_numpy() - y) ** 2
    uyears = sorted(sub["target_year"].unique())
    k = len(uyears)
    masks = {yy: (yr == yy) for yy in uyears}
    drs = []
    for _ in range(n):
        chosen = []
        while len(chosen) < k:
            s = int(rng.integers(0, k))
            chosen += [uyears[(s + i) % k] for i in range(L)]
        chosen = chosen[:k]
        sm = sr = cnt = 0.0
        for yy in chosen:
            mk = masks[yy]
            sm += e_m[mk].sum(); sr += e_r[mk].sum(); cnt += mk.sum()
        if cnt:
            drs.append(np.sqrt(sm / cnt) - np.sqrt(sr / cnt))
    drs = np.array(drs)
    return float(np.percentile(drs, 2.5)), float(np.percentile(drs, 97.5))


def diebold_mariano(sub, pred_col, ref_col, h):
    from scipy import stats
    y = sub["target"].to_numpy()
    d = (sub[pred_col].to_numpy() - y) ** 2 - (sub[ref_col].to_numpy() - y) ** 2
    s = sub.assign(_d=d).groupby(["target_year", "target_month"])["_d"].mean()
    d = s.sort_index().to_numpy()
    T = len(d)
    if T < 3:
        return np.nan, np.nan, T
    dbar = d.mean()
    lag = max(h - 1, 0)
    g0 = np.mean((d - dbar) ** 2)
    lrv = g0
    for L in range(1, lag + 1):
        cov = np.mean((d[L:] - dbar) * (d[:-L] - dbar))
        lrv += 2 * (1 - L / (lag + 1)) * cov
    if lrv <= 0:
        lrv = g0
    dm = dbar / np.sqrt(lrv / T)
    hln = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    dm_adj = dm * hln
    p = float(2 * stats.t.cdf(-abs(dm_adj), df=T - 1))
    return float(dm_adj), p, T


def significance_table(teF: pd.DataFrame) -> pd.DataFrame:
    hl = _headline(teF)
    rows = []
    for m in ["ridge", "rf", "xgb", "svr", "ensemble"]:
        for h in (1, 2, 3):
            sub = hl[hl["lead"] == h]
            y = sub["target"].to_numpy()
            rmse_m = np.sqrt(np.mean((sub[f"pred_{m}"].to_numpy() - y) ** 2))
            rmse_d = np.sqrt(np.mean((sub["pred_damped_anomaly"].to_numpy() - y) ** 2))
            lo, hi = block_bootstrap_drmse(sub, f"pred_{m}", "pred_damped_anomaly")
            dm, p, T = diebold_mariano(sub, f"pred_{m}", "pred_damped_anomaly", h)
            rows.append({"model": m, "lead": h, "rmse_model": rmse_m,
                         "rmse_damped": rmse_d, "dRMSE": rmse_m - rmse_d,
                         "ci95_low": lo, "ci95_high": hi, "dm_stat": dm,
                         "dm_p": p, "dm_n_months": T})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _fig_rmse_vs_lead(pooled: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hl = pooled[(pooled["scope"] == "headline") & (pooled["lead"].astype(str) != "all")]
    hl = hl.assign(lead=hl["lead"].astype(int))
    fig, ax = plt.subplots(figsize=(3.5, 2.6), dpi=300)
    # persistence omitted from the axes (off-scale); its values go in the caption.
    styles = {"climatology": ("0.4", "--", 1.2), "damped_anomaly": ("k", "-", 2.4),
              "ridge": ("#4C72B0", "-", 1.2), "rf": ("#55A868", "-", 1.2),
              "xgb": ("#C44E52", "-", 1.2), "svr": ("#8172B2", "-", 1.2),
              "ensemble": ("#CCB974", "-", 2.4)}
    for m, (c, ls, lw) in styles.items():
        s = hl[hl["method"] == m].sort_values("lead")
        ax.plot(s["lead"], s["rmse"], ls, color=c, lw=lw, marker="o", ms=3, label=m)
    ax.set_xlabel("lead (months)"); ax.set_ylabel("test RMSE (headline)")
    ax.set_xticks([1, 2, 3]); ax.legend(fontsize=5, ncol=2, frameon=False)
    fig.tight_layout(); fig.savefig(_FIGS / "test_rmse_vs_lead.png"); plt.close(fig)


def _fig_ss_heatmap(by_group: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = by_group[(by_group["method"] == BEST) & (by_group["headline"])]
    piv = g.groupby(["band", "lead"])["ss_vs_damped"].mean().unstack("lead")
    piv = piv.reindex(index=[1, 2, 3, 4, 5], columns=[1, 2, 3])
    fig, ax = plt.subplots(figsize=(3.5, 2.6), dpi=300)
    im = ax.imshow(piv.to_numpy(), cmap="RdBu", vmin=-0.3, vmax=0.3, aspect="auto")
    ax.set_xticks(range(3)); ax.set_xticklabels([1, 2, 3])
    ax.set_yticks(range(5)); ax.set_yticklabels([1, 2, 3, 4, 5])
    ax.set_xlabel("lead (months)"); ax.set_ylabel("elevation band")
    for i in range(5):
        for j in range(3):
            v = piv.to_numpy()[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5,
                        color="k")
    ax.set_title(f"{BEST.upper()} skill vs damped (headline)", fontsize=6)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(_FIGS / "test_ss_vs_damped_heatmap.png"); plt.close(fig)


def _pick_zones(teF: pd.DataFrame) -> dict[int, int]:
    """One well-observed zone per band (1 low, 3 mid, 5 high) at h=1."""
    h1 = teF[teF["lead"] == 1]
    chosen = {}
    for band in (1, 3, 5):
        cand = h1[h1["band_index"] == band]
        if len(cand):
            chosen[band] = int(cand["zone_id"].value_counts().idxmax())
    return chosen


def _fig_timeseries(teF: pd.DataFrame, zones: dict[int, int]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h1 = teF[teF["lead"] == 1].copy()
    h1["date"] = pd.to_datetime(dict(year=h1["target_year"], month=h1["target_month"],
                                     day=1))
    # full monthly axis so missing / excluded months become gaps (NaN), not lines
    # drawn straight across them
    full = pd.date_range(h1["date"].min(), h1["date"].max(), freq="MS")
    bands = sorted(zones)
    fig, axes = plt.subplots(len(bands), 1, figsize=(3.5, 4.4), dpi=300, sharex=True)
    for ax, band in zip(np.atleast_1d(axes), bands):
        z = zones[band]
        s = (h1[h1["zone_id"] == z].sort_values("date")
             .set_index("date").reindex(full))
        ax.plot(full, s["target"], "k-", lw=1.1, marker="o", ms=2, label="observed")
        ax.plot(full, s[f"pred_{BEST}"], "-", color="#8172B2", lw=1.0,
                label=BEST.upper())
        ax.plot(full, s["pred_ensemble"], "-", color="#CCB974", lw=1.0,
                label="ensemble")
        ax.plot(full, s["pred_damped_anomaly"], "--", color="0.5", lw=0.9,
                label="damped")
        ax.set_ylabel(f"SCF\nband {band}", fontsize=6); ax.set_ylim(-0.05, 1.05)
        ax.tick_params(labelsize=5)
        ax.set_title(f"zone {z} (band {band})", fontsize=6)
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=5,
               frameon=False, bbox_to_anchor=(0.5, 1.005))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(_FIGS / "test_timeseries_zones.png", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def _git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=_REPO).decode().strip()[:12]
    except Exception:
        return "unknown"


def main() -> None:
    _FIGS.mkdir(parents=True, exist_ok=True)
    teF, teD, n_common = build_test_frame()

    pooled = pooled_table(teF, teD)
    by_group = by_group_table(teF)
    sig = significance_table(teF)

    pooled.round(4).to_csv(_TABLES / "test_results_pooled.csv", index=False)
    by_group.round(4).to_csv(_TABLES / "test_results_by_group.csv", index=False)
    sig.round(4).to_csv(_TABLES / "test_significance.csv", index=False)

    zones = _pick_zones(teF)
    _fig_rmse_vs_lead(pooled)
    _fig_ss_heatmap(by_group)
    _fig_timeseries(teF, zones)

    # append-only run log
    log = _TABLES / "test_run_log.csv"
    row = pd.DataFrame([{"timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                         "git_commit": _git_hash(), "methods": "+".join(METHODS),
                         "n_rows_common": n_common}])
    row.to_csv(log, mode="a", header=not log.exists(), index=False)

    # ---- console report ----
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("=== TEST (2019-2024) pooled headline RMSE ===")
    hp = pooled[(pooled["scope"] == "headline")].pivot(
        index="lead", columns="method", values="rmse")
    cols = [m for m in METHODS if m in hp.columns] + ["D_xgb_twin"]
    print(hp[cols].round(4).to_string())

    print("\n=== CV vs TEST overfit check (overall headline RMSE) ===")
    cvp = pd.read_csv(_TABLES / "cv_model_vs_baseline_pooled.csv")
    cv_all = cvp[cvp["lead"].astype(str) == "all"].iloc[0]
    test_all = pooled[(pooled["scope"] == "headline") & (pooled["lead"] == "all")]
    print(f"  {'method':>14} {'CV':>8} {'test':>8} {'d(test-CV)':>11}")
    for m in ["persistence", "climatology", "damped_anomaly", "ridge", "rf", "xgb", "svr"]:
        cvv = float(cv_all[m]) if m in cv_all.index else np.nan
        tv = float(test_all[test_all["method"] == m]["rmse"].iloc[0])
        print(f"  {m:>14} {cvv:>8.4f} {tv:>8.4f} {tv - cvv:>+11.4f}")
    tv_e = float(test_all[test_all["method"] == "ensemble"]["rmse"].iloc[0])
    print(f"  {'ensemble':>14} {'--':>8} {tv_e:>8.4f} {'(no CV)':>11}")

    print("\n=== Significance vs damped (headline, per lead) ===")
    print(sig[["model", "lead", "dRMSE", "ci95_low", "ci95_high", "dm_stat",
               "dm_p"]].round(4).to_string(index=False))

    print(f"\nrepresentative zones (low/mid/high): {zones}")
    print(f"n common test rows (all leads) = {n_common}")
    print("saved test_results_pooled.csv, test_results_by_group.csv, "
          "test_significance.csv, test_run_log.csv + 3 figures")


if __name__ == "__main__":
    main()
