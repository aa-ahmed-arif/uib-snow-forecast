"""Phase 9 — warming-sensitivity scenario twin (Setup-D XGB, h=1).

Descriptive, NOT a forecast or climate projection. The twin answers: given the
observed snowpack and origin-month state, how would next month's snow cover respond
if ONLY that target month were ΔT warmer? We shift the target-month TerraClimate and
ERA5 temperatures by ΔT, recompute every temperature-derived feature, and read the
change in predicted SCF. Snow state, SWE, precip and all origin-month inputs are held
at their observed values.

The headline twin is refit on ALL 2001-2024 with FIXED hyperparameters (no tuning /
selection / early stopping). The reported twin *skill* (test RMSE 0.085) comes from
the 2001-2018 model (Phase 7); this all-years model is for the sensitivity surface
only. A 2001-2018 twin is also built for robustness comparison.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

from src import evaluate, splits  # noqa: E402
from src.features import FoldClimatology, feature_columns, make_rows  # noqa: E402
from src.preprocess import load_panel  # noqa: E402

SEED = 42
_TABLES = _REPO / "reports" / "tables"
_FIGS = _REPO / "reports" / "figures"
_MODELS = _REPO / "models"
ALL_YEARS = list(range(2001, 2025))
DT_GRID = [0.0, 0.5, 1.0, 1.5, 2.0]
_MELT = [4, 5, 6, 7, 8, 9]

# target-month temperature features: 6 shift by +ΔT, pdm is recomputed from Tmean
SHIFT6 = ["tgt_tc_tmean", "tgt_tc_tmax", "tgt_tc_tmin", "tgt_era5_t2m",
          "tgt_tc_tmean_anom", "tgt_era5_t2m_anom"]
PDM = "tgt_pdm_tc_fwd"
TEMP7 = SHIFT6 + [PDM]


# --------------------------------------------------------------------------- #
# Config + twin construction
# --------------------------------------------------------------------------- #
def best_cfg() -> tuple[dict, int]:
    """Fixed XGB hyperparameters + best_iteration for the Setup-D h=1 twin."""
    bp = pd.read_csv(_TABLES / "best_params.csv")
    row = bp[(bp["setup"] == "D") & (bp["model"] == "xgb") & (bp["lead"] == 1)].iloc[0]
    params = json.loads(row["params"])
    params.pop("n_estimators", None)
    return params, int(row["best_iteration"])


def _mono_tuple(feats: list[str]) -> tuple:
    idx = {feats.index(f) for f in TEMP7}
    return tuple(-1 if i in idx else 0 for i in range(len(feats)))


def fit_twin(panel: pd.DataFrame, train_years: list[int], clim_years: list[int],
             monotone: bool = False, label: str = "") -> dict:
    """Refit the Setup-D h=1 twin on `train_years` (fixed hyperparameters)."""
    import xgboost as xgb
    from sklearn.impute import SimpleImputer

    params, bi = best_cfg()
    rows_d = make_rows(panel, "D")              # populates feature globals first
    feats = feature_columns("D")
    clim = FoldClimatology().fit(panel, clim_years)
    r = clim.transform(rows_d)
    tr = r[splits.split_mask(r, train_years) & (r["lead"] == 1)]
    imp = SimpleImputer(strategy="median").fit(tr[feats])
    kw = {"monotone_constraints": _mono_tuple(feats)} if monotone else {}
    est = xgb.XGBRegressor(random_state=SEED, n_jobs=-1, n_estimators=bi,
                           **params, **kw)
    est.fit(imp.transform(tr[feats]), tr["y_anom"].to_numpy())
    return {"model": est, "imputer": imp, "feats": feats, "clim": clim,
            "monotone": monotone, "label": label}


def load_scenario_twin(panel: pd.DataFrame) -> dict:
    """Load the saved all-years scenario twin and attach an all-years climatology."""
    import joblib
    b = joblib.load(_MODELS / "D_xgb_h1_scenario.joblib")
    b["clim"] = FoldClimatology().fit(panel, ALL_YEARS)
    return b


def rows_for(panel: pd.DataFrame, twin: dict, years: list[int] | None = None) -> pd.DataFrame:
    """Eligible Setup-D h=1 rows with the twin's clim_target attached."""
    r = twin["clim"].transform(make_rows(panel, "D"))
    r = r[(r["lead"] == 1) & r["eligible"].fillna(False)]
    if years is not None:
        r = r[r["target_year"].isin(years)]
    return r[r["clim_target"].notna()].copy()


# --------------------------------------------------------------------------- #
# Scenario perturbation + prediction
# --------------------------------------------------------------------------- #
def scenario_X(rows: pd.DataFrame, feats: list[str], dT: float) -> pd.DataFrame:
    """Feature matrix with target-month temperatures shifted by ΔT (others fixed)."""
    X = rows[feats].copy()
    for f in SHIFT6:
        X[f] = rows[f] + dT
    X[PDM] = (rows["tgt_tc_tmean"] + dT).clip(lower=0)   # recomputed, not shifted
    return X


def predict_scf(twin: dict, rows: pd.DataFrame, dT: float) -> np.ndarray:
    """Predicted SCF under ΔT = clip(clim_target + anomaly_prediction, 0, 1)."""
    X = scenario_X(rows, twin["feats"], dT)
    anom = np.asarray(twin["model"].predict(twin["imputer"].transform(X)), dtype=float)
    return np.clip(rows["clim_target"].to_numpy() + anom, 0.0, 1.0)


def delta_scf(twin: dict, rows: pd.DataFrame, dT: float) -> np.ndarray:
    return predict_scf(twin, rows, dT) - predict_scf(twin, rows, 0.0)


def delta_per_degree(twin: dict, rows: pd.DataFrame) -> np.ndarray:
    """ΔSCF per °C = (SCF(+2) − SCF(0)) / 2."""
    return (predict_scf(twin, rows, 2.0) - predict_scf(twin, rows, 0.0)) / 2.0


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #
def monotonicity_share(twin: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """Share of rows where SCF INCREASES from ΔT=0 to +2 (unphysical), by band."""
    inc = (predict_scf(twin, rows, 2.0) - predict_scf(twin, rows, 0.0)) > 1e-4
    df = pd.DataFrame({"band": rows["band_index"].to_numpy(), "inc": inc})
    g = df.groupby("band")["inc"].mean().rename("share_increasing").reset_index()
    overall = pd.DataFrame([{"band": "all", "share_increasing": float(df["inc"].mean())}])
    return pd.concat([g, overall], ignore_index=True)


def extrapolation_share(panel: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Share of rows whose target-month Tmean + ΔT exceeds the 2001-2024 observed
    max for that zone×target-month (trees extrapolate flat), by band, at +1/+2."""
    tmax = rows.groupby(["zone_id", "target_month"])["tgt_tc_tmean"].transform("max")
    out = []
    for dT in (1.0, 2.0):
        over = (rows["tgt_tc_tmean"] + dT) > tmax
        d = pd.DataFrame({"band": rows["band_index"].to_numpy(), "over": over.to_numpy()})
        g = d.groupby("band")["over"].mean()
        for b, v in g.items():
            out.append({"dT": dT, "band": int(b), "share_extrapolating": float(v)})
        out.append({"dT": dT, "band": "all", "share_extrapolating": float(d["over"].mean())})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- #
# CV + LOYO evaluation (for the monotone decision; test set untouched)
# --------------------------------------------------------------------------- #
def _fit_pred_fold(tr, va, feats, params, bi, monotone):
    import xgboost as xgb
    from sklearn.impute import SimpleImputer
    imp = SimpleImputer(strategy="median").fit(tr[feats])
    kw = {"monotone_constraints": _mono_tuple(feats)} if monotone else {}
    est = xgb.XGBRegressor(random_state=SEED, n_jobs=-1, n_estimators=bi, **params, **kw)
    est.fit(imp.transform(tr[feats]), tr["y_anom"].to_numpy())
    pred = np.clip(va["clim_target"].to_numpy()
                   + np.asarray(est.predict(imp.transform(va[feats])), float), 0, 1)
    hl = ~((va["band_index"] == 1) & va["target_month"].isin(_MELT))
    y = va["target"].to_numpy()[hl.to_numpy()]
    return float(np.sqrt(np.mean((pred[hl.to_numpy()] - y) ** 2)))


def eval_cv_loyo(panel: pd.DataFrame, monotone: bool) -> tuple[float, float]:
    params, bi = best_cfg()
    rows = make_rows(panel, "D")                # populates feature globals first
    feats = feature_columns("D")
    # CV (expanding folds, per-fold clim)
    cv = []
    for val_year, train_years in splits.cv_folds():
        clim = FoldClimatology().fit(panel, train_years)
        r = clim.transform(rows)
        tr = r[splits.split_mask(r, train_years) & (r["lead"] == 1)]
        va = r[splits.split_mask(r, [val_year]) & (r["lead"] == 1)]
        cv.append(_fit_pred_fold(tr, va, feats, params, bi, monotone))
    # LOYO
    loyo = []
    for Y in range(2003, 2019):
        tyears = [y for y in splits.TRAIN_POOL if y not in (Y, Y + 1)]
        clim = FoldClimatology().fit(panel, tyears)
        r = clim.transform(rows)
        tr = r[splits.split_mask(r, tyears) & (r["lead"] == 1)]
        va = r[splits.split_mask(r, [Y]) & (r["lead"] == 1)]
        loyo.append(_fit_pred_fold(tr, va, feats, params, bi, monotone))
    return float(np.mean(cv)), float(np.mean(loyo))


# --------------------------------------------------------------------------- #
# Aggregated results
# --------------------------------------------------------------------------- #
def heatmap_table(twin: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """Mean ΔSCF per °C by band × target month (averaged over all years)."""
    d = delta_per_degree(twin, rows)
    df = pd.DataFrame({"band": rows["band_index"].to_numpy(),
                       "month": rows["target_month"].to_numpy(), "dpd": d})
    return df.groupby(["band", "month"])["dpd"].mean().unstack("month")


def sca_change_by_month(twin: dict, rows: pd.DataFrame, areas: dict[int, float],
                        dT: float) -> pd.Series:
    """UIB snow-covered-area change (km²) by target month at ΔT."""
    d = delta_scf(twin, rows, dT)
    df = pd.DataFrame({"zone": rows["zone_id"].to_numpy(),
                       "month": rows["target_month"].to_numpy(), "d": d})
    # mean ΔSCF per zone×month over years, × zone area, summed over zones
    g = df.groupby(["month", "zone"])["d"].mean().reset_index()
    g["contrib"] = g["d"] * g["zone"].map(areas)
    return g.groupby("month")["contrib"].sum()


def bootstrap_spread(panel: pd.DataFrame, rows_template_years: list[int],
                     n: int = 10) -> pd.DataFrame:
    """10 year-block bootstrap refits (fixed hyperparameters) → 5-95% ΔSCF/°C by band."""
    rng = np.random.default_rng(SEED)
    years = ALL_YEARS
    L = 3
    per_band = {b: [] for b in (1, 2, 3, 4, 5)}
    for _ in range(n):
        chosen = []
        while len(chosen) < len(years):
            s = int(rng.integers(0, len(years)))
            chosen += [years[(s + i) % len(years)] for i in range(L)]
        chosen = sorted(set(chosen[:len(years)]))
        twin = fit_twin(panel, chosen, chosen, monotone=_ADOPT_MONO, label="boot")
        rows = rows_for(panel, twin)
        dpd = delta_per_degree(twin, rows)
        bands = rows["band_index"].to_numpy()
        for b in per_band:
            per_band[b].append(float(np.mean(dpd[bands == b])))
    out = []
    for b, vals in per_band.items():
        out.append({"band": b, "p05": float(np.percentile(vals, 5)),
                    "p50": float(np.percentile(vals, 50)),
                    "p95": float(np.percentile(vals, 95))})
    return pd.DataFrame(out)


_ADOPT_MONO = False   # set by main() after the CV/LOYO decision


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def _zone_areas() -> dict[int, float]:
    zt = pd.read_csv(_TABLES / "zone_table.csv")
    return dict(zip(zt["zone_id"], zt["area_km2"]))


def main() -> None:
    global _ADOPT_MONO
    import joblib
    _FIGS.mkdir(parents=True, exist_ok=True)
    panel = load_panel()

    # --- unconstrained all-years + 2001-2018 twins ---
    twin_all = fit_twin(panel, ALL_YEARS, ALL_YEARS, monotone=False, label="all_2001_2024")
    twin_1018 = fit_twin(panel, splits.TRAIN_POOL, splits.TRAIN_POOL, monotone=False,
                         label="train_2001_2018")
    rows_all = rows_for(panel, twin_all)

    # --- monotonicity + extrapolation ---
    mono = monotonicity_share(twin_all, rows_all)
    extr = extrapolation_share(panel, rows_all)
    mono_all = float(mono[mono["band"] == "all"]["share_increasing"].iloc[0])
    print("monotonicity (share SCF increases 0->+2C), by band:")
    print(mono.to_string(index=False))
    print("\nextrapolation share (T+dT exceeds zone-month max), by band:")
    print(extr.to_string(index=False))

    # --- monotone decision (CV + LOYO only) ---
    cv_u, loyo_u = eval_cv_loyo(panel, monotone=False)
    adopt = False
    cv_m = loyo_m = np.nan
    if mono_all > 0.10:
        cv_m, loyo_m = eval_cv_loyo(panel, monotone=True)
        within = cv_m <= cv_u * 1.02 and loyo_m <= loyo_u * 1.02
        adopt = bool(within)
        print(f"\nmonotone share {mono_all:.1%} > 10% -> tested monotone variant:")
        print(f"  CV   RMSE  unconstrained {cv_u:.4f}  monotone {cv_m:.4f}")
        print(f"  LOYO RMSE  unconstrained {loyo_u:.4f}  monotone {loyo_m:.4f}")
        print(f"  adopt monotone: {adopt}")
    else:
        print(f"\nmonotone share {mono_all:.1%} <= 10% -> no monotone variant")
    _ADOPT_MONO = adopt
    if adopt:
        twin_all = fit_twin(panel, ALL_YEARS, ALL_YEARS, monotone=True, label="all_mono")
        rows_all = rows_for(panel, twin_all)

    joblib.dump({k: twin_all[k] for k in ("model", "imputer", "feats", "monotone", "label")},
                _MODELS / "D_xgb_h1_scenario.joblib")

    # --- heatmaps (both models) + closeness ---
    hm_all = heatmap_table(twin_all, rows_all)
    hm_1018 = heatmap_table(twin_1018, rows_for(panel, twin_1018))
    hm_all.round(5).to_csv(_TABLES / "scenario_dSCF_per_degC_allyears.csv")
    hm_1018.round(5).to_csv(_TABLES / "scenario_dSCF_per_degC_2001_2018.csv")
    common = hm_all.reindex_like(hm_1018)
    diff = float(np.nanmax(np.abs(common.to_numpy() - hm_1018.to_numpy())))
    corr = float(np.corrcoef(common.to_numpy()[~np.isnan(common.to_numpy())],
                             hm_1018.to_numpy()[~np.isnan(hm_1018.to_numpy())])[0, 1])
    print(f"\nheatmap all-years vs 2001-2018: max abs diff={diff:.4f}, corr={corr:.3f}")

    # --- SCA change km² by month at +1/+2 ---
    areas = _zone_areas()
    sca1 = sca_change_by_month(twin_all, rows_all, areas, 1.0)
    sca2 = sca_change_by_month(twin_all, rows_all, areas, 2.0)
    sca = pd.DataFrame({"dSCA_km2_+1C": sca1, "dSCA_km2_+2C": sca2})
    sca.round(1).to_csv(_TABLES / "scenario_sca_change_by_month.csv")
    print(f"\nUIB snow-covered-area change: +1C total {sca1.sum():.0f} km², "
          f"+2C total {sca2.sum():.0f} km² (summed over months)")

    # --- bootstrap spread ---
    boot = bootstrap_spread(panel, ALL_YEARS, n=10)
    boot.round(5).to_csv(_TABLES / "scenario_bootstrap_spread.csv", index=False)
    print("\nbootstrap 5-95% dSCF per degC by band:")
    print(boot.to_string(index=False))

    mono.round(4).to_csv(_TABLES / "scenario_monotonicity.csv", index=False)
    extr.round(4).to_csv(_TABLES / "scenario_extrapolation.csv", index=False)

    _figures(hm_all, hm_1018, sca, boot, adopt)
    print("\nsaved scenario tables + figures; model -> models/D_xgb_h1_scenario.joblib")


def _figures(hm_all, hm_1018, sca, boot, adopt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # heatmap ΔSCF/°C by band × month; B5 Dec-Feb are excluded targets -> grey
    fig, ax = plt.subplots(figsize=(3.5, 2.6), dpi=300)
    months = list(range(1, 13))
    M = hm_all.reindex(index=[1, 2, 3, 4, 5], columns=months).to_numpy().astype(float)
    excl = [(4, months.index(m)) for m in (12, 1, 2)]   # band 5 row = index 4
    for r, c in excl:
        M[r, c] = np.nan
    v = np.nanmax(np.abs(M))
    cmap = plt.cm.RdBu.copy(); cmap.set_bad("0.8")       # greyed excluded cells
    im = ax.imshow(M, cmap=cmap, vmin=-v, vmax=v, aspect="auto")
    for r, c in excl:
        ax.text(c, r, "excl", ha="center", va="center", fontsize=4, color="0.25")
    ax.set_xticks(range(12)); ax.set_xticklabels(months, fontsize=6)
    ax.set_yticks(range(5)); ax.set_yticklabels([f"B{b}" for b in range(1, 6)], fontsize=6)
    ax.set_xlabel("target month", fontsize=7); ax.set_ylabel("band", fontsize=7)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("ΔSCF per °C", fontsize=6); cb.ax.tick_params(labelsize=5)
    fig.tight_layout(); fig.savefig(_FIGS / "scenario_dSCF_heatmap.png"); plt.close(fig)

    # SCA change by month
    fig, ax = plt.subplots(figsize=(3.5, 2.5), dpi=300)
    ax.plot(sca.index, sca["dSCA_km2_+1C"], "-o", ms=3, color="#4C72B0", label="+1 °C")
    ax.plot(sca.index, sca["dSCA_km2_+2C"], "-o", ms=3, color="#C44E52", label="+2 °C")
    ax.axhline(0, color="k", lw=0.5); ax.set_xticks(range(1, 13))
    ax.set_xlabel("target month", fontsize=7); ax.set_ylabel("ΔSCA (km²)", fontsize=7)
    ax.tick_params(labelsize=6); ax.legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(_FIGS / "scenario_sca_change.png"); plt.close(fig)


if __name__ == "__main__":
    main()
