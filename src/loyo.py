"""Phase 7 LOYO cross-check (pre-registered): leave-one-year-out generalisation.

For each target year Y in 2003-2018, refit Ridge/RF/XGB/SVR with their FIXED tuned
hyperparameters (NO retuning) on all other 2001-2018 years minus {Y, Y+1}, predict Y;
also the three baselines and the ensemble; h=1,2,3; identical common/headline rows.
Reports per-year ΔRMSE vs damped, split into untouched years (2003-2013) and the
tuning years (2014-2018, optimistic — hyperparameters were chosen on them).

random_state=42 upstream. CV/test are not touched.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

from src import baselines, models, splits  # noqa: E402
from src.features import FoldClimatology, feature_columns, make_rows  # noqa: E402
from src.preprocess import load_panel  # noqa: E402

_TABLES = _REPO / "reports" / "tables"
_FIGS = _REPO / "reports" / "figures"
ML = ["ridge", "rf", "xgb", "svr"]
MELT = [4, 5, 6, 7, 8, 9]
YEARS = list(range(2003, 2019))     # Y = 2003..2018


def fit_fixed(model, params, best_iter, tr, va, feats, target):
    """Refit with fixed hyperparameters (no tuning, no early stopping)."""
    ytr = models._target_vec(tr, target)
    if model == "xgb":
        import xgboost as xgb
        from sklearn.impute import SimpleImputer
        imp = SimpleImputer(strategy="median").fit(tr[feats])
        est = xgb.XGBRegressor(random_state=models.SEED, n_jobs=-1,
                               **{**params, "n_estimators": int(best_iter)})
        est.fit(imp.transform(tr[feats]), ytr)
        pred = est.predict(imp.transform(va[feats]))
    else:
        est = models._make_sklearn(model, params)
        est.fit(tr[feats], ytr)
        pred = est.predict(va[feats])
    pred = np.asarray(pred, dtype=float)
    if target == "anom":
        pred = va["clim_target"].to_numpy() + pred
    return np.clip(pred, 0.0, 1.0)


def _rmse(y, yh):
    return float(np.sqrt(np.mean((np.asarray(yh) - y) ** 2)))


def main() -> None:
    panel = load_panel()
    bp = pd.read_csv(_TABLES / "best_params.csv")
    bp = bp[bp["setup"] == "F"]
    cfg = {(r["model"], int(r["lead"])): (json.loads(r["params"]), r["target"],
            r["best_iteration"])
           for _, r in bp.iterrows()}

    rows = make_rows(panel, "F")
    feats = feature_columns("F")

    rec = []
    for Y in YEARS:
        train_years = [y for y in splits.TRAIN_POOL if y not in (Y, Y + 1)]
        fc = FoldClimatology().fit(panel, train_years)
        rt = fc.transform(rows)
        tr_all = rt[splits.split_mask(rt, train_years)]
        va_all = rt[splits.split_mask(rt, [Y])]
        rho = baselines.fit_rho(tr_all)
        for h in (1, 2, 3):
            tr = tr_all[tr_all["lead"] == h]
            va = va_all[va_all["lead"] == h].copy()
            va["pred_persistence"] = baselines.persistence(va)
            va["pred_climatology"] = baselines.climatology(va)
            va["pred_damped_anomaly"] = baselines.damped_anomaly(va, rho)
            for m in ML:
                params, target, bi = cfg[(m, h)]
                va[f"pred_{m}"] = fit_fixed(m, params, bi, tr, va, feats, target)
            va["pred_ensemble"] = np.clip(
                va[[f"pred_{m}" for m in ML]].mean(axis=1).to_numpy(), 0.0, 1.0)

            hl = va[~((va["band_index"] == 1) & va["target_month"].isin(MELT))]
            y = hl["target"].to_numpy()
            rmse_d = _rmse(y, hl["pred_damped_anomaly"])
            for m in ML + ["ensemble", "climatology", "persistence"]:
                rm = _rmse(y, hl[f"pred_{m}"])
                rec.append({"year": Y, "lead": h, "method": m, "rmse": rm,
                            "rmse_damped": rmse_d, "dRMSE": rm - rmse_d, "n": len(hl),
                            "group": "untouched_2003_2013" if Y <= 2013
                            else "tuning_2014_2018"})
        print(f"  LOYO year {Y} done", flush=True)

    df = pd.DataFrame(rec)
    df.round(4).to_csv(_TABLES / "loyo_results.csv", index=False)

    # summary: mean +/- std dRMSE per method x lead x group (forecast models + ensemble)
    print("\n=== LOYO mean+/-std dRMSE vs damped (headline), by group ===")
    for grp in ("untouched_2003_2013", "tuning_2014_2018"):
        print(f"\n[{grp}]  (negative = better than damped)")
        sub = df[(df["group"] == grp) & (df["method"].isin(ML + ["ensemble"]))]
        piv_m = sub.groupby(["method", "lead"])["dRMSE"].mean().unstack("lead")
        piv_s = sub.groupby(["method", "lead"])["dRMSE"].std().unstack("lead")
        for m in ML + ["ensemble"]:
            cells = " ".join(f"h{h}:{piv_m.loc[m, h]:+.4f}+/-{piv_s.loc[m, h]:.4f}"
                             for h in (1, 2, 3))
            print(f"  {m:>9}  {cells}")

    # figure: ΔRMSE vs damped by year, one panel per lead
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"ridge": "#4C72B0", "rf": "#55A868", "xgb": "#C44E52",
            "svr": "#8172B2", "ensemble": "#CCB974"}
    fig, axes = plt.subplots(3, 1, figsize=(3.5, 5.2), dpi=300, sharex=True)
    for ax, h in zip(axes, (1, 2, 3)):
        ax.axvspan(2013.5, 2018.5, color="0.9", zorder=0)      # tuning years
        ax.axhline(0, color="k", lw=0.6)
        for m, c in cols.items():
            s = df[(df["lead"] == h) & (df["method"] == m)].sort_values("year")
            ax.plot(s["year"], s["dRMSE"], "-o", ms=2.5, lw=1.0, color=c, label=m)
        ax.set_ylabel(f"ΔRMSE vs damped\nh={h}", fontsize=6)
        ax.tick_params(labelsize=6)
    axes[0].legend(fontsize=5, frameon=False, ncol=3)
    axes[0].set_title("LOYO: negative = model beats damped (shaded = tuning years)",
                      fontsize=6)
    axes[-1].set_xlabel("held-out year", fontsize=6)
    fig.tight_layout(); fig.savefig(_FIGS / "loyo_drmse_by_year.png"); plt.close(fig)
    print("\nsaved loyo_results.csv + loyo_drmse_by_year.png")


if __name__ == "__main__":
    main()
