"""Phase 5 — forecast metrics and skill scores (eligible targets only).

Metric definitions:
  * R2  = squared Pearson correlation between observed and predicted.
  * NSE = 1 - SSE / SS_obs  (Nash-Sutcliffe; SS_obs = sum((y - mean(y))^2)).
  * SS  = 1 - MSE_model / MSE_ref  (skill score vs a reference baseline).

All methods are scored on an IDENTICAL row set within each (lead, band, season)
group: the common mask where the target and every method's prediction are finite.

B1 Apr-Sep has near-zero SCF variance, so NSE is unstable there; those groups are
reported (headline=False) but excluded from headline averages. The "headline set"
is all eligible rows except band 1 in Apr-Sep.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """RMSE, MAE, R2 (squared Pearson), bias, NSE over finite pairs."""
    y = np.asarray(y_true, dtype=float)
    yh = np.asarray(y_pred, dtype=float)
    m = np.isfinite(y) & np.isfinite(yh)
    y, yh = y[m], yh[m]
    n = len(y)
    if n == 0:
        return {"n": 0, "rmse": np.nan, "mae": np.nan, "r2": np.nan,
                "bias": np.nan, "nse": np.nan, "mse": np.nan}
    err = yh - y
    mse = float(np.mean(err ** 2))
    sstot = float(np.sum((y - y.mean()) ** 2))
    nse = 1.0 - np.sum(err ** 2) / sstot if sstot > 0 else np.nan
    if y.std() > 0 and yh.std() > 0:
        r2 = float(np.corrcoef(y, yh)[0, 1] ** 2)
    else:
        r2 = np.nan
    return {"n": n, "rmse": float(np.sqrt(mse)), "mae": float(np.mean(np.abs(err))),
            "r2": r2, "bias": float(err.mean()), "nse": float(nse), "mse": mse}


def skill_score(mse_model: float, mse_ref: float) -> float:
    """SS = 1 - MSE_model / MSE_ref."""
    return 1.0 - mse_model / mse_ref if mse_ref and mse_ref > 0 else np.nan


def _season(month: pd.Series) -> pd.Series:
    return np.where(month.isin([10, 11, 12, 1, 2, 3]), "Oct-Mar", "Apr-Sep")


def common_mask(grp: pd.DataFrame, pred_columns: list[str]) -> np.ndarray:
    """Finite mask shared by the target and every prediction column."""
    mask = np.isfinite(grp["target"].to_numpy())
    for col in pred_columns:
        mask &= np.isfinite(grp[col].to_numpy())
    return mask


def is_headline(band: int, season: str) -> bool:
    """Headline set = all eligible rows except band 1 in Apr-Sep (near-zero var)."""
    return not (int(band) == 1 and season == "Apr-Sep")


def metrics_by_group(rows: pd.DataFrame, pred_cols: dict[str, str],
                     ref_persist: str, ref_clim: str) -> pd.DataFrame:
    """Metrics by lead x band x season for each method, on the COMMON row set.

    `pred_cols` maps method name -> prediction column; refs name the persistence
    and climatology prediction columns (for skill scores). Adds a `headline` flag.
    """
    df = rows.copy()
    df["season"] = _season(df["target_month"])
    all_preds = sorted(set(pred_cols.values()) | {ref_persist, ref_clim})
    out = []
    for (lead, band, season), grp in df.groupby(["lead", "band_index", "season"]):
        g = grp[common_mask(grp, all_preds)]          # identical rows for all methods
        y = g["target"].to_numpy()
        ref_p = metrics(y, g[ref_persist].to_numpy())["mse"]
        ref_c = metrics(y, g[ref_clim].to_numpy())["mse"]
        for name, col in pred_cols.items():
            mt = metrics(y, g[col].to_numpy())
            out.append({
                "lead": lead, "band": band, "season": season, "baseline": name,
                "headline": is_headline(band, season),
                **{k: mt[k] for k in ("n", "rmse", "mae", "r2", "bias", "nse")},
                "ss_vs_persistence": skill_score(mt["mse"], ref_p),
                "ss_vs_climatology": skill_score(mt["mse"], ref_c),
            })
    return pd.DataFrame(out)
