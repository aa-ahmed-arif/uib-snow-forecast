"""Phase 5 — reference baselines for SCF forecasting.

* persistence        : y_hat = scf(t)
* climatology        : y_hat = clim(z, m(t+h))         [fold-fit]
* damped anomaly     : y_hat = clim(z, m(t+h)) + rho_{h,band} * (scf(t) - clim(z, m(t)))
                       rho fit by least squares per lead x band on the training fold,
                       clipped to [0, 1].

Requires `FoldClimatology.transform` to have added clim_origin / clim_target first.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src import evaluate, splits  # noqa: E402
from src.features import FoldClimatology, make_rows  # noqa: E402
from src.preprocess import load_panel  # noqa: E402


def persistence(rows: pd.DataFrame) -> pd.Series:
    return rows["scf_t"]


def climatology(rows: pd.DataFrame) -> pd.Series:
    return rows["clim_target"]


def fit_rho(train_rows: pd.DataFrame) -> dict[tuple[int, int], float]:
    """Least-squares rho per (lead, band), clipped to [0, 1]."""
    rho: dict[tuple[int, int], float] = {}
    for (h, b), grp in train_rows.groupby(["lead", "band_index"]):
        x = (grp["scf_t"] - grp["clim_origin"]).to_numpy()
        y = (grp["target"] - grp["clim_target"]).to_numpy()
        m = np.isfinite(x) & np.isfinite(y)
        x, y = x[m], y[m]
        denom = float(np.sum(x * x))
        r = float(np.sum(x * y) / denom) if (len(x) >= 5 and denom > 0) else 0.0
        rho[(int(h), int(b))] = float(np.clip(r, 0.0, 1.0))
    return rho


def damped_anomaly(rows: pd.DataFrame, rho: dict[tuple[int, int], float]) -> pd.Series:
    r = np.array([rho.get((int(h), int(b)), 0.0)
                  for h, b in zip(rows["lead"], rows["band_index"])])
    return rows["clim_target"] + r * (rows["scf_t"] - rows["clim_origin"])


def _add_predictions(rows: pd.DataFrame, rho: dict[tuple[int, int], float]) -> pd.DataFrame:
    rows = rows.copy()
    rows["pred_persistence"] = persistence(rows)
    rows["pred_climatology"] = climatology(rows)
    rows["pred_damped"] = damped_anomaly(rows, rho)
    return rows


_PRED_COLS = {"persistence": "pred_persistence", "climatology": "pred_climatology",
              "damped_anomaly": "pred_damped"}


def run() -> None:
    panel = load_panel()
    rows = make_rows(panel, "F")

    rho_records = []
    cv_val_frames = []

    # --- expanding-window CV: each val year predicted by its own fold ---
    for val_year, train_years in splits.cv_folds():
        fc = FoldClimatology().fit(panel, train_years)
        r = fc.transform(rows)
        tr = r[splits.split_mask(r, train_years)]
        va = r[splits.split_mask(r, [val_year])]
        rho = fit_rho(tr)
        for (h, b), v in rho.items():
            rho_records.append({"fold": f"cv_val_{val_year}", "lead": h, "band": b, "rho": v})
        cv_val_frames.append(_add_predictions(va, rho))

    cv_pred = pd.concat(cv_val_frames, ignore_index=True)

    # --- test: fit on all of 2001-2018, evaluate once on 2019-2024 ---
    fc = FoldClimatology().fit(panel, splits.TRAIN_POOL)
    r = fc.transform(rows)
    tr = r[splits.split_mask(r, splits.TRAIN_POOL)]
    te = r[splits.test_mask(r)]
    rho_test = fit_rho(tr)
    for (h, b), v in rho_test.items():
        rho_records.append({"fold": "test_fit_2001_2018", "lead": h, "band": b, "rho": v})
    test_pred = _add_predictions(te, rho_test)

    # --- metrics by lead x band x season ---
    cv_m = evaluate.metrics_by_group(cv_pred, _PRED_COLS, "pred_persistence", "pred_climatology")
    cv_m.insert(0, "split", "cv")
    te_m = evaluate.metrics_by_group(test_pred, _PRED_COLS, "pred_persistence", "pred_climatology")
    te_m.insert(0, "split", "test")
    out = pd.concat([cv_m, te_m], ignore_index=True)

    tables = _REPO_ROOT / "reports" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(tables / "baselines.csv", index=False)
    pd.DataFrame(rho_records).to_csv(tables / "rho_by_lead_band.csv", index=False)

    # --- row counts per lead ---
    print("row counts per lead (eligible targets):")
    print(f"  {'lead':>4} {'train(2001-18)':>15} {'cv_val(2014-18)':>16} {'test(2019-24)':>14}")
    for h in (1, 2, 3):
        n_tr = int(splits.split_mask(rows, splits.TRAIN_POOL)[rows["lead"] == h].sum())
        n_cv = int(splits.split_mask(rows, splits.CV_VAL_YEARS)[rows["lead"] == h].sum())
        n_te = int(splits.test_mask(rows)[rows["lead"] == h].sum())
        print(f"  {h:>4} {n_tr:>15} {n_cv:>16} {n_te:>14}")

    # --- headline skill (pooled over bands/seasons, excluding B1 Apr-Sep) ---
    print("\nheadline RMSE by split x lead x baseline (headline set):")
    for split, pred in [("cv", cv_pred), ("test", test_pred)]:
        hl = pred[~((pred["band_index"] == 1)
                    & pred["target_month"].isin([4, 5, 6, 7, 8, 9]))]
        for h in (1, 2, 3):
            sub = hl[hl["lead"] == h]
            y = sub["target"].to_numpy()
            rp = evaluate.metrics(y, sub["pred_persistence"])["rmse"]
            rc = evaluate.metrics(y, sub["pred_climatology"])["rmse"]
            rd = evaluate.metrics(y, sub["pred_damped"])["rmse"]
            print(f"  {split:>4} h={h}: persist={rp:.3f} clim={rc:.3f} damped={rd:.3f}")
    print(f"\nsaved {tables/'baselines.csv'} and rho_by_lead_band.csv")


if __name__ == "__main__":
    run()
