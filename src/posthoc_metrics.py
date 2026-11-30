"""Post-hoc, descriptive test metrics (NOT pre-registered).

Reads the frozen headline test predictions and reports, per method x lead, the
anomaly R^2 and anomaly correlation of the predicted anomaly (pred - clim_target)
against the observed anomaly (y - clim_target). These complement the pre-registered
RMSE/skill metrics and were decided after the test was unblinded, so they are labelled
descriptive. A robustness row re-evaluates damped anomaly with its predictions clipped
to [0,1].

Outputs reports/tables/posthoc_metrics.csv (consumed by src/paper_kit.py for
tab_posthoc). No model use, no re-prediction.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

from src.predictions import load_predictions  # noqa: E402

_TABLES = _REPO / "reports" / "tables"
METHODS = ["persistence", "climatology", "damped_anomaly",
           "ridge", "rf", "xgb", "svr", "ensemble"]


def _anom_metrics(y, pred, clim):
    ya = y - clim
    pa = pred - clim
    ok = np.isfinite(ya) & np.isfinite(pa)
    n = int(ok.sum())
    if n < 3 or np.std(ya[ok]) == 0 or np.std(pa[ok]) == 0:
        return np.nan, np.nan, n          # climatology: pred-clim is identically 0
    r = float(np.corrcoef(ya[ok], pa[ok])[0, 1])
    return r ** 2, r, n


def main() -> None:
    df = load_predictions()
    hl = df[df["headline"]].copy()
    clim = hl["clim_target"].to_numpy()
    y = hl["target"].to_numpy()

    rows = []
    for row_kind, method, pred in (
        [("main", m, hl[f"pred_{m}"].to_numpy()) for m in METHODS]
        + [("robustness", "damped_anomaly_clipped",
            np.clip(hl["pred_damped_anomaly"].to_numpy(), 0.0, 1.0))]):
        for lead in ["all", 1, 2, 3]:
            mk = np.ones(len(hl), bool) if lead == "all" else (hl["lead"] == lead).to_numpy()
            r2, r, n = _anom_metrics(y[mk], pred[mk], clim[mk])
            rows.append({"row": row_kind, "method": method, "lead": lead,
                         "anom_r2": r2, "anom_corr": r, "n": n})
    out = pd.DataFrame(rows)
    out.round(4).to_csv(_TABLES / "posthoc_metrics.csv", index=False)

    pd.set_option("display.width", 160)
    print("=== post-hoc anomaly R2 (headline test), method x lead ===")
    print(out[out["row"] == "main"].pivot(index="method", columns="lead",
                                          values="anom_r2").round(3).to_string())
    print("\nrobustness (damped clipped to [0,1]):")
    print(out[out["row"] == "robustness"][["lead", "anom_r2", "anom_corr"]]
          .round(4).to_string(index=False))
    print("\nsaved posthoc_metrics.csv")


if __name__ == "__main__":
    main()
