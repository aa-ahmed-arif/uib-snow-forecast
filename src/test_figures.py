"""Rebuild the three test-set figures from committed results — no re-prediction.

Reads reports/tables/test_results_pooled.csv, test_results_by_group.csv and
data/processed/test_predictions.parquet, then calls the figure functions in
``final_eval`` (same code the pre-registered test run uses). This does NOT call
``final_eval.main`` and so never appends to test_run_log.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

from src import final_eval  # noqa: E402
from src.predictions import load_predictions  # noqa: E402

_TABLES = _REPO / "reports" / "tables"


def main() -> None:
    pooled = pd.read_csv(_TABLES / "test_results_pooled.csv")
    by_group = pd.read_csv(_TABLES / "test_results_by_group.csv")
    by_group["headline"] = by_group["headline"].isin([True, "True"])
    teF = load_predictions()

    final_eval._fig_rmse_vs_lead(pooled)
    final_eval._fig_ss_heatmap(by_group)
    zones = final_eval._pick_zones(teF)
    final_eval._fig_timeseries(teF, zones)
    print(f"rebuilt test_rmse_vs_lead / test_ss_vs_damped_heatmap / "
          f"test_timeseries_zones (zones={zones})")


if __name__ == "__main__":
    main()
