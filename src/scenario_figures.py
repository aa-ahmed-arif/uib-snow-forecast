"""Rebuild the scenario figures from committed scenario_*.csv (no twin refit).

``scenario.py`` re-fits the twin, which a reporting-only pass must not do; this
driver reloads the saved sensitivity heatmap and SCA-change tables and calls
``scenario._figures`` (only hm_all and sca are used by the drawing code).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

from src import scenario  # noqa: E402

_TABLES = _REPO / "reports" / "tables"


def main() -> None:
    hm_all = pd.read_csv(_TABLES / "scenario_dSCF_per_degC_allyears.csv", index_col=0)
    hm_all.index = hm_all.index.astype(int)
    hm_all.columns = [int(float(c)) for c in hm_all.columns]
    sca = pd.read_csv(_TABLES / "scenario_sca_change_by_month.csv", index_col=0)
    sca.index = sca.index.astype(int)
    scenario._figures(hm_all, None, sca, None, True)
    print("rebuilt scenario_dSCF_heatmap.png + scenario_sca_change.png")


if __name__ == "__main__":
    main()
