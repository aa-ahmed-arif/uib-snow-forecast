"""Rebuild loyo_drmse_by_year.png from committed loyo_results.csv (no refit).

``loyo.py`` itself re-fits the models per held-out year, which a reporting-only pass
must not do; this driver just redraws the figure from the saved results frame.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

from src import loyo  # noqa: E402


def main() -> None:
    df = pd.read_csv(_REPO / "reports" / "tables" / "loyo_results.csv")
    loyo._figure(df)
    print("rebuilt loyo_drmse_by_year.png")


if __name__ == "__main__":
    main()
