"""Phase 5 — train/CV/test splits by TARGET date (no leakage).

* Test  : target years 2019-2024 (untouched until Phase 6's final run).
* CV    : expanding-window, year-blocked inside 2001-2018; validate on target years
          2014..2018, each trained on all earlier target years.
* LOYO  : Phase-7 helper — hold out target year Y, drop train targets in Y and Y+1.
"""

from __future__ import annotations

import pandas as pd

TEST_YEARS = list(range(2019, 2025))      # 2019-2024
CV_VAL_YEARS = [2014, 2015, 2016, 2017, 2018]
TRAIN_POOL = list(range(2001, 2019))      # 2001-2018


def cv_folds() -> list[tuple[int, list[int]]]:
    """(val_year, train_years) for the expanding-window CV."""
    return [(vy, list(range(2001, vy))) for vy in CV_VAL_YEARS]


def eligible_mask(rows: pd.DataFrame) -> pd.Series:
    return rows["eligible"].fillna(False)


def split_mask(rows: pd.DataFrame, years: list[int]) -> pd.Series:
    """Eligible rows whose TARGET year is in `years`."""
    return eligible_mask(rows) & rows["target_year"].isin(years)


def test_mask(rows: pd.DataFrame) -> pd.Series:
    return split_mask(rows, TEST_YEARS)


def loyo_fold(rows: pd.DataFrame, holdout_year: int,
              pool: list[int] | None = None) -> tuple[pd.Series, pd.Series]:
    """Leave-one-year-out: val = holdout_year; train = pool minus {Y, Y+1} buffer."""
    pool = pool if pool is not None else TRAIN_POOL
    train_years = [y for y in pool if y not in (holdout_year, holdout_year + 1)]
    return split_mask(rows, train_years), split_mask(rows, [holdout_year])
