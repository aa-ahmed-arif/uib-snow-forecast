"""Phase 5 — no-leakage tests for features, splits, and climatology."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src import features as F  # noqa: E402
from src import splits  # noqa: E402
from src.preprocess import load_panel  # noqa: E402

_PANEL = _REPO_ROOT / "data" / "processed" / "panel.parquet"
pytestmark = pytest.mark.skipif(
    not _PANEL.exists(), reason="run `python src/preprocess.py --force` first")

_CUT = pd.Timestamp("2015-06-01")
_PERTURB = ["scf", "era5_t2m_c", "tc_tmean_c", "chirps_pr_mm", "tc_pr_mm",
            "era5_tp_mm", "era5_swe_mm", "tc_swe_mm", "era5_snowfall_mm",
            "tc_tmean_anom", "era5_t2m_anom"]


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return load_panel()


def test_future_perturbation_leaves_setupF_features_unchanged(panel: pd.DataFrame) -> None:
    """Changing any value after month t must not change Setup-F features at origin <= t."""
    base = F.make_rows(panel, "F")
    p2 = panel.copy()
    m = p2["date"] > _CUT
    for c in _PERTURB:
        p2.loc[m, c] = p2.loc[m, c] + 999.0
    pert = F.make_rows(p2, "F")

    cols = F.feature_columns("F")
    key = ["zone_id", "date", "lead"]
    a = base[base["date"] <= _CUT].sort_values(key).reset_index(drop=True)
    b = pert[pert["date"] <= _CUT].sort_values(key).reset_index(drop=True)
    assert np.array_equal(a[cols].fillna(-9.0).to_numpy(),
                          b[cols].fillna(-9.0).to_numpy())


def test_no_test_target_in_any_training_or_cv_fold(panel: pd.DataFrame) -> None:
    rows = F.make_rows(panel, "F")
    test_years = set(splits.TEST_YEARS)
    for val_year, train_years in splits.cv_folds():
        assert set(train_years).isdisjoint(test_years)
        assert val_year not in test_years
        tr = rows[splits.split_mask(rows, train_years)]
        va = rows[splits.split_mask(rows, [val_year])]
        assert tr["target_year"].isin(test_years).sum() == 0
        assert va["target_year"].isin(test_years).sum() == 0


def test_climatology_differs_by_fold_and_excludes_future(panel: pd.DataFrame) -> None:
    rows = F.make_rows(panel, "F")
    fc14 = F.FoldClimatology().fit(panel, list(range(2001, 2014)))
    fc18 = F.FoldClimatology().fit(panel, list(range(2001, 2018)))
    # never uses years >= the validation year
    assert max(fc14.train_years_) < 2014
    assert max(fc18.train_years_) < 2018
    # different training windows -> different climatology somewhere
    c14 = fc14.transform(rows)["clim_target"]
    c18 = fc18.transform(rows)["clim_target"]
    assert not np.allclose(c14.fillna(-1), c18.fillna(-1))


def test_setupF_has_no_target_month_climate_but_setupD_does(panel: pd.DataFrame) -> None:
    F.make_rows(panel, "D")  # populate column registries
    f_cols = F.feature_columns("F")
    d_cols = F.feature_columns("D")
    assert not any(c.startswith("tgt_") for c in f_cols)
    assert any(c.startswith("tgt_") for c in d_cols)
    assert set(f_cols).issubset(set(d_cols))


def test_ineligible_targets_never_in_train_or_eval(panel: pd.DataFrame) -> None:
    rows = F.make_rows(panel, "F")
    years = splits.TRAIN_POOL + splits.TEST_YEARS
    used = rows[splits.split_mask(rows, years)]
    assert (used["target_imputed"] == 0).all()
    assert (~((used["band_index"] == 5) & used["target_month"].isin([12, 1, 2]))).all()
    assert used["target"].notna().all()
