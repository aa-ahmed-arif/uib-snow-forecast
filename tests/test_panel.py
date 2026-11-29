"""Tests for the Phase 4 processed panel (data/processed/panel.parquet)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.preprocess import TRAIN_YEARS, load_panel  # noqa: E402

_PANEL = _REPO_ROOT / "data" / "processed" / "panel.parquet"
_MISS = _REPO_ROOT / "reports" / "tables" / "missingness_report.csv"

pytestmark = pytest.mark.skipif(
    not _PANEL.exists(), reason="run `python src/preprocess.py --force` first")


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return load_panel()


def test_row_count(panel: pd.DataFrame) -> None:
    assert len(panel) == 42 * 288 == 12096


def test_keys_unique(panel: pd.DataFrame) -> None:
    assert not panel.duplicated(subset=["zone_id", "year", "month"]).any()


def test_scf_in_unit_range(panel: pd.DataFrame) -> None:
    for col in ("scf", "fsc"):
        assert panel[col].notna().all(), f"{col} has NaN"
        assert panel[col].between(0.0, 1.0).all(), f"{col} outside [0,1]"


def test_train_years_exclude_test_period() -> None:
    assert max(TRAIN_YEARS) < 2019


def test_climatology_fill_uses_no_test_years(panel: pd.DataFrame) -> None:
    """Climatology-imputed values must equal the 2001-2018 good-month mean."""
    train = set(TRAIN_YEARS)
    good = panel[(panel["scf_imputed"] == 0)]  # non-imputed = observed good months
    zone_clim = (good[good["year"].isin(train)]
                 .groupby(["zone_id", "month"])["scf_raw"].mean())

    clim_rows = panel[panel["impute_method"] == "climatology"]
    assert len(clim_rows) > 0
    for _, r in clim_rows.iterrows():
        expected = zone_clim.get((r["zone_id"], r["month"]))
        assert expected == pytest.approx(r["scf"], abs=1e-6), (
            f"zone {r['zone_id']} {int(r['year'])}-{int(r['month'])} "
            f"climatology fill {r['scf']} != 2001-2018 mean {expected}")


def test_imputed_count_matches_report(panel: pd.DataFrame) -> None:
    miss = pd.read_csv(_MISS)
    assert int(panel["scf_imputed"].sum()) == int(miss["n_imputed"].sum())
    # methods partition the imputed rows exactly.
    by_method = panel.loc[panel["scf_imputed"] == 1, "impute_method"].value_counts()
    assert by_method.get("interp", 0) == int(miss["n_interp"].sum())
    assert by_method.get("climatology", 0) == int(miss["n_climatology"].sum())
    assert by_method.get("band_fallback", 0) == int(miss["n_band_fallback"].sum())
