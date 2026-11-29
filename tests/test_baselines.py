"""Phase 5 — baselines share an identical scored row set per (lead, band, season)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src import baselines, evaluate, splits  # noqa: E402
from src.features import FoldClimatology, make_rows  # noqa: E402
from src.preprocess import load_panel  # noqa: E402

_PANEL = _REPO_ROOT / "data" / "processed" / "panel.parquet"
pytestmark = pytest.mark.skipif(
    not _PANEL.exists(), reason="run `python src/preprocess.py --force` first")

_PRED = ["pred_persistence", "pred_climatology", "pred_damped"]


@pytest.fixture(scope="module")
def pred_rows() -> pd.DataFrame:
    panel = load_panel()
    rows = make_rows(panel, "F")
    val_year, train_years = splits.cv_folds()[-1]   # val 2018
    fc = FoldClimatology().fit(panel, train_years)
    r = fc.transform(rows)
    va = r[splits.split_mask(r, [val_year])]
    rho = baselines.fit_rho(r[splits.split_mask(r, train_years)])
    return baselines._add_predictions(va, rho)


def test_all_methods_have_finite_climatology(pred_rows: pd.DataFrame) -> None:
    """Band fallback => clim_origin/clim_target never missing on eligible rows."""
    assert pred_rows["clim_origin"].notna().all()
    assert pred_rows["clim_target"].notna().all()


def test_common_row_set_identical_across_methods(pred_rows: pd.DataFrame) -> None:
    for (lead, band), grp in pred_rows.groupby(["lead", "band_index"]):
        masks = [np.isfinite(grp[c].to_numpy()) for c in _PRED]
        for m in masks[1:]:
            assert np.array_equal(masks[0], m), f"lead {lead} band {band}: method rows differ"


def test_metrics_report_equal_n_per_group(pred_rows: pd.DataFrame) -> None:
    pc = {"persistence": "pred_persistence", "climatology": "pred_climatology",
          "damped_anomaly": "pred_damped"}
    rep = evaluate.metrics_by_group(pred_rows, pc, "pred_persistence", "pred_climatology")
    for _, grp in rep.groupby(["lead", "band", "season"]):
        assert grp["n"].nunique() == 1, "methods scored on different row counts"
    assert "headline" in rep.columns
    assert not rep[(rep["band"] == 1) & (rep["season"] == "Apr-Sep")]["headline"].any()
