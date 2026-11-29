"""Phase 9 — scenario twin invariants.

* ΔT=0 reproduces the baseline feature matrix (and predictions) exactly.
* Only temperature-derived columns change under ΔT; the 6 shift by exactly ΔT and
  tgt_pdm_tc_fwd is recomputed; every other column is untouched.
* The monotone-constrained variant never increases SCF as ΔT rises.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

from src import scenario  # noqa: E402
from src.preprocess import load_panel  # noqa: E402

_PANEL = _REPO / "data" / "processed" / "panel.parquet"
pytestmark = pytest.mark.skipif(
    not _PANEL.exists(), reason="run `python src/preprocess.py --force` first")


@pytest.fixture(scope="module")
def panel():
    return load_panel()


@pytest.fixture(scope="module")
def twin(panel):
    return scenario.fit_twin(panel, scenario.ALL_YEARS, scenario.ALL_YEARS)


@pytest.fixture(scope="module")
def rows(panel, twin):
    return scenario.rows_for(panel, twin)


def test_dt0_reproduces_baseline(twin, rows):
    feats = twin["feats"]
    X0 = scenario.scenario_X(rows, feats, 0.0).to_numpy()
    assert np.array_equal(X0, rows[feats].to_numpy(), equal_nan=True)
    base = np.clip(rows["clim_target"].to_numpy()
                   + twin["model"].predict(twin["imputer"].transform(rows[feats])), 0, 1)
    assert np.array_equal(scenario.predict_scf(twin, rows, 0.0), base)


def test_only_temp_columns_change(twin, rows):
    feats = twin["feats"]
    X0 = rows[feats]
    X1 = scenario.scenario_X(rows, feats, 1.0)
    non_temp = [c for c in feats if c not in scenario.TEMP7]
    assert np.array_equal(X0[non_temp].to_numpy(), X1[non_temp].to_numpy(), equal_nan=True)
    for c in scenario.SHIFT6:
        assert np.allclose((X1[c] - X0[c]).dropna(), 1.0)
    assert np.allclose(X1[scenario.PDM].to_numpy(),
                       (rows["tgt_tc_tmean"] + 1.0).clip(lower=0).to_numpy(), equal_nan=True)


def test_monotone_never_increases(panel):
    mtwin = scenario.fit_twin(panel, scenario.ALL_YEARS, scenario.ALL_YEARS, monotone=True)
    rows = scenario.rows_for(panel, mtwin)
    d = scenario.predict_scf(mtwin, rows, 2.0) - scenario.predict_scf(mtwin, rows, 0.0)
    assert (d <= 1e-6).all(), f"monotone variant increased SCF on {(d > 1e-6).sum()} rows"
