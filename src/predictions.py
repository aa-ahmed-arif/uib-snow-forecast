"""Materialise the frozen 2019-2024 test predictions to a single parquet.

Reuses ``final_eval.build_test_frame`` (loads the saved Setup-F models + the
Setup-D twin, predicts the untouched test targets) WITHOUT writing the test run
log — this is a read-only re-prediction, not a new pre-registered test run. The
resulting ``data/processed/test_predictions.parquet`` is the single source other
reporting scripts read, so they never re-predict.

No training, tuning or model selection happens here. random_state=42 upstream.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

from src import final_eval  # noqa: E402

_PROCESSED = _REPO / "data" / "processed"
_PARQUET = _PROCESSED / "test_predictions.parquet"
_MELT = [4, 5, 6, 7, 8, 9]
_KEYS = ["zone_id", "target_year", "target_month", "lead"]


def build() -> pd.DataFrame:
    """Setup-F test rows with every method's prediction + the merged D-twin."""
    teF, teD, _ = final_eval.build_test_frame()
    out = teF.copy()
    # merge the Setup-D twin prediction onto the identical target rows
    dtwin = teD[_KEYS + ["pred_dxgb"]].drop_duplicates(_KEYS)
    out = out.merge(dtwin, on=_KEYS, how="left")
    out["headline"] = ~((out["band_index"] == 1) & out["target_month"].isin(_MELT))
    return out


def load_predictions() -> pd.DataFrame:
    """Read the materialised test predictions (built by ``build``)."""
    if not _PARQUET.exists():
        raise FileNotFoundError(
            f"{_PARQUET} missing - run `python src/predictions.py` first.")
    return pd.read_parquet(_PARQUET)


def main() -> None:
    _PROCESSED.mkdir(parents=True, exist_ok=True)
    df = build()
    df.to_parquet(_PARQUET, index=False)
    n = len(df)
    nh = int(df["headline"].sum())
    methods = [c[len("pred_"):] for c in df.columns if c.startswith("pred_")]
    print(f"saved {_PARQUET.relative_to(_REPO)}")
    print(f"  rows={n} (headline={nh}); methods={methods}")
    # tiny integrity echo (not a results table; for the console only)
    hp = df[df["headline"]]
    for m in ("damped_anomaly", "ensemble", "xgb", "svr", "dxgb"):
        col = f"pred_{m}"
        if col in df.columns:
            e = hp[col].to_numpy() - hp["target"].to_numpy()
            ok = np.isfinite(e)
            print(f"  headline RMSE {m:>14}: {np.sqrt(np.mean(e[ok] ** 2)):.4f}")


if __name__ == "__main__":
    main()
