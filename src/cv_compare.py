"""Phase 6 CV reporting: tuned models vs baselines on the identical common row set.

Regenerates out-of-fold CV predictions for each Setup-F tuned model (best params,
refit per expanding-window fold), adds the three baselines on the same rows, and
reports headline-set RMSE pooled by lead and broken out by lead x band x season.
No test data touched; random_state=42 upstream.

NOTE: running this re-fits the four models on each CV fold. It is deterministic
(fixed best params, no tuning or selection), but it IS a refit, so it is NOT run
during a reporting-only polish pass. It is the durable generator of
``cv_model_vs_baseline_pooled.csv`` and ``cv_model_vs_baseline_by_group.csv``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

from src import baselines, evaluate, splits  # noqa: E402
from src.features import FoldClimatology, feature_columns, make_rows  # noqa: E402
from src.models import fit_predict_fold  # noqa: E402
from src.preprocess import load_panel  # noqa: E402

_TABLES = _REPO / "reports" / "tables"
MODELS = ["ridge", "rf", "xgb", "svr"]
PRED = {"persistence": "pred_persistence", "climatology": "pred_climatology",
        "damped_anomaly": "pred_damped", "ridge": "pred_ridge", "rf": "pred_rf",
        "xgb": "pred_xgb", "svr": "pred_svr"}


def main() -> None:
    panel = load_panel()
    bp = pd.read_csv(_TABLES / "best_params.csv")
    bp_F = bp[bp["setup"] == "F"]

    rows = make_rows(panel, "F")          # populates FEATURES_F global first
    feats = feature_columns("F")

    cfg = {}
    for _, r in bp_F.iterrows():
        params = json.loads(r["params"])
        cfg[(r["model"], int(r["lead"]))] = (params, r["target"])

    oof_frames = []
    for val_year, train_years in splits.cv_folds():
        fc = FoldClimatology().fit(panel, train_years)
        rt = fc.transform(rows)
        tr_all = rt[splits.split_mask(rt, train_years)]
        va_all = rt[splits.split_mask(rt, [val_year])]
        rho = baselines.fit_rho(tr_all)
        for h in (1, 2, 3):
            tr = tr_all[tr_all["lead"] == h]
            va = va_all[va_all["lead"] == h].copy()
            va["pred_persistence"] = baselines.persistence(va)
            va["pred_climatology"] = baselines.climatology(va)
            va["pred_damped"] = baselines.damped_anomaly(va, rho)
            for m in MODELS:
                params, target = cfg[(m, h)]
                pred, _ = fit_predict_fold(m, params, tr, va, feats, target)
                va[f"pred_{m}"] = pred
            oof_frames.append(va)

    oof = pd.concat(oof_frames, ignore_index=True)

    grp = evaluate.metrics_by_group(oof, PRED, "pred_persistence", "pred_climatology")
    grp.round(4).to_csv(_TABLES / "cv_model_vs_baseline_by_group.csv", index=False)

    methods = list(PRED)
    is_hl = ~((oof["band_index"] == 1) & oof["target_month"].isin([4, 5, 6, 7, 8, 9]))
    hl = oof[is_hl]

    print("=== POOLED HEADLINE-SET CV RMSE (val 2014-2018) ===")
    print(f"{'lead':>4} " + " ".join(f"{m:>12}" for m in methods))
    pooled = {}
    for h in (1, 2, 3):
        sub = hl[hl["lead"] == h]
        y = sub["target"].to_numpy()
        line = {m: float(np.sqrt(np.mean((sub[PRED[m]].to_numpy() - y) ** 2))) for m in methods}
        pooled[h] = line
        print(f"{h:>4} " + " ".join(f"{line[m]:>12.4f}" for m in methods))
    y = hl["target"].to_numpy()
    allline = {m: float(np.sqrt(np.mean((hl[PRED[m]].to_numpy() - y) ** 2))) for m in methods}
    print(f"{'all':>4} " + " ".join(f"{allline[m]:>12.4f}" for m in methods))

    prows = [{"lead": h, **pooled[h]} for h in (1, 2, 3)] + [{"lead": "all", **allline}]
    pd.DataFrame(prows).round(4).to_csv(
        _TABLES / "cv_model_vs_baseline_pooled.csv", index=False)
    print("\nsaved cv_model_vs_baseline_pooled.csv and cv_model_vs_baseline_by_group.csv")


if __name__ == "__main__":
    main()
