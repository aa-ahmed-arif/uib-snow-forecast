"""Phase 6 — ML models + Optuna tuning on the expanding-window CV (test untouched).

Models (one study per model x lead, Setup F): Ridge, RandomForest, XGBoost, SVR(RBF).
Pipeline SimpleImputer(median) -> StandardScaler -> model, fit inside each fold;
predictions clipped to [0,1]. Target is an Optuna categorical {y, y_anom+clim}.
XGBoost uses early stopping on an inner-train tail (last training year) and its
best_iteration is recorded for the later final refit. random_state=42 everywhere.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src import splits  # noqa: E402
from src.features import FoldClimatology, feature_columns, make_rows  # noqa: E402
from src.preprocess import load_panel  # noqa: E402

SEED = 42
MODELS = ("ridge", "rf", "xgb", "svr")
# SVR cut to 25 at the timing gate (O(n^2) RBF bottleneck; fewer trials, no subsample).
N_TRIALS = {"ridge": 20, "rf": 50, "xgb": 50, "svr": 25}
_XGB_EARLY = 50


# --------------------------------------------------------------------------- #
# Fold caches (climatology transform done once per fold, reused by all trials)
# --------------------------------------------------------------------------- #
def build_folds(panel: pd.DataFrame, setup: str) -> tuple[dict[int, list], list[str]]:
    """{lead: [(train_df, val_df) x5]} for the CV folds, plus the feature columns."""
    rows = make_rows(panel, setup)
    feats = feature_columns(setup)
    per_lead: dict[int, list] = {h: [] for h in (1, 2, 3)}
    for val_year, train_years in splits.cv_folds():
        fc = FoldClimatology().fit(panel, train_years)
        r = fc.transform(rows)
        tr_all = r[splits.split_mask(r, train_years)]
        va_all = r[splits.split_mask(r, [val_year])]
        for h in (1, 2, 3):
            per_lead[h].append((tr_all[tr_all["lead"] == h].copy(),
                                va_all[va_all["lead"] == h].copy()))
    return per_lead, feats


# --------------------------------------------------------------------------- #
# Hyperparameter spaces and estimators
# --------------------------------------------------------------------------- #
def suggest_params(trial, model: str) -> tuple[dict, str]:
    target = trial.suggest_categorical("target", ["y", "anom"])
    if model == "ridge":
        p = {"alpha": trial.suggest_float("alpha", 1e-3, 1e3, log=True)}
    elif model == "rf":
        none = trial.suggest_categorical("max_depth_none", [True, False])
        p = {"n_estimators": trial.suggest_int("n_estimators", 200, 600),
             "max_depth": None if none else trial.suggest_int("max_depth", 4, 20),
             "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
             "max_features": trial.suggest_float("max_features", 0.3, 1.0)}
    elif model == "xgb":
        p = {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
             "max_depth": trial.suggest_int("max_depth", 3, 8),
             "n_estimators": 1500,
             "subsample": trial.suggest_float("subsample", 0.6, 1.0),
             "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
             "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
             "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 10.0)}
    elif model == "svr":
        p = {"C": trial.suggest_float("C", 0.1, 100, log=True),
             "gamma": trial.suggest_float("gamma", 1e-4, 1.0, log=True),
             "epsilon": trial.suggest_float("epsilon", 0.005, 0.1)}
    else:
        raise ValueError(model)
    return p, target


def _make_sklearn(model: str, params: dict):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR

    if model == "ridge":
        est = Ridge(random_state=SEED, **params)
    elif model == "rf":
        est = RandomForestRegressor(random_state=SEED, n_jobs=-1, **params)
    elif model == "svr":
        est = SVR(kernel="rbf", **params)
    else:
        raise ValueError(model)
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("sc", StandardScaler()), ("m", est)])


def _target_vec(df: pd.DataFrame, kind: str) -> np.ndarray:
    return df["y_anom"].to_numpy() if kind == "anom" else df["target"].to_numpy()


def fit_predict_fold(model: str, params: dict, tr: pd.DataFrame, va: pd.DataFrame,
                     feats: list[str], target: str) -> tuple[np.ndarray, int | None]:
    """Fit on a fold's train, return clipped val predictions (and XGB best_iteration)."""
    ytr = _target_vec(tr, target)
    best_iter = None
    if model == "xgb":
        import xgboost as xgb
        from sklearn.impute import SimpleImputer
        imp = SimpleImputer(strategy="median").fit(tr[feats])
        Xtr, Xva = imp.transform(tr[feats]), imp.transform(va[feats])
        last = tr["target_year"].max()
        inner = (tr["target_year"] < last).to_numpy()
        m = xgb.XGBRegressor(random_state=SEED, n_jobs=-1, eval_metric="rmse",
                             early_stopping_rounds=_XGB_EARLY, **params)
        m.fit(Xtr[inner], ytr[inner], eval_set=[(Xtr[~inner], ytr[~inner])], verbose=False)
        best_iter = int(m.best_iteration)
        pred = m.predict(Xva)
    else:
        est = _make_sklearn(model, params)
        est.fit(tr[feats], ytr)
        pred = est.predict(va[feats])
    if target == "anom":
        pred = va["clim_target"].to_numpy() + pred
    return np.clip(pred, 0.0, 1.0), best_iter


# --------------------------------------------------------------------------- #
# Optuna objective + study
# --------------------------------------------------------------------------- #
def _fold_rmse(pred: np.ndarray, va: pd.DataFrame) -> float:
    y = va["target"].to_numpy()
    return float(np.sqrt(np.mean((pred - y) ** 2)))


def make_objective(model: str, folds: list, feats: list[str]):
    def objective(trial) -> float:
        params, target = suggest_params(trial, model)
        rmses, iters = [], []
        for tr, va in folds:
            pred, bi = fit_predict_fold(model, params, tr, va, feats, target)
            rmses.append(_fold_rmse(pred, va))
            if bi is not None:
                iters.append(bi)
        if iters:
            trial.set_user_attr("best_iters", iters)
        return float(np.mean(rmses))
    return objective


def run_study(model: str, folds: list, feats: list[str], n_trials: int):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(make_objective(model, folds, feats), n_trials=n_trials)
    return study


# --------------------------------------------------------------------------- #
# Timing test
# --------------------------------------------------------------------------- #
def timing_test(panel: pd.DataFrame, n_trials: int = 5) -> None:
    foldsF, featsF = build_folds(panel, "F")
    foldsD, featsD = build_folds(panel, "D")
    print(f"5-trial timing test (per model x lead); full budget {N_TRIALS}\n")
    print(f"  {'model':>6} {'lead':>4} {'5-trial s':>10} {'s/trial':>8} "
          f"{'full trials':>11} {'proj. s':>9}")
    total = 0.0
    for setup, folds, feats, models in [("F", foldsF, featsF, MODELS),
                                        ("D", foldsD, featsD, ("xgb",))]:
        for model in models:
            for h in (1, 2, 3):
                t0 = time.perf_counter()
                run_study(model, folds[h], feats, n_trials)
                dt = time.perf_counter() - t0
                per = dt / n_trials
                nfull = N_TRIALS[model]
                proj = per * nfull
                total += proj
                tag = f"{model}" + ("·D" if setup == "D" else "")
                print(f"  {tag:>6} {h:>4} {dt:>10.1f} {per:>8.2f} {nfull:>11} {proj:>9.0f}")
    print(f"\n  PROJECTED FULL-SEARCH RUNTIME: {total:.0f} s = {total/60:.1f} min")


def _params_from_best(model: str, bp: dict) -> tuple[dict, str]:
    target = bp["target"]
    if model == "ridge":
        p = {"alpha": bp["alpha"]}
    elif model == "rf":
        p = {"n_estimators": bp["n_estimators"],
             "max_depth": None if bp["max_depth_none"] else bp.get("max_depth"),
             "min_samples_leaf": bp["min_samples_leaf"], "max_features": bp["max_features"]}
    elif model == "xgb":
        p = {"learning_rate": bp["learning_rate"], "max_depth": bp["max_depth"],
             "n_estimators": 1500, "subsample": bp["subsample"],
             "colsample_bytree": bp["colsample_bytree"],
             "min_child_weight": bp["min_child_weight"], "reg_lambda": bp["reg_lambda"]}
    else:
        p = {"C": bp["C"], "gamma": bp["gamma"], "epsilon": bp["epsilon"]}
    return p, target


def _cv_per_fold(model, params, folds, feats, target):
    out = []
    for (tr, va) in folds:
        pred, bi = fit_predict_fold(model, params, tr, va, feats, target)
        out.append((int(va["target_year"].iloc[0]), _fold_rmse(pred, va), bi))
    return out


def _refit_full(model, params, target, r_full, feats, lead, best_iter):
    import joblib
    tr = r_full[(r_full["lead"] == lead)]
    tr = tr[splits.split_mask(r_full, splits.TRAIN_POOL)[tr.index]]
    ytr = _target_vec(tr, target)
    if model == "xgb":
        import xgboost as xgb
        from sklearn.impute import SimpleImputer
        imp = SimpleImputer(strategy="median").fit(tr[feats])
        m = xgb.XGBRegressor(random_state=SEED, n_jobs=-1,
                             **{**params, "n_estimators": int(best_iter)})
        m.fit(imp.transform(tr[feats]), ytr)
        return {"kind": "xgb", "model": m, "imputer": imp, "feats": feats,
                "target": target, "best_iteration": int(best_iter)}
    est = _make_sklearn(model, params)
    est.fit(tr[feats], ytr)
    return {"kind": "sklearn", "model": est, "feats": feats, "target": target}


def run_full(panel: pd.DataFrame) -> None:
    import json
    import joblib
    import optuna

    tables = _REPO_ROOT / "reports" / "tables"
    mdir = _REPO_ROOT / "models"
    tables.mkdir(parents=True, exist_ok=True)
    mdir.mkdir(parents=True, exist_ok=True)

    best_rows, cv_rows, abl_rows, trial_frames = [], [], [], []
    jobs = [("F", m) for m in MODELS] + [("D", "xgb")]

    for setup in ("F", "D"):
        folds, feats = build_folds(panel, setup)
        fc_full = FoldClimatology().fit(panel, splits.TRAIN_POOL)
        r_full = fc_full.transform(make_rows(panel, setup))
        for s, model in [(s, m) for (s, m) in jobs if s == setup]:
            for h in (1, 2, 3):
                t0 = time.perf_counter()
                study = run_study(model, folds[h], feats, N_TRIALS[model])
                dt = time.perf_counter() - t0
                bp = study.best_params
                params, target = _params_from_best(model, bp)

                fold_res = _cv_per_fold(model, params, folds[h], feats, target)
                best_iter = None
                if model == "xgb":
                    iters = [bi for *_, bi in fold_res if bi is not None]
                    best_iter = int(np.mean(iters)) if iters else 300
                for vy, rmse, _ in fold_res:
                    cv_rows.append({"setup": setup, "model": model, "lead": h,
                                    "fold_val_year": vy, "rmse": rmse})

                other = "anom" if target == "y" else "y"
                other_rmse = float(np.mean([r for _, r, _ in
                                            _cv_per_fold(model, params, folds[h], feats, other)]))
                abl_rows.append({"setup": setup, "model": model, "lead": h,
                                 "chosen_target": target, "cv_rmse_chosen": study.best_value,
                                 "other_target": other, "cv_rmse_other": other_rmse})

                bundle = _refit_full(model, params, target, r_full, feats, h, best_iter or 300)
                joblib.dump(bundle, mdir / f"{setup}_{model}_h{h}.joblib")

                best_rows.append({"setup": setup, "model": model, "lead": h,
                                  "target": target, "cv_rmse": study.best_value,
                                  "best_iteration": best_iter, "n_trials": N_TRIALS[model],
                                  "fit_s": round(dt, 1), "params": json.dumps(params)})
                tdf = study.trials_dataframe()
                tdf.insert(0, "setup", setup); tdf.insert(1, "model", model); tdf.insert(2, "lead", h)
                trial_frames.append(tdf)
                print(f"[{setup} {model} h{h}] best CV RMSE {study.best_value:.4f} "
                      f"target={target} ({dt:.0f}s)", flush=True)

    pd.DataFrame(best_rows).to_csv(tables / "best_params.csv", index=False)
    pd.DataFrame(cv_rows).to_csv(tables / "cv_results.csv", index=False)
    pd.DataFrame(abl_rows).to_csv(tables / "target_ablation.csv", index=False)
    pd.concat(trial_frames, ignore_index=True).to_csv(tables / "optuna_trials.csv", index=False)
    print(f"\nsaved best_params.csv, cv_results.csv, target_ablation.csv, optuna_trials.csv "
          f"and {len(best_rows)} models to models/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6 — model tuning.")
    parser.add_argument("--timing", action="store_true", help="5-trial timing test")
    parser.add_argument("--full", action="store_true", help="run the full CV search")
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()
    panel = load_panel()
    if args.timing:
        timing_test(panel, args.trials)
    elif args.full:
        run_full(panel)
    else:
        print("pass --timing or --full")


if __name__ == "__main__":
    main()
