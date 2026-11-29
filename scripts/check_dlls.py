"""Smoke-test scientific-stack imports / compiled backends in isolated subprocesses.

Each library is exercised in its own subprocess so a blocked DLL (e.g. a Smart
App Control / CodeIntegrity policy) fails only that one check instead of killing
the whole run. Reports OK / BLOCKED with the exact error and a summary table.

Run (from repo root, with .venv active):
    python scripts/check_dlls.py
"""

from __future__ import annotations

import subprocess
import sys

# name -> python snippet that must run without raising.
CHECKS: dict[str, str] = {
    "numpy": "import numpy as np; np.arange(10).sum()",
    "pandas": "import pandas as pd; pd.DataFrame({'a':[1,2,3]}).sum()",
    "pyarrow": "import pyarrow as pa; pa.array([1,2,3])",
    "scikit-learn": (
        "import numpy as np;"
        "from sklearn.ensemble import RandomForestRegressor;"
        "from sklearn.svm import SVR;"
        "X=np.random.RandomState(42).rand(20,3); y=X[:,0];"
        "RandomForestRegressor(n_estimators=5, random_state=42).fit(X,y);"
        "SVR().fit(X,y)"
    ),
    "xgboost": (
        "import numpy as np, xgboost as xgb;"
        "X=np.random.RandomState(42).rand(20,3); y=X[:,0];"
        "xgb.XGBRegressor(n_estimators=5, random_state=42).fit(X,y)"
    ),
    "shap": (
        "import numpy as np, xgboost as xgb, shap;"
        "X=np.random.RandomState(42).rand(20,3); y=X[:,0];"
        "m=xgb.XGBRegressor(n_estimators=5, random_state=42).fit(X,y);"
        "shap.TreeExplainer(m).shap_values(X)"
    ),
    "optuna": (
        "import optuna;"
        "optuna.logging.set_verbosity(optuna.logging.WARNING);"
        "s=optuna.create_study();"
        "s.optimize(lambda t: (t.suggest_float('x',-1,1))**2, n_trials=3)"
    ),
    "matplotlib": (
        "import matplotlib; matplotlib.use('Agg');"
        "import matplotlib.pyplot as plt, tempfile, os;"
        "fig,ax=plt.subplots(); ax.plot([0,1,2],[2,1,0]);"
        "f=tempfile.NamedTemporaryFile(suffix='.png', delete=False); f.close();"
        "fig.savefig(f.name, dpi=300); os.remove(f.name)"
    ),
    "seaborn": "import seaborn as sns; sns.color_palette()",
    "plotly": (
        "import plotly.graph_objects as go;"
        "go.Figure(go.Scatter(x=[1,2],y=[2,1])).to_json()"
    ),
    "streamlit": "import streamlit",
    "pymannkendall": (
        "import numpy as np, pymannkendall as mk;"
        "mk.original_test(np.arange(20)+np.random.RandomState(42).rand(20))"
    ),
    "geemap": "import geemap",
}


def run_check(name: str, snippet: str) -> tuple[str, str]:
    """Run one snippet in a fresh subprocess; return (status, detail)."""
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        capture_output=True, text=True, timeout=300,
    )
    if proc.returncode == 0:
        return "OK", ""
    err = (proc.stderr.strip() or proc.stdout.strip()).splitlines()
    detail = err[-1] if err else f"exit {proc.returncode}"
    return "BLOCKED", detail


def main() -> None:
    print(f"Python: {sys.executable}\n")
    results: list[tuple[str, str, str]] = []
    for name, snippet in CHECKS.items():
        print(f"checking {name} ...", flush=True)
        try:
            status, detail = run_check(name, snippet)
        except subprocess.TimeoutExpired:
            status, detail = "BLOCKED", "timeout (>300s)"
        results.append((name, status, detail))

    width = max(len(n) for n in CHECKS)
    print("\n" + "=" * (width + 40))
    print(f"{'library':<{width}}  {'status':<8}  detail")
    print("-" * (width + 40))
    for name, status, detail in results:
        print(f"{name:<{width}}  {status:<8}  {detail[:60]}")
    print("=" * (width + 40))

    n_ok = sum(1 for _, s, _ in results if s == "OK")
    n_bad = len(results) - n_ok
    print(f"\n{n_ok} OK, {n_bad} BLOCKED")
    if n_bad:
        print("Blocked:", ", ".join(n for n, s, _ in results if s == "BLOCKED"))


if __name__ == "__main__":
    main()
