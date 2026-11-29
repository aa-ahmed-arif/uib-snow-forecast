"""Phase 8 — SHAP explanation of the XGB models (TreeExplainer; NO fitting).

Explains (i) the Setup-F forecast XGB at h=1 and (ii) the Setup-D diagnostic twin
XGB at h=1 on the 2019-2024 test rows. Produces beeswarm (top 15), mean|SHAP|
grouped into feature families per elevation band, dependence plots (SWE for F,
target-month temperature anomaly for D), and the tc_swe share of importance in B5.

Pure post-hoc explanation: models are loaded from models/*.joblib, nothing is
refit, the test set is only read.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

from src import final_eval  # noqa: E402

_TABLES = _REPO / "reports" / "tables"
_FIGS = _REPO / "reports" / "figures"
_MODELS = _REPO / "models"

FAMILIES = ["snow state", "temperature", "precip", "SWE", "calendar", "terrain",
            "basin"]
_CAL = {"sin_month", "cos_month", "months_since_oct"}
_TERRAIN = {"elev_mean", "elev_std", "slope_mean", "northness", "eastness",
            "area_km2", "band_index"}


def family_of(feat: str) -> str:
    """Map a feature name to one of the 7 families (checked in priority order)."""
    if feat.startswith("scf"):
        return "snow state"
    if feat.startswith("basin_"):
        return "basin"
    if feat in _CAL:
        return "calendar"
    if "swe" in feat:                       # era5/tc swe + int_swe_tanom
        return "SWE"
    if any(t in feat for t in ("t2m", "tmean", "tmax", "tmin", "pdm")):
        return "temperature"
    if any(t in feat for t in ("chirps", "_pr", "tp_mm", "era5_tp", "snowfall")):
        return "precip"
    if feat in _TERRAIN:
        return "terrain"
    return "other"


def _explain(setup: str, te: pd.DataFrame):
    import shap
    b = joblib.load(_MODELS / f"{setup}_xgb_h1.joblib")
    feats = b["feats"]
    sub = te[te["lead"] == 1].copy()
    X = b["imputer"].transform(sub[feats])
    Xdf = pd.DataFrame(X, columns=feats, index=sub.index)
    sv = shap.TreeExplainer(b["model"]).shap_values(Xdf)
    return b, sub, feats, Xdf, np.asarray(sv)


def _beeswarm(setup, Xdf, sv):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    plt.figure()
    shap.summary_plot(sv, Xdf, max_display=15, show=False, plot_size=(3.5, 4.2))
    plt.title(f"{setup}: XGB h=1 SHAP (test)", fontsize=7)
    plt.gcf().set_dpi(300)
    plt.tight_layout()
    plt.savefig(_FIGS / f"shap_beeswarm_{setup}.png", dpi=300)
    plt.close("all")


def _family_by_band(setup, sub, feats, sv) -> pd.DataFrame:
    fam = np.array([family_of(f) for f in feats])
    unmapped = sorted(set(feats[i] for i in range(len(feats)) if fam[i] == "other"))
    if unmapped:
        print(f"  [warn {setup}] unmapped features -> other: {unmapped}")
    rows = []
    abssv = np.abs(sv)
    bands = sorted(sub["band_index"].unique())
    for band in bands:
        m = (sub["band_index"] == band).to_numpy()
        if m.sum() == 0:
            continue
        mean_abs = abssv[m].mean(axis=0)                 # per feature
        for family in FAMILIES:
            val = float(mean_abs[fam == family].sum())
            rows.append({"setup": setup, "band": int(band), "family": family,
                         "mean_abs_shap": val})
    return pd.DataFrame(rows)


def _family_figure(setup, df_fam):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    piv = df_fam.pivot(index="band", columns="family", values="mean_abs_shap")[FAMILIES]
    bands = piv.index.to_numpy()
    x = np.arange(len(bands)); w = 0.8 / len(FAMILIES)
    colors = plt.cm.tab10(np.linspace(0, 1, len(FAMILIES)))
    fig, ax = plt.subplots(figsize=(3.5, 2.8), dpi=300)
    for i, family in enumerate(FAMILIES):
        ax.bar(x + (i - len(FAMILIES) / 2) * w, piv[family].to_numpy(), w,
               label=family, color=colors[i])
    ax.set_xticks(x); ax.set_xticklabels([f"B{b}" for b in bands], fontsize=6)
    ax.set_ylabel("mean |SHAP|", fontsize=6); ax.tick_params(labelsize=6)
    ax.legend(fontsize=4.5, ncol=2, frameon=False)
    ax.set_title(f"{setup}: SHAP importance by family x band (test)", fontsize=6)
    fig.tight_layout(); fig.savefig(_FIGS / f"shap_family_by_band_{setup}.png")
    plt.close(fig)


def _dependence(setup, feat, Xdf, sv, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    if feat not in Xdf.columns:
        print(f"  [warn {setup}] dependence feature {feat} missing")
        return
    plt.figure(figsize=(3.5, 2.8))
    shap.dependence_plot(feat, sv, Xdf, show=False, ax=plt.gca(), dot_size=4)
    plt.title(f"{setup}: SHAP dependence, {feat}", fontsize=6)
    plt.gca().tick_params(labelsize=6)
    plt.tight_layout(); plt.savefig(_FIGS / f"shap_dependence_{setup}_{tag}.png", dpi=300)
    plt.close("all")


def main() -> None:
    _FIGS.mkdir(parents=True, exist_ok=True)
    teF, teD, _ = final_eval.build_test_frame()

    fam_frames = []
    tc_swe_share = {}
    store = {}
    for setup, te in [("F", teF), ("D", teD)]:
        b, sub, feats, Xdf, sv = _explain(setup, te)
        store[setup] = (Xdf, sv)
        _beeswarm(setup, Xdf, sv)
        df_fam = _family_by_band(setup, sub, feats, sv)
        fam_frames.append(df_fam)
        _family_figure(setup, df_fam)

        # tc_swe share of total |SHAP| in band 5
        fa = np.abs(sv)
        tcswe_cols = [i for i, f in enumerate(feats) if f.startswith("tc_swe")]
        m5 = (sub["band_index"] == 5).to_numpy()
        if m5.sum() and tcswe_cols:
            tot = fa[m5].mean(axis=0).sum()
            tcswe = fa[m5][:, tcswe_cols].mean(axis=0).sum()
            tc_swe_share[setup] = float(tcswe / tot) if tot > 0 else np.nan
        print(f"[{setup}] explained {len(sub)} test rows at h=1; "
              f"tc_swe share of B5 |SHAP| = {tc_swe_share.get(setup, np.nan):.3f}")

    _dependence("F", "era5_swe_mm_t", *store["F"], tag="swe")
    _dependence("D", "tgt_era5_t2m_anom", *store["D"], tag="tgt_tanom")

    out = pd.concat(fam_frames, ignore_index=True)
    out.round(5).to_csv(_TABLES / "shap_importance_by_band.csv", index=False)

    # top families overall per setup
    print("\n=== top-3 families by total mean|SHAP| (summed over bands) ===")
    for setup in ("F", "D"):
        s = (out[out["setup"] == setup].groupby("family")["mean_abs_shap"].sum()
             .sort_values(ascending=False))
        print(f"  {setup}: " + ", ".join(f"{k} {v:.3f}" for k, v in s.head(3).items()))
    print("\nsaved shap_importance_by_band.csv + 6 figures")


if __name__ == "__main__":
    main()
