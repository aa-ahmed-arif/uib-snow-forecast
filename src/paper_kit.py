"""Assemble reports/paper/ : renamed figures, LaTeX tables, figures.md, numbers.md.

No new analysis and no model use. Reads reports/tables/*.csv and reports/figures/
*.png only; every value quoted in numbers.md is read from a CSV at build time (never
hard-coded), except the UIB polygon area (a fixed zoning constant, labelled as such).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

T = _REPO / "reports" / "tables"
F = _REPO / "reports" / "figures"
PAPER = _REPO / "reports" / "paper"
PFIG = PAPER / "figures"

# figures in paper order: (source png, caption)
FIGS = [
    ("uib_zones_map.png", "study area: UIB sub-basins and elevation-band zones"),
    ("eda_seasonal_cycle.png", "monthly SCF seasonal cycle by elevation band (2001-2024)"),
    ("eda_scf_heatmaps.png", "mean SCF by elevation band and month"),
    ("eda_corr_matrix.png", "correlation among SCF and candidate driver features"),
    ("test_rmse_vs_lead.png", "test RMSE vs lead for all methods (headline set)"),
    ("loyo_drmse_by_year.png", "leave-one-year-out dRMSE vs damped anomaly, by year and lead"),
    ("test_bias_diagnostic.png", "test-set warm shift and model error vs origin temperature anomaly"),
    ("shap_beeswarm_F.png", "SHAP values, Setup-F forecast XGB, h=1 (test rows)"),
    ("shap_beeswarm_D.png", "SHAP values, Setup-D diagnostic twin XGB, h=1 (test rows)"),
    ("zone_trend_map.png", "per-zone Sen's-slope SCF trend (annual, MAM, JJA); none survive FDR"),
    ("pixel_trend_map.png", "per-pixel Mar-Sep SCF Sen's-slope trend at 1 km, 2001-2024; significance not tested (Kendall p-value band degenerate)"),
    ("scenario_dSCF_heatmap.png", "twin warming sensitivity: dSCF per degC by band and target month (grey = excluded B5 Dec-Feb targets)"),
    ("scenario_sensitivity_vs_tmean.png", "dSCF per degC vs climatological target-month temperature"),
    ("scenario_sca_change.png", "UIB snow-covered-area change by month at +1 and +2 degC"),
]
DOUBLE = {"zone_trend_map.png"}   # 7.16 in double column; rest single (3.5 in)


# --------------------------------------------------------------------------- #
# LaTeX helpers
# --------------------------------------------------------------------------- #
def esc(s):
    return str(s).replace("_", r"\_").replace("%", r"\%")


def _fmt_params(params: dict, best_iter) -> str:
    """Compact 'k=v' best-hyperparameter string (floats to 3 sig figs)."""
    parts = []
    for k, v in params.items():
        if isinstance(v, float):
            parts.append(f"{k}={v:.3g}")
        else:
            parts.append(f"{k}={v}")
    if pd.notna(best_iter):
        parts.append(f"n_est(ES)={int(best_iter)}")
    return ", ".join(parts).replace("_", r"\_")   # escape for LaTeX


def build_hyperparams_table():
    """Setup-F best hyperparameters per (model, lead), search ranges in the caption."""
    import json
    bp = pd.read_csv(T / "best_params.csv")
    bpf = bp[bp["setup"] == "F"].copy()
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
             r"\caption{Best Setup-F hyperparameters per model and lead (Optuna TPE, "
             r"seed 42; Ridge 20, RF 50, XGB 50, SVR 25 trials). Search ranges: Ridge "
             r"$\alpha\in[10^{-3},10^{3}]$ log; RF n\_est 200--600, max\_depth "
             r"$\{$None,4--20$\}$, min\_leaf 1--20, max\_feat 0.3--1.0; XGB lr 0.01--0.2 "
             r"log, depth 3--8, subsample/colsample 0.6--1.0, min\_child 1--10, "
             r"$\lambda$ 0--10, n\_est 1500 + early stopping; SVR $C$ 0.1--100 log, "
             r"$\gamma$ $10^{-4}$--1 log, $\epsilon$ 0.005--0.1. CV RMSE is the Optuna "
             r"objective over all common eligible rows, so it differs from the "
             r"headline-set CV in Table~\ref{tab:cv}.}",
             r"\label{tab:hyperparams}",
             r"\begin{tabular}{llrp{5.2cm}}", r"\toprule",
             r"Model & h & CV RMSE & Best values \\", r"\midrule"]
    for _, r in bpf.sort_values(["model", "lead"]).iterrows():
        params = json.loads(r["params"])
        best = _fmt_params(params, r.get("best_iteration"))
        lines.append(f"{esc(r['model'])} & {int(r['lead'])} & "
                     f"{float(r['cv_rmse']):.4f} & {best} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (PAPER / "tab_hyperparams.tex").write_text("\n".join(lines), encoding="utf-8")


def df_to_booktabs(df, colfmt, header, caption, label, floatfmt="%.4f", size=""):
    lines = [r"\begin{table}[t]", r"\centering",
             rf"\caption{{{caption}}}", rf"\label{{{label}}}"]
    if size:
        lines.append(size)
    lines += [rf"\begin{{tabular}}{{{colfmt}}}", r"\toprule",
              " & ".join(header) + r" \\", r"\midrule"]
    int_cols = {c for c in df.columns if pd.api.types.is_integer_dtype(df[c])}
    float_cols = {c for c in df.columns if pd.api.types.is_float_dtype(df[c])}
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if c in int_cols:
                cells.append(esc(int(v)))
            elif c in float_cols:
                cells.append("" if pd.isna(v) else floatfmt % float(v))
            else:
                cells.append(esc(v))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    fname = label.replace(":", "_") + ".tex"      # ':' illegal in Windows filenames
    (PAPER / fname).write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def build_figures():
    # persistence RMSE per lead for the fig05 caption (it is off the axes)
    tp = pd.read_csv(T / "test_results_pooled.csv")
    per = tp[(tp["scope"] == "headline") & (tp["method"] == "persistence")].copy()
    per["lead"] = per["lead"].astype(str)
    pvals = {lead: per[per["lead"] == lead]["rmse"].iloc[0] for lead in ("1", "2", "3")}
    persist_note = (f" Persistence (off scale): "
                    f"h=1 {pvals['1']:.3f}, h=2 {pvals['2']:.3f}, h=3 {pvals['3']:.3f}.")

    fig_rows = []
    for i, (src, cap) in enumerate(FIGS, 1):
        if src == "test_rmse_vs_lead.png":
            cap = cap + persist_note
        sp = F / src
        dst = PFIG / f"fig{i:02d}_{src.replace('.png', '')}.png"
        shutil.copy(sp, dst)
        dpi = Image.open(sp).info.get("dpi", (None, None))[0]
        width = "double (7.16 in)" if src in DOUBLE else "single (3.5 in)"
        fig_rows.append((f"fig{i:02d}", dst.name, cap, dpi, width))
    (PAPER / "figures.md").write_text(
        "# Figures (paper order)\n\n"
        "All panels rendered at 300 dpi; width class noted for IEEE columns.\n\n"
        + "\n".join(f"- **{n}** (`figures/{fn}`, {w}, {int(d) if d else '?'} dpi): {c}"
                    for n, fn, c, d, w in fig_rows) + "\n", encoding="utf-8")
    bad = [r for r in fig_rows if not r[3] or abs(r[3] - 300) > 1]
    print("figures copied:", len(fig_rows), "| non-300-dpi:", [r[1] for r in bad] or "none")


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def build_tables():
    # datasets (hand-authored structure; values are catalogue facts)
    (PAPER / "tab_datasets.tex").write_text("\n".join([
        r"\begin{table}[t]", r"\centering",
        r"\caption{Earth observation and reanalysis datasets. CHIRPS is 0.05$^\circ$ "
        r"daily precipitation summed to monthly totals.}",
        r"\label{tab:datasets}",
        r"\begin{tabular}{lllll}", r"\toprule",
        r"Dataset & Variable & Native res. & Role & Cite \\", r"\midrule",
        r"MODIS MOD10A1/MYD10A1 v6.1 & NDSI snow cover & 500 m daily & SCF target+lags & \cite{hall_modis} \\",
        r"TerraClimate & Tmean/Tmax/Tmin, precip, SWE & 1/24$^\circ$ monthly & drivers & \cite{abatzoglou_terraclimate} \\",
        r"CHIRPS v2.0 & precipitation (daily$\to$monthly) & 0.05$^\circ$ daily & driver & \cite{funk_chirps} \\",
        r"ERA5-Land monthly & t2m, total precip, snowfall, SWE & 0.1$^\circ$ monthly & drivers & \cite{munoz_era5land} \\",
        r"HydroBASINS L6 & sub-basin polygons & vector & zoning & \cite{lehner_hydrobasins} \\",
        r"SRTMGL1 v003 & elevation/terrain & 30 m & bands+terrain & \cite{farr_srtm} \\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]), encoding="utf-8")

    # hyperparameter best values (Setup-F); search ranges + trials go in the caption
    build_hyperparams_table()

    # CV pooled
    cv = pd.read_csv(T / "cv_model_vs_baseline_pooled.csv")
    cvl = cv[cv["lead"].astype(str) != "all"].copy()
    cvl["lead"] = cvl["lead"].astype(int)
    df_to_booktabs(
        cvl[["lead", "persistence", "climatology", "damped_anomaly", "ridge", "rf", "xgb", "svr"]],
        "lrrrrrrr", ["Lead", "Persist", "Clim", "Damped", "Ridge", "RF", "XGB", "SVR"],
        "Cross-validation RMSE (headline set), pooled by lead.", "tab:cv")

    # test pooled (headline, RMSE by method x lead)
    tp = pd.read_csv(T / "test_results_pooled.csv")
    th = tp[(tp["scope"] == "headline") & (tp["lead"].astype(str) != "all")].pivot(
        index="lead", columns="method", values="rmse").reset_index()
    th["lead"] = th["lead"].astype(int)
    order = ["lead", "persistence", "climatology", "damped_anomaly", "ridge", "rf", "xgb",
             "svr", "ensemble", "D_xgb_twin"]
    th = th[[c for c in order if c in th.columns]]
    df_to_booktabs(
        th, "l" + "r" * (len(th.columns) - 1),
        ["Lead", "Persist", "Clim", "Damped", "Ridge", "RF", "XGB", "SVR", "Ens", "D-twin"][:len(th.columns)],
        "Test RMSE (2019-2024, headline set), pooled by lead. The Setup-D twin uses the "
        "observed target-month weather, which is unavailable at forecast time, so it is "
        "an upper bound given a perfect monthly weather forecast, not a forecast method.",
        "tab:test")

    # significance
    sg = pd.read_csv(T / "test_significance.csv")
    df_to_booktabs(
        sg[["model", "lead", "dRMSE", "ci95_low", "ci95_high", "dm_stat", "dm_p"]],
        "llrrrrr", ["Model", "h", "dRMSE", "CI lo", "CI hi", "DM", "p"],
        "Significance vs damped anomaly (moving-block bootstrap 95\\% CI; "
        "Diebold-Mariano). Bootstrap CIs exclude 0 at h=2-3 for several models where DM "
        "does not; with only 6 test years the tests have limited power.",
        "tab:significance")

    # LOYO summary
    lo = pd.read_csv(T / "loyo_results.csv")
    ml = ["ridge", "rf", "xgb", "svr", "ensemble"]
    agg = (lo[lo["method"].isin(ml)].groupby(["group", "method", "lead"])["dRMSE"].mean()
           .reset_index())
    piv = agg.pivot_table(index=["group", "method"], columns="lead", values="dRMSE").reset_index()
    piv.columns = ["group", "model", "h1", "h2", "h3"]
    df_to_booktabs(piv, "llrrr", ["Group", "Model", "h=1", "h=2", "h=3"],
                   "LOYO mean dRMSE vs damped anomaly, by year-group and lead (negative "
                   "favours the model).", "tab:loyo")

    # scenario sensitivity by band
    bo = pd.read_csv(T / "scenario_bootstrap_spread.csv")
    bo["band"] = bo["band"].astype(int)
    df_to_booktabs(bo[["band", "p05", "p50", "p95"]], "lrrr",
                   ["Band", "5\\%", "median", "95\\%"],
                   "Twin warming sensitivity dSCF per degC by band (year-block "
                   "bootstrap).", "tab:scenario")

    # post-hoc metrics (if present — written by src/posthoc_metrics.py)
    ph = T / "posthoc_metrics.csv"
    if ph.exists():
        pm = pd.read_csv(ph)
        pm["lead"] = pm["lead"].astype(str)
        main = pm[(pm["row"] == "main") & (pm["method"] != "climatology")]
        r2 = main.pivot(index="method", columns="lead", values="anom_r2")
        cr = main.pivot(index="method", columns="lead", values="anom_corr")
        leads = [l for l in ["1", "2", "3", "all"] if l in r2.columns]
        tab = pd.DataFrame({"method": r2.index.astype(str)})
        headers = ["Method"]
        for l in leads:
            lbl = f"h{l}" if l.isdigit() else "pooled"
            tab[f"{lbl}_r2"] = r2[l].to_numpy()
            tab[f"{lbl}_r"] = cr[l].to_numpy()
            headers += [f"{lbl} $R^2$", f"{lbl} $r$"]
        df_to_booktabs(tab, "l" + "rr" * len(leads), headers,
                       "Post-hoc, descriptive (not pre-registered): anomaly $R^2$ and "
                       "signed anomaly correlation $r$ (y$-$clim vs pred$-$clim) per "
                       "method and lead on headline test rows. $R^2$ hides the sign, so "
                       "a negative correlation (e.g. XGBoost at h=3) still shows a small "
                       "positive $R^2$. Climatology is omitted (its anomaly is "
                       "identically zero). Clipping damped-anomaly predictions to [0,1] "
                       "raises its pooled anomaly $R^2$ from 0.078 to 0.082 (robustness "
                       "row in posthoc\\_metrics.csv).", "tab:posthoc",
                       floatfmt="%.3f", size="\\footnotesize")
    print("wrote LaTeX tables")


# --------------------------------------------------------------------------- #
# numbers.md (every value read from a CSV)
# --------------------------------------------------------------------------- #
def build_numbers():
    zt = pd.read_csv(T / "zone_table.csv")
    n_zones = len(zt)
    n_sub = zt["zone_id"].apply(lambda z: z // 10).nunique()
    area_pixel = zt["area_km2"].sum() if "area_km2" in zt.columns else float("nan")
    # Headline area = sum of the vectorised sub-basin polygons (Phase-1 zoning export,
    # not derivable from the 500 m zone-pixel tables); pixel area is area_pixel above.
    area_vector = 203879.0

    gc = pd.read_csv(T / "gee_costs.csv").set_index("stage")["eecu_h"]
    px = pd.read_csv(T / "pixel_trend_summary.csv").set_index("metric")["value"]

    tr = pd.read_csv(T / "trends.csv")
    n_series_zones = tr["zone_id"].nunique()
    _map = tr["period"].isin(["annual", "MAM", "JJA"])
    n_raw_map = int((tr[_map]["p_value"] < 0.05).sum())     # periods shown on the map
    n_raw_all = int((tr["p_value"] < 0.05).sum())           # all five periods
    n_fdr = int(tr["significant_fdr"].sum())

    cv = pd.read_csv(T / "cv_model_vs_baseline_pooled.csv")
    cvi = cv.copy(); cvi["lead"] = cvi["lead"].astype(str); cvi = cvi.set_index("lead")
    cv_all = cvi.loc["all"]

    tp = pd.read_csv(T / "test_results_pooled.csv")
    tph = tp[(tp["scope"] == "headline") & (tp["lead"].astype(str) == "all")].set_index("method")
    tpl = tp[(tp["scope"] == "headline")].copy()
    tpl["lead"] = tpl["lead"].astype(str)
    dmp = tpl[tpl["method"] == "damped_anomaly"].set_index("lead")["rmse"]

    sg = pd.read_csv(T / "test_significance.csv")
    n_beats = int(((sg["dRMSE"] < 0) & (sg["ci95_high"] < 0)).sum())
    svr_h2 = sg[(sg["model"] == "svr") & (sg["lead"] == 2)].iloc[0]

    shap = pd.read_csv(T / "shap_importance_by_band.csv")
    fam = shap.groupby(["setup", "family"])["mean_abs_shap"].sum()
    tot = shap.groupby("setup")["mean_abs_shap"].sum()
    share = (fam / tot * 100)

    def sh(setup, family):
        try:
            return share.loc[(setup, family)]
        except KeyError:
            return 0.0

    mdf = pd.read_csv(T / "scenario_monotonicity.csv")
    mono = {str(b): v for b, v in zip(mdf["band"].astype(str), mdf["share_increasing"])}
    extr = pd.read_csv(T / "scenario_extrapolation.csv")
    extr["band"] = extr["band"].astype(str)
    ex1 = extr[(extr["dT"] == 1.0) & (extr["band"] == "all")]["share_extrapolating"].iloc[0]
    ex2 = extr[(extr["dT"] == 2.0) & (extr["band"] == "all")]["share_extrapolating"].iloc[0]
    bo = pd.read_csv(T / "scenario_bootstrap_spread.csv").set_index("band")
    sca = pd.read_csv(T / "scenario_sca_change_by_month.csv").set_index("month")

    # heatmap all-years vs 2001-2018 correlation (flattened grids)
    ha = pd.read_csv(T / "scenario_dSCF_per_degC_allyears.csv").set_index("band").to_numpy().ravel()
    hb = pd.read_csv(T / "scenario_dSCF_per_degC_2001_2018.csv").set_index("band").to_numpy().ravel()
    ok = np.isfinite(ha) & np.isfinite(hb)
    hm_corr = float(np.corrcoef(ha[ok], hb[ok])[0, 1])

    bins_line = ""
    binp = T / "scenario_sensitivity_bins.csv"
    if binp.exists():
        b = pd.read_csv(binp)
        def bv(var, bn):
            return b[(b["variant"] == var) & (b["tmean_bin"] == bn)]["mean_dSCF_per_degC"].iloc[0]
        bins_line = (
            f"- Sensitivity by clim Tmean bin (monotone / unconstrained), "
            f"`scenario_sensitivity_bins.csv`:\n"
            f"  <-8C {bv('monotone','<-8C'):.4f} / {bv('unconstrained','<-8C'):.4f}; "
            f"-8..+4C {bv('monotone','-8..+4C'):.4f} / {bv('unconstrained','-8..+4C'):.4f}; "
            f">+4C {bv('monotone','>+4C'):.4f} / {bv('unconstrained','>+4C'):.4f}.\n")

    nums = f"""# Numbers for the paper (each with its source CSV)

Generated by `src/paper_kit.py`; every value below is read from a file in
`reports/tables/` at build time, except the UIB polygon area (a fixed zoning constant).

## Study area / zones - `zone_table.csv`, `trends.csv`, `gee_costs.csv`
- UIB area {area_vector:,.0f} km^2 (sum of sub-basin polygons; the 500 m zone-pixel
  area is {area_pixel:,.0f} km^2); {n_sub} sub-basins; {n_zones} zones (sub-basin x
  band); {n_series_zones} zones carry a trend series.
- GEE compute ~{gc['total']:.0f} of 150 EECU-h (snow {gc['snow_extraction']:.2f},
  drivers {gc['drivers']:.2f}, pixel trend {gc['pixel_trend']:.2f}).

## Baselines & CV (headline set) - `cv_model_vs_baseline_pooled.csv`
- Damped-anomaly CV RMSE by lead: {cvi.loc['1','damped_anomaly']:.4f} /
  {cvi.loc['2','damped_anomaly']:.4f} / {cvi.loc['3','damped_anomaly']:.4f}.
- Best CV model SVR, overall headline RMSE {float(cv_all['svr']):.4f} vs damped
  {float(cv_all['damped_anomaly']):.4f}.

## Test (2019-2024, headline) - `test_results_pooled.csv`, `test_significance.csv`
- Overall RMSE: damped {float(tph.loc['damped_anomaly','rmse']):.4f}, ensemble
  {float(tph.loc['ensemble','rmse']):.4f}, xgb {float(tph.loc['xgb','rmse']):.4f}, svr
  {float(tph.loc['svr','rmse']):.4f}, D-twin {float(tph.loc['D_xgb_twin','rmse']):.4f}.
- Per-lead damped RMSE: {dmp['1']:.4f} / {dmp['2']:.4f} / {dmp['3']:.4f}.
- Models whose bootstrap CI shows a significant improvement over damped (dRMSE<0 and
  CI high<0): {n_beats}. SVR at h=2 is significantly worse (DM p={svr_h2['dm_p']:.3f},
  dRMSE {svr_h2['dRMSE']:+.4f}).

## Trends - `trends.csv`, `pixel_trend_summary.csv`
- Zone (annual/MAM/JJA, shown on the map): {n_raw_map} series at raw p<0.05;
  {n_raw_all} across all five periods; {n_fdr} survive Benjamini-Hochberg FDR.
- Pixel (UIB, {px['n_pixels']:,.0f} px): median Sen's slope {px['median_sens_slope_scf_per_yr']:.5f}
  SCF/yr, {px['pct_pixels_negative']:.1f}% negative, median tau {px['median_tau']:.3f};
  Kendall p-band degenerate, so pixel significance was not tested.

## SHAP (% of sum mean|SHAP|) - `shap_importance_by_band.csv`
- Setup-F: snow state {sh('F','snow state'):.0f}%, temperature {sh('F','temperature'):.0f}%,
  SWE {sh('F','SWE'):.0f}%, precip {sh('F','precip'):.0f}%.
- Setup-D: temperature {sh('D','temperature'):.0f}%, snow state {sh('D','snow state'):.0f}%,
  precip {sh('D','precip'):.0f}%, SWE {sh('D','SWE'):.0f}%.

## Scenario twin - `scenario_*.csv`
- Monotonicity share_increasing by band: B1 {mono['1']:.3f}, B2 {mono['2']:.3f},
  B3 {mono['3']:.3f}, B4 {mono['4']:.3f}, B5 {mono['5']:.3f}; pooled {mono['all']:.3f}
  (>10% -> monotone variant adopted).
- Pooled extrapolation share: +1C {ex1:.3f}, +2C {ex2:.3f}.
- Heatmap all-years vs 2001-2018 correlation r={hm_corr:.2f}.
- dSCF per degC by band (bootstrap median): B1 {bo.loc[1,'p50']:.4f}, B3 {bo.loc[3,'p50']:.4f},
  B5 {bo.loc[5,'p50']:.4f}.
- UIB SCA change at +1C: Jan {sca.loc[1.0,'dSCA_km2_+1C']:,.0f} km^2,
  Aug {sca.loc[8.0,'dSCA_km2_+1C']:,.0f} km^2; at +2C Jan {sca.loc[1.0,'dSCA_km2_+2C']:,.0f} km^2.
{bins_line}"""
    (PAPER / "numbers.md").write_text(nums, encoding="utf-8")
    print("wrote numbers.md")


def main():
    PAPER.mkdir(parents=True, exist_ok=True)
    PFIG.mkdir(parents=True, exist_ok=True)
    build_figures()
    build_tables()
    build_numbers()


if __name__ == "__main__":
    main()
