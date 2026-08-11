"""End-to-end pipeline: prepare -> decompose -> backtest -> forecast -> save.

Run once from the project root:

    python -m src.run_pipeline

Everything the Streamlit dashboard needs is written to outputs/ so the app
starts instantly and never refits models on a user click.
"""

from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from . import config as C
from . import evaluate as E
from .data_prep import prepare
from .models import MODEL_FAMILIES, build_registry


def decompose_series(df: pd.DataFrame, col: str, period: int = C.SEASONAL_PERIOD) -> pd.DataFrame:
    from statsmodels.tsa.seasonal import STL

    s = df[col].astype(float).interpolate().bfill().ffill()
    if len(s) < 2 * period + 1:
        return pd.DataFrame(index=s.index)
    stl = STL(s, period=period, robust=True).fit()
    return pd.DataFrame({"observed": s, "trend": stl.trend,
                         "seasonal": stl.seasonal, "resid": stl.resid})


def adf_summary(series: pd.Series) -> dict:
    from statsmodels.tsa.stattools import adfuller

    s = series.dropna().astype(float)
    try:
        stat, p, *_ = adfuller(s, autolag="AIC")
        return {"adf_stat": round(float(stat), 3), "p_value": round(float(p), 4),
                "stationary_at_5pct": bool(p < 0.05)}
    except Exception:
        return {"adf_stat": None, "p_value": None, "stationary_at_5pct": None}


def main(verbose: bool = True) -> dict:
    t0 = time.time()
    bundle = prepare()
    daily, regime, meta = bundle["daily"], bundle["regime"], bundle["meta"]

    if verbose:
        print("=" * 72)
        print("UAC PREDICTIVE FORECASTING PIPELINE")
        print("=" * 72)
        print(f"Calendar span      : {meta['first_date']:%Y-%m-%d} -> {meta['last_date']:%Y-%m-%d}")
        print(f"Reported days      : {meta['n_reported_days']} of {meta['n_calendar_days']} "
              f"({meta['coverage_pct']}% coverage)")
        print(f"Structural breaks  : {[str(b.date()) for b in meta['all_breaks']]}")
        print(f"Modelling regime   : {meta['regime_start']:%Y-%m-%d} onwards "
              f"({meta['regime_days']} days, {meta['regime_reported_days']} reported)")
        print(f"Mean care load     : {meta['pre_break_mean_hhs']:,.0f} pre-break -> "
              f"{meta['post_regime_mean_hhs']:,.0f} in current regime")

    # ---------------------------------------------------------- persist data
    daily.to_csv(C.DATA_DIR / "daily_series.csv")
    regime.to_csv(C.DATA_DIR / "regime_series.csv")
    bundle["raw"].to_csv(C.DATA_DIR / "reported_series.csv", index=False)

    # ------------------------------------------------------- decompositions
    diagnostics = {}
    for col in C.TARGETS:
        dec_full = decompose_series(daily, col)
        dec_reg = decompose_series(regime, col)
        dec_full.to_csv(C.DATA_DIR / f"decomposition_full_{col}.csv")
        dec_reg.to_csv(C.DATA_DIR / f"decomposition_regime_{col}.csv")
        diagnostics[col] = {
            "adf_full": adf_summary(daily[col]),
            "adf_regime": adf_summary(regime[col]),
            "adf_regime_diff": adf_summary(regime[col].diff()),
            "seasonal_strength": float(
                max(0.0, 1 - dec_reg["resid"].var() /
                    (dec_reg["seasonal"] + dec_reg["resid"]).var())) if not dec_reg.empty else None,
            "trend_strength": float(
                max(0.0, 1 - dec_reg["resid"].var() /
                    (dec_reg["trend"] + dec_reg["resid"]).var())) if not dec_reg.empty else None,
        }

    # -------------------------------------------------------- walk-forward
    all_wf, all_hm = [], []
    for target in C.TARGETS:
        if verbose:
            print(f"\n--- Backtesting target: {target} "
                  f"({C.TARGETS[target]}) ---")
        registry = build_registry()
        for name in registry:
            t1 = time.time()
            wf = E.walk_forward(
                regime, target,
                model_factory=lambda n=name: build_registry()[n],
                model_name=name, verbose=verbose)
            if wf.empty:
                if verbose:
                    print(f"  {name:<30} SKIPPED (no successful origins)")
                continue
            all_wf.append(wf)
            s = E.scored(wf)
            h7 = s[s["horizon"] == 7]
            if verbose:
                print(f"  {name:<30} origins={wf['origin'].nunique():>3} "
                      f"MAE@7d={E.mae(h7['actual'].to_numpy(), h7['forecast'].to_numpy()):>8.1f} "
                      f"({time.time()-t1:>5.1f}s)")

    wf_all = pd.concat(all_wf, ignore_index=True)
    wf_all.to_csv(C.METRIC_DIR / "walk_forward_results.csv", index=False)

    hm = E.horizon_metrics(wf_all)
    hm.to_csv(C.METRIC_DIR / "horizon_metrics.csv", index=False)
    om = E.overall_metrics(wf_all)
    om.to_csv(C.METRIC_DIR / "overall_metrics.csv", index=False)

    resq = E.residual_quantiles(wf_all)
    resq.to_csv(C.METRIC_DIR / "residual_quantiles.csv", index=False)

    # ------------------------------------------------------------- KPIs
    kpis = []
    for target in C.TARGETS:
        k = E.kpi_table(wf_all[wf_all["target"] == target], regime[target], target)
        k.insert(0, "target", target)
        kpis.append(k)
    kpi_df = pd.concat(kpis, ignore_index=True)
    kpi_df.to_csv(C.METRIC_DIR / "kpis.csv", index=False)

    surges = {t: E.detect_surges(regime[t]) for t in C.TARGETS}
    pd.concat([s.assign(target=t) for t, s in surges.items()], ignore_index=True) \
        .to_csv(C.METRIC_DIR / "surge_events.csv", index=False)

    # -------------------------------------------- production forecasts
    forecasts, importances = [], []
    horizons = list(range(1, C.MAX_HORIZON + 1))
    for target in C.TARGETS:
        registry = build_registry()
        for name, model in registry.items():
            try:
                fitted = model.fit(regime, target)
                fc = fitted.predict(horizons).reset_index(names="target_date")
                fc["horizon"] = horizons
                fc["model"] = name
                fc["target"] = target
                fc["family"] = MODEL_FAMILIES.get(name, "other")
                fc = fc.rename(columns={"lower": "lower_analytic", "upper": "upper_analytic"})
                fc = E.attach_intervals(fc, resq, target, name, level=80)
                fc = fc.rename(columns={"lower": "lower80", "upper": "upper80"})
                fc95 = E.attach_intervals(fc[["horizon", "forecast"]].copy(),
                                          resq, target, name, level=95)
                fc["lower95"], fc["upper95"] = fc95["lower"].to_numpy(), fc95["upper"].to_numpy()
                forecasts.append(fc)
                if hasattr(fitted, "feature_importance"):
                    imp = fitted.feature_importance.head(20).rename("importance").reset_index()
                    imp.columns = ["feature", "importance"]
                    imp["model"], imp["target"] = name, target
                    importances.append(imp)
            except Exception as exc:
                if verbose:
                    print(f"  ! final fit failed for {name} / {target}: {exc}")

    fc_all = pd.concat(forecasts, ignore_index=True)
    fc_all.to_csv(C.FORECAST_DIR / "future_forecasts.csv", index=False)
    if importances:
        pd.concat(importances, ignore_index=True).to_csv(
            C.METRIC_DIR / "feature_importance.csv", index=False)

    # ---------------------------------------------- champion + breach risk
    champions = {}
    for target in C.TARGETS:
        sub = om[(om["target"] == target)]
        if not sub.empty:
            champions[target] = str(sub.sort_values("MAE").iloc[0]["model"])
    breach = []
    for target, model in champions.items():
        cap = C.DEFAULT_CAPACITY if target == "hhs_stock" else float(
            np.ceil(regime[target].rolling(30).mean().iloc[-1] * 2))
        pf = fc_all[(fc_all["target"] == target) & (fc_all["model"] == model)]
        b = E.capacity_breach_probability(pf, resq, target, model, cap)
        b["model"], b["target"] = model, target
        breach.append(b)
    pd.concat(breach, ignore_index=True).to_csv(
        C.METRIC_DIR / "capacity_breach.csv", index=False)

    # ------------------------------------------------------------- summary
    summary = {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "runtime_seconds": round(time.time() - t0, 1),
        "meta": {k: (str(v) if isinstance(v, (pd.Timestamp,)) else
                     [str(x) for x in v] if isinstance(v, list) else v)
                 for k, v in meta.items()},
        "diagnostics": diagnostics,
        "champions": champions,
        "targets": C.TARGETS,
        "max_horizon": C.MAX_HORIZON,
        "n_models": int(wf_all["model"].nunique()),
        "n_origins": int(wf_all["origin"].nunique()),
    }
    (C.OUTPUTS / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))

    if verbose:
        print("\n" + "=" * 72)
        print("CHAMPION MODELS (lowest MAE across horizons 1/3/7/14)")
        for t, m in champions.items():
            row = om[(om["target"] == t) & (om["model"] == m)].iloc[0]
            print(f"  {C.TARGETS[t]:<52} -> {m}  (MAE {row['MAE']:.1f}, MAPE {row['MAPE']:.1f}%)")
        print(f"\nArtifacts written to {C.OUTPUTS}")
        print(f"Total runtime: {time.time()-t0:.1f}s")

    return {"wf": wf_all, "metrics": om, "kpis": kpi_df,
            "forecasts": fc_all, "summary": summary}


if __name__ == "__main__":  # pragma: no cover
    main()
