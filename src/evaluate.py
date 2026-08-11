"""Walk-forward validation, error metrics and the operational KPI layer."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import config as C


# ================================================================ metrics ===
def mae(a, f):
    return float(np.mean(np.abs(a - f)))


def rmse(a, f):
    return float(np.sqrt(np.mean((a - f) ** 2)))


def mape(a, f):
    m = a != 0
    return float(np.mean(np.abs((a[m] - f[m]) / a[m])) * 100) if m.any() else np.nan


def smape(a, f):
    d = (np.abs(a) + np.abs(f)) / 2
    m = d != 0
    return float(np.mean(np.abs(a[m] - f[m]) / d[m]) * 100) if m.any() else np.nan


def bias(a, f):
    return float(np.mean(f - a))


def score_block(g: pd.DataFrame) -> pd.Series:
    a = g["actual"].to_numpy(dtype=float)
    f = g["forecast"].to_numpy(dtype=float)
    return pd.Series({
        "n": len(g),
        "MAE": mae(a, f),
        "RMSE": rmse(a, f),
        "MAPE": mape(a, f),
        "sMAPE": smape(a, f),
        "Bias": bias(a, f),
    })


# ========================================================== walk-forward ====
def origins_for(df: pd.DataFrame, initial_train: int, step: int,
                max_horizon: int) -> list[pd.Timestamp]:
    """Forecast origins for expanding-window validation.

    Origins are restricted to days that were actually published, so every
    backtest starts from information a planner really had.
    """
    idx = df.index
    if len(idx) < initial_train + max_horizon + 1:
        raise ValueError("Not enough history for the requested validation setup")
    candidates = idx[initial_train: len(idx) - max_horizon]
    if "is_reported" in df.columns:
        candidates = candidates[df["is_reported"].reindex(candidates).to_numpy(dtype=bool)]
    return list(candidates[::step])


def walk_forward(df: pd.DataFrame, target: str, model_factory,
                 model_name: str,
                 initial_train: int = C.WF_INITIAL_TRAIN,
                 step: int = C.WF_STEP,
                 max_horizon: int = C.MAX_HORIZON,
                 verbose: bool = False) -> pd.DataFrame:
    """Expanding-window backtest. Returns one row per (origin, horizon)."""
    horizons = list(range(1, max_horizon + 1))
    rows, failures = [], 0

    for origin in origins_for(df, initial_train, step, max_horizon):
        hist = df.loc[:origin]
        try:
            model = model_factory().fit(hist, target)
            fc = model.predict(horizons)
        except Exception as exc:  # a single unstable window must not kill the run
            failures += 1
            if verbose:
                print(f"    ! {model_name} failed at {origin.date()}: {exc}")
            continue

        actual = df[target].reindex(fc.index)
        rep = df["is_reported"].reindex(fc.index).fillna(False) if "is_reported" in df else True
        block = pd.DataFrame({
            "model": model_name,
            "target": target,
            "origin": origin,
            "target_date": fc.index,
            "horizon": horizons,
            "forecast": fc["forecast"].to_numpy(),
            "actual": actual.to_numpy(),
            "is_reported": np.asarray(rep, dtype=bool),
        })
        rows.append(block)

    if not rows:
        return pd.DataFrame(columns=["model", "target", "origin", "target_date",
                                     "horizon", "forecast", "actual", "is_reported"])
    out = pd.concat(rows, ignore_index=True)
    out.attrs["failures"] = failures
    return out


def scored(wf: pd.DataFrame) -> pd.DataFrame:
    """Backtest rows restricted to genuinely published target days."""
    return wf[wf["is_reported"] & wf["actual"].notna()].copy()


def horizon_metrics(wf: pd.DataFrame) -> pd.DataFrame:
    s = scored(wf)
    if s.empty:
        return pd.DataFrame()
    return (s.groupby(["target", "model", "horizon"])
              .apply(score_block, include_groups=False)
              .reset_index())


def overall_metrics(wf: pd.DataFrame,
                    horizons: Sequence[int] = C.HORIZONS_REPORTED) -> pd.DataFrame:
    s = scored(wf)
    s = s[s["horizon"].isin(list(horizons))]
    if s.empty:
        return pd.DataFrame()
    return (s.groupby(["target", "model"])
              .apply(score_block, include_groups=False)
              .reset_index())


# ============================================ empirical prediction bands ====
def residual_quantiles(wf: pd.DataFrame, levels=(0.80, 0.95)) -> pd.DataFrame:
    """Per (model, horizon) empirical error quantiles from the backtest.

    These give every model -- including the ones with no analytic variance --
    honest, comparable uncertainty bands built from its own realised errors.
    """
    s = scored(wf)
    if s.empty:
        return pd.DataFrame()
    s = s.assign(err=s["actual"] - s["forecast"])
    recs = []
    for (tgt, model, h), g in s.groupby(["target", "model", "horizon"]):
        rec = {"target": tgt, "model": model, "horizon": h,
               "n": len(g), "sigma": float(g["err"].std(ddof=1)) if len(g) > 1 else 0.0}
        for lv in levels:
            lo, hi = (1 - lv) / 2, 1 - (1 - lv) / 2
            rec[f"q{int(lv*100)}_lo"] = float(g["err"].quantile(lo))
            rec[f"q{int(lv*100)}_hi"] = float(g["err"].quantile(hi))
        recs.append(rec)
    return pd.DataFrame(recs)


def attach_intervals(forecast: pd.DataFrame, resq: pd.DataFrame,
                     target: str, model: str, level: int = 80) -> pd.DataFrame:
    """Add empirical lower/upper bands to a point-forecast frame."""
    out = forecast.copy()
    q = resq[(resq["target"] == target) & (resq["model"] == model)].set_index("horizon")
    lo_col, hi_col = f"q{level}_lo", f"q{level}_hi"
    los, his, sig = [], [], []
    for h in out["horizon"]:
        if h in q.index:
            los.append(q.loc[h, lo_col])
            his.append(q.loc[h, hi_col])
            sig.append(q.loc[h, "sigma"])
        else:
            los.append(np.nan); his.append(np.nan); sig.append(np.nan)
    out["lower"] = out["forecast"] + np.array(los)
    out["upper"] = out["forecast"] + np.array(his)
    out["sigma"] = sig
    return out


# ==================================================================== KPIs ===
def forecast_accuracy(wf: pd.DataFrame, horizon: int = 7) -> pd.DataFrame:
    """KPI 1 -- Forecast Accuracy (%) = 100 - MAPE, floored at zero."""
    hm = horizon_metrics(wf)
    if hm.empty:
        return pd.DataFrame()
    hm = hm[hm["horizon"] == horizon].copy()
    hm["Forecast Accuracy (%)"] = (100 - hm["MAPE"]).clip(lower=0)
    return hm[["target", "model", "horizon", "MAPE", "Forecast Accuracy (%)"]]


def detect_surges(series: pd.Series, window: int = C.SURGE_WINDOW,
                  k: float = C.SURGE_SIGMA) -> pd.DataFrame:
    """Surge events: first day a level breaks its trailing mean + k*sigma."""
    roll_mean = series.rolling(window).mean()
    roll_std = series.rolling(window).std()
    thresh = roll_mean + k * roll_std
    above = (series > thresh) & thresh.notna()
    onset = above & ~above.shift(1, fill_value=False)
    return pd.DataFrame({"date": series.index[onset],
                         "level": series[onset].to_numpy(),
                         "threshold": thresh[onset].to_numpy()})


def surge_lead_time(wf: pd.DataFrame, series: pd.Series, model: str,
                    window: int = C.SURGE_WINDOW,
                    k: float = C.SURGE_SIGMA) -> dict:
    """KPI 2 -- Surge Lead Time.

    For each observed surge onset, the largest lead (days) at which this
    model's forecast for that date already sat above the surge threshold.
    """
    events = detect_surges(series, window, k)
    thresh = (series.rolling(window).mean() + k * series.rolling(window).std())
    sub = wf[wf["model"] == model]
    leads = []
    for _, ev in events.iterrows():
        d = ev["date"]
        cand = sub[(sub["target_date"] == d) & (sub["forecast"] >= thresh.get(d, np.inf))]
        if not cand.empty:
            leads.append(int(cand["horizon"].max()))
        else:
            leads.append(0)   # surge landed with no advance warning
    return {
        "model": model,
        "n_surge_events": int(len(events)),
        "n_detected_in_advance": int(sum(l > 0 for l in leads)),
        "median_lead_days": float(np.median(leads)) if leads else np.nan,
        "max_lead_days": float(np.max(leads)) if leads else np.nan,
        "detection_rate_pct": float(100 * np.mean([l > 0 for l in leads])) if leads else np.nan,
    }


def capacity_breach_probability(point_forecast: pd.DataFrame, resq: pd.DataFrame,
                                target: str, model: str,
                                capacity: float) -> pd.DataFrame:
    """KPI 3 -- probability the forecast path exceeds a capacity threshold.

    Uses the model's own empirical error distribution at each horizon rather
    than a normality assumption where enough backtest points exist.
    """
    q = resq[(resq["target"] == target) & (resq["model"] == model)].set_index("horizon")
    rows = []
    for _, r in point_forecast.iterrows():
        h = int(r["horizon"])
        if h not in q.index or not np.isfinite(q.loc[h, "sigma"]) or q.loc[h, "sigma"] == 0:
            p = float(r["forecast"] > capacity)
        else:
            sigma = float(q.loc[h, "sigma"])
            p = float(1 - norm.cdf((capacity - r["forecast"]) / sigma))
        rows.append({"target_date": r["target_date"], "horizon": h,
                     "forecast": r["forecast"], "capacity": capacity,
                     "breach_probability": p})
    return pd.DataFrame(rows)


def forecast_stability_index(wf: pd.DataFrame, model: str, target: str) -> float:
    """KPI 4 -- how much a forecast for a fixed date moves between vintages.

    100 = a target date's forecast never gets revised as new data arrives;
    lower values mean the model rewrites its own story week to week.
    """
    sub = wf[(wf["model"] == model) & (wf["target"] == target)]
    sub = sub.sort_values(["target_date", "origin"])
    revisions, levels = [], []
    for d, g in sub.groupby("target_date"):
        if len(g) < 2:
            continue
        revisions.extend(np.abs(np.diff(g["forecast"].to_numpy())))
        levels.append(np.abs(g["forecast"].mean()))
    if not revisions or not levels or np.mean(levels) == 0:
        return np.nan
    return float(np.clip(100 * (1 - np.mean(revisions) / np.mean(levels)), 0, 100))


def horizon_degradation(wf: pd.DataFrame, model: str, target: str,
                        short: int = 1, long: int = 14) -> float:
    """KPI 5 -- long-term reliability: MAE(long) / MAE(short). Lower is better."""
    hm = horizon_metrics(wf)
    hm = hm[(hm["model"] == model) & (hm["target"] == target)].set_index("horizon")
    if short not in hm.index or long not in hm.index or hm.loc[short, "MAE"] == 0:
        return np.nan
    return float(hm.loc[long, "MAE"] / hm.loc[short, "MAE"])


def kpi_table(wf: pd.DataFrame, series: pd.Series, target: str,
              accuracy_horizon: int = 7) -> pd.DataFrame:
    """All five KPIs, one row per model."""
    acc = forecast_accuracy(wf, accuracy_horizon)
    acc = acc[acc["target"] == target].set_index("model")
    rows = []
    for model in sorted(wf["model"].unique()):
        sl = surge_lead_time(wf[wf["target"] == target], series, model)
        rows.append({
            "Model": model,
            f"Forecast Accuracy % (h={accuracy_horizon})":
                round(acc["Forecast Accuracy (%)"].get(model, np.nan), 1),
            "Surge Lead Time (median days)": sl["median_lead_days"],
            "Surge Detection Rate %": round(sl["detection_rate_pct"], 1)
                if np.isfinite(sl["detection_rate_pct"]) else np.nan,
            "Forecast Stability Index": round(forecast_stability_index(wf, model, target), 1),
            "Horizon Degradation (MAE14/MAE1)":
                round(horizon_degradation(wf, model, target), 2),
        })
    return pd.DataFrame(rows)
