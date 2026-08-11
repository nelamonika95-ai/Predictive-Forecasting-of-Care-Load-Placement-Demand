"""Streamlit dashboard: Predictive Forecasting of Care Load & Placement Demand.

Reads pre-computed artifacts from outputs/ -- run `python -m src.run_pipeline`
first. Nothing is refitted on a user interaction, so every control is instant.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src import config as C
from src import evaluate as E
from src import viz

st.set_page_config(page_title="UAC Care Load Forecasting",
                   page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")

PLOTLY_CFG = {"displayModeBar": False, "responsive": True}


# ============================================================ data loading ==
@st.cache_data(show_spinner=False)
def load_artifacts() -> dict | None:
    need = [C.DATA_DIR / "daily_series.csv",
            C.METRIC_DIR / "horizon_metrics.csv",
            C.FORECAST_DIR / "future_forecasts.csv"]
    if not all(p.exists() for p in need):
        return None

    def rd(p, **kw):
        return pd.read_csv(p, **kw) if Path(p).exists() else pd.DataFrame()

    daily = pd.read_csv(C.DATA_DIR / "daily_series.csv", index_col=0, parse_dates=True)
    regime = pd.read_csv(C.DATA_DIR / "regime_series.csv", index_col=0, parse_dates=True)
    wf = rd(C.METRIC_DIR / "walk_forward_results.csv",
            parse_dates=["origin", "target_date"])
    fc = rd(C.FORECAST_DIR / "future_forecasts.csv", parse_dates=["target_date"])
    summary = json.loads((C.OUTPUTS / "run_summary.json").read_text())

    dec = {}
    for t in C.TARGETS:
        p = C.DATA_DIR / f"decomposition_regime_{t}.csv"
        if p.exists():
            dec[t] = pd.read_csv(p, index_col=0, parse_dates=True)

    return {
        "daily": daily, "regime": regime, "wf": wf, "forecasts": fc,
        "horizon_metrics": rd(C.METRIC_DIR / "horizon_metrics.csv"),
        "overall_metrics": rd(C.METRIC_DIR / "overall_metrics.csv"),
        "kpis": rd(C.METRIC_DIR / "kpis.csv"),
        "residuals": rd(C.METRIC_DIR / "residual_quantiles.csv"),
        "surges": rd(C.METRIC_DIR / "surge_events.csv", parse_dates=["date"]),
        "importance": rd(C.METRIC_DIR / "feature_importance.csv"),
        "decomp": dec, "summary": summary,
    }


ART = load_artifacts()
if ART is None:
    st.error("No model artifacts found.")
    st.markdown("Build them once from the project root:")
    st.code("python -m src.run_pipeline", language="bash")
    st.stop()

daily, regime, wf, FC = ART["daily"], ART["regime"], ART["wf"], ART["forecasts"]
summary, meta = ART["summary"], ART["summary"]["meta"]
MODELS = sorted(FC["model"].unique())
FAMILY = FC.drop_duplicates("model").set_index("model")["family"].to_dict()


# ================================================================ helpers ===
def metric_card(col, label, value, help_text=None):
    col.metric(label, value, help=help_text)


def kpi_for(target: str) -> pd.DataFrame:
    k = ART["kpis"]
    return k[k["target"] == target].drop(columns=["target"]).reset_index(drop=True)


def fc_for(target: str, model: str) -> pd.DataFrame:
    d = FC[(FC["target"] == target) & (FC["model"] == model)]
    return d.sort_values("horizon").reset_index(drop=True)


def champion(target: str) -> str:
    return summary["champions"].get(target, MODELS[0])


def styled(df: pd.DataFrame, highlight: str | None = None, low_is_good=True):
    sty = df.style.format(precision=2, thousands=",")
    if highlight and highlight in df.columns:
        sty = sty.background_gradient(
            subset=[highlight], cmap="Blues_r" if low_is_good else "Blues")
    return sty


# ================================================================= sidebar ==
with st.sidebar:
    st.title("📈 UAC Forecasting")
    st.caption("HHS Unaccompanied Alien Children Program — "
               "predictive care-load & placement-demand intelligence")

    st.markdown("### Forecast horizon")
    horizon = st.slider("Days ahead", 1, C.MAX_HORIZON, 7,
                        help="How far into the future to plan for.")

    st.markdown("### Model")
    default_ix = MODELS.index(champion("hhs_stock")) if champion("hhs_stock") in MODELS else 0
    active_model = st.selectbox("Primary model", MODELS, index=default_ix)
    st.caption(f"Family: **{FAMILY.get(active_model, '—')}**")

    st.markdown("### Capacity assumptions")
    capacity = st.number_input(
        "Care-load capacity (beds)", min_value=500, max_value=20000,
        value=int(C.DEFAULT_CAPACITY), step=100,
        help="Licensed-bed proxy. Drives the breach-probability KPI.")
    placement_capacity = st.number_input(
        "Daily placement throughput", min_value=1, max_value=1000,
        value=int(max(5, round(regime["discharges"].rolling(30).mean().iloc[-1] * 2))),
        step=1,
        help="Discharges per day the caseworker pipeline can sustain.")

    st.markdown("### Display")
    show_bands = st.checkbox("Show uncertainty bands", value=True)
    hist_window = st.select_slider("History shown (days)",
                                   options=[30, 60, 90, 180, 365], value=90)

    st.divider()
    st.caption(
        f"Artifacts built {summary['generated_at'][:16].replace('T', ' ')}  \n"
        f"{summary['n_models']} models × {summary['n_origins']} walk-forward origins")


# ================================================================== header ==
st.title("Predictive Forecasting of Care Load & Placement Demand")
st.caption("U.S. Department of Health and Human Services — Unaccompanied Alien "
           "Children Program · forward-looking operational intelligence")

last_date = regime.index.max()
cur_load = float(regime["hhs_stock"].iloc[-1])
cur_disch = float(regime["discharges"].iloc[-1])
fc_champ = fc_for("hhs_stock", active_model)
fc_disch = fc_for("discharges", active_model)
row_h = fc_champ[fc_champ["horizon"] == horizon]
row_d = fc_disch[fc_disch["horizon"] == horizon]

c1, c2, c3, c4, c5 = st.columns(5)
metric_card(c1, "Children in HHS care", f"{cur_load:,.0f}",
            f"Latest published figure ({last_date:%d %b %Y})")
if not row_h.empty:
    proj = float(row_h["forecast"].iloc[0])
    metric_card(c2, f"Projected in {horizon}d", f"{proj:,.0f}",
                f"{active_model} central forecast")
    c3.metric("Change vs today", f"{proj - cur_load:+,.0f}",
              delta=f"{100*(proj-cur_load)/cur_load:+.1f}%")
if not row_d.empty:
    metric_card(c4, f"Placements needed in {horizon}d",
                f"{max(float(row_d['forecast'].iloc[0]), 0):,.0f}/day",
                "Forecast discharge (sponsor placement) demand")
util = 100 * cur_load / capacity
metric_card(c5, "Capacity utilisation", f"{util:.0f}%",
            f"Against a {capacity:,} bed assumption")

st.divider()

tabs = st.tabs([
    "🏥 Care load forecast",
    "🚪 Discharge demand",
    "⚖️ Model comparison",
    "🔀 Scenario comparison",
    "🚨 Early warning & KPIs",
    "🔍 Data & diagnostics",
])


# ================================================= 1. CARE LOAD FORECAST ====
with tabs[0]:
    st.subheader("Future care-load forecast")
    st.caption(
        f"Trained on the current operating regime only "
        f"({meta['regime_start'][:10]} onwards). Bands are **empirical** — built "
        f"from this model's own realised errors in {summary['n_origins']} "
        f"walk-forward backtests, not from a normality assumption.")

    fc = fc_for("hhs_stock", active_model)
    if fc.empty:
        st.warning("No forecast available for this model.")
    else:
        st.plotly_chart(
            viz.forecast_chart(regime["hhs_stock"], fc.head(horizon),
                               "Children in HHS care", hist_window, show_bands,
                               capacity=capacity,
                               title=f"{active_model} — {horizon}-day outlook"),
            width="stretch", config=PLOTLY_CFG)

        a, b = st.columns([3, 2])
        with a:
            st.markdown("**Forecast table**")
            tbl = fc.head(horizon)[["target_date", "horizon", "forecast",
                                    "lower80", "upper80", "lower95", "upper95"]]
            tbl = tbl.rename(columns={
                "target_date": "Date", "horizon": "Days ahead",
                "forecast": "Central", "lower80": "80% low", "upper80": "80% high",
                "lower95": "95% low", "upper95": "95% high"})
            tbl["Date"] = tbl["Date"].dt.strftime("%a %d %b %Y")
            st.dataframe(tbl.style.format({
                c: "{:,.0f}" for c in tbl.columns if c not in ("Date", "Days ahead")}),
                width="stretch", hide_index=True, height=360)
            st.download_button("⬇ Download forecast (CSV)",
                               tbl.to_csv(index=False).encode(),
                               f"care_load_forecast_{active_model}.csv", "text/csv")
        with b:
            st.markdown("**Capacity risk over the horizon**")
            br = E.capacity_breach_probability(fc.head(horizon), ART["residuals"],
                                               "hhs_stock", active_model, capacity)
            st.plotly_chart(viz.breach_chart(br, height=300),
                            width="stretch", config=PLOTLY_CFG)
            pmax = br["breach_probability"].max()
            if pmax >= 0.5:
                st.error(f"🔴 **Critical** — up to {pmax:.0%} chance of exceeding "
                         f"{capacity:,} beds within {horizon} days.")
            elif pmax >= 0.2:
                st.warning(f"🟠 **Elevated** — up to {pmax:.0%} breach probability. "
                           "Pre-position surge capacity.")
            else:
                st.success(f"🟢 **Within capacity** — peak breach probability "
                           f"{pmax:.0%} over the next {horizon} days.")


# ================================================ 2. DISCHARGE DEMAND ======
with tabs[1]:
    st.subheader("Discharge (placement) demand forecast")
    st.caption("Discharges are successful sponsor placements. This panel sizes "
               "the caseworker and reunification workload, not the bed count.")

    fcd = fc_for("discharges", active_model)
    if fcd.empty:
        st.warning("No forecast available for this model.")
    else:
        st.plotly_chart(
            viz.forecast_chart(regime["discharges"], fcd.head(horizon),
                               "Children discharged per day", hist_window,
                               show_bands, capacity=placement_capacity,
                               title=f"{active_model} — placement demand, "
                                     f"{horizon}-day outlook"),
            width="stretch", config=PLOTLY_CFG)

        l, r = st.columns(2)
        with l:
            st.markdown("**Intake vs exit balance**")
            st.plotly_chart(
                viz.multi_series_chart(
                    regime.iloc[-hist_window:],
                    {"transfers_to_hhs": "Transfers in (from CBP)",
                     "discharges": "Discharges out (to sponsors)"},
                    "Children per day",
                    title="Flow balance — the driver of care load"),
                width="stretch", config=PLOTLY_CFG)
        with r:
            st.markdown("**Net pressure (transfers − discharges)**")
            st.plotly_chart(
                viz.history_chart(regime.iloc[-hist_window:], "net_pressure",
                                  "Net daily pressure",
                                  title="Positive = care load growing"),
                width="stretch", config=PLOTLY_CFG)

        cum = float(fcd.head(horizon)["forecast"].clip(lower=0).sum())
        m1, m2, m3 = st.columns(3)
        m1.metric(f"Placements needed, next {horizon}d", f"{cum:,.0f}")
        m2.metric("Implied caseworker-days",
                  f"{cum * 1.0:,.0f}",
                  help="One caseworker-day per placement — replace with the "
                       "programme's own staffing ratio.")
        los = regime["implied_los_days"].iloc[-1]
        m3.metric("Implied length of stay",
                  f"{los:,.0f} days" if np.isfinite(los) else "—",
                  help="Care load ÷ 7-day mean discharge rate.")


# ================================================= 3. MODEL COMPARISON =====
with tabs[2]:
    st.subheader("Model selection & comparison")
    st.caption("Every number below comes from walk-forward validation with a "
               "strict time-based split — no random sampling, no look-ahead, and "
               "scored only on days HHS genuinely published.")

    tgt = st.radio("Target series", list(C.TARGETS), horizontal=True,
                   format_func=lambda t: C.TARGETS[t], key="cmp_target")

    om = ART["overall_metrics"]
    om_t = om[om["target"] == tgt].copy()
    om_t["Family"] = om_t["model"].map(FAMILY)
    naive_mae = float(om_t[om_t["model"] == "Naive (persistence)"]["MAE"].iloc[0]) \
        if (om_t["model"] == "Naive (persistence)").any() else np.nan
    om_t["Skill vs naive %"] = 100 * (1 - om_t["MAE"] / naive_mae)
    om_t = om_t.sort_values("MAE")
    show = om_t[["model", "Family", "MAE", "RMSE", "MAPE", "sMAPE", "Bias",
                 "Skill vs naive %"]].rename(columns={"model": "Model"})

    st.dataframe(show.style.format({
        "MAE": "{:,.2f}", "RMSE": "{:,.2f}", "MAPE": "{:,.1f}%",
        "sMAPE": "{:,.1f}%", "Bias": "{:+,.2f}", "Skill vs naive %": "{:+,.1f}%"
    }).background_gradient(subset=["MAE"], cmap="Blues_r"),
        width="stretch", hide_index=True)

    if tgt == "discharges":
        st.info("**Read MAE and sMAPE here, not MAPE.** Daily discharges are "
                "single-digit counts in the current regime, so percentage error "
                "explodes on small denominators — a 3-child miss on a 4-child day "
                "is 75% MAPE but operationally trivial.")

    st.markdown("#### Horizon error — how fast each model decays")
    pick = st.multiselect(
        "Models to plot (max 8 — the palette never cycles a hue)",
        MODELS, default=list(om_t["model"].head(4)), max_selections=8)
    hm = ART["horizon_metrics"]
    hm_t = hm[(hm["target"] == tgt) & (hm["model"].isin(pick))]
    metric_choice = st.radio("Metric", ["MAE", "RMSE", "sMAPE"],
                             horizontal=True, key="hz_metric")
    if not hm_t.empty:
        st.plotly_chart(
            viz.horizon_error_chart(hm_t, metric_choice,
                                    title=f"{metric_choice} by forecast horizon — "
                                          f"{C.TARGETS[tgt]}"),
            width="stretch", config=PLOTLY_CFG)

    st.markdown("#### Backtest replay")
    st.caption("What the selected model predicted at this horizon, against what "
               "actually happened.")
    bt_model = st.selectbox("Model", MODELS,
                            index=MODELS.index(active_model), key="bt_model")
    wsub = wf[(wf["target"] == tgt) & (wf["model"] == bt_model)]
    if not wsub.empty:
        st.plotly_chart(
            viz.backtest_chart(wsub, horizon, C.TARGETS[tgt],
                               title=f"{bt_model} — {horizon}-day-ahead backtest"),
            width="stretch", config=PLOTLY_CFG)

    imp = ART["importance"]
    if not imp.empty:
        imp_t = imp[(imp["target"] == tgt) & (imp["model"] == bt_model)]
        if not imp_t.empty:
            st.markdown("#### What the model is actually using")
            st.plotly_chart(
                viz.importance_chart(imp_t.sort_values("importance", ascending=False),
                                     title=f"{bt_model} — top predictive features"),
                width="stretch", config=PLOTLY_CFG)


# ================================================ 4. SCENARIO COMPARISON ===
with tabs[3]:
    st.subheader("Scenario comparison")
    st.caption("Put several models' forward paths on one axis. Where they agree, "
               "plan with confidence; where they diverge, that spread *is* the "
               "planning risk.")

    stgt = st.radio("Target series", list(C.TARGETS), horizontal=True,
                    format_func=lambda t: C.TARGETS[t], key="scn_target")
    default_pick = [m for m in [champion(stgt), "SARIMA (weekly)", "Random Forest",
                                "Naive (persistence)"] if m in MODELS][:4]
    scn = st.multiselect("Models in this scenario view", MODELS,
                         default=default_pick, max_selections=8, key="scn_models")

    cap = capacity if stgt == "hhs_stock" else placement_capacity
    if scn:
        paths = {m: fc_for(stgt, m).head(horizon) for m in scn}
        paths = {m: d for m, d in paths.items() if not d.empty}
        st.plotly_chart(
            viz.scenario_chart(regime[stgt], paths, C.TARGETS[stgt],
                               history_days=min(hist_window, 90), capacity=cap,
                               title=f"Scenario spread — next {horizon} days"),
            width="stretch", config=PLOTLY_CFG)

        rows = []
        for m, d in paths.items():
            end = d.iloc[-1]
            rows.append({
                "Model": m,
                "Family": FAMILY.get(m, "—"),
                f"Value at +{horizon}d": end["forecast"],
                "Change vs today": end["forecast"] - float(regime[stgt].iloc[-1]),
                "80% low": end.get("lower80", np.nan),
                "80% high": end.get("upper80", np.nan),
                f"Peak over {horizon}d": d["forecast"].max(),
                "Breaches capacity?": "⚠️ yes" if d["forecast"].max() > cap else "✓ no",
            })
        cmp_df = pd.DataFrame(rows).sort_values(f"Value at +{horizon}d")
        st.dataframe(cmp_df.style.format({
            c: "{:,.1f}" for c in cmp_df.columns
            if c not in ("Model", "Family", "Breaches capacity?")}),
            width="stretch", hide_index=True)

        vals = cmp_df[f"Value at +{horizon}d"]
        spread = float(vals.max() - vals.min())
        base = float(regime[stgt].iloc[-1]) or 1.0
        s1, s2, s3 = st.columns(3)
        s1.metric("Model consensus (median)", f"{vals.median():,.1f}")
        s2.metric("Scenario spread", f"{spread:,.1f}",
                  help="Widest disagreement between the selected models.")
        s3.metric("Spread as % of today", f"{100*spread/abs(base):.1f}%")
        if 100 * spread / abs(base) > 15:
            st.warning("Models disagree materially at this horizon. Plan against "
                       "the upper path, not the consensus.")
    else:
        st.info("Select at least one model to build a scenario view.")


# ================================================= 5. EARLY WARNING & KPIs ==
with tabs[4]:
    st.subheader("Early-warning indicators & programme KPIs")

    ktgt = st.radio("Target series", list(C.TARGETS), horizontal=True,
                    format_func=lambda t: C.TARGETS[t], key="kpi_target")
    k = kpi_for(ktgt)
    st.markdown("#### KPI scorecard")
    st.caption("Accuracy % = 100 − MAPE at 7 days · Surge lead time = median days "
               "of advance warning on observed surge onsets · Stability = how "
               "little a forecast for a fixed date is revised between vintages · "
               "Horizon degradation = MAE(14d) ÷ MAE(1d), lower is better.")
    st.dataframe(k, width="stretch", hide_index=True)

    ch = champion(ktgt)
    kc = k[k["Model"] == ch]
    if not kc.empty:
        r = kc.iloc[0]
        g1, g2, g3, g4 = st.columns(4)
        acc_col = [c for c in k.columns if c.startswith("Forecast Accuracy")][0]
        g1.metric("Forecast accuracy", f"{r[acc_col]:.1f}%",
                  help=f"Champion model: {ch}")
        g2.metric("Surge lead time", f"{r['Surge Lead Time (median days)']:.0f} d",
                  help="Median advance warning on historical surge onsets.")
        g3.metric("Forecast stability", f"{r['Forecast Stability Index']:.1f}")
        g4.metric("Horizon degradation",
                  f"{r['Horizon Degradation (MAE14/MAE1)']:.1f}×")

    st.markdown("#### Detected surge events in the current regime")
    st.caption("A surge onset is the first day the series breaks its trailing "
               "30-day mean plus 2σ.")
    sg = ART["surges"]
    sg_t = sg[sg["target"] == ktgt].copy()
    if sg_t.empty:
        st.info("No surge onsets detected in the current regime.")
    else:
        sg_t["date"] = sg_t["date"].dt.strftime("%a %d %b %Y")
        sg_t = sg_t.rename(columns={"date": "Onset", "level": "Level reached",
                                    "threshold": "Surge threshold"})
        st.dataframe(sg_t[["Onset", "Level reached", "Surge threshold"]].style.format(
            {"Level reached": "{:,.0f}", "Surge threshold": "{:,.0f}"}),
            width="stretch", hide_index=True)
        st.plotly_chart(
            viz.history_chart(regime, ktgt, C.TARGETS[ktgt],
                              breaks=list(pd.to_datetime(sg[sg["target"] == ktgt]["date"])),
                              title="Current regime with surge onsets marked"),
            width="stretch", config=PLOTLY_CFG)

    st.markdown("#### Operational triggers")
    st.caption("Suggested decision rules. Thresholds are programme policy — "
               "these are defaults, not prescriptions.")
    br_all = E.capacity_breach_probability(
        fc_for("hhs_stock", ch if ktgt == "hhs_stock" else champion("hhs_stock")),
        ART["residuals"], "hhs_stock", champion("hhs_stock"), capacity)
    trig = pd.DataFrame([
        {"Trigger": "Pre-position surge beds",
         "Condition": f"P(care load > {capacity:,}) ≥ 20% at any horizon ≤ 14d",
         "Status": "⚠️ ACTIVE" if br_all["breach_probability"].max() >= 0.20 else "✓ clear"},
        {"Trigger": "Escalate to regional leadership",
         "Condition": f"P(care load > {capacity:,}) ≥ 50% at any horizon ≤ 14d",
         "Status": "🔴 ACTIVE" if br_all["breach_probability"].max() >= 0.50 else "✓ clear"},
        {"Trigger": "Add placement caseworkers",
         "Condition": f"Forecast discharge demand > {placement_capacity}/day",
         "Status": "⚠️ ACTIVE" if fc_for("discharges", champion("discharges"))[
             "forecast"].max() > placement_capacity else "✓ clear"},
        {"Trigger": "Review net-pressure trend",
         "Condition": "7-day mean net pressure positive and rising",
         "Status": "⚠️ ACTIVE" if regime["net_pressure"].rolling(7).mean().iloc[-1] >
                   regime["net_pressure"].rolling(7).mean().iloc[-8] and
                   regime["net_pressure"].rolling(7).mean().iloc[-1] > 0 else "✓ clear"},
    ])
    st.dataframe(trig, width="stretch", hide_index=True)


# ================================================ 6. DATA & DIAGNOSTICS ====
with tabs[5]:
    st.subheader("Data, structural breaks & diagnostics")

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Reported days", f"{meta['n_reported_days']:,}")
    d2.metric("Calendar coverage", f"{meta['coverage_pct']}%")
    d3.metric("Current regime starts", meta["regime_start"][:10])
    d4.metric("Regime observations", f"{meta['regime_reported_days']:,}")

    st.markdown("#### Full published history and detected structural breaks")
    st.caption(
        "Binary segmentation finds three level shifts. The last one "
        f"({meta['all_breaks'][-1][:10]}) separates the current operating regime "
        f"— mean care load fell from {float(meta['pre_break_mean_hhs']):,.0f} to "
        f"{float(meta['post_regime_mean_hhs']):,.0f}. **Training on the full "
        "history would bias every forecast upward**, which is why all models here "
        "are fitted on the post-break regime only.")
    st.plotly_chart(
        viz.history_chart(daily, "hhs_stock", "Children in HHS care",
                          breaks=[b[:10] for b in meta["all_breaks"]],
                          title="Children in HHS care, Jan 2023 – Dec 2025"),
        width="stretch", config=PLOTLY_CFG)

    st.plotly_chart(
        viz.multi_series_chart(
            daily, {"cbp_apprehended": "Apprehended into CBP",
                    "transfers_to_hhs": "Transferred CBP → HHS",
                    "discharges": "Discharged from HHS"},
            "Children per day", title="Daily flows across the full record"),
        width="stretch", config=PLOTLY_CFG)

    st.markdown("#### Seasonal decomposition (current regime)")
    dt = st.radio("Series", list(C.TARGETS), horizontal=True,
                  format_func=lambda t: C.TARGETS[t], key="dec_target")
    if dt in ART["decomp"]:
        st.plotly_chart(viz.decomposition_chart(ART["decomp"][dt], C.TARGETS[dt]),
                        width="stretch", config=PLOTLY_CFG)
        diag = summary["diagnostics"].get(dt, {})
        e1, e2, e3 = st.columns(3)
        e1.metric("Trend strength", f"{diag.get('trend_strength', float('nan')):.2f}")
        e2.metric("Weekly seasonal strength",
                  f"{diag.get('seasonal_strength', float('nan')):.2f}")
        adf = diag.get("adf_regime", {})
        e3.metric("ADF p-value (level)",
                  f"{adf.get('p_value', float('nan')):.3f}",
                  help="Above 0.05 ⇒ non-stationary ⇒ differencing required.")

    st.markdown("#### Data-quality notes")
    st.markdown(f"""
- **Reporting calendar.** HHS publishes on roughly five days a week
  (Sun–Thu); Fridays and Saturdays are almost never reported. Calendar coverage
  is {meta['coverage_pct']}%. Missing days are interpolated for modelling but
  **every accuracy figure is computed only on genuinely published days**.
- **Flows are daily rates, not gap totals.** The value published after a
  three-day gap is statistically indistinguishable from one published after a
  one-day gap, so flows are interpolated as rates rather than spread across the
  gap.
- **The stock identity does not close.** `care load[t] − care load[t−1]` does
  not equal `transfers[t] − discharges[t]`; the residual is tracked as
  `stock_identity_residual`. Exits recorded outside the discharge column
  (age-outs, transfers to other custody) and reporting lag both contribute, so
  care load must be modelled directly rather than reconstructed from flows.
- **Three structural breaks.** {', '.join(b[:10] for b in meta['all_breaks'])}.
  Only post-break data is used for training.
""")

    with st.expander("Preview the prepared modelling series"):
        st.dataframe(regime.tail(60).round(2), width="stretch")
    st.download_button("⬇ Download prepared daily series (CSV)",
                       daily.to_csv().encode(), "uac_daily_series.csv", "text/csv")


st.divider()
st.caption(
    "Built from the HHS Unaccompanied Alien Children Program daily publication. "
    "Forecasts are statistical projections of recent operating conditions and "
    "carry no assumption about future policy changes — a policy shift of the kind "
    "seen in early 2025 would invalidate any model trained on the current regime.")
