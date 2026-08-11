"""Export static PNG figures for the research paper and executive summary.

Reads the artifacts produced by run_pipeline and writes to outputs/figures.

    python -m src.make_figures
"""

from __future__ import annotations

import json
import warnings

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from . import config as C
from . import viz

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
    "figure.facecolor": viz.SURFACE,
    "axes.facecolor": viz.SURFACE,
    "axes.edgecolor": viz.GRID,
    "axes.labelcolor": viz.INK_2,
    "axes.titlesize": 13,
    "axes.titleweight": "600",
    "axes.titlecolor": viz.INK,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": viz.GRID,
    "grid.linewidth": 0.8,
    "xtick.color": viz.INK_2,
    "ytick.color": viz.INK_2,
    "font.size": 10,
    "legend.frameon": False,
    "lines.linewidth": 2,
})

THOUSANDS = FuncFormatter(lambda v, _: f"{v:,.0f}")


def _clean(ax, ylab="", title="", numeric_y=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", visible=False)
    if numeric_y:
        ax.yaxis.set_major_formatter(THOUSANDS)
    if ylab:
        ax.set_ylabel(ylab)
    if title:
        ax.set_title(title, loc="left", pad=12)


def _save(fig, name):
    path = C.FIG_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path.name}")
    return path


def main():
    daily = pd.read_csv(C.DATA_DIR / "daily_series.csv", index_col=0, parse_dates=True)
    regime = pd.read_csv(C.DATA_DIR / "regime_series.csv", index_col=0, parse_dates=True)
    summary = json.loads((C.OUTPUTS / "run_summary.json").read_text())
    meta = summary["meta"]
    hm = pd.read_csv(C.METRIC_DIR / "horizon_metrics.csv")
    om = pd.read_csv(C.METRIC_DIR / "overall_metrics.csv")
    fc = pd.read_csv(C.FORECAST_DIR / "future_forecasts.csv", parse_dates=["target_date"])
    wf = pd.read_csv(C.METRIC_DIR / "walk_forward_results.csv",
                     parse_dates=["origin", "target_date"])
    breaks = [pd.Timestamp(b) for b in meta["all_breaks"]]

    print("Writing figures...")

    # --- Fig 1: full history + structural breaks ---------------------------
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.plot(daily.index, daily["hhs_stock"], color=viz.SERIES[0])
    ax.axvspan(pd.Timestamp(meta["regime_start"]), daily.index.max(),
               color=viz.SERIES[0], alpha=0.07, lw=0)
    ax.set_ylim(0, daily["hhs_stock"].max() * 1.18)
    # Stagger the labels so the two 2025 breaks don't collide.
    for j, b in enumerate(breaks):
        ax.axvline(b, color=viz.STATUS["serious"], ls=":", lw=1.5)
        ax.annotate(f"break\n{b:%b %Y}", xy=(b, ax.get_ylim()[1]),
                    xytext=(4, -14 - 26 * (j % 2)), textcoords="offset points",
                    fontsize=8, color=viz.STATUS["serious"], va="top")
    ax.annotate("modelling regime\n(training window)",
                xy=(0.985, 0.06), xycoords="axes fraction", ha="right",
                fontsize=9, color=viz.SERIES[0], weight="600")
    _clean(ax, "Children in HHS care",
           "Fig 1 — Children in HHS care, Jan 2023 – Dec 2025, with detected structural breaks")
    _save(fig, "fig01_history_breaks.png")

    # --- Fig 2: daily flows ------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, (col, lab) in enumerate([("cbp_apprehended", "Apprehended into CBP"),
                                    ("transfers_to_hhs", "Transferred CBP → HHS"),
                                    ("discharges", "Discharged from HHS")]):
        ax.plot(daily.index, daily[col], color=viz.SERIES[i], label=lab, lw=1.6)
    ax.legend(loc="upper right", ncols=3, fontsize=9)
    _clean(ax, "Children per day", "Fig 2 — Daily flows across the full record")
    _save(fig, "fig02_flows.png")

    # --- Fig 3: current regime, care load + discharges (small multiples) ---
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
    axes[0].plot(regime.index, regime["hhs_stock"], color=viz.SERIES[0])
    _clean(axes[0], "In HHS care",
           f"Fig 3 — Current operating regime ({meta['regime_start'][:10]} onwards)")
    axes[1].plot(regime.index, regime["discharges"], color=viz.SERIES[2])
    _clean(axes[1], "Discharges / day")
    fig.tight_layout()
    _save(fig, "fig03_regime.png")

    # --- Fig 4: STL decomposition -----------------------------------------
    dec = pd.read_csv(C.DATA_DIR / "decomposition_regime_hhs_stock.csv",
                      index_col=0, parse_dates=True)
    fig, axes = plt.subplots(4, 1, figsize=(10, 7.2), sharex=True)
    for i, (col, lab) in enumerate([("observed", "Observed"), ("trend", "Trend"),
                                    ("seasonal", "Weekly component"),
                                    ("resid", "Remainder")]):
        axes[i].plot(dec.index, dec[col], color=viz.SERIES[i])
        _clean(axes[i], lab, "Fig 4 — STL decomposition, children in HHS care" if i == 0 else "")
    fig.tight_layout()
    _save(fig, "fig04_decomposition.png")

    # --- Fig 5: horizon error curves (care load) ---------------------------
    for tgt, fname, lab in [("hhs_stock", "fig05_horizon_error_careload.png",
                             "children in HHS care"),
                            ("discharges", "fig06_horizon_error_discharges.png",
                             "daily discharges")]:
        h = hm[hm["target"] == tgt]
        order = (om[om["target"] == tgt].sort_values("MAE")["model"].tolist())[:8]
        fig, ax = plt.subplots(figsize=(9, 4.4))
        for i, m in enumerate(order):
            g = h[h["model"] == m].sort_values("horizon")
            ax.plot(g["horizon"], g["MAE"], color=viz.series_color(i),
                    marker="o", ms=4.5, label=m,
                    mec=viz.SURFACE, mew=1.2)
        ax.legend(fontsize=8, ncols=2, loc="upper left")
        ax.set_xlabel("Forecast horizon (days ahead)")
        _clean(ax, "MAE", f"Fig {5 if tgt=='hhs_stock' else 6} — Error growth "
                          f"with horizon, {lab}")
        _save(fig, fname)

    # --- Fig 7: model ranking bar -----------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, tgt, lab in [(axes[0], "hhs_stock", "Children in HHS care"),
                         (axes[1], "discharges", "Daily discharges")]:
        d = om[om["target"] == tgt].sort_values("MAE", ascending=False)
        mx = d["MAE"].max() or 1
        cols = [viz.seq_color(0.35 + 0.6 * (1 - v / mx)) for v in d["MAE"]]
        ax.barh(d["model"], d["MAE"], color=cols, edgecolor=viz.SURFACE, lw=2)
        for y, v in zip(d["model"], d["MAE"]):
            ax.annotate(f"{v:,.1f}", xy=(v, y), xytext=(5, 0),
                        textcoords="offset points", va="center",
                        fontsize=8.5, color=viz.INK_2)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, mx * 1.22)
        _clean(ax, "", f"{lab}\nMAE (pooled over 1/3/7/14-day horizons)",
               numeric_y=False)
        ax.set_xlabel("MAE (children)")
        ax.tick_params(axis="y", labelsize=9)
    fig.suptitle("Fig 7 — Model accuracy ranking, walk-forward validation",
                 x=0.01, ha="left", size=13, weight="600", color=viz.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, "fig07_model_ranking.png")

    # --- Fig 8: production forecast with bands -----------------------------
    for tgt, fname, lab, num in [("hhs_stock", "fig08_forecast_careload.png",
                                  "Children in HHS care", 8),
                                 ("discharges", "fig09_forecast_discharges.png",
                                  "Discharges per day", 9)]:
        champ = summary["champions"][tgt]
        f = fc[(fc["target"] == tgt) & (fc["model"] == champ)].sort_values("horizon")
        hist = regime[tgt].iloc[-75:]
        fig, ax = plt.subplots(figsize=(10, 4.4))
        ax.plot(hist.index, hist.to_numpy(), color=viz.SERIES[0], label="Observed")
        x = [hist.index[-1]] + list(f["target_date"])
        y = [float(hist.iloc[-1])] + list(f["forecast"])
        ax.plot(x, y, color=viz.SERIES[1], ls="--", marker="o", ms=4.5,
                mec=viz.SURFACE, mew=1.2, label=f"Forecast ({champ})")
        ax.fill_between(f["target_date"], f["lower95"], f["upper95"],
                        color=viz.SERIES[0], alpha=0.07, lw=0, label="95% interval")
        ax.fill_between(f["target_date"], f["lower80"], f["upper80"],
                        color=viz.SERIES[0], alpha=0.15, lw=0, label="80% interval")
        ax.axvline(hist.index[-1], color=viz.GRID, lw=1.5)
        ax.legend(fontsize=9, ncols=2, loc="upper left")
        _clean(ax, lab, f"Fig {num} — 14-day operational forecast with empirical "
                        f"prediction intervals")
        _save(fig, fname)

    # --- Fig 10: backtest replay ------------------------------------------
    champ = summary["champions"]["hhs_stock"]
    g = wf[(wf["target"] == "hhs_stock") & (wf["model"] == champ) &
           (wf["horizon"] == 7) & wf["is_reported"]].sort_values("target_date")
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(g["target_date"], g["actual"], color=viz.SERIES[0],
            marker="o", ms=4.5, mec=viz.SURFACE, mew=1.2, label="Actual")
    ax.plot(g["target_date"], g["forecast"], color=viz.SERIES[1], ls="--",
            marker="o", ms=4.5, mec=viz.SURFACE, mew=1.2,
            label="Forecast, 7 days ahead")
    ax.legend(fontsize=9, ncols=2)
    _clean(ax, "Children in HHS care",
           f"Fig 10 — Walk-forward backtest replay: {champ}, 7-day horizon")
    _save(fig, "fig10_backtest_replay.png")

    # --- Fig 11: reporting-calendar data quality ---------------------------
    rep = daily["is_reported"].astype(bool)
    by_dow = pd.DataFrame({
        "dow": daily.index.dayofweek, "rep": rep.to_numpy()
    }).groupby("dow")["rep"].mean() * 100
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.bar(names, by_dow.reindex(range(7)).to_numpy(),
           color=[viz.seq_color(v / 100) for v in by_dow.reindex(range(7))],
           edgecolor=viz.SURFACE, lw=2)
    for i, v in enumerate(by_dow.reindex(range(7))):
        ax.annotate(f"{v:.0f}%", xy=(i, v), xytext=(0, 4),
                    textcoords="offset points", ha="center",
                    fontsize=9, color=viz.INK_2)
    ax.set_ylim(0, 108)
    ax.grid(axis="x", visible=False)
    _clean(ax, "Days published (%)",
           "Fig 11 — Publication calendar: Fridays and Saturdays are effectively never reported")
    _save(fig, "fig11_reporting_calendar.png")

    print(f"\n{len(list(C.FIG_DIR.glob('*.png')))} figures in {C.FIG_DIR}")


if __name__ == "__main__":  # pragma: no cover
    main()
