"""Chart theme and Plotly builders shared by the dashboard and the figure export.

Colour is assigned by the job it does, not by taste:
  * categorical (identity)  -> fixed slot order, never cycled
  * sequential (magnitude)  -> one blue hue, light -> dark
  * status (state)          -> reserved, always shipped with a label
The chart surface commits to a single light look, so every step below is
validated against that one surface.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# --- surfaces & ink --------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e8e7e3"

# --- categorical slots (fixed order) ---------------------------------------
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
          "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
MAX_SERIES = len(SERIES)

# --- sequential blue ramp ---------------------------------------------------
SEQ_BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec",
            "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab",
            "#184f95", "#104281", "#0d366b"]

# --- reserved status palette ------------------------------------------------
STATUS = {"good": "#0ca30c", "warning": "#fab219",
          "serious": "#ec835a", "critical": "#d03b3b"}

BAND_FILL = "rgba(42,120,214,0.13)"
BAND_FILL_WIDE = "rgba(42,120,214,0.07)"

FONT = dict(family="Inter, Segoe UI, system-ui, sans-serif", size=13, color=INK)


def series_color(i: int) -> str:
    """Fixed-order categorical assignment. Never cycles past the last slot."""
    return SERIES[min(i, MAX_SERIES - 1)]


def seq_color(frac: float) -> str:
    """Sequential blue step for a 0-1 magnitude."""
    frac = float(np.clip(frac, 0, 1))
    return SEQ_BLUE[int(round(frac * (len(SEQ_BLUE) - 1)))]


def base_layout(title: str = "", ylab: str = "", height: int = 420,
                legend: bool = True) -> dict:
    return dict(
        title=dict(text=title, font=dict(size=16, color=INK), x=0, xanchor="left"),
        height=height,
        margin=dict(l=8, r=16, t=48 if title else 16, b=8),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=FONT,
        hovermode="x unified",
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0,
                    font=dict(color=INK_2, size=12), bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(showgrid=False, linecolor=GRID, ticks="outside",
                   tickcolor=GRID, tickfont=dict(color=INK_2, size=11)),
        yaxis=dict(title=dict(text=ylab, font=dict(color=INK_2, size=12)),
                   showgrid=True, gridcolor=GRID, zeroline=False,
                   linecolor="rgba(0,0,0,0)",
                   tickfont=dict(color=INK_2, size=11)),
    )


# ------------------------------------------------------------------ charts --
def history_chart(df: pd.DataFrame, col: str, label: str,
                  breaks: list | None = None, title: str = "",
                  height: int = 420) -> go.Figure:
    """Single-series history. One series, so the title names it: no legend box."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index, y=df[col], mode="lines", name=label,
        line=dict(color=SERIES[0], width=2),
        hovertemplate="%{x|%d %b %Y}<br><b>%{y:,.0f}</b><extra></extra>"))
    for b in (breaks or []):
        b = pd.Timestamp(b)
        fig.add_vline(x=b, line=dict(color=STATUS["serious"], width=1.5, dash="dot"))
        fig.add_annotation(x=b, y=1.0, yref="paper", text=f"break {b:%b %Y}",
                           showarrow=False, yanchor="bottom",
                           font=dict(size=10, color=INK_2))
    fig.update_layout(**base_layout(title, label, height, legend=False))
    return fig


def multi_series_chart(df: pd.DataFrame, cols: dict[str, str], ylab: str,
                       title: str = "", height: int = 420) -> go.Figure:
    """cols maps column -> display label. Legend always present for >= 2 series."""
    fig = go.Figure()
    for i, (col, label) in enumerate(cols.items()):
        fig.add_trace(go.Scatter(
            x=df.index, y=df[col], mode="lines", name=label,
            line=dict(color=series_color(i), width=2),
            hovertemplate="%{y:,.0f}<extra>" + label + "</extra>"))
    fig.update_layout(**base_layout(title, ylab, height, legend=len(cols) > 1))
    return fig


def forecast_chart(history: pd.Series, fc: pd.DataFrame, label: str,
                   history_days: int = 90, show_bands: bool = True,
                   capacity: float | None = None, title: str = "",
                   height: int = 480) -> go.Figure:
    """History + forecast path with empirical 80% / 95% bands."""
    h = history.iloc[-history_days:]
    fig = go.Figure()

    if show_bands and {"lower95", "upper95"} <= set(fc.columns):
        fig.add_trace(go.Scatter(
            x=list(fc["target_date"]) + list(fc["target_date"])[::-1],
            y=list(fc["upper95"]) + list(fc["lower95"])[::-1],
            fill="toself", fillcolor=BAND_FILL_WIDE, line=dict(width=0),
            name="95% interval", hoverinfo="skip"))
    if show_bands and {"lower80", "upper80"} <= set(fc.columns):
        fig.add_trace(go.Scatter(
            x=list(fc["target_date"]) + list(fc["target_date"])[::-1],
            y=list(fc["upper80"]) + list(fc["lower80"])[::-1],
            fill="toself", fillcolor=BAND_FILL, line=dict(width=0),
            name="80% interval", hoverinfo="skip"))

    fig.add_trace(go.Scatter(
        x=h.index, y=h.to_numpy(), mode="lines", name="Observed",
        line=dict(color=SERIES[0], width=2),
        hovertemplate="%{x|%d %b}<br>observed <b>%{y:,.0f}</b><extra></extra>"))

    # Connect the last observation to the first forecast point.
    bridge_x = [h.index[-1]] + list(fc["target_date"])
    bridge_y = [float(h.iloc[-1])] + list(fc["forecast"])
    fig.add_trace(go.Scatter(
        x=bridge_x, y=bridge_y, mode="lines+markers", name="Forecast",
        line=dict(color=SERIES[1], width=2, dash="dash"),
        marker=dict(size=8, color=SERIES[1],
                    line=dict(color=SURFACE, width=2)),
        hovertemplate="%{x|%d %b}<br>forecast <b>%{y:,.0f}</b><extra></extra>"))

    if capacity is not None:
        fig.add_hline(y=capacity, line=dict(color=STATUS["critical"], width=2, dash="dot"))
        fig.add_annotation(x=1, xref="paper", y=capacity, xanchor="right",
                           yanchor="bottom", showarrow=False,
                           text=f"⚠ capacity {capacity:,.0f}",
                           font=dict(size=11, color=STATUS["critical"]))

    fig.add_vline(x=h.index[-1], line=dict(color=GRID, width=1.5))
    fig.update_layout(**base_layout(title, label, height))
    return fig


def scenario_chart(history: pd.Series, fcs: dict[str, pd.DataFrame], label: str,
                   history_days: int = 60, capacity: float | None = None,
                   title: str = "", height: int = 480) -> go.Figure:
    """Several model paths on one axis for side-by-side scenario comparison."""
    h = history.iloc[-history_days:]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=h.index, y=h.to_numpy(), mode="lines", name="Observed",
        line=dict(color=INK_2, width=2),
        hovertemplate="%{x|%d %b}<br>observed <b>%{y:,.0f}</b><extra></extra>"))
    for i, (name, fc) in enumerate(fcs.items()):
        fig.add_trace(go.Scatter(
            x=[h.index[-1]] + list(fc["target_date"]),
            y=[float(h.iloc[-1])] + list(fc["forecast"]),
            mode="lines+markers", name=name,
            line=dict(color=series_color(i), width=2, dash="dash"),
            marker=dict(size=8, color=series_color(i),
                        line=dict(color=SURFACE, width=2)),
            hovertemplate="%{y:,.0f}<extra>" + name + "</extra>"))
    if capacity is not None:
        fig.add_hline(y=capacity, line=dict(color=STATUS["critical"], width=2, dash="dot"))
        fig.add_annotation(x=1, xref="paper", y=capacity, xanchor="right",
                           yanchor="bottom", showarrow=False,
                           text=f"⚠ capacity {capacity:,.0f}",
                           font=dict(size=11, color=STATUS["critical"]))
    fig.add_vline(x=h.index[-1], line=dict(color=GRID, width=1.5))
    fig.update_layout(**base_layout(title, label, height))
    return fig


def horizon_error_chart(hm: pd.DataFrame, metric: str = "MAE",
                        title: str = "", height: int = 420) -> go.Figure:
    """Error growth with horizon, one line per model (cap the selection at 8)."""
    fig = go.Figure()
    order = hm.groupby("model")[metric].mean().sort_values().index
    for i, model in enumerate(order):
        g = hm[hm["model"] == model].sort_values("horizon")
        fig.add_trace(go.Scatter(
            x=g["horizon"], y=g[metric], mode="lines+markers", name=model,
            line=dict(color=series_color(i), width=2),
            marker=dict(size=8, color=series_color(i),
                        line=dict(color=SURFACE, width=2)),
            hovertemplate="h=%{x}d<br>" + metric + " <b>%{y:,.1f}</b>"
                          "<extra>" + model + "</extra>"))
    lay = base_layout(title, metric, height)
    lay["xaxis"]["title"] = dict(text="Forecast horizon (days ahead)",
                                 font=dict(color=INK_2, size=12))
    lay["hovermode"] = "closest"
    fig.update_layout(**lay)
    return fig


def backtest_chart(wf_model: pd.DataFrame, horizon: int, label: str,
                   title: str = "", height: int = 420) -> go.Figure:
    """Walk-forward replay: what this model said h days out vs what happened."""
    g = wf_model[(wf_model["horizon"] == horizon) & wf_model["is_reported"]]
    g = g.sort_values("target_date")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=g["target_date"], y=g["actual"], mode="lines+markers", name="Actual",
        line=dict(color=SERIES[0], width=2),
        marker=dict(size=8, color=SERIES[0], line=dict(color=SURFACE, width=2)),
        hovertemplate="%{x|%d %b}<br>actual <b>%{y:,.0f}</b><extra></extra>"))
    fig.add_trace(go.Scatter(
        x=g["target_date"], y=g["forecast"], mode="lines+markers",
        name=f"Forecast ({horizon}d ahead)",
        line=dict(color=SERIES[1], width=2, dash="dash"),
        marker=dict(size=8, color=SERIES[1], line=dict(color=SURFACE, width=2)),
        hovertemplate="forecast <b>%{y:,.0f}</b><extra></extra>"))
    fig.update_layout(**base_layout(title, label, height))
    return fig


def breach_chart(breach: pd.DataFrame, title: str = "", height: int = 360) -> go.Figure:
    """Breach probability by horizon. Magnitude -> sequential blue, not status hues."""
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=breach["horizon"], y=100 * breach["breach_probability"],
        marker=dict(color=[seq_color(p) for p in breach["breach_probability"]],
                    line=dict(color=SURFACE, width=2)),
        hovertemplate="h=%{x}d<br>breach risk <b>%{y:.1f}%</b><extra></extra>",
        name="Breach probability"))
    fig.add_hline(y=50, line=dict(color=STATUS["critical"], width=2, dash="dot"))
    fig.add_annotation(x=1, xref="paper", y=50, xanchor="right", yanchor="bottom",
                       showarrow=False, text="⚠ escalation threshold 50%",
                       font=dict(size=11, color=STATUS["critical"]))
    lay = base_layout(title, "Probability of exceeding capacity (%)", height, legend=False)
    lay["xaxis"]["title"] = dict(text="Days ahead", font=dict(color=INK_2, size=12))
    lay["yaxis"]["range"] = [0, 100]
    fig.update_layout(**lay)
    return fig


def decomposition_chart(dec: pd.DataFrame, label: str, height: int = 560) -> go.Figure:
    """Small multiples: observed / trend / weekly / remainder stacked on one x."""
    from plotly.subplots import make_subplots

    rows = ["observed", "trend", "seasonal", "resid"]
    names = {"observed": "Observed", "trend": "Trend",
             "seasonal": "Weekly component", "resid": "Remainder"}
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        subplot_titles=[names[r] for r in rows])
    for i, r in enumerate(rows, start=1):
        fig.add_trace(go.Scatter(
            x=dec.index, y=dec[r], mode="lines", name=names[r],
            line=dict(color=series_color(i - 1), width=2),
            hovertemplate="%{x|%d %b}<br>%{y:,.1f}<extra>" + names[r] + "</extra>"),
            row=i, col=1)
    fig.update_layout(height=height, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
                      font=FONT, showlegend=False,
                      margin=dict(l=8, r=16, t=32, b=8), hovermode="x unified",
                      title=dict(text=f"STL decomposition — {label}",
                                 font=dict(size=16, color=INK), x=0, xanchor="left"))
    fig.update_xaxes(showgrid=False, linecolor=GRID,
                     tickfont=dict(color=INK_2, size=11))
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False,
                     linecolor="rgba(0,0,0,0)", tickfont=dict(color=INK_2, size=11))
    for a in fig.layout.annotations:
        a.font.size = 12
        a.font.color = INK_2
        a.x = 0
        a.xanchor = "left"
    return fig


def importance_chart(imp: pd.DataFrame, top: int = 12, title: str = "",
                     height: int = 420) -> go.Figure:
    """Ordered magnitude -> one sequential hue, darkest at the top."""
    d = imp.head(top).iloc[::-1]
    mx = d["importance"].max() or 1.0
    fig = go.Figure(go.Bar(
        x=d["importance"], y=d["feature"], orientation="h",
        marker=dict(color=[seq_color(0.35 + 0.65 * v / mx) for v in d["importance"]],
                    line=dict(color=SURFACE, width=2)),
        hovertemplate="%{y}<br>importance <b>%{x:.3f}</b><extra></extra>"))
    lay = base_layout(title, "", height, legend=False)
    lay["xaxis"]["title"] = dict(text="Mean impurity reduction",
                                 font=dict(color=INK_2, size=12))
    lay["yaxis"]["automargin"] = True
    lay["hovermode"] = "closest"
    fig.update_layout(**lay)
    return fig
