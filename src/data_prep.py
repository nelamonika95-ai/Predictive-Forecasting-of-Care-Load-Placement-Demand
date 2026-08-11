"""Load, clean and regularise the UAC daily time series.

The published file is reverse-chronological, uses long-form dates, thousands
separators, and is only released on ~5 days per week. This module turns it into
a gap-free daily DataFrame with an explicit `is_reported` mask so that no model
is ever *scored* against a value we invented.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


# ---------------------------------------------------------------- loading ---
def load_raw(path=None) -> pd.DataFrame:
    """Read the published CSV into a tidy, chronological, typed frame."""
    path = path or C.RAW_CSV
    df = pd.read_csv(path, thousands=",")
    df = df.dropna(how="all")

    rename = {c: C.RAW_TO_TIDY[c] for c in df.columns if c in C.RAW_TO_TIDY}
    df = df.rename(columns=rename)

    missing = [c for c in ["date"] + C.VALUE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Unexpected schema; missing columns: {missing}")

    df["date"] = pd.to_datetime(df["date"], format="%B %d, %Y", errors="coerce")
    df = df.dropna(subset=["date"])

    for c in C.VALUE_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = (
        df[["date"] + C.VALUE_COLS]
        .sort_values("date")
        .drop_duplicates(subset="date", keep="last")
        .reset_index(drop=True)
    )
    return df


# --------------------------------------------------- daily regularisation ---
def build_daily(raw: pd.DataFrame) -> pd.DataFrame:
    """Reindex onto a gap-free daily calendar and fill the gaps.

    Stocks (point-in-time head-counts) are interpolated in time -- a child in
    care on Friday and on Monday was in care over the weekend, so linear
    interpolation of the level is a defensible reconstruction.

    Flows are also interpolated as *rates*, not spread as interval totals.
    That choice is empirical: in the published data the flow reported after a
    three-day gap is no larger than the flow reported after a one-day gap
    (regime means 9.4 vs 9.6 transfers/day), so each figure is a single-day
    count rather than a cumulative catch-up. Dividing it across the gap would
    manufacture a spurious weekly cycle.

    Either way, `is_reported` marks which days are real; nothing is ever scored
    against a filled value.
    """
    idx = pd.date_range(raw["date"].min(), raw["date"].max(), freq="D")
    df = raw.set_index("date").reindex(idx)
    df.index.name = "date"

    df["is_reported"] = ~df[C.VALUE_COLS].isna().all(axis=1)

    for c in C.STOCK_COLS + C.FLOW_COLS:
        df[c] = df[c].interpolate(method="time", limit_direction="both")

    reported_pos = np.flatnonzero(df["is_reported"].to_numpy())
    span = np.diff(np.concatenate([[reported_pos[0] - 1], reported_pos]))
    df["gap_days"] = 0
    df.loc[df.index[reported_pos], "gap_days"] = span

    return df


# ------------------------------------------------------ derived quantities ---
def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Flow-based operational signals used everywhere downstream."""
    out = df.copy()
    out["net_pressure"] = out["transfers_to_hhs"] - out["discharges"]
    out["hhs_delta"] = out["hhs_stock"].diff()
    # Unexplained change in the head-count: the stock identity does not close
    # in the published data (age-outs, reunifications recorded elsewhere,
    # reporting lag). Tracking it explicitly is more honest than ignoring it.
    out["stock_identity_residual"] = out["hhs_delta"] - out["net_pressure"]
    # Implied average length of stay, in days, at the current discharge rate.
    out["implied_los_days"] = out["hhs_stock"] / out["discharges"].rolling(7).mean().replace(0, np.nan)
    out["discharge_rate"] = out["discharges"] / out["hhs_stock"].replace(0, np.nan)
    out["intake_rate"] = out["transfers_to_hhs"] / out["hhs_stock"].replace(0, np.nan)
    return out


# ------------------------------------------------------ structural breaks ---
def detect_breaks(series: pd.Series, max_breaks: int = 3,
                  min_segment: int | None = None,
                  min_gain: float = 0.10) -> list[pd.Timestamp]:
    """Binary segmentation: repeatedly split the segment with the best gain.

    A candidate split is kept only if it reduces that segment's sum of squares
    by at least `min_gain` (10% by default), which stops the search from
    manufacturing breaks out of ordinary noise.
    """
    min_segment = min_segment or C.BREAK_MIN_SEGMENT
    y = series.astype(float).to_numpy()

    def seg_sse(a: int, b: int) -> float:
        s = y[a:b]
        return float(((s - s.mean()) ** 2).sum()) if len(s) else 0.0

    def best_split(a: int, b: int):
        if b - a < 2 * min_segment + 1:
            return None
        base = seg_sse(a, b)
        cuts = np.arange(a + min_segment, b - min_segment)
        scores = np.array([seg_sse(a, k) + seg_sse(k, b) for k in cuts])
        k = int(cuts[int(np.argmin(scores))])
        gain = (base - scores.min()) / base if base > 0 else 0.0
        return (gain, k) if gain >= min_gain else None

    bounds = [0, len(y)]
    for _ in range(max_breaks):
        cands = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            hit = best_split(a, b)
            if hit:
                cands.append(hit)
        if not cands:
            break
        bounds = sorted(bounds + [max(cands)[1]])
    return [series.index[k] for k in bounds[1:-1]]


def regime_slice(df: pd.DataFrame, break_date: pd.Timestamp,
                 buffer_days: int | None = None) -> pd.DataFrame:
    """Rows strictly after the break plus a transition buffer."""
    buffer_days = C.REGIME_BUFFER_DAYS if buffer_days is None else buffer_days
    start = pd.Timestamp(break_date) + pd.Timedelta(days=buffer_days)
    return df.loc[df.index >= start].copy()


# ------------------------------------------------------------- entrypoint ---
def prepare(path=None) -> dict:
    """Full preparation pipeline. Returns raw / daily / regime frames + meta."""
    raw = load_raw(path)
    daily = add_derived(build_daily(raw))
    breaks = detect_breaks(daily["hhs_stock"])
    break_date = breaks[-1] if breaks else daily.index[0]
    regime = regime_slice(daily, break_date)

    meta = {
        "all_breaks": [pd.Timestamp(b) for b in breaks],
        "n_reported_days": int(daily["is_reported"].sum()),
        "n_calendar_days": int(len(daily)),
        "coverage_pct": round(100 * daily["is_reported"].mean(), 1),
        "first_date": daily.index.min(),
        "last_date": daily.index.max(),
        "break_date": pd.Timestamp(break_date),
        "regime_start": regime.index.min(),
        "regime_days": int(len(regime)),
        "regime_reported_days": int(regime["is_reported"].sum()),
        "pre_break_mean_hhs": float(daily.loc[daily.index <= break_date, "hhs_stock"].mean()),
        "post_regime_mean_hhs": float(regime["hhs_stock"].mean()),
    }
    return {"raw": raw, "daily": daily, "regime": regime, "meta": meta}


if __name__ == "__main__":  # pragma: no cover
    bundle = prepare()
    for k, v in bundle["meta"].items():
        print(f"{k:>24}: {v}")
