"""Feature engineering for direct multi-horizon forecasting.

Everything here is built so that the feature row indexed by origin date `t`
contains only information observable on day `t`. Calendar attributes of the
*target* day `t+h` are added at supervision time (they are known in advance).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

LAGS = (0, 1, 2, 3, 6, 13)
ROLL_WINDOWS = (7, 14, 28)


# ------------------------------------------------------------- calendar -----
def _federal_holidays(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    try:
        from pandas.tseries.holiday import USFederalHolidayCalendar

        cal = USFederalHolidayCalendar()
        return pd.DatetimeIndex(cal.holidays(index.min(), index.max()))
    except Exception:  # pragma: no cover - defensive, keeps pipeline running
        return pd.DatetimeIndex([])


def calendar_frame(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar effects for a set of dates. Known arbitrarily far ahead."""
    hol = _federal_holidays(index)
    cal = pd.DataFrame(index=index)
    cal["dow"] = index.dayofweek
    cal["month"] = index.month
    cal["day_of_month"] = index.day
    cal["week_of_year"] = index.isocalendar().week.to_numpy().astype(int)
    cal["is_weekend"] = (index.dayofweek >= 5).astype(int)
    cal["is_month_end"] = index.is_month_end.astype(int)
    cal["is_month_start"] = index.is_month_start.astype(int)
    cal["is_holiday"] = index.isin(hol).astype(int)
    if len(hol):
        near = np.min(np.abs(index.values[:, None] - hol.values[None, :]), axis=1)
        cal["days_to_holiday"] = (near / np.timedelta64(1, "D")).astype(int).clip(0, 30)
    else:
        cal["days_to_holiday"] = 30
    # Fourier terms capture the weekly reporting cycle smoothly.
    doy = index.dayofweek.to_numpy()
    for k in (1, 2):
        cal[f"wk_sin{k}"] = np.sin(2 * np.pi * k * doy / C.SEASONAL_PERIOD)
        cal[f"wk_cos{k}"] = np.cos(2 * np.pi * k * doy / C.SEASONAL_PERIOD)
    return cal


# ------------------------------------------------------- origin features ----
def origin_features(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Feature matrix indexed by forecast origin `t` (info available at `t`)."""
    f = pd.DataFrame(index=df.index)
    y = df[target].astype(float)

    for lag in LAGS:
        f[f"{target}_lag{lag}"] = y.shift(lag)
    for w in ROLL_WINDOWS:
        f[f"{target}_rmean{w}"] = y.rolling(w).mean()
        f[f"{target}_rstd{w}"] = y.rolling(w).std()
    f[f"{target}_diff1"] = y.diff(1)
    f[f"{target}_diff7"] = y.diff(7)
    f[f"{target}_trend7"] = y.diff(7) / 7.0
    f[f"{target}_z28"] = (y - y.rolling(28).mean()) / y.rolling(28).std().replace(0, np.nan)

    # Operational flow signals -- the leading indicators of care-load change.
    for col in ("transfers_to_hhs", "discharges", "net_pressure", "cbp_stock",
                "cbp_apprehended"):
        if col == target or col not in df.columns:
            continue
        s = df[col].astype(float)
        f[f"{col}_lag0"] = s
        f[f"{col}_rmean7"] = s.rolling(7).mean()
        f[f"{col}_rmean14"] = s.rolling(14).mean()

    if "hhs_stock" in df.columns and target != "hhs_stock":
        f["hhs_stock_lag0"] = df["hhs_stock"].astype(float)
    if "discharge_rate" in df.columns:
        f["discharge_rate_rmean7"] = df["discharge_rate"].rolling(7).mean()
    if "implied_los_days" in df.columns:
        f["implied_los_days"] = df["implied_los_days"]

    f = f.replace([np.inf, -np.inf], np.nan)
    return f


def supervised(df: pd.DataFrame, target: str, horizon: int,
               reported_only: bool = True):
    """Return (X, y, target_dates) for direct h-step-ahead learning."""
    X = origin_features(df, target)
    tgt_dates = df.index + pd.Timedelta(days=horizon)
    cal = calendar_frame(pd.DatetimeIndex(tgt_dates))
    cal.index = df.index
    cal = cal.add_prefix("tgt_")
    X = pd.concat([X, cal], axis=1)
    X["horizon"] = horizon

    y = df[target].astype(float).shift(-horizon)
    y.index = df.index

    mask = X.notna().all(axis=1) & y.notna()
    if reported_only and "is_reported" in df.columns:
        # Only learn from target days that were genuinely published.
        mask &= df["is_reported"].shift(-horizon).fillna(False).astype(bool)
    return X.loc[mask], y.loc[mask], pd.DatetimeIndex(tgt_dates)[mask.to_numpy()]


def latest_origin_row(df: pd.DataFrame, target: str, horizon: int) -> pd.DataFrame:
    """Feature row for forecasting from the final observed day."""
    X = origin_features(df, target)
    origin = df.index[-1]
    tgt_date = origin + pd.Timedelta(days=horizon)
    cal = calendar_frame(pd.DatetimeIndex([tgt_date])).add_prefix("tgt_")
    cal.index = [origin]
    row = pd.concat([X.loc[[origin]], cal], axis=1)
    row["horizon"] = horizon
    return row.ffill(axis=1).fillna(0.0)
