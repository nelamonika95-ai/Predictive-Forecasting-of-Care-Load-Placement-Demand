"""Forecasting models with a single uniform interface.

Every model implements:

    fit(history: pd.DataFrame, target: str) -> self
    predict(horizons: Sequence[int]) -> pd.DataFrame indexed by target date,
        with columns ['forecast'] and optionally ['lower', 'upper'] when the
        model produces analytic intervals.

`history` is the full prepared frame up to and including the forecast origin,
so models are free to use exogenous columns (flows, calendar) or ignore them.
"""

from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

from . import config as C
from .features import latest_origin_row, supervised

warnings.filterwarnings("ignore")


class Forecaster:
    name = "base"
    family = "baseline"
    supports_analytic_ci = False

    def fit(self, history: pd.DataFrame, target: str):
        self.history = history
        self.target = target
        self.y = history[target].astype(float)
        self.origin = history.index[-1]
        return self

    def _dates(self, horizons: Sequence[int]) -> pd.DatetimeIndex:
        return pd.DatetimeIndex([self.origin + pd.Timedelta(days=int(h)) for h in horizons])

    def predict(self, horizons: Sequence[int]) -> pd.DataFrame:  # pragma: no cover
        raise NotImplementedError


# ============================================================== baselines ===
class NaivePersistence(Forecaster):
    name = "Naive (persistence)"
    family = "baseline"

    def predict(self, horizons):
        v = float(self.y.iloc[-1])
        return pd.DataFrame({"forecast": [v] * len(horizons)}, index=self._dates(horizons))


class SeasonalNaive(Forecaster):
    name = "Seasonal naive (t-7)"
    family = "baseline"

    def predict(self, horizons):
        y = self.y.to_numpy()
        m = C.SEASONAL_PERIOD
        out = []
        for h in horizons:
            back = int(h) - m * int(np.ceil(int(h) / m))   # <= 0
            idx = len(y) - 1 + back
            out.append(float(y[max(idx, 0)]))
        return pd.DataFrame({"forecast": out}, index=self._dates(horizons))


class MovingAverage(Forecaster):
    family = "baseline"

    def __init__(self, window: int = 7):
        self.window = window
        self.name = f"Moving average ({window}d)"

    def predict(self, horizons):
        v = float(self.y.iloc[-self.window:].mean())
        return pd.DataFrame({"forecast": [v] * len(horizons)}, index=self._dates(horizons))


class DriftNaive(Forecaster):
    name = "Drift (linear trend)"
    family = "baseline"

    def __init__(self, window: int = 14):
        self.window = window

    def predict(self, horizons):
        y = self.y.iloc[-self.window:].to_numpy()
        slope = np.polyfit(np.arange(len(y)), y, 1)[0] if len(y) > 2 else 0.0
        last = float(self.y.iloc[-1])
        return pd.DataFrame({"forecast": [last + slope * int(h) for h in horizons]},
                            index=self._dates(horizons))


# ============================================================ statistical ===
class _SMWrapper(Forecaster):
    family = "statistical"
    supports_analytic_ci = True

    def _forecast_frame(self, horizons):
        hmax = int(max(horizons))
        fc = self.res.get_forecast(steps=hmax)
        mean = np.asarray(fc.predicted_mean)
        ci = np.asarray(fc.conf_int(alpha=0.20))
        take = [int(h) - 1 for h in horizons]
        return pd.DataFrame(
            {"forecast": mean[take], "lower": ci[take, 0], "upper": ci[take, 1]},
            index=self._dates(horizons),
        )


class ARIMAModel(_SMWrapper):
    name = "ARIMA"

    def __init__(self, orders=((1, 1, 1), (2, 1, 1), (1, 1, 0), (0, 1, 1), (2, 1, 2), (3, 1, 0))):
        self.orders = orders

    def fit(self, history, target):
        super().fit(history, target)
        from statsmodels.tsa.arima.model import ARIMA

        best, best_aic = None, np.inf
        for order in self.orders:
            try:
                res = ARIMA(self.y, order=order,
                            enforce_stationarity=False,
                            enforce_invertibility=False).fit()
                if np.isfinite(res.aic) and res.aic < best_aic:
                    best, best_aic = res, res.aic
                    self.order = order
            except Exception:
                continue
        if best is None:
            raise RuntimeError("ARIMA failed to fit on this window")
        self.res = best
        return self

    def predict(self, horizons):
        return self._forecast_frame(horizons)


class SARIMAModel(_SMWrapper):
    name = "SARIMA (weekly)"

    def __init__(self, orders=((1, 1, 1), (0, 1, 1), (1, 1, 0)),
                 seasonal=((1, 0, 1, 7), (0, 1, 1, 7), (1, 0, 0, 7))):
        self.orders = orders
        self.seasonal = seasonal

    def fit(self, history, target):
        super().fit(history, target)
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        best, best_aic = None, np.inf
        for order in self.orders:
            for sorder in self.seasonal:
                try:
                    res = SARIMAX(self.y, order=order, seasonal_order=sorder,
                                  enforce_stationarity=False,
                                  enforce_invertibility=False).fit(disp=False)
                    if np.isfinite(res.aic) and res.aic < best_aic:
                        best, best_aic = res, res.aic
                        self.order, self.seasonal_order = order, sorder
                except Exception:
                    continue
        if best is None:
            raise RuntimeError("SARIMA failed to fit on this window")
        self.res = best
        return self

    def predict(self, horizons):
        return self._forecast_frame(horizons)


class ExponentialSmoothingModel(_SMWrapper):
    name = "Exponential smoothing (ETS)"

    def fit(self, history, target):
        super().fit(history, target)
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        y = self.y.copy()
        specs = [
            dict(trend="add", damped_trend=True, seasonal="add",
                 seasonal_periods=C.SEASONAL_PERIOD),
            dict(trend="add", damped_trend=True, seasonal=None),
            dict(trend=None, seasonal=None),
        ]
        self.res = None
        for spec in specs:
            try:
                if spec.get("seasonal") and len(y) < 2 * C.SEASONAL_PERIOD + 2:
                    continue
                self.res = ExponentialSmoothing(y, initialization_method="estimated",
                                                **spec).fit(optimized=True)
                self.spec = spec
                break
            except Exception:
                continue
        if self.res is None:
            raise RuntimeError("ETS failed to fit on this window")
        return self

    def predict(self, horizons):
        hmax = int(max(horizons))
        mean = np.asarray(self.res.forecast(hmax))
        take = [int(h) - 1 for h in horizons]
        resid = np.asarray(self.res.resid)
        sigma = float(np.nanstd(resid)) if resid.size else 0.0
        # Holt-Winters has no closed-form interval here; widen with sqrt(h).
        spread = 1.2816 * sigma * np.sqrt(np.array([int(h) for h in horizons]))
        return pd.DataFrame(
            {"forecast": mean[take],
             "lower": mean[take] - spread,
             "upper": mean[take] + spread},
            index=self._dates(horizons),
        )


# ==================================================== machine learning ======
class _DirectMLModel(Forecaster):
    """One regressor per horizon, trained on strictly-past features.

    Trees cannot extrapolate beyond the range of their training targets, which
    is fatal for a trending head-count. So the learning target is the *change*
    y[t+h] - y[t]; the level anchor y[t] is added back at prediction time. The
    model therefore only has to learn the dynamics, not the level.
    """

    family = "ml"
    delta_target = True

    def _make(self):  # pragma: no cover
        raise NotImplementedError

    def fit(self, history, target):
        super().fit(history, target)
        self.models = {}
        self.columns = None
        anchor_all = history[target].astype(float)
        for h in range(1, C.MAX_HORIZON + 1):
            X, y, _ = supervised(history, target, h)
            if len(X) < 25:
                continue
            y_fit = y - anchor_all.reindex(X.index) if self.delta_target else y
            m = self._make()
            m.fit(X.to_numpy(), y_fit.to_numpy())
            self.models[h] = m
            self.columns = X.columns
        if not self.models:
            raise RuntimeError(f"{self.name}: not enough supervised rows to train")
        return self

    def predict(self, horizons):
        anchor = float(self.y.iloc[-1])
        out = []
        for h in horizons:
            h = int(h)
            m = self.models.get(h) or self.models[max(self.models)]
            row = latest_origin_row(self.history, self.target, h)
            row = row.reindex(columns=self.columns, fill_value=0.0)
            pred = float(m.predict(row.to_numpy())[0])
            out.append(anchor + pred if self.delta_target else pred)
        return pd.DataFrame({"forecast": out}, index=self._dates(horizons))

    @property
    def feature_importance(self) -> pd.Series:
        if not self.models:
            return pd.Series(dtype=float)
        imps = np.mean([m.feature_importances_ for m in self.models.values()], axis=0)
        return pd.Series(imps, index=self.columns).sort_values(ascending=False)


class RandomForestModel(_DirectMLModel):
    name = "Random Forest"

    def _make(self):
        return RandomForestRegressor(
            n_estimators=200, max_depth=8, min_samples_leaf=3,
            max_features="sqrt", n_jobs=-1, random_state=C.RANDOM_STATE)


class GradientBoostingModel(_DirectMLModel):
    name = "Gradient Boosting"

    def _make(self):
        return GradientBoostingRegressor(
            n_estimators=250, learning_rate=0.05, max_depth=3,
            subsample=0.9, random_state=C.RANDOM_STATE)


# ================================================================ registry ==
def build_registry() -> dict:
    """Fresh, unfitted model instances keyed by display name."""
    models = [
        NaivePersistence(),
        SeasonalNaive(),
        MovingAverage(7),
        DriftNaive(),
        ARIMAModel(),
        SARIMAModel(),
        ExponentialSmoothingModel(),
        RandomForestModel(),
        GradientBoostingModel(),
    ]
    return {m.name: m for m in models}


MODEL_FAMILIES = {
    "Naive (persistence)": "baseline",
    "Seasonal naive (t-7)": "baseline",
    "Moving average (7d)": "baseline",
    "Drift (linear trend)": "baseline",
    "ARIMA": "statistical",
    "SARIMA (weekly)": "statistical",
    "Exponential smoothing (ETS)": "statistical",
    "Random Forest": "ml",
    "Gradient Boosting": "ml",
}
