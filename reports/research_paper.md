# Predictive Forecasting of Care Load and Placement Demand in the HHS Unaccompanied Alien Children Program

**A short-horizon time-series and machine-learning study of daily care-load dynamics, 2023–2025**

Prepared for the U.S. Department of Health and Human Services · Unaccompanied Alien Children Program
Analysis date: 1 August 2026 · Data through 21 December 2025

---

## Abstract

The UAC Program publishes a daily operational record of children moving through
CBP and HHS custody, but uses it almost entirely retrospectively. This study
converts that record into short-horizon predictive intelligence. We prepare 1,075
calendar days (720 published) into a gap-free daily series with an explicit
reporting mask, detect three structural breaks in the care-load level, and fit
nine forecasting models — four baselines, three statistical, two machine-learning
— to the post-break operating regime under expanding-window walk-forward
validation across 40 forecast origins and horizons of 1 to 14 days.

The best care-load model (ARIMA, effectively tied with damped exponential
smoothing) achieves a mean absolute error of **24.7 children**, or **1.1% MAPE**,
a **36% reduction in error against a naïve persistence benchmark**. Placement
demand is substantially harder: the best model (exponential smoothing) reaches
**MAE 4.3 discharges per day**, only **18% better than naïve**, because daily
discharges are now single-digit counts dominated by a strong day-of-week
scheduling rhythm rather than by any forecastable trend.

Three findings matter more than the model scores. First, a **policy-driven
structural break in early 2025** cut mean care load from roughly 7,400 to 2,270
and daily flows by more than 90%; any model trained on the full history is
unusable. Second, **implied length of stay has risen from about 30 days in 2023
to roughly 190 days in the current regime** — the care load is now sustained by
slow exit, not by high intake. Third, **children in CBP custody is the strongest
single leading indicator of HHS care load** in the learned models, which gives
the programme a genuine upstream early-warning signal. Surge onsets in the
current regime are detected a median of **7.5 days in advance** with a 67%
detection rate.

---

## 1. Background and problem

The UAC Program operates under high uncertainty. Border activity, enforcement
policy and humanitarian conditions can change the number of children entering
federal care faster than shelter capacity, medical staffing or caseworker
rosters can be adjusted. Descriptive reporting answers *what happened*.
Operational planning needs *what is about to happen*.

Three specific gaps motivated this work:

1. No short-term forecast of children in HHS care.
2. No predictive estimate of discharge (sponsor placement) demand.
3. No early-warning indicator of impending capacity stress.

The consequences of reacting rather than anticipating are concrete: overcrowding
risk, staff burnout, and extended length of stay for children.

### 1.1 Objectives

**Primary.** Forecast the number of children in HHS care; estimate the future
imbalance between intake and exits; predict short-term discharge demand.

**Secondary.** Provide early warnings for healthcare planners; quantify forecast
uncertainty; compare statistical against machine-learning approaches.

---

## 2. Data

### 2.1 Source and schema

A single published file, `HHS_Unaccompanied_Alien_Children_Program.csv`, covering
**12 January 2023 to 21 December 2025**.

| Column | Meaning | Type |
|---|---|---|
| Date | Reporting date | — |
| Children apprehended and placed in CBP custody | Daily intake volume | flow |
| Children in CBP custody | Active CBP care load | stock |
| Children transferred out of CBP custody | Flow into the HHS system | flow |
| Children in HHS Care | Active HHS care load | **stock — primary target** |
| Children discharged from HHS Care | Successful sponsor placements | **flow — secondary target** |

720 rows carry data; 450 trailing rows in the file are empty and are dropped.

### 2.2 The publication calendar

Coverage is **67.0%** of calendar days. The gaps are not random — they follow the
federal working week. Publication rates by weekday across the full record:

| Mon | Tue | Wed | Thu | Fri | Sat | Sun |
|---|---|---|---|---|---|---|
| 95% | 97% | 96% | 96% | 1% | 0% | 84% |

Fridays and Saturdays are effectively never reported (Fig 11). Any analysis that
treats the series as a naturally daily process without accounting for this will
manufacture a weekly cycle out of a reporting artefact.

### 2.3 Are published flows daily rates or gap totals?

This question determines how gaps should be filled, and it has an empirical
answer. If a Sunday figure were a cumulative catch-up covering Friday, Saturday
and Sunday, it would be roughly three times a mid-week figure. It is not:

| Days since previous report | Mean transfers | Mean discharges | n |
|---|---|---|---|
| 1 day | 9.63 | 13.02 | 136 |
| 3 days | 9.38 | 7.47 | 32 |

The three-day-gap figure is *no larger* — in fact discharges are lower, matching
a genuine weekend slowdown. **The published flow is a single-day count.**
Consequently flows are interpolated as rates across gaps, not divided across
them. An earlier version of this pipeline spread flows across the gap and
produced a spurious three-fold weekly cycle that every model dutifully learned;
correcting it changed the discharge champion's MAE from 3.97 to 4.33 — a
seemingly worse number that is in fact an honest one, because the earlier figure
was partly scored against the artefact the same procedure had created.

### 2.4 The stock identity does not close

For a closed system we would expect

    care load[t] − care load[t−1] = transfers[t] − discharges[t]

Over the full record the correlation between the two sides is only 0.33. Within
the current regime it improves to **0.83**, but a systematic residual remains:
mean **+2.7 children per day** (SD 4.7). The head-count rises by more than the
published flows explain.

Plausible causes include exits recorded outside the discharge column (age-outs
at 18, transfers to other custody, ORR-side reclassification) and reporting lag
between the CBP and HHS columns. The practical implication is firm: **care load
must be modelled directly as a level, not reconstructed from flows.** The
residual is retained in the prepared data as `stock_identity_residual` so it can
be monitored rather than silently absorbed.

---

## 3. Exploratory analysis

### 3.1 A programme in three regimes

![Fig 1](../outputs/figures/fig01_history_breaks.png)

Binary segmentation on the care-load level, with a 10% minimum
sum-of-squares-reduction gate and a 60-day minimum segment, identifies three
breaks: **30 March 2024**, **12 January 2025** and **13 March 2025**. The last
two bracket a collapse, not a fluctuation.

| Era | n | Mean care load | Range | Transfers/day | Discharges/day | Apprehended/day | Implied LOS |
|---|---|---|---|---|---|---|---|
| 2023 | 230 | 8,646 | 5,679–11,516 | 157.1 | 288.0 | 117.6 | 30 days |
| 2024 | 251 | 7,043 | 5,664–10,870 | 209.4 | 205.9 | 148.1 | 34 days |
| Jan–Mar 2025 (transition) | 60 | 3,396 | 2,109–6,405 | 37.6 | 79.8 | 29.6 | 43 days |
| **Current regime (27 Mar 2025 →)** | **179** | **2,257** | **1,972–2,528** | **9.6** | **11.9** | **7.5** | **190 days** |

Mean care load fell by 68% between 2024 and the current regime. Daily transfers
fell by 95%. Apprehensions fell by 95%.

**The length-of-stay finding is the most consequential in this table.** Care load
divided by the mean discharge rate implies a typical stay of about 30 days in
2023 and about **190 days now** — a six-fold increase. The population in care is
no longer a fast-moving queue replenished by high intake; it is a slow-moving
resident cohort. That changes what "capacity planning" means: the binding
constraint has shifted from surge-bed availability toward sustained
accommodation, schooling, medical continuity and case management for children
who stay for months.

### 3.2 The current operating regime

![Fig 3](../outputs/figures/fig03_regime.png)

Within the regime the care load is not flat. It runs from 2,159 to 2,484 — a
**+15.1% rise over 270 days** — with a mid-year dip to 1,972 in early September.
Volatility is low in relative terms (CV 0.071; mean absolute daily change 10.1
children) but the level drifts persistently, which is exactly the regime where
naïve persistence loses to a trend-aware model.

Discharges behave completely differently: mean 11.9/day, SD 6.2, **CV 0.52**, and
a mean absolute day-to-day change of 5.5 — nearly half the level itself.

### 3.3 Decomposition and stationarity

![Fig 4](../outputs/figures/fig04_decomposition.png)

STL decomposition (period 7, robust) on the current regime:

| Series | Trend strength | Weekly seasonal strength | ADF p (level) | ADF p (differenced) |
|---|---|---|---|---|
| Children in HHS care | **0.999** | 0.161 | 0.163 | 0.288 |
| Discharges | 0.612 | **0.423** | 0.069 | **0.000** |

Care load is overwhelmingly trend-driven with almost no weekly structure, and is
non-stationary in level. Notably it does not become clearly stationary after one
difference either (ADF p = 0.288), and the differenced series retains
autocorrelation of 0.59 at lag 1 — the series exhibits persistent local drift
rather than mean reversion. This is what makes the drift and ARIMA families
competitive and the moving-average baseline actively harmful.

Discharges are the mirror image: weak trend, **strong weekly seasonality**, and
stationary after one difference.

### 3.4 The weekly rhythm of placements

Mean discharges by weekday in the current regime (reported days only):

| Thu | Wed | Tue | Mon | Sun |
|---|---|---|---|---|
| 14.8 | 13.9 | 12.2 | 11.1 | 7.4 |

Thursday runs **twice** Sunday. Transfers show no comparable pattern (8.9–10.9
across all days). This asymmetry is a signature of *administrative* rather than
*demand* driving: sponsor placements are completed when caseworkers, courts and
sponsor verification staff are at full strength. It is also directly actionable —
weekend placement capacity is the cheapest available lever on length of stay.

### 3.5 Autocorrelation

| Series | lag 1 | lag 2 | lag 3 | lag 7 | lag 14 |
|---|---|---|---|---|---|
| Care load | 0.995 | 0.988 | 0.980 | 0.939 | 0.828 |
| Care load, differenced | 0.592 | 0.537 | 0.494 | 0.508 | 0.424 |
| Discharges | 0.662 | 0.414 | 0.285 | **0.520** | 0.471 |
| Discharges, differenced | −0.135 | −0.180 | −0.133 | **0.259** | 0.269 |

Care load is a near-random walk with strong momentum in its increments.
Discharges show a clear lag-7 echo that survives differencing — confirming the
weekday effect is real signal, not noise.

---

## 4. Methodology

### 4.1 Time-series preparation

1. Parse long-form dates and thousands separators; sort chronologically;
   de-duplicate.
2. Reindex onto a gap-free daily calendar (1,075 days) and record an explicit
   `is_reported` boolean for each day.
3. Interpolate head-counts in time (a child in care on Thursday and on Sunday
   was in care on Friday).
4. Interpolate flows as daily rates, per the evidence in §2.3.
5. Derive `net_pressure = transfers − discharges`, `hhs_delta`,
   `stock_identity_residual`, `implied_los_days`, `discharge_rate`,
   `intake_rate`.
6. Detect structural breaks; restrict training data to the final regime plus a
   14-day transition buffer.

**Nothing is ever scored against an interpolated value.** Every error metric in
this paper is computed only on days HHS genuinely published. This is the
"masking" half of the interpolate-or-mask choice, applied where it matters —
interpolation for model *input*, masking for model *assessment*.

### 4.2 Feature engineering

Features are indexed by forecast origin `t` and contain only information
observable at `t`. Calendar attributes of the target day `t+h` are added
separately, since they are known arbitrarily far ahead.

- **Lags:** t, t−1, t−2, t−3, t−6, t−13
- **Rolling statistics:** mean and standard deviation over 7, 14, 28 days
- **Differences:** first difference, seasonal (7-day) difference, 7-day trend
  slope, 28-day z-score
- **Flow signals:** transfers, discharges, net pressure, CBP stock, CBP
  apprehensions — each at lag 0 and as 7- and 14-day rolling means
- **Ratios:** 7-day mean discharge rate, implied length of stay
- **Calendar:** day of week, month, day of month, ISO week, weekend flag,
  month-start/end flags, US federal holiday flag, days to nearest holiday, and
  two pairs of weekly Fourier terms

### 4.3 Train–test strategy

Strict time-based splitting; **no random sampling anywhere**. Expanding-window
walk-forward validation: an initial 75-day training window, forecast origins
every 3 days restricted to genuinely published days, horizons 1–14 evaluated at
each origin. This yields **40 origins**, and 128 scored (origin, horizon) pairs
per model at the four headline horizons of 1, 3, 7 and 14 days.

Each origin refits the model from scratch on data up to that origin only. There
is no leakage of future information into any fitted parameter, feature or
hyperparameter.

### 4.4 Models

**Baselines.** Naïve persistence; seasonal naïve (t−7); 7-day moving average;
drift (14-day linear trend extrapolation).

**Statistical.** ARIMA with order selected by AIC over a six-order grid; SARIMA
with weekly seasonal orders over a 3×3 grid; damped Holt–Winters exponential
smoothing with additive weekly seasonality, falling back to simpler
specifications when estimation fails.

**Machine learning.** Random Forest (200 trees, depth 8) and Gradient Boosting
(250 stages, learning rate 0.05), both trained **direct-per-horizon** — one
regressor per horizon rather than recursive one-step chaining, which avoids
compounding errors through a feedback loop.

One design choice was decisive. In a first pass the tree models predicted the
care-load *level* and performed badly (MAE 87 at 7 days against 22 for ETS).
Trees cannot extrapolate beyond the range of their training targets, and the
care load trends upward out of that range. Reformulating the learning target as
the **change** `y[t+h] − y[t]`, and adding the anchor `y[t]` back at prediction
time, brought Random Forest to MAE 27.0 — competitive with the statistical
family. The model then only has to learn dynamics, not level. Practitioners
applying tree ensembles to trending operational series should treat this as the
default, not an optimisation.

### 4.5 Uncertainty quantification

Prediction intervals are **empirical**: the 10th/90th and 2.5th/97.5th
percentiles of each model's own realised walk-forward errors at each horizon,
added to the point forecast. This gives every model — including baselines with
no analytic variance — bands built from its actual out-of-sample behaviour, and
makes intervals directly comparable across model families. Analytic intervals
from ARIMA/SARIMA are computed and retained alongside for reference.

For the champion care-load model the empirical 80% band widens from −13/+5
children at 1 day to −43/+29 at 7 days and −48/+71 at 14 days.

### 4.6 Evaluation metrics

MAE (absolute accuracy), RMSE (penalises large errors), MAPE (relative error),
sMAPE (symmetric alternative, robust to small denominators), bias (mean signed
error), and error by horizon (short- against medium-term reliability).

---

## 5. Results

### 5.1 Care load — children in HHS care

![Fig 7](../outputs/figures/fig07_model_ranking.png)

Pooled over horizons 1, 3, 7 and 14 days, 128 scored forecasts per model:

| Model | Family | MAE | RMSE | MAPE | sMAPE | Bias | Skill vs naïve |
|---|---|---|---|---|---|---|---|
| **ARIMA** | statistical | **24.65** | 39.64 | 1.12% | 1.12% | −0.73 | **+35.9%** |
| Exponential smoothing (ETS) | statistical | 24.67 | 39.36 | 1.12% | 1.12% | −0.72 | +35.8% |
| Drift (linear trend) | baseline | 25.52 | 40.63 | 1.17% | 1.17% | −1.37 | +33.6% |
| Random Forest | ML | 26.31 | 46.56 | 1.21% | 1.20% | +3.13 | +31.5% |
| SARIMA (weekly) | statistical | 26.71 | 45.23 | 1.22% | 1.23% | −4.47 | +30.5% |
| Gradient Boosting | ML | 30.90 | 52.42 | 1.42% | 1.42% | +1.81 | +19.6% |
| Naïve (persistence) | baseline | 38.43 | 55.44 | 1.74% | 1.73% | +1.04 | — |
| Seasonal naïve (t−7) | baseline | 50.02 | 62.78 | 2.27% | 2.26% | +1.48 | −30.2% |
| Moving average (7d) | baseline | 54.58 | 71.27 | 2.48% | 2.46% | +1.34 | −42.0% |

Error by horizon (MAE):

| Model | 1 day | 3 days | 7 days | 14 days |
|---|---|---|---|---|
| Drift (linear trend) | **5.3** | 11.0 | **25.1** | 49.9 |
| Exponential smoothing (ETS) | 6.0 | **10.7** | 25.3 | 46.5 |
| ARIMA | 5.9 | 13.0 | 25.4 | **45.1** |
| SARIMA (weekly) | 6.0 | 11.8 | 25.6 | 52.4 |
| Random Forest | 5.6 | 11.5 | 27.0 | 50.1 |
| Gradient Boosting | 6.3 | 12.6 | 28.9 | 62.5 |
| Naïve (persistence) | 8.0 | 16.6 | 40.4 | 72.5 |

![Fig 5](../outputs/figures/fig05_horizon_error_careload.png)

Observations:

- The top four models are separated by **2 children of MAE** — statistically
  indistinguishable at this sample size. Model choice is not where the value is.
- **Both seasonal baselines are worse than doing nothing.** Seasonal naïve at
  1 day has MAE 43.2 against naïve's 8.0. There is no exploitable weekly cycle
  in the care load (seasonal strength 0.16), and imposing one is destructive.
  The moving average is worse still, because smoothing a persistently drifting
  series guarantees systematic lag.
- **Trend-awareness, not sophistication, is what pays.** The single largest jump
  in accuracy is naïve → drift (38.4 → 25.5, a two-line model). Everything after
  that is incremental.
- Bias is small and slightly negative for the statistical family, meaning they
  marginally under-project a rising load. SARIMA's −4.5 bias is the largest and
  is a mild argument against it for capacity planning, where under-projection is
  the costlier direction of error.

### 5.2 Placement demand — daily discharges

| Model | Family | MAE | RMSE | sMAPE | Bias | Skill vs naïve |
|---|---|---|---|---|---|---|
| **Exponential smoothing (ETS)** | statistical | **4.33** | 6.01 | 36.8% | +0.05 | **+17.6%** |
| SARIMA (weekly) | statistical | 4.61 | 6.15 | 38.0% | +0.59 | +12.3% |
| Random Forest | ML | 4.62 | 6.39 | 37.8% | +0.57 | +12.0% |
| ARIMA | statistical | 4.74 | 6.03 | 39.1% | −0.27 | +9.8% |
| Seasonal naïve (t−7) | baseline | 4.76 | 6.35 | 39.7% | +0.05 | +9.3% |
| Moving average (7d) | baseline | 4.77 | 6.21 | 39.8% | −0.35 | +9.2% |
| Gradient Boosting | ML | 5.17 | 7.58 | 40.7% | +0.65 | +1.6% |
| Naïve (persistence) | baseline | 5.25 | 6.90 | 44.8% | −0.48 | — |
| Drift (linear trend) | baseline | 5.76 | 7.28 | 54.7% | −1.32 | −9.6% |

![Fig 6](../outputs/figures/fig06_horizon_error_discharges.png)

The picture inverts. Here the **seasonal** models win and the trend models lose —
exactly as the decomposition predicted (seasonal strength 0.42, trend 0.61 but
non-directional). Seasonal naïve beats plain naïve; drift is worse than doing
nothing.

Two cautions on reading these numbers:

- **MAPE is uninformative for this series and should not be quoted.** Daily
  discharges are single-digit counts; a three-child miss on a four-child day is
  75% MAPE and operationally trivial. Reported MAPE ranges from 42% to 54% and
  says almost nothing. Use MAE and sMAPE.
- Absolute skill is genuinely low. The best model reduces error by 18% over
  naïve. The irreducible component is real: with a mean of 11.9 and a mean
  absolute daily change of 5.5, day-level discharge counts are close to
  arithmetically unpredictable. **Forecast discharges as a weekly total, not a
  daily count** — the weekly aggregate is far more stable, and it is the
  quantity staffing decisions actually need.

### 5.3 What the models are using

Random Forest mean impurity reduction, care load:

| Rank | Feature | Importance |
|---|---|---|
| 1 | CBP stock, 7-day mean | 0.093 |
| 2 | CBP stock, 14-day mean | 0.082 |
| 3 | Care load, 7-day trend slope | 0.077 |
| 4 | Net pressure, 7-day mean | 0.075 |
| 5 | Net pressure, 14-day mean | 0.066 |
| 6 | Care load, 28-day z-score | 0.066 |

**Children currently in CBP custody is the single most informative feature for
future HHS care load** — ahead of the care load's own recent trend. This is
mechanically sensible: CBP custody is the upstream reservoir, and children there
today become HHS transfers within days. It is also operationally valuable,
because it means HHS has a *leading* indicator that does not depend on
extrapolating its own history.

For discharges the top features are the series' own z-score and lag, followed by
net pressure and the weekly Fourier terms — the weekday rhythm, confirmed a
third way.

### 5.4 Production forecast, 22 December 2025 – 4 January 2026

![Fig 8](../outputs/figures/fig08_forecast_careload.png)

| Horizon | Date | Central | 80% interval | 95% interval |
|---|---|---|---|---|
| 1 day | Mon 22 Dec | 2,487 | 2,474 – 2,492 | 2,470 – 2,496 |
| 3 days | Wed 24 Dec | 2,493 | 2,470 – 2,510 | 2,458 – 2,517 |
| 7 days | Sun 28 Dec | 2,503 | 2,460 – 2,532 | 2,437 – 2,570 |
| 14 days | Sun 4 Jan | 2,518 | 2,470 – 2,589 | 2,380 – 2,634 |

Care load is projected to continue drifting upward, from 2,484 to about 2,518 —
a 1.4% rise over two weeks, consistent with the regime trend. Against a 3,000-bed
planning assumption the breach probability is **effectively zero at every
horizon**, and the 95% upper bound at 14 days (2,634) remains 12% below capacity.

![Fig 9](../outputs/figures/fig09_forecast_discharges.png)

Placement demand is projected at **11–19 per day**, cycling with the weekday
pattern, for a two-week total of about 210 placements.

### 5.5 Backtest replay

![Fig 10](../outputs/figures/fig10_backtest_replay.png)

Seven-day-ahead ARIMA forecasts tracked against realised care load across the
validation period. The model follows the trend faithfully and its misses are
concentrated at turning points — most visibly the early-September trough, where
it continued projecting decline for several days after the actual series had
bottomed. This is the characteristic failure mode of trend-extrapolating models
and it is the main reason the surge detection rate is 67% rather than higher.

---

## 6. Key performance indicators

Definitions are implemented in `src/evaluate.py`.

| KPI | Definition |
|---|---|
| Forecast Accuracy (%) | 100 − MAPE at a 7-day horizon, floored at zero |
| Surge Lead Time | Median days of advance warning across observed surge onsets, where an onset is the first day the series exceeds its trailing 30-day mean + 2σ, and warning means the model's forecast for that date already exceeded the same threshold |
| Capacity Breach Probability | P(forecast + error > capacity) at each horizon, from the model's own empirical error distribution |
| Forecast Stability Index | 100 × (1 − mean absolute revision between successive forecast vintages for the same target date ÷ mean level) |
| Horizon Degradation | MAE at 14 days ÷ MAE at 1 day — long-horizon reliability, lower is better |

### Care load

| Model | Accuracy % | Surge lead (median days) | Surge detection % | Stability | Horizon degradation |
|---|---|---|---|---|---|
| ARIMA | 98.8 | **7.5** | **66.7** | 98.5 | 7.66 |
| Exponential smoothing (ETS) | 98.9 | **7.5** | **66.7** | 98.5 | 7.78 |
| SARIMA (weekly) | 98.8 | **7.5** | **66.7** | 98.4 | 8.75 |
| Gradient Boosting | 98.7 | 6.5 | 66.7 | 98.5 | 9.85 |
| Random Forest | 98.8 | 2.0 | 50.0 | 98.7 | 8.91 |
| Drift (linear trend) | 98.9 | 2.0 | 50.0 | 98.9 | 9.40 |
| Naïve (persistence) | 98.2 | 0.0 | 0.0 | 98.8 | 9.06 |
| Moving average (7d) | 97.4 | 0.0 | 0.0 | 98.9 | 3.46 |

Six surge onsets were detected in the current regime (8 May, 15 May, 11 Sep,
20 Sep, 13 Nov, 22 Nov 2025). The three statistical models each anticipated four
of the six, a median of **7.5 days in advance** — a full planning week.

Two cautions on reading this table. Accuracy percentages cluster at 97–99% for
every model including the naïve benchmark, because the care load is large and
smooth; a 98.2% figure that loses to a 98.9% figure is not "nearly as good", it
is 56% more error. **Rank models on MAE and use accuracy % only for external
communication.** And the moving average's flattering horizon-degradation score
(3.46) is an artefact of being uniformly bad rather than selectively good — the
ratio only means something between models of comparable absolute accuracy.

### Placement demand

| Model | Accuracy % | Surge detection % | Stability | Horizon degradation |
|---|---|---|---|---|
| Random Forest | 64.9 | 16.7 | 69.3 | 0.90 |
| Exponential smoothing (ETS) | 64.7 | 16.7 | 76.4 | 0.89 |
| SARIMA (weekly) | 62.2 | 0.0 | 84.9 | 1.07 |
| Naïve (persistence) | 57.5 | 0.0 | 52.6 | 0.78 |

**Surge lead time is 0 for every model.** Discharge spikes — six were detected,
reaching 2–3× the prevailing level — arrive with no statistical warning
whatsoever. Horizon degradation below 1.0 confirms the series has no forecastable
trajectory: the 14-day forecast is no worse than the 1-day forecast because
neither carries much information beyond the mean and the weekday effect. Any
early-warning capability for placement demand must come from operational data
this dataset does not contain (pending sponsor applications, case-review
queues, court schedules), not from better modelling of the published series.

---

## 7. Discussion

### 7.1 Statistical versus machine-learning approaches

On this data the statistical family wins narrowly and consistently, and the
reason is sample size, not method quality. The current regime supplies about 180
published observations. ARIMA and exponential smoothing estimate a handful of
parameters; the tree ensembles estimate a decision structure over 60+ features.
Gradient Boosting in particular overfits, and its horizon degradation (9.85, the
worst of the credible models) shows where — it holds up at 1 day and falls apart
at 14.

Random Forest is nonetheless worth keeping in the ensemble for two reasons that
have nothing to do with its accuracy ranking. It is the only model that can
ingest the CBP-side leading indicators, and it is the only one that reports
*which* signals it is using. Its feature importances are how §5.3's finding was
discovered. It should be run as an interpretive companion to the statistical
forecast, not as a competitor to it.

The broader lesson is that the value in this project came from data
understanding — regime detection, the flow-rate question, the delta-target
reformulation, the reporting mask — rather than from algorithm selection. The
gap between the best and fourth-best model is 2 children. The gap between
training on the current regime and training on the full history is thousands.

### 7.2 What the forecasts mean operationally

The programme is currently in a **stable, slowly rising, well-under-capacity**
state. Care load is drifting up about 1% per fortnight from a base of roughly
2,500 against a 3,000-bed planning assumption. Nothing in the 14-day outlook
requires surge action.

The risks are structural rather than imminent:

- **Length of stay, not intake, is the binding problem.** At 190 implied days,
  the care load would remain above 2,000 for months even if transfers stopped
  entirely tomorrow. Resourcing should be sized for long-stay care, not surge
  response.
- **The upward drift is driven by exit failure, not entry pressure.** Transfers
  (9.6/day) and discharges (11.9/day) are nearly balanced, yet the head-count
  rose 15% across the regime. The unexplained +2.7/day identity residual is of
  the same order as the observed growth and warrants a data-quality
  investigation before it is treated as a real inflow.
- **A policy change would invalidate every model here within days.** The early-2025
  break is the proof. Break detection runs as part of the pipeline for exactly
  this reason.

### 7.3 Limitations

1. **Regime length.** 180 published observations support 1–14-day forecasting.
   They do not support monthly or seasonal outlooks, and no such claim is made.
2. **Interval calibration is in-sample.** Empirical bands are quantiles of the
   same backtest errors used to fit them, so their 80%/95% coverage is true by
   construction and not an independent validation. A genuine calibration test
   needs a held-out period the pipeline has never seen.
3. **No exogenous drivers.** Border encounters, policy announcements, court
   backlogs, sponsor-application volumes and shelter openings are all absent.
   The models extrapolate the programme's own dynamics and nothing else.
4. **Holiday effects are only partially handled.** The ML models carry holiday
   features; ARIMA and ETS do not. The current forecast places its weekly
   discharge peak on Christmas Day, which is certainly wrong — a holiday
   regressor is the obvious next addition.
5. **Capacity thresholds are proxies.** The 3,000-bed figure is a planning
   placeholder, not an official licensed-bed count. Every capacity-derived KPI
   should be recomputed against the programme's real numbers.
6. **The stock identity gap is unexplained.** Until the +2.7/day residual is
   attributed, care-load forecasts and flow-based reasoning will not reconcile.

---

## 8. Recommendations

**Adopt for operational use now.**

1. Run the **ARIMA care-load forecast at 7 and 14 days** as the planning baseline,
   refreshed on each publication day. Report it with its 80% band, never as a
   point estimate. At 1.1% MAPE it is fit for capacity decisions.
2. Run **exponential smoothing for placement demand as a weekly total**, not a
   daily count. Daily discharge forecasting is not reliable enough to staff
   against; the weekly aggregate is.
3. Adopt the four **operational triggers** implemented in the dashboard:
   pre-position surge beds at ≥20% breach probability within 14 days; escalate to
   regional leadership at ≥50%; add placement caseworkers when forecast discharge
   demand exceeds sustained throughput; review the net-pressure trend whenever
   its 7-day mean is positive and rising.

**Instrument and investigate.**

4. **Monitor CBP custody as the primary leading indicator.** It out-ranks the
   care load's own history in the learned models. A rise in CBP stock is the
   earliest warning HHS can get from this dataset.
5. **Reconcile the stock identity.** Commission a data-quality review of the
   +2.7 children/day gap between head-count change and published net flow. Until
   it is explained, the flow columns cannot be used for planning arithmetic.
6. **Publish on Fridays and Saturdays, or state the convention explicitly.** The
   two-day blackout costs roughly 28% of the observations and forces
   interpolation over precisely the interval where the weekend placement
   slowdown occurs.

**Act on the length-of-stay finding.**

7. Treat the six-fold LOS increase as a programme-level priority in its own
   right. It is the largest single change in the data and it is not a forecasting
   problem — it is a throughput problem that forecasting merely makes visible.
8. **Test weekend and holiday placement capacity.** Thursday discharges run twice
   Sunday's. If even part of that gap is administrative rather than substantive,
   extending placement operations across the weekend is the cheapest available
   intervention on length of stay.

**Improve the models.**

9. Add a **holiday regressor** to the statistical models (limitation 4).
10. Hold out a genuine validation period to test **interval calibration**
    independently (limitation 2).
11. Add **exogenous drivers** — border encounters, sponsor-application volumes,
    shelter-capacity changes — which is the only route to materially better
    accuracy and to any real early warning on placement demand.
12. Schedule **automatic break re-detection** on each data refresh, with an alert
    when a new break is found. This is the pipeline's own tripwire against
    silently forecasting from a dead regime.

---

## 9. Conclusion

The UAC daily publication supports genuine operational forecasting. Two-week
care-load projections are accurate to about 1.1% and give roughly a week of
advance warning on surge onsets — enough lead time to matter for shelter,
medical and caseworker planning. Placement demand at daily resolution is close to
the limit of what the published data can predict, and should be planned weekly.

The analytical work that mattered most was not model selection. It was
recognising that the programme changed regime in early 2025, that the published
flows are daily rates rather than gap totals, that tree models must predict
change rather than level on a trending series, and that accuracy must be scored
only on days that were genuinely published. Each of those decisions moved results
by more than the entire spread between the nine models tested.

The most important finding is not a forecast at all. Implied length of stay has
risen roughly six-fold, from about 30 days to about 190. The care load is now
sustained by children who cannot leave rather than by children who keep arriving.
Forecasting tells the programme what next fortnight looks like; that number tells
it what to fix.

---

## Appendix A — Reproduction

```bash
pip install -r requirements.txt
python -m src.run_pipeline     # ~12 min: 9 models × 2 targets × 14 horizons × 40 origins
python -m src.make_figures
streamlit run app.py
```

All results are deterministic (`random_state = 42`). Artifacts are written to
`outputs/`; `outputs/run_summary.json` records run metadata, diagnostics and
champion selection.

## Appendix B — Artifact index

| File | Contents |
|---|---|
| `outputs/data/daily_series.csv` | Prepared gap-free daily series with `is_reported` mask |
| `outputs/data/regime_series.csv` | Current-regime modelling frame |
| `outputs/data/decomposition_*.csv` | STL components, full history and regime |
| `outputs/metrics/walk_forward_results.csv` | Every (model, origin, horizon) forecast and actual |
| `outputs/metrics/horizon_metrics.csv` | MAE/RMSE/MAPE/sMAPE/bias by model and horizon |
| `outputs/metrics/overall_metrics.csv` | Pooled metrics at horizons 1/3/7/14 |
| `outputs/metrics/residual_quantiles.csv` | Empirical error quantiles used for prediction bands |
| `outputs/metrics/kpis.csv` | Five-KPI scorecard by model and target |
| `outputs/metrics/surge_events.csv` | Detected surge onsets |
| `outputs/metrics/capacity_breach.csv` | Breach probability by horizon |
| `outputs/metrics/feature_importance.csv` | Top-20 features per ML model and target |
| `outputs/forecasts/future_forecasts.csv` | 14-day forecasts, all models, with 80%/95% bands |
| `outputs/figures/*.png` | Figures 1–11 |
