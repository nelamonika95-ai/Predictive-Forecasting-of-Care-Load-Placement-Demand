# Executive Summary

## Predictive Forecasting of Care Load & Placement Demand
### Unaccompanied Alien Children Program · U.S. Department of Health and Human Services

**Prepared:** 1 August 2026 · **Data through:** 21 December 2025 · **Full analysis:** `reports/research_paper.md`

---

## The question we were asked

Can the UAC Program's daily publication tell leadership what is about to happen,
not just what already has? Specifically: how many children will be in HHS care
over the coming fortnight, how many sponsor placements will be needed, and how
much warning can we expect before capacity comes under stress?

**The answer is yes for care load, partly for placement demand, and the exercise
surfaced a structural finding that matters more than either forecast.**

---

## What we built

Nine forecasting models — from simple benchmarks to statistical time-series
methods to machine learning — tested against 40 separate historical "what would
we have said on this date" checkpoints, at horizons from 1 to 14 days. All of it
is delivered as a live Streamlit dashboard with adjustable horizon, model
selection, scenario comparison and capacity assumptions.

---

## Four findings for leadership

### 1. Two-week care-load forecasts are accurate enough to plan on

The best model is wrong by an average of **25 children out of ~2,500 — about 1%**.
It cuts forecast error **36% below** simply assuming tomorrow looks like today.

| Horizon | Typical error | As % of care load |
|---|---|---|
| 1 day | 6 children | 0.2% |
| 7 days | 25 children | 1.0% |
| 14 days | 45 children | 1.8% |

**Current outlook (22 Dec 2025 – 4 Jan 2026):** care load drifting up from 2,484
to roughly **2,518**, a 1.4% rise. Against a 3,000-bed planning assumption the
probability of exceeding capacity is **effectively zero at every horizon**, with
the 95% worst case (2,634) still 12% below capacity. **No surge action is
indicated in the next fortnight.**

### 2. We get about a week of warning before a surge

Across the six care-load surges in the current period, the forecasting models
flagged four of them a **median of 7.5 days in advance** — a full planning week
to move beds, staff and medical cover.

That is the good news. The counterpart is that **placement-demand spikes arrive
with no warning at all** (0 days lead, every model). Discharge surges cannot be
anticipated from the published data. Any early warning on placement workload must
come from operational systems this dataset does not include — pending sponsor
applications, case-review queues, court calendars.

### 3. Children in CBP custody is our best leading indicator

When the machine-learning models were asked what actually predicts future HHS
care load, the top answer was not the care load's own recent history. It was
**the number of children currently in CBP custody**.

This is mechanically obvious in hindsight and operationally valuable: CBP custody
is the upstream reservoir, and it gives HHS an advance signal that does not depend
on extrapolating its own trend. **Recommendation: monitor CBP custody levels as a
formal leading indicator in the programme's operational dashboard.**

### 4. ⚠️ The finding that matters most is not a forecast

**Implied length of stay has risen roughly six-fold — from about 30 days in 2023
to about 190 days today.**

| | 2023 | 2024 | Current (Mar 2025 →) |
|---|---|---|---|
| Mean children in care | 8,646 | 7,043 | **2,257** |
| Transfers in per day | 157 | 209 | **10** |
| Discharges per day | 288 | 206 | **12** |
| **Implied length of stay** | **30 days** | **34 days** | **≈190 days** |

The population in care fell by two-thirds — but it is no longer a fast-moving
queue. It is a slow-moving resident cohort. Even if transfers stopped entirely
tomorrow, care load would remain above 2,000 for months.

Two direct consequences:

- **Resourcing should be sized for long-stay care, not surge response.** The
  binding constraint has shifted from surge-bed availability toward sustained
  accommodation, schooling, medical continuity and long-horizon case management.
- **Care load is rising because exits are slow, not because arrivals are high.**
  Transfers (10/day) and discharges (12/day) are nearly balanced, yet the
  head-count rose **15% over the last nine months**.

---

## One operational lever available immediately

Sponsor placements follow the federal working week, not need:

| Thursday | Wednesday | Tuesday | Monday | Sunday |
|---|---|---|---|---|
| 14.8/day | 13.9/day | 12.2/day | 11.1/day | **7.4/day** |

**Thursday runs twice Sunday.** Transfers *into* care show no such pattern — they
arrive evenly all week. The gap is administrative, not substantive: placements
complete when caseworkers, sponsor-verification staff and courts are at full
strength.

If even part of that gap can be closed, **extending placement operations across
weekends and holidays is the cheapest available intervention on length of stay** —
no new beds, no new facilities.

---

## Recommended actions

| # | Action | Owner | Timeframe |
|---|---|---|---|
| 1 | Adopt the 7- and 14-day care-load forecast as the standing capacity-planning baseline, refreshed each publication day. Always report the range, never a single number. | Operations planning | Immediate |
| 2 | Forecast placement demand **weekly, not daily**. Daily discharge counts are too volatile to staff against; the weekly total is reliable. | Placement operations | Immediate |
| 3 | Activate the four escalation triggers built into the dashboard (surge-bed pre-positioning at 20% breach risk; leadership escalation at 50%; caseworker surge on placement demand; net-pressure review). | Operations planning | Immediate |
| 4 | Add **children in CBP custody** to the leading-indicator set. | Operations planning | 30 days |
| 5 | **Pilot weekend/holiday placement capacity** and measure the effect on length of stay. | Placement operations | 90 days |
| 6 | Commission a data-quality review of the **unexplained +2.7 children/day** gap between head-count change and published net flow. Until it is explained, the flow columns cannot be used for planning arithmetic. | Data governance | 60 days |
| 7 | Publish on **Fridays and Saturdays**, or document the reporting convention explicitly. The two-day blackout removes 28% of observations, precisely over the weekend placement slowdown. | Data governance | 90 days |
| 8 | Treat the **length-of-stay increase** as a programme priority in its own right. It is a throughput problem that forecasting makes visible, not a forecasting problem. | Programme leadership | Ongoing |

---

## What these forecasts do not do

Stated plainly, because capacity decisions will be made from them:

- **They assume no policy change.** The early-2025 shift cut care load by
  two-thirds in ten weeks. No model trained on the current period would have seen
  it coming, and none would survive a repeat. Automatic regime-break detection
  runs on every data refresh as a tripwire — but it detects a break *after* it
  starts, it does not predict one.
- **They are two-week instruments.** The current operating period supplies about
  180 published observations. That supports 1–14-day forecasting. It does not
  support monthly or seasonal outlooks, and none are offered here.
- **They use only the published series.** Border encounters, sponsor-application
  volumes, court backlogs and shelter openings are not in the data and not in the
  models. Adding them is the single largest available accuracy improvement — and
  the only realistic route to early warning on placement demand.
- **Capacity thresholds are placeholders.** The 3,000-bed figure is a planning
  proxy, not a licensed-bed count. Every capacity-derived risk figure should be
  recomputed against the programme's actual numbers before it informs a decision.

---

## Bottom line

The programme can forecast its care load two weeks ahead to within about 1%, and
can expect roughly a week of warning before a surge. Today's outlook is stable
and comfortably within capacity.

The urgent issue is not the next fortnight. It is that children are now staying
in HHS care roughly six times longer than in 2023, that the care load is growing
because exits are slow rather than because arrivals are high, and that placements
run at half rate on Sundays. Forecasting tells the programme what next fortnight
looks like. Those three numbers tell it what to fix.
