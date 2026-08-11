"""Central configuration for the UAC care-load forecasting project."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "HHS_Unaccompanied_Alien_Children_Program.csv"

OUTPUTS = ROOT / "outputs"
FIG_DIR = OUTPUTS / "figures"
METRIC_DIR = OUTPUTS / "metrics"
FORECAST_DIR = OUTPUTS / "forecasts"
DATA_DIR = OUTPUTS / "data"
REPORT_DIR = ROOT / "reports"

for _d in (FIG_DIR, METRIC_DIR, FORECAST_DIR, DATA_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Canonical column names -------------------------------------------------
RAW_TO_TIDY = {
    "Date": "date",
    "Children apprehended and placed in CBP custody*": "cbp_apprehended",
    "Children apprehended and placed in CBP custody": "cbp_apprehended",
    "Children in CBP custody": "cbp_stock",
    "Children transferred out of CBP custody": "transfers_to_hhs",
    "Children in HHS Care": "hhs_stock",
    "Children discharged from HHS Care": "discharges",
}

STOCK_COLS = ["cbp_stock", "hhs_stock"]
FLOW_COLS = ["cbp_apprehended", "transfers_to_hhs", "discharges"]
VALUE_COLS = FLOW_COLS + STOCK_COLS

# --- Forecast targets -------------------------------------------------------
TARGETS = {
    "hhs_stock": "Children in HHS Care (care load)",
    "discharges": "Children discharged from HHS Care (placement demand)",
}

# --- Modelling settings -----------------------------------------------------
# Data is published on a ~5-day-per-week reporting calendar. We model on the
# full daily calendar with interpolated gap-fills but *score only on days that
# were actually reported* (see evaluate.py).
SEASONAL_PERIOD = 7
MAX_HORIZON = 14
HORIZONS_REPORTED = (1, 3, 7, 14)

# Walk-forward validation
WF_INITIAL_TRAIN = 75       # days in the first training window
WF_STEP = 3                 # days between successive forecast origins
WF_MIN_ORIGINS = 6

# Structural-break detection
BREAK_MIN_SEGMENT = 60      # min days either side of a candidate break
REGIME_BUFFER_DAYS = 14     # discard days right after the break (transition)

# Capacity assumptions used by the KPI layer. Overridable in the dashboard.
DEFAULT_CAPACITY = 3000     # licensed-bed proxy for children in HHS care
SURGE_SIGMA = 2.0           # surge = level above trailing mean + k*sigma
SURGE_WINDOW = 30

RANDOM_STATE = 42
