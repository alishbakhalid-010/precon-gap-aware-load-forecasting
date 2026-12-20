"""All settings for the study in one place."""
import os

# ---------- data ----------
# Folder with the PRECON house files (House1.csv ... House42.csv).
# Override for testing: PRECON_DIR=data/test_precon python run_all.py
DATA_DIR = os.environ.get("PRECON_DIR", "data/precon")
TOTAL_COL = "Usage_kW"          # whole-house load column in PRECON
RESAMPLE = "15min"              # analysis resolution
SLOT_H = 0.25                   # hours per slot
MIN_COVERAGE = 0.8              # a 15-min slot needs >= 80% of its minutes, else missing
MAX_GAP_FILL = 2                # interpolate gaps of up to 2 slots (30 min) only

# PRECON has a row for every minute; outages are not blank rows. During an
# outage every channel freezes at one exact, near-zero value (e.g. 0.0074 kW
# unchanged for an hour). A minute is treated as missing if the whole-house
# reading is frozen for at least FROZEN_MIN_MINUTES below FROZEN_MAX_KW.
FROZEN_MIN_MINUTES = 10
FROZEN_MAX_KW = 0.1

# ---------- forecasting ----------
HORIZON = 4                     # 4 slots = 1 hour ahead
DAY = 96                        # slots per day
LAGS = [0, 1, 2, 3, 4, 8]       # recent lags for the linear model
TRAIN_FRACTION = 0.7            # chronological split: first 70% train, last 30% test

# ---------- controlled gap injection ----------
GAP_FRACTIONS = [0.02, 0.05, 0.10, 0.20]   # share of slots removed
GAP_LEN_SLOTS = (4, 24)                    # each gap 1 to 6 hours, like load-shedding
INJECTION_REPEATS = 5                      # random repeats per fraction
MIN_CLEAN_DAYS = 28                        # need a 4-week continuous stretch

# ---------- demand response ----------
# Time-of-use tariff, PKR/kWh. PLACEHOLDERS: replace with the current
# LESCO peak hours and rates from an official tariff notice before
# reporting any PKR figure. The kWh and kW results do not depend on these.
PEAK_HOURS = range(18, 22)      # 18:00 to 21:59
PEAK_RATE = 60.0
OFF_PEAK_RATE = 50.0

# Flexible appliance columns in PRECON: column -> (label, earliest hour, latest hour)
# The appliance's measured daily profile may be moved as a block, but only
# inside this window, which is when a household would accept running it.
FLEXIBLE = {
    "WP_kW": ("water pump", 6, 23),
    "Iron_kW": ("iron", 7, 22),
    "Laundary_kW": ("laundry", 8, 21),
}
ACTIVE_KW = 0.1                 # appliance counts as running above standby + 100 W
MIN_DAILY_KWH = 0.05            # ignore an appliance on days it barely ran
MAX_FLEX_DAILY_KWH = 5.0        # a column averaging more than this is a whole circuit
                                # with other loads on it, not one appliance: excluded
