"""Project-wide settings: folders, months and the definition of a late stop."""

from pathlib import Path

# Folders, built from this file's location so they work from any working directory.
PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data"
REPORTS_DIR = PROJECT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

MONTHS = ["2026-04", "2026-05", "2026-06", "2026-07", "2026-08", "2026-09"]  # files in data/

DELAY_COLUMN = "delay_in_min"
LATE_THRESHOLD_MIN = 6  # a stop is "late" at this many minutes or more
PLANNED_TIME_COLUMNS = ["departure_planned_time", "arrival_planned_time"]

# Cleaning rules (docs/rules_note.md, sections 9 and 10).
CANCEL_COLUMN = "departure_is_canceled"  # cancelled = the departure flag only
DROPPED_TRAIN_TYPES = ["Bus"]            # SBH stays
TIMETABLE_KEY = ["eva", "train_number", "departure_planned_time"]  # one planned stop

STOP_COLUMNS = [
    "train_type", "train_number", "line_number", "eva", "station_name",
    DELAY_COLUMN, CANCEL_COLUMN,
    *PLANNED_TIME_COLUMNS,
    "train_line_station_num",  # stop number in the ride: an ML input (task 18), never filtered on
]

# Lookup with fallback (rules note, section 2): level name -> key columns, finest first.
LOOKUP_LEVELS = {
    "service_station_daytype": ["train_type", "train_number", "eva", "daytype"],
    "service_station": ["train_type", "train_number", "eva"],
    "type_station": ["train_type", "eva"],
    "type": ["train_type"],
    "overall": [],
}
# Not a fallback level: an extra count table for task 3e (expected rate from type + line).
LINE_LEVEL_NAME = "type_line_station"
LINE_LEVEL = ["train_type", "line_number", "eva"]
UNKNOWN_LINE = "unknown"         # label for stops with no line_number (kept, never dropped)
MIN_LATE_STOPS = 30              # P(late): fewest history stops a lookup group needs
CANCEL_MIN_STOPS_MENU = [30, 100]  # P(cancelled): August chooses one (rules note, section 2)
COUNTS_DIR = DATA_DIR / "counts" # monthly count tables (data/ is gitignored)

# Months whose planned days the stops-per-day check covers (September is the test month).
DAY_CHECK_MONTHS = ["2026-04", "2026-05", "2026-06", "2026-07", "2026-08"]
COUNT_MONTHS = DAY_CHECK_MONTHS  # monthly lookup counts: every month before the test month

ALPHA = 0.05  # accepted chance that ML "wins" by pure luck

# Scoring on August (rules note, sections 1-3 and 11). September is never scored here.
CHOOSE_MONTH = "2026-08"   # the month that settles the open choices
DEFAULT_WINDOW = "A"       # history window default; "B" must beat it on the daily sign test
LOG_LOSS_CLIP = 1e-4       # log loss only: probabilities kept inside [clip, 1 - clip]
CALIBRATION_BINS = 10      # equal-width bins 0-10%, ..., 90-100% (rules note, section 4)

# Machine learning for P(late) (task 18; rules note sections 4, 5 and 12). Fixed before any
# model is trained; August chooses nothing here. P(cancelled) has no ML (rules note, intro).
ML_DIR = DATA_DIR / "ml"      # one feature table per month (data/ is gitignored)
ML_TRAIN_MONTH = "2026-07"    # training rows: the one month before the scored month
ML_HISTORY_WINDOW = "B"       # rate features from all months before the row's month
VALIDATION_DAYS = 7           # last planned days of the training month: early stopping only
MAX_TRAIN_TYPES = 255         # most categories a HistGradientBoosting feature may have
ML_RATE_LEVELS = [name for name in LOOKUP_LEVELS if name != "overall"] + [LINE_LEVEL_NAME]
ML_ROW_FEATURES = ["train_type", "planned_hour", "planned_weekday", "train_line_station_num"]
ML_FEATURES = (ML_ROW_FEATURES
               + [f"{level}_late_rate" for level in ML_RATE_LEVELS]
               + [f"{level}_stops_per_month" for level in ML_RATE_LEVELS])
ML_MODEL_SETTINGS = {
    "loss": "log_loss", "learning_rate": 0.1, "max_iter": 1000,
    "early_stopping": True, "n_iter_no_change": 20, "random_state": 0,
}  # every other setting is scikit-learn's default
ML_BRIER_BAR = 0.95           # rule 1 of rules note 4: ML Brier <= 0.95 x lookup Brier

# The September test (task 19; rules note sections 1, 4-6 and 12). Scored once.
TEST_MONTH = "2026-09"            # the test month: read for the first time in task 19
ML_TEST_TRAIN_MONTH = "2026-08"   # retraining rows for the test (ML_TRAIN_MONTH records task 18)
ML_TEST_DIR = ML_DIR / "test"     # task 19 tables only, so task 18's files are never overwritten
