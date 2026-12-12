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
    "train_type", "train_number", "eva", "station_name",
    DELAY_COLUMN, CANCEL_COLUMN,
    *PLANNED_TIME_COLUMNS,
]

# Months whose planned days the stops-per-day check covers (September is the test month).
DAY_CHECK_MONTHS = ["2026-04", "2026-05", "2026-06", "2026-07", "2026-08"]

ALPHA = 0.05  # accepted chance that ML "wins" by pure luck
