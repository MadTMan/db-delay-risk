"""Monthly count tables per lookup level: the building blocks for rates that add across months.

Each table holds, per group, four counts:
- base_stops and cancelled (from the shared base, for P(cancelled));
- judged_stops and late_stops (from the late table, for P(late)).
Counts add across months, so later steps never reload a full month.
"""

from pathlib import Path

import pandas as pd

from dbdelay.analysis import late_stops, prepare_stops
from dbdelay.config import (
    LINE_LEVEL, LINE_LEVEL_NAME, LOOKUP_LEVELS, STOP_COLUMNS, UNKNOWN_LINE,
)
from dbdelay.data import load_month

COUNT_COLUMNS = ["base_stops", "cancelled", "judged_stops", "late_stops"]
REQUIRED_KEYS = LOOKUP_LEVELS["service_station"]  # line_number may be missing


def add_daytype(stops: pd.DataFrame) -> pd.DataFrame:
    """Add daytype: "weekend" for a planned departure on Saturday or Sunday, else "weekday"."""
    is_weekend = stops["departure_planned_time"].dt.dayofweek >= 5
    typed = stops.copy()
    typed["daytype"] = is_weekend.map({True: "weekend", False: "weekday"})
    return typed


def check_no_missing_keys(stops: pd.DataFrame) -> None:
    """Print missing values per lookup key, and stop if any (groupby would drop them silently)."""
    for column in REQUIRED_KEYS:
        missing = int(stops[column].isna().sum())
        print(f"Missing {column}: {missing:,}")
        assert missing == 0, f"{missing:,} stops have no {column}; groupby would drop them"


def label_unknown_lines(stops: pd.DataFrame) -> pd.DataFrame:
    """Print how many stops have no line_number, and label them "unknown" (never dropped)."""
    missing = stops["line_number"].isna()
    print(f"No line_number, labelled {UNKNOWN_LINE!r}: {int(missing.sum()):,}")
    labelled = stops.copy()
    labelled["line_number"] = labelled["line_number"].fillna(UNKNOWN_LINE)
    return labelled


def group_counts(base: pd.DataFrame, judged: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """The four counts per group. keys=[] gives one row: the overall totals.

    Groups come from the base; a group whose stops were all cancelled keeps
    judged_stops = 0 instead of disappearing.
    """
    if not keys:
        return pd.DataFrame([{
            "base_stops": len(base),
            "cancelled": int(base["is_cancelled"].sum()),
            "judged_stops": len(judged),
            "late_stops": int(judged["is_late"].sum()),
        }])
    from_base = base.groupby(keys).agg(
        base_stops=("is_cancelled", "size"), cancelled=("is_cancelled", "sum"))
    from_judged = judged.groupby(keys).agg(
        judged_stops=("is_late", "size"), late_stops=("is_late", "sum"))
    counts = from_base.join(from_judged, how="left").fillna(0).astype("int64")
    return counts.reset_index()


def all_level_counts(base: pd.DataFrame, judged: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Count tables for every lookup level plus the line level (task 3e)."""
    levels = {**LOOKUP_LEVELS, LINE_LEVEL_NAME: LINE_LEVEL}
    return {name: group_counts(base, judged, keys) for name, keys in levels.items()}


def clean_month(month_rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The cleaning steps after loading: the shared base and the judged (late-metric) stops.

    Every user of a month's stops (counts, scoring) goes through here, so cleaning is identical.
    """
    base = prepare_stops(month_rows)
    check_no_missing_keys(base)
    base = add_daytype(label_unknown_lines(base))
    judged = late_stops(base)
    return base, judged


def counts_from_rows(month_rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Clean one month's rows and count them at every level (the steps after loading)."""
    return all_level_counts(*clean_month(month_rows))


def month_counts(month: str) -> dict[str, pd.DataFrame]:
    """Load one month and return only its small count tables.

    The full month lives inside this function only, so it is freed on return.
    """
    return counts_from_rows(load_month(month, columns=STOP_COLUMNS))


def level_totals(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Column sums of every level's table; each row should equal the overall totals."""
    return pd.DataFrame({name: table[COUNT_COLUMNS].sum() for name, table in tables.items()}).T


def check_levels_add_up(tables: dict[str, pd.DataFrame]) -> None:
    """Stop if any level's counts do not sum to the overall totals."""
    totals = level_totals(tables)
    overall = totals.loc["overall"]
    mismatched = totals[(totals != overall).any(axis=1)]
    assert mismatched.empty, f"Levels that do not add up:\n{mismatched}"


def counts_path(folder: Path, month: str, level: str) -> Path:
    """File for one month and level, e.g. counts/2026-07/type_station.parquet."""
    return folder / month / f"{level}.parquet"


def save_counts(tables: dict[str, pd.DataFrame], month: str, folder: Path) -> None:
    """Save each level's table of one month as Parquet under folder/month/."""
    for level, table in tables.items():
        path = counts_path(folder, month, level)
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(path, index=False)


def load_counts(months: list[str], level: str, folder: Path) -> list[pd.DataFrame]:
    """Read one level's saved tables for several months."""
    return [pd.read_parquet(counts_path(folder, month, level)) for month in months]


def add_counts(tables: list[pd.DataFrame], keys: list[str]) -> pd.DataFrame:
    """Add count tables of several months group by group (counts add; rates do not)."""
    stacked = pd.concat(tables, ignore_index=True)
    if not keys:
        return stacked[COUNT_COLUMNS].sum().to_frame().T
    return stacked.groupby(keys, as_index=False)[COUNT_COLUMNS].sum()


def add_rates(counts: pd.DataFrame) -> pd.DataFrame:
    """Add cancel_rate (cancelled / base_stops) and late_rate (late_stops / judged_stops)."""
    rated = counts.copy()
    rated["cancel_rate"] = rated["cancelled"] / rated["base_stops"]
    rated["late_rate"] = rated["late_stops"] / rated["judged_stops"]
    return rated
