"""Coverage check: how many rows each planned day has, read from planned-time columns only."""

import pandas as pd

from dbdelay.config import PLANNED_TIME_COLUMNS
from dbdelay.data import month_path
from dbdelay.evaluation import planned_day


def planned_day_counts(month: str) -> pd.DataFrame:
    """For one file: rows, and rows with a planned departure, per planned day.

    Reads only the planned-time columns. Rows with no planned time get the day NaT.
    """
    planned = pd.read_parquet(month_path(month), columns=PLANNED_TIME_COLUMNS)
    flags = pd.DataFrame({
        "day": planned_day(planned),
        "has_departure": planned["departure_planned_time"].notna(),
    })
    return flags.groupby("day", dropna=False).agg(
        rows=("has_departure", "size"),
        with_departure=("has_departure", "sum"),
    )


def rows_per_planned_day(file_months: list[str]) -> pd.DataFrame:
    """Add up the per-day counts of several files (a day's rows can sit in two files)."""
    per_file = [planned_day_counts(month) for month in file_months]
    return pd.concat(per_file).groupby(level=0, dropna=False).sum()


def calendar_table(counts: pd.DataFrame, first_month: str, last_month: str) -> pd.DataFrame:
    """Every calendar day from first_month to last_month, with 0 where a day has no rows.

    No day is dropped: an empty day shows up as a row of zeros.
    """
    days = pd.date_range(
        pd.Period(first_month, freq="M").start_time,
        pd.Period(last_month, freq="M").end_time.normalize(),
        freq="D",
    )
    table = counts.reindex(days, fill_value=0).astype("int64")
    table.index.name = "planned_day"
    table.insert(0, "weekday", table.index.day_name())
    return table
