"""Cleaning stops and summarising late rates by group."""

import pandas as pd

from dbdelay.config import (
    CANCEL_COLUMN, DELAY_COLUMN, DROPPED_TRAIN_TYPES, LATE_THRESHOLD_MIN,
    STOP_COLUMNS, TIMETABLE_KEY,
)


def drop_rows(stops: pd.DataFrame, remove: pd.Series, reason: str) -> pd.DataFrame:
    """Remove the flagged rows, and print how many went and how many are left."""
    kept = stops[~remove]
    print(f"Removed, {reason}: {int(remove.sum()):,}  ->  left: {len(kept):,}")
    return kept


def prepare_stops(month_rows: pd.DataFrame) -> pd.DataFrame:
    """Build the shared base for P(late) and P(cancelled): one row per planned departure.

    Follows the rules note, sections 9 and 10. The order matters:
    1. rows with no planned departure go first, because the duplicate check
       would treat their empty times as equal;
    2. buses go before the duplicate check, so a bus can never be the copy that
       is kept while a train with the same key is dropped;
    3. extra copies of the same stop (same station, train number and planned
       departure): the first is kept.
    Adds is_cancelled (the departure flag only). Cancelled stops stay here,
    because they are the events P(cancelled) counts.
    """
    stops = month_rows[STOP_COLUMNS]
    print(f"Rows in the month: {len(stops):,}")
    stops = drop_rows(stops, stops["departure_planned_time"].isna(), "no planned departure")
    stops = drop_rows(stops, stops["train_type"].isin(DROPPED_TRAIN_TYPES),
                      f"train type {', '.join(DROPPED_TRAIN_TYPES)}")
    stops = drop_rows(stops, stops.duplicated(subset=TIMETABLE_KEY, keep="first"),
                      "extra copy of the same stop")

    base = stops.copy()
    base["is_cancelled"] = base[CANCEL_COLUMN]
    print(f"Base for both metrics: {len(base):,} stops, "
          f"of which cancelled: {int(base['is_cancelled'].sum()):,}")
    return base


def late_stops(base: pd.DataFrame) -> pd.DataFrame:
    """Stops whose lateness can be judged (the train ran, a delay was recorded), with is_late."""
    running = drop_rows(base, base["is_cancelled"], "cancelled (leaves the late metric only)")
    judged = drop_rows(running, running[DELAY_COLUMN].isna(), "no delay recorded").copy()
    judged["is_late"] = judged[DELAY_COLUMN] >= LATE_THRESHOLD_MIN
    return judged


def late_summary(stops: pd.DataFrame, by: str, min_stops: int) -> pd.DataFrame:
    """Count stops and late stops per group, with the late rate."""
    summary = stops.groupby(by, observed=True).agg(
        stops=("is_late", "size"),
        late_stops=("is_late", "sum"),
    )
    summary["late_rate"] = summary["late_stops"] / summary["stops"]
    enough = summary["stops"] >= min_stops
    return summary[enough].sort_values("late_rate", ascending=False)


def station_names(stops: pd.DataFrame) -> pd.Series:
    """Map each station number (eva) to one readable station name."""
    return stops.drop_duplicates(subset="eva").set_index("eva")["station_name"]


def add_type_late_rate(stops: pd.DataFrame) -> pd.DataFrame:
    """Add each stop's train-type late rate, measured across all stations."""
    type_rate = stops.groupby("train_type", observed=True)["is_late"].mean()
    typed = stops.copy()
    typed["type_late_rate"] = typed["train_type"].map(type_rate).astype("float64")
    return typed


def station_vs_expected(stops: pd.DataFrame, min_stops: int) -> pd.DataFrame:
    """Per station: actual late rate vs the rate its train mix would predict."""
    stations = stops.groupby("eva", observed=True).agg(
        stops=("is_late", "size"),
        late_rate=("is_late", "mean"),
        expected_rate=("type_late_rate", "mean"),
    )
    stations["excess"] = stations["late_rate"] - stations["expected_rate"]
    return stations[stations["stops"] >= min_stops]
