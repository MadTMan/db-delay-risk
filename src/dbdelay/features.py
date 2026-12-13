"""Model inputs for P(late), one table per month (task 18; rules note sections 5 and 12).

Every input is known before the train runs: from the row itself (train type, planned hour
and weekday, stop number in the ride) or from the saved history counts of months BEFORE
the row's month (late rate and stops per history month, per group level). Nothing comes
from the row's own month except its planned timetable.

The lookup prediction for the same rows (P(late), window and minimum as chosen on August)
is added as a column, so both methods are always scored on the same stops. It is not an input.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from dbdelay.config import (
    LINE_LEVEL, LINE_LEVEL_NAME, LOOKUP_LEVELS, MAX_TRAIN_TYPES, MIN_LATE_STOPS,
    ML_HISTORY_WINDOW, ML_RATE_LEVELS,
)
from dbdelay.counts import add_counts, load_counts
from dbdelay.evaluation import planned_day
from dbdelay.lookup import FINEST_KEYS, LEVELS, group_history, ladder, level_rates
from dbdelay.stability import history_months

# Every level's keys (lookup levels and the line level) are a subset of these.
FEATURE_KEYS = [*FINEST_KEYS, "line_number"]
HISTORY_LEVELS = {**LOOKUP_LEVELS, LINE_LEVEL_NAME: LINE_LEVEL}
OUTCOME_COLUMNS = ["is_late", "day", "lookup_prob"]   # kept beside the inputs, never inputs


# ---------- inputs from the row ----------

def train_type_categories(judged: pd.DataFrame) -> pd.CategoricalDtype:
    """The training month's train types, as the category list every month will use."""
    types = sorted(judged["train_type"].unique())
    print(f"Train types in the training month: {len(types)}")
    assert len(types) <= MAX_TRAIN_TYPES, f"{len(types)} train types; the model allows at most "\
                                          f"{MAX_TRAIN_TYPES}"
    return pd.CategoricalDtype(categories=types)


def row_features(judged: pd.DataFrame, train_types: pd.CategoricalDtype) -> pd.DataFrame:
    """Inputs taken from the row: train type, planned hour and weekday, stop number.

    A train type the training month never saw becomes missing (counted and printed).
    """
    planned = judged["departure_planned_time"]
    types = judged["train_type"].astype(train_types)
    print(f"Stops with a train type unseen in training (set to missing): "
          f"{int(types.isna().sum()):,}")
    stop_number = pd.to_numeric(judged["train_line_station_num"]).astype("float32")
    print(f"Stops with no stop number (left missing): {int(stop_number.isna().sum()):,}")
    return pd.DataFrame({
        "train_type": types.array,           # stays categorical (the model needs the dtype)
        "planned_hour": planned.dt.hour.to_numpy(dtype="float32"),
        "planned_weekday": planned.dt.dayofweek.to_numpy(dtype="float32"),
        "train_line_station_num": stop_number.to_numpy(),
    })


# ---------- inputs from the history counts ----------

def feature_groups(judged: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Group id per row and one row per group (group_id = row number), on FEATURE_KEYS.

    History is joined once per group (about a million) instead of once per stop.
    """
    group_id = judged.groupby(FEATURE_KEYS, sort=False).ngroup()
    assert (group_id >= 0).all(), "a row has a missing key and would get no group"
    first_rows = ~group_id.duplicated()
    groups = (judged.loc[first_rows, FEATURE_KEYS].assign(group_id=group_id[first_rows])
              .sort_values("group_id").reset_index(drop=True))
    assert (groups["group_id"].to_numpy() == np.arange(len(groups))).all()
    return group_id.to_numpy(), groups


def earlier_months(months: list[str], target: str, window: str) -> list[str]:
    """The history months for the target, checked to be all BEFORE it (leakage control)."""
    used = history_months(months, target, window)
    assert all(month < target for month in used), f"history {used} is not before {target}"
    print(f"History for {target} (window {window}): {', '.join(used)}")
    return used


def history_by_group(groups: pd.DataFrame, used: list[str],
                     folder: Path) -> dict[str, pd.DataFrame]:
    """Per level: the summed history counts of every group (0 where none), one level at a time."""
    by_level = {}
    for level, keys in HISTORY_LEVELS.items():
        history = add_counts(load_counts(used, level, folder), keys)
        by_level[level] = group_history(groups, history, keys)
    return by_level


def rate_features(counts_by_level: dict[str, pd.DataFrame],
                  history_month_count: int) -> pd.DataFrame:
    """Per group and level: late rate (NaN with no judged history stops) and judged stops
    per history month (so a 3-month and a 4-month history are on the same scale).

    No minimum: the model sees the raw rate and how many stops it rests on.
    """
    columns = {}
    for level in ML_RATE_LEVELS:
        judged_stops = counts_by_level[level]["judged_stops"]
        late = counts_by_level[level]["late_stops"]
        columns[f"{level}_late_rate"] = (late / judged_stops).where(judged_stops > 0)
        columns[f"{level}_stops_per_month"] = judged_stops / history_month_count
    return pd.DataFrame(columns).astype("float32")


def lookup_probability(counts_by_level: dict[str, pd.DataFrame]) -> np.ndarray:
    """Per group: the full lookup ladder for P(late) (task 17's functions, minimum 30)."""
    lookup_counts = {level: counts_by_level[level] for level in LOOKUP_LEVELS}
    prob, _ = ladder(level_rates(lookup_counts, "late", MIN_LATE_STOPS), LEVELS)
    return prob


# ---------- one month ----------

def month_features(judged: pd.DataFrame, months: list[str], target: str, folder: Path,
                   train_types: pd.CategoricalDtype,
                   window: str = ML_HISTORY_WINDOW) -> pd.DataFrame:
    """The model table of one month: inputs (ML_FEATURES), then is_late, day, lookup_prob.

    One row per judged stop, in the order of judged.
    """
    day = planned_day(judged)
    start = pd.Period(target, freq="M").start_time
    in_month = (day >= start) & (day < start + pd.offsets.MonthBegin(1))
    assert in_month.all(), f"{int((~in_month).sum()):,} rows are not planned in {target}"
    used = earlier_months(months, target, window)
    group_id, groups = feature_groups(judged)
    print(f"Stops: {len(judged):,}  groups: {len(groups):,}")
    counts_by_level = history_by_group(groups, used, folder)
    group_rates = rate_features(counts_by_level, len(used))
    group_lookup = lookup_probability(counts_by_level)
    del counts_by_level

    table = pd.concat([row_features(judged, train_types),
                       group_rates.iloc[group_id].reset_index(drop=True)], axis=1)
    table["is_late"] = judged["is_late"].to_numpy(dtype=bool)
    table["day"] = day.to_numpy()
    table["lookup_prob"] = group_lookup[group_id]
    assert len(table) == len(judged)
    return table


def features_path(folder: Path, month: str) -> Path:
    """File of one month's model table, e.g. ml/features_2026-07.parquet."""
    return folder / f"features_{month}.parquet"
