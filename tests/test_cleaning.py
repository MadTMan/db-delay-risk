"""Fake-data tests for the month loader, the cleaning rules and the per-day check.

They never read data/: each test writes tiny Parquet files to a temporary folder.
Run with:  python tests/test_cleaning.py
"""

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

import dbdelay.data as data
from dbdelay.analysis import late_stops, prepare_stops
from dbdelay.checks import calendar_table, rows_per_planned_day
from dbdelay.evaluation import planned_day

T = pd.Timestamp
NO_TIME = pd.NaT


def fake_rows(rows: list[tuple]) -> pd.DataFrame:
    """Rows of (name, planned departure, planned arrival) as a table with real column types."""
    table = pd.DataFrame(rows, columns=["name", "departure_planned_time", "arrival_planned_time"])
    for column in ["departure_planned_time", "arrival_planned_time"]:
        table[column] = pd.to_datetime(table[column]).astype("datetime64[ns]")
    return table


FAKE_FILES = {
    "2026-06": fake_rows([
        ("jun_departs_jul_1", T("2026-07-01 00:05"), NO_TIME),   # moves in
        ("jun_no_time", NO_TIME, NO_TIME),                       # must NOT move in
        ("jun_departs_jun_15", T("2026-06-15 10:00"), NO_TIME),  # stays in June
    ]),
    "2026-07": fake_rows([
        ("jul_departs_jun_30", T("2026-06-30 23:50"), NO_TIME),  # moves out
        ("jul_departs_jul_15", T("2026-07-15 10:00"), NO_TIME),  # stays
        ("jul_no_time", NO_TIME, NO_TIME),                       # stays (cleaning removes it)
        ("jul_final_stop_jul_31", NO_TIME, T("2026-07-31 23:58")),  # stays
        ("jul_departs_aug_1", T("2026-08-01 00:02"), T("2026-07-31 23:58")),  # moves out
    ]),
    "2026-08": fake_rows([
        ("aug_departs_jul_31", T("2026-07-31 23:59"), NO_TIME),  # moves in
        ("aug_final_stop_jul_31", NO_TIME, T("2026-07-31 22:00")),  # moves in
        ("aug_departs_aug_1", T("2026-08-01 00:02"), T("2026-07-31 23:58")),  # stays out
    ]),
}
EXPECTED_JULY = {
    "jun_departs_jul_1", "jul_departs_jul_15", "jul_no_time",
    "jul_final_stop_jul_31", "aug_departs_jul_31", "aug_final_stop_jul_31",
}


@contextmanager
def fake_data_dir() -> Iterator[Path]:
    """Save the fake files under the real file names in a temporary folder, and point the
    loader there; the real data folder setting is restored afterwards."""
    real_dir = data.DATA_DIR
    with tempfile.TemporaryDirectory() as folder:
        for month, table in FAKE_FILES.items():
            table.to_parquet(Path(folder) / f"data-{month}.parquet")
        data.DATA_DIR = Path(folder)
        try:
            yield Path(folder)
        finally:
            data.DATA_DIR = real_dir


def test_load_month() -> None:
    """July = its own rows planned in July (plus no-time rows) + neighbour rows planned in July."""
    with fake_data_dir():
        july = data.load_month("2026-07")
        assert set(july["name"]) == EXPECTED_JULY

        # Same answer as the planned_day rule used everywhere else.
        everything = pd.concat(FAKE_FILES.values(), ignore_index=True)
        in_july = planned_day(everything).dt.to_period("M") == pd.Period("2026-07", freq="M")
        assert set(everything.loc[in_july, "name"]) | {"jul_no_time"} == EXPECTED_JULY

        # Filtering still works when the planned-time columns are not loaded.
        names_only = data.load_month("2026-07", columns=["name"])
        assert set(names_only["name"]) == EXPECTED_JULY


def fake_stops(rows: list[dict]) -> pd.DataFrame:
    """A small stops table with every column prepare_stops needs."""
    defaults = {"train_type": "RE", "train_number": "1", "line_number": "RE1", "eva": "100",
                "train_line_station_num": 1,
                "station_name": "A",
                "delay_in_min": 0.0, "departure_is_canceled": False,
                "departure_planned_time": T("2026-07-15 10:00"), "arrival_planned_time": NO_TIME}
    return pd.DataFrame([{**defaults, **row} for row in rows])


def test_prepare_stops() -> None:
    """Removal order: no departure, then Bus, then extra copies (first kept)."""
    stops = fake_stops([
        {"train_number": "9", "departure_planned_time": NO_TIME},   # no departure: removed
        {"train_number": "9", "departure_planned_time": NO_TIME},   # no departure: removed too
        {"train_number": "5", "train_type": "Bus"},                 # Bus: removed
        {"train_number": "5", "train_type": "RE"},                  # same key as the bus: kept
        {"train_number": "7", "delay_in_min": 1.0},                 # first copy: kept
        {"train_number": "7", "delay_in_min": 99.0},                # extra copy: removed
        {"train_number": "8", "train_type": "SBH"},                 # SBH: kept
        {"train_number": "6", "departure_is_canceled": True},       # cancelled: kept in base
    ])
    base = prepare_stops(stops)
    assert sorted(zip(base["train_type"], base["train_number"])) == [
        ("RE", "5"), ("RE", "6"), ("RE", "7"), ("SBH", "8")]
    assert base.loc[base["train_number"] == "7", "delay_in_min"].item() == 1.0
    assert base.loc[base["train_number"] == "6", "is_cancelled"].item()


def test_late_stops() -> None:
    """Cancelled and missing-delay stops leave the late metric; 6 minutes is late, 5 is not."""
    base = prepare_stops(fake_stops([
        {"train_number": "1", "delay_in_min": 6.0},
        {"train_number": "2", "delay_in_min": 5.0},
        {"train_number": "3", "delay_in_min": float("nan")},
        {"train_number": "4", "delay_in_min": 30.0, "departure_is_canceled": True},
    ]))
    judged = late_stops(base)
    assert dict(zip(judged["train_number"], judged["is_late"])) == {"1": True, "2": False}


def test_rows_per_planned_day() -> None:
    """Counts add up across files, no-time rows stay as NaT, and empty days show as zeros."""
    with fake_data_dir():
        counts = rows_per_planned_day(list(FAKE_FILES))
        assert counts.loc[pd.NaT, "rows"].item() == 2            # one each in June and July
        assert counts.loc[T("2026-07-31"), "rows"].item() == 3   # rows from July and August
        assert counts["rows"].sum() == sum(len(t) for t in FAKE_FILES.values())

        table = calendar_table(counts, "2026-07", "2026-07")
        assert len(table) == 31                                   # every July day, none dropped
        assert table.loc[T("2026-07-02"), "rows"] == 0
        assert table.loc[T("2026-07-15"), "with_departure"] == 1


if __name__ == "__main__":
    for test in [test_load_month, test_prepare_stops, test_late_stops, test_rows_per_planned_day]:
        test()
        print(f"passed: {test.__name__}")
    print("All checks passed")
