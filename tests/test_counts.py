"""Fake-data tests for the monthly count tables (task 15). They never read data/.

Run with:  python tests/test_counts.py
"""

import tempfile
from pathlib import Path

import pandas as pd

from dbdelay.analysis import prepare_stops
from dbdelay.config import LINE_LEVEL, LINE_LEVEL_NAME, LOOKUP_LEVELS, UNKNOWN_LINE
from dbdelay.counts import (
    COUNT_COLUMNS, add_counts, add_daytype, add_rates, check_levels_add_up,
    check_no_missing_keys, counts_from_rows, load_counts, save_counts,
)

T = pd.Timestamp
MONDAY = T("2026-07-13 10:00")
SATURDAY = T("2026-07-18 10:00")


def fake_stops(rows: list[dict]) -> pd.DataFrame:
    """A small stops table with every column prepare_stops needs."""
    defaults = {"train_type": "RE", "train_number": "1", "line_number": "RE1", "eva": "100",
                "train_line_station_num": 1,
                "station_name": "A", "delay_in_min": 0.0, "departure_is_canceled": False,
                "departure_planned_time": MONDAY, "arrival_planned_time": pd.NaT}
    return pd.DataFrame([{**defaults, **row} for row in rows])


def fake_month_tables(rows: list[dict]) -> dict[str, pd.DataFrame]:
    """The real counting steps (everything after loading) on fake rows."""
    return counts_from_rows(fake_stops(rows))


FAKE_JULY = [
    {"train_number": "1", "delay_in_min": 8.0},                                 # late, Monday
    {"train_number": "1", "delay_in_min": 2.0, "departure_planned_time": SATURDAY},
    {"train_number": "2", "eva": "200", "line_number": None, "delay_in_min": 10.0},
    {"train_number": "3", "departure_is_canceled": True},                       # only stop: cancelled
    {"train_number": "4", "train_type": "ICE", "line_number": None, "delay_in_min": float("nan")},
]
FAKE_AUGUST = [
    {"train_number": "1", "delay_in_min": 0.0},
    {"train_number": "1", "delay_in_min": 20.0, "departure_planned_time": SATURDAY},
]


def test_daytype() -> None:
    """A Saturday and a Monday stop land in different daytypes."""
    typed = add_daytype(fake_stops([{"departure_planned_time": MONDAY},
                                    {"departure_planned_time": SATURDAY},
                                    {"departure_planned_time": T("2026-07-19 23:59")}]))
    assert list(typed["daytype"]) == ["weekday", "weekend", "weekend"]


def test_levels_add_up() -> None:
    """Every level, the line level included, sums to the overall totals."""
    tables = fake_month_tables(FAKE_JULY)
    assert set(tables) == {*LOOKUP_LEVELS, LINE_LEVEL_NAME}
    check_levels_add_up(tables)
    overall = tables["overall"].iloc[0]
    # 5 stops; 1 cancelled; 3 judged (cancelled and no-delay leave); 2 late (8 and 10 min).
    assert overall[COUNT_COLUMNS].tolist() == [5, 1, 3, 2]

    finest = tables["service_station_daytype"].set_index(LOOKUP_LEVELS["service_station_daytype"])
    assert finest.loc[("RE", "1", "100", "weekday"), "late_stops"] == 1
    assert finest.loc[("RE", "1", "100", "weekend"), "late_stops"] == 0


def test_all_cancelled_group_survives() -> None:
    """A group whose only stop was cancelled keeps a row, with judged_stops 0 (whole numbers)."""
    service = fake_month_tables(FAKE_JULY)["service_station"].set_index(
        LOOKUP_LEVELS["service_station"])
    row = service.loc[("RE", "3", "100")]
    assert row.tolist() == [1, 1, 0, 0]
    assert (service.dtypes == "int64").all()


def test_missing_line_is_unknown() -> None:
    """Stops with no line_number are counted under "unknown", never dropped."""
    lines = fake_month_tables(FAKE_JULY)[LINE_LEVEL_NAME].set_index(LINE_LEVEL)
    assert lines.loc[("RE", UNKNOWN_LINE, "200"), "base_stops"] == 1
    assert lines.loc[("ICE", UNKNOWN_LINE, "100"), "base_stops"] == 1


def test_missing_key_stops() -> None:
    """A stop with no train_number stops the run instead of vanishing in groupby."""
    base = prepare_stops(fake_stops([{"train_number": None}]))
    try:
        check_no_missing_keys(base)
    except AssertionError:
        return
    raise AssertionError("a missing train_number was not caught")


def test_two_months_add() -> None:
    """Counts saved for two months, read back and added, match hand counts."""
    with tempfile.TemporaryDirectory() as folder:
        save_counts(fake_month_tables(FAKE_JULY), "2026-07", Path(folder))
        save_counts(fake_month_tables(FAKE_AUGUST), "2026-08", Path(folder))
        months = ["2026-07", "2026-08"]

        keys = LOOKUP_LEVELS["service_station_daytype"]
        both = add_counts(load_counts(months, "service_station_daytype", Path(folder)), keys)
        weekend = both.set_index(keys).loc[("RE", "1", "100", "weekend")]
        assert weekend.tolist() == [2, 0, 2, 1]   # July 2 min, August 20 min

        overall = add_rates(add_counts(load_counts(months, "overall", Path(folder)), []))
        assert overall[COUNT_COLUMNS].iloc[0].tolist() == [7, 1, 5, 3]
        assert overall["late_rate"].item() == 3 / 5


if __name__ == "__main__":
    for test in [test_daytype, test_levels_add_up, test_all_cancelled_group_survives,
                 test_missing_line_is_unknown, test_missing_key_stops, test_two_months_add]:
        test()
        print(f"passed: {test.__name__}")
    print("All checks passed")
