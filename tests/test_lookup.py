"""Fake-data tests for the lookup ladder, the scores and the August choices (task 17).

They never read data/. Run with:  python tests/test_lookup.py
"""

import contextlib
import io
import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from dbdelay.config import LOOKUP_LEVELS
from dbdelay.counts import clean_month, counts_from_rows, save_counts
from dbdelay.evaluation import calibration_gap, calibration_table, log_loss, min_wins_needed
from dbdelay.lookup import (
    LEVELS, MENUS, Setting, alternative_replaces, choose, combine, final_cancel_setting,
    group_history, ladder, level_rates, menu_choices, score_month, scoring_tables,
)
from dbdelay.stability import level_density, stability_row

NAN = float("nan")


def quiet(function, *args):
    """Run a function without its progress prints."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args)


def test_ladder_picks_first_rung_with_history() -> None:
    """Group 0 uses the finest rate, group 1 falls back one rung, group 2 falls to overall."""
    rates = pd.DataFrame([[0.5, 0.4, 0.3, 0.2, 0.1],
                          [NAN, 0.4, 0.3, 0.2, 0.1],
                          [NAN, NAN, NAN, NAN, 0.1]], columns=LEVELS)
    prob, rung = ladder(rates, LEVELS)
    assert prob.tolist() == [0.5, 0.4, 0.1] and rung.tolist() == [0, 1, 4]
    prob, rung = ladder(rates, LEVELS[2:])          # ladder started at type x station
    assert prob.tolist() == [0.3, 0.3, 0.1] and rung.tolist() == [2, 2, 4]


def test_level_rates_minimum() -> None:
    """29 history stops is too few, 30 is enough; the overall level must always cover."""
    counts = pd.DataFrame({"base_stops": [29, 30], "cancelled": [0, 0],
                           "judged_stops": [29, 30], "late_stops": [29, 3]})
    overall = pd.DataFrame({"base_stops": [500, 500], "cancelled": [5, 5],
                            "judged_stops": [500, 500], "late_stops": [50, 50]})
    rates = level_rates({**{level: counts for level in LEVELS[:-1]}, "overall": overall},
                        "late", 30)
    assert math.isnan(rates.iloc[0, 0]) and rates.iloc[1, 0] == 0.1
    assert rates["overall"].tolist() == [0.1, 0.1]


def test_group_without_history_gets_zero() -> None:
    """A group missing from the history gets 0 counts (kept, so it falls back later)."""
    groups = pd.DataFrame({"train_type": ["RE", "ICE"], "group_id": [0, 1]})
    history = pd.DataFrame({"train_type": ["RE"], "base_stops": [40], "cancelled": [1],
                            "judged_stops": [39], "late_stops": [4]})
    counts = group_history(groups, history, ["train_type"])
    assert counts["base_stops"].tolist() == [40, 0]
    assert group_history(groups, history, [])["base_stops"].tolist() == [40, 40]


def test_log_loss_and_calibration_by_hand() -> None:
    """Log loss with clipping, and the calibration gap, including a prediction of exactly 1."""
    loss, clipped = log_loss(pd.Series([True, False]), pd.Series([0.8, 0.0]), clip=1e-4)
    assert clipped == 1
    assert math.isclose(loss, -(math.log(0.8) + math.log(1 - 1e-4)) / 2)

    table = calibration_table(pd.Series([False, True, False, True]),
                              pd.Series([0.05, 0.15, 0.15, 1.0]))
    assert table.index.tolist() == [0, 1, 9]       # 1.0 lands in the last bin
    assert math.isclose(calibration_gap(table), (0.05 * 1 + 0.35 * 2 + 0.0 * 1) / 4)


def test_choice_rule() -> None:
    """B replaces A at exactly wins_needed, not one fewer; 31 decided days need 21 wins."""
    assert min_wins_needed(31) == 21
    assert alternative_replaces(21, 21) and not alternative_replaces(20, 21)

    # Day 1: B is right and A is not. Day 2: both predict the same, a tie that is dropped.
    outcomes = pd.DataFrame({"group_id": [0, 1], "event": [True, False],
                             "day": pd.to_datetime(["2026-08-01", "2026-08-02"])})
    test = choose(outcomes, np.array([0.5, 0.3]), np.array([0.9, 0.3]))
    assert (test["days"], test["days_decided"], test["b_wins"]) == (2, 1, 1)
    assert not test["alternative_replaces"]          # one decided day can never be enough


def test_final_cancel_setting() -> None:
    """Each cancel menu decides its own part; both winning gives the untested pair (B, 100)."""
    def choices(window_wins: bool, minimum_wins: bool) -> pd.DataFrame:
        return pd.DataFrame({"menu": ["P(cancelled) window", "P(cancelled) minimum"],
                             "alternative_replaces": [window_wins, minimum_wins]})
    assert final_cancel_setting(choices(False, False)) == Setting("cancel", "A", 30)
    assert final_cancel_setting(choices(True, False)) == Setting("cancel", "B", 30)
    assert final_cancel_setting(choices(False, True)) == Setting("cancel", "A", 100)
    assert final_cancel_setting(choices(True, True)) == Setting("cancel", "B", 100)


# Uneven train numbers: some fine groups have plenty of history, others must fall back.
NUMBER_WEIGHTS = np.array([2.0 ** -i for i in range(10)]) / sum(2.0 ** -i for i in range(10))


def fake_month(month: str, seed: int) -> pd.DataFrame:
    """Random raw rows for one month, with every column the cleaning needs."""
    rng = np.random.default_rng(seed)
    n = 4000
    days = (pd.Timestamp(f"{month}-01") + pd.Timedelta(hours=9)
            + pd.to_timedelta(rng.integers(0, 28, n), unit="D")
            + pd.to_timedelta(rng.integers(0, 600, n), unit="min"))   # distinct stops, few copies
    return pd.DataFrame({
        "train_type": rng.choice(["RE", "ICE", "S"], n),
        "train_number": rng.choice([str(x) for x in range(10)], n, p=NUMBER_WEIGHTS),
        "line_number": rng.choice(["L1", None], n),
        "train_line_station_num": rng.integers(1, 20, n),
        "eva": rng.choice([str(x) for x in range(100, 104)], n),
        "station_name": "A", "delay_in_min": rng.exponential(4, n),
        "departure_is_canceled": rng.random(n) < 0.05,
        "departure_planned_time": days, "arrival_planned_time": pd.NaT})


def test_score_month_end_to_end() -> None:
    """History from saved fake counts, August from fake rows: controls that notebook 05 prints."""
    months = ["2026-06", "2026-07", "2026-08"]
    raw = {month: fake_month(month, seed) for seed, month in enumerate(months)}
    with tempfile.TemporaryDirectory() as folder:
        for month in months[:-1]:
            quiet(save_counts, quiet(counts_from_rows, raw[month]), month, Path(folder))
        base, judged = quiet(clean_month, raw["2026-08"])
        stops, groups = scoring_tables(base, judged)
        results = quiet(score_month, stops, groups, months, "2026-08", Path(folder))

    methods = combine(results, "methods")
    assert set(methods["start_level"]) == set(LEVELS)
    for setting, result in results.items():
        scored = len(judged) if setting.metric == "late" else len(base)
        assert (result["methods"]["stops"] == scored).all()          # same stops for all
        assert result["daily"].groupby("start_level")["stops"].sum().eq(scored).all()
        assert math.isclose(result["rungs"]["share"].sum(), 1)

    # Cumulative rung share = density covered share at the same level (levels are nested).
    tables = {month: quiet(counts_from_rows, raw[month]) for month in months}
    for level, keys in LOOKUP_LEVELS.items():
        level_tables = {month: table[level] for month, table in tables.items()}
        density = pd.DataFrame(level_density(level_tables, level, keys))
        density = density[density["target"] == "2026-08"].set_index(
            ["window", "metric", "min_stops"])
        for setting, result in results.items():
            expected = density.loc[(setting.window, setting.metric, setting.min_stops),
                                   "covered_share"]
            got = result["rungs"].set_index("level").loc[level, "cumulative_share"]
            assert math.isclose(got, expected), (setting, level)

    # Naive under window A = task 16's overall Brier for July -> August.
    for setting in [s for s in results if s.window == "A"]:
        naive = results[setting]["methods"].set_index("start_level").loc["overall", "brier"]
        overall = stability_row(tables["2026-08"]["overall"], tables["2026-07"]["overall"], [],
                                setting.metric, setting.min_stops)
        assert math.isclose(naive, overall["brier_overall"])

    lookup = combine(results, "rungs").query("metric == 'late' and window == 'B'")
    assert 0 < lookup["share"].iloc[0] < 1                            # fallback really happens

    choices = menu_choices(stops, results)
    assert choices["menu"].tolist() == list(MENUS)
    assert (choices["days"] == 28).all()                              # fake August has 28 days


if __name__ == "__main__":
    for test in [test_ladder_picks_first_rung_with_history, test_level_rates_minimum,
                 test_group_without_history_gets_zero, test_log_loss_and_calibration_by_hand,
                 test_choice_rule, test_final_cancel_setting, test_score_month_end_to_end]:
        test()
        print(f"passed: {test.__name__}")
    print("All checks passed")
