"""Fake-data tests for the stability and density tables (task 16). They never read data/.

Run with:  python tests/test_stability.py
"""

import math
import tempfile
from pathlib import Path

import pandas as pd

from dbdelay.counts import add_counts, load_counts, save_counts
from dbdelay.evaluation import brier_from_counts
from dbdelay.stability import (
    history_months, join_history, level_density, level_stability, stability_row,
)

KEYS = ["train_type", "eva"]
COLUMNS = [*KEYS, "base_stops", "cancelled", "judged_stops", "late_stops"]


def counts(rows: list[tuple]) -> pd.DataFrame:
    """A type x station count table from (type, eva, base, cancelled, judged, late) rows."""
    return pd.DataFrame(rows, columns=COLUMNS)


# Hand-made months. In April, RE at 100 has 40 judged stops (covered at 30), ICE at 200 has 10.
FAKE = {
    "2026-04": counts([("RE", "100", 42, 2, 40, 10), ("ICE", "200", 10, 0, 10, 5)]),
    "2026-05": counts([("RE", "100", 52, 2, 50, 20), ("ICE", "200", 25, 0, 25, 5),
                       ("S", "300", 25, 0, 25, 0)]),   # S at 300 is new: no history
    "2026-06": counts([("RE", "100", 30, 0, 30, 3), ("ICE", "200", 21, 1, 20, 10),
                       ("S", "300", 10, 0, 10, 1)]),
}


def by_setting(rows: list[dict], **match) -> list[dict]:
    """The rows whose fields equal every given value."""
    return [row for row in rows if all(row[key] == value for key, value in match.items())]


def test_brier_from_counts() -> None:
    """Equals the stop-by-stop Brier; a group scored with its own rate p gives p(1-p)."""
    n, k, p = pd.Series([4, 2]), pd.Series([1, 2]), pd.Series([0.25, 0.9])
    stop_by_stop = [(0.25 - 1) ** 2] + [0.25 ** 2] * 3 + [(0.9 - 1) ** 2] * 2
    assert math.isclose(brier_from_counts(n, k, p), sum(stop_by_stop) / 6)
    assert math.isclose(brier_from_counts(pd.Series([10]), pd.Series([3]), 0.3), 0.3 * 0.7)


def test_stability_by_hand() -> None:
    """April -> May, P(late), minimum 30: only RE at 100 is covered (40 history stops)."""
    row = stability_row(FAKE["2026-05"], FAKE["2026-04"], KEYS, "late", 30)
    assert row["covered_stops"] == 50 and row["covered_share"] == 0.5
    group = (20 * 0.75 ** 2 + 30 * 0.25 ** 2) / 50     # RE's April rate 10/40 = 0.25
    overall = (20 * 0.7 ** 2 + 30 * 0.3 ** 2) / 50     # April's overall rate 15/50 = 0.3
    assert math.isclose(row["brier_group"], group)
    assert math.isclose(row["brier_overall"], overall)
    assert math.isclose(row["improvement"], 1 - group / overall)


def test_no_history_group_is_kept() -> None:
    """A target group with no history stays in, as not covered (no silent drop)."""
    joined = join_history(FAKE["2026-05"], FAKE["2026-04"], KEYS, "late")
    assert len(joined) == 3
    assert joined.set_index(KEYS).loc[("S", "300"), "history_n"] == 0


def test_key_dtype_mismatch_stops() -> None:
    """eva as numbers in one month and text in another would join nothing: stop instead."""
    numeric = FAKE["2026-04"].astype({"eva": "int64"})
    try:
        join_history(FAKE["2026-05"], numeric, KEYS, "late")
    except AssertionError:
        return
    raise AssertionError("a key type mismatch was not caught")


def test_overall_level_controls() -> None:
    """Overall level: 100% covered and improvement exactly 0, for every pair and setting.

    Counts are scaled by 10 so even the 100-stop minimum is met (real months: millions)."""
    overall = {month: add_counts([table], []) * 10 for month, table in FAKE.items()}
    rows = level_stability(overall, "overall", [])
    assert all(row["covered_share"] == 1 and row["improvement"] == 0 for row in rows)
    assert all(row["covered_share"] == 1 for row in level_density(overall, "overall", []))


def test_density_windows() -> None:
    """June: window A (May) covers RE only; window B (April + May) also covers ICE (10 + 25)."""
    rows = level_density(FAKE, "type_station", KEYS)
    june = by_setting(rows, target="2026-06", metric="late", min_stops=30)
    shares = {row["window"]: row["covered_share"] for row in june}
    assert shares == {"A": 30 / 60, "B": 50 / 60}
    assert history_months(list(FAKE), "2026-06", "B") == ["2026-04", "2026-05"]

    # Stability M -> M+1 and density window A use the same one-month history: same coverage.
    for row in level_stability(FAKE, "type_station", KEYS):
        window_a = by_setting(rows, window="A", target=row["target"], metric=row["metric"],
                              min_stops=row["min_stops"])[0]
        assert window_a["covered_share"] == row["covered_share"]

    may = by_setting(rows, target="2026-05")       # only April is earlier: A equals B
    for metric, min_stops in {(row["metric"], row["min_stops"]) for row in may}:
        same = by_setting(may, metric=metric, min_stops=min_stops)
        assert same[0]["covered_share"] == same[1]["covered_share"]


def test_cancel_minimum_100_covers_less() -> None:
    """A higher minimum never covers more stops; with nothing covered the Brier is empty."""
    rows = level_stability(FAKE, "type_station", KEYS)
    for pair in {row["target"] for row in rows}:
        share_30 = by_setting(rows, target=pair, metric="cancel", min_stops=30)[0]
        share_100 = by_setting(rows, target=pair, metric="cancel", min_stops=100)[0]
        assert share_100["covered_share"] <= share_30["covered_share"]
        assert share_100["covered_share"] == 0 and math.isnan(share_100["brier_group"])


def test_saved_tables_round_trip() -> None:
    """Saved and re-read count tables give the same stability rows (key types survive)."""
    with tempfile.TemporaryDirectory() as folder:
        for month, table in FAKE.items():
            save_counts({"type_station": table}, month, Path(folder))
        loaded = dict(zip(FAKE, load_counts(list(FAKE), "type_station", Path(folder))))
    from_files = pd.DataFrame(level_stability(loaded, "type_station", KEYS))
    in_memory = pd.DataFrame(level_stability(FAKE, "type_station", KEYS))
    assert from_files.equals(in_memory)   # equals() treats matching NaNs as equal


if __name__ == "__main__":
    for test in [test_brier_from_counts, test_stability_by_hand, test_no_history_group_is_kept,
                 test_key_dtype_mismatch_stops, test_overall_level_controls,
                 test_density_windows, test_cancel_minimum_100_covers_less,
                 test_saved_tables_round_trip]:
        test()
        print(f"passed: {test.__name__}")
    print("All checks passed")
