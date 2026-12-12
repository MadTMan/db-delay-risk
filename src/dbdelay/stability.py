"""Stability and density, from the saved monthly count tables only (task 16).

Stability: does a group's rate in month M predict month M+1 better than M's overall rate?
Density: what share of a month's stops sits in a group with enough history stops?
Both look at ONE lookup level at a time; they do not run the fallback chain.
Descriptive only: nothing here chooses the history window or the cancel minimum.
"""

import pandas as pd

from dbdelay.config import CANCEL_MIN_STOPS_MENU, LOOKUP_LEVELS, MIN_LATE_STOPS
from dbdelay.counts import add_counts
from dbdelay.evaluation import brier_from_counts

# Metric -> (stops column, events column) in the count tables.
METRIC_COLUMNS = {
    "late": ("judged_stops", "late_stops"),
    "cancel": ("base_stops", "cancelled"),
}
# (metric, minimum history stops) combinations to report.
METRIC_SETTINGS = [("late", MIN_LATE_STOPS)] + [("cancel", m) for m in CANCEL_MIN_STOPS_MENU]
WINDOWS = ["A", "B"]  # rules note, section 7: A = the month before, B = all earlier months


def history_months(months: list[str], target: str, window: str) -> list[str]:
    """Months that feed the history for target: A = the month before, B = all earlier ones."""
    earlier = months[:months.index(target)]
    assert earlier, f"{target} has no earlier month"
    return earlier[-1:] if window == "A" else earlier


def history_counts(tables: dict[str, pd.DataFrame], months: list[str],
                   keys: list[str]) -> pd.DataFrame:
    """One level's counts summed over the history months."""
    return add_counts([tables[month] for month in months], keys)


def check_key_dtypes(target: pd.DataFrame, history: pd.DataFrame, keys: list[str]) -> None:
    """Stop if a key column has a different type in target and history (the join would miss)."""
    for key in keys:
        assert target[key].dtype == history[key].dtype, (
            f"{key}: {target[key].dtype} in target vs {history[key].dtype} in history")


def join_history(target: pd.DataFrame, history: pd.DataFrame, keys: list[str],
                 metric: str) -> pd.DataFrame:
    """Target groups with their history counts (history_n, history_k); 0 where no history.

    Target is on the left, so a target group without history is kept (never dropped).
    keys=[] is the overall level: one row, the history totals copied onto it.
    """
    n_col, k_col = METRIC_COLUMNS[metric]
    target = target[[*keys, n_col, k_col]]
    renamed = history[[*keys, n_col, k_col]].rename(
        columns={n_col: "history_n", k_col: "history_k"})
    if not keys:
        joined = target.assign(history_n=renamed["history_n"].sum(),
                               history_k=renamed["history_k"].sum())
    else:
        check_key_dtypes(target, history, keys)
        joined = target.merge(renamed, on=keys, how="left", validate="one_to_one")
        joined[["history_n", "history_k"]] = joined[["history_n", "history_k"]].fillna(0)
    assert joined[n_col].sum() == target[n_col].sum(), "join changed the target's stop count"
    return joined


def covered_rows(joined: pd.DataFrame, metric: str, min_stops: int) -> pd.DataFrame:
    """Target groups whose history has at least min_stops stops.

    Checks that covered + not covered stops add up to all target stops.
    """
    n_col, _ = METRIC_COLUMNS[metric]
    is_covered = joined["history_n"] >= min_stops
    covered = joined[is_covered]
    assert covered[n_col].sum() + joined.loc[~is_covered, n_col].sum() == joined[n_col].sum()
    return covered


def covered_share(joined: pd.DataFrame, metric: str, min_stops: int) -> float:
    """Share of the target's stops that sit in a covered group."""
    n_col, _ = METRIC_COLUMNS[metric]
    return covered_rows(joined, metric, min_stops)[n_col].sum() / joined[n_col].sum()


def stability_row(target: pd.DataFrame, history: pd.DataFrame, keys: list[str],
                  metric: str, min_stops: int) -> dict:
    """Score the history's group rates on the target month's covered stops.

    brier_group: each covered group predicted by its own history rate.
    brier_overall: the same stops predicted by the history's overall rate.
    improvement = 1 - brier_group / brier_overall: above 0 means the groups help,
    0 means no gain, below 0 means the group rates do worse than the overall rate.
    Empty (NaN) when nothing is covered, or when the overall Brier is 0 (no events at all).
    """
    n_col, k_col = METRIC_COLUMNS[metric]
    joined = join_history(target, history, keys, metric)
    covered = covered_rows(joined, metric, min_stops)
    row = {"covered_share": covered_share(joined, metric, min_stops),
           "covered_stops": int(covered[n_col].sum())}
    if covered.empty:
        return {**row, "brier_group": float("nan"), "brier_overall": float("nan"),
                "improvement": float("nan")}
    group_rate = covered["history_k"] / covered["history_n"]
    overall_rate = history[k_col].sum() / history[n_col].sum()
    brier_group = brier_from_counts(covered[n_col], covered[k_col], group_rate)
    brier_overall = brier_from_counts(covered[n_col], covered[k_col], overall_rate)
    improvement = 1 - brier_group / brier_overall if brier_overall > 0 else float("nan")
    return {**row, "brier_group": brier_group, "brier_overall": brier_overall,
            "improvement": improvement}


def level_stability(tables: dict[str, pd.DataFrame], level: str,
                    keys: list[str]) -> list[dict]:
    """Stability rows for one level: every month pair (M -> M+1) and metric setting."""
    months = list(tables)
    rows = []
    for history_month, target_month in zip(months, months[1:]):
        for metric, min_stops in METRIC_SETTINGS:
            result = stability_row(tables[target_month], tables[history_month], keys,
                                   metric, min_stops)
            rows.append({"level": level, "metric": metric, "min_stops": min_stops,
                         "history": history_month, "target": target_month, **result})
    return rows


def level_density(tables: dict[str, pd.DataFrame], level: str,
                  keys: list[str]) -> list[dict]:
    """Density rows for one level: every target month after the first, both windows."""
    months = list(tables)
    rows = []
    for target_month in months[1:]:
        for window in WINDOWS:
            used = history_months(months, target_month, window)
            history = history_counts(tables, used, keys)
            for metric, min_stops in METRIC_SETTINGS:
                joined = join_history(tables[target_month], history, keys, metric)
                rows.append({"level": level, "metric": metric, "min_stops": min_stops,
                             "window": window, "history": f"{used[0]} to {used[-1]}",
                             "target": target_month,
                             "covered_share": covered_share(joined, metric, min_stops)})
    return rows


def pivot_levels(rows: pd.DataFrame, value: str, columns: str | list[str]) -> pd.DataFrame:
    """One value as a levels x months table, levels in fallback order (finest first)."""
    table = rows.pivot(index="level", columns=columns, values=value)
    return table.reindex([level for level in LOOKUP_LEVELS if level in table.index])
