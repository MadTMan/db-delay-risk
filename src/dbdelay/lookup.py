"""The lookup with fallback, scored on one month from saved history counts (task 17).

The ladder (rules note, section 2): a stop gets the rate of the first level, finest first,
whose history group has at least the minimum stops; the overall rate always covers.
Every level's keys are a subset of the finest level's keys, so the ladder is worked out
once per finest group (about 1.1 million) instead of once per stop (about 13 million).
"""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from dbdelay.config import (
    CANCEL_MIN_STOPS_MENU, DEFAULT_WINDOW, LOOKUP_LEVELS, MIN_LATE_STOPS,
)
from dbdelay.counts import COUNT_COLUMNS, add_counts, load_counts
from dbdelay.evaluation import (
    brier_by_day, calibration_gap, calibration_table, compare_by_day, log_loss, planned_day,
    summarise_days,
)
from dbdelay.stability import METRIC_COLUMNS, check_key_dtypes, history_months

LEVELS = list(LOOKUP_LEVELS)          # finest first
FINEST_KEYS = LOOKUP_LEVELS[LEVELS[0]]
METHOD_LABELS = {"overall": "naive", "type_station": "group rates", LEVELS[0]: "lookup"}


class Setting(NamedTuple):
    """One way to run the lookup: which metric, which history window, which minimum."""
    metric: str
    window: str
    min_stops: int

    def label(self) -> str:
        """Short readable name, e.g. "cancel, window B, minimum 100"."""
        return f"{self.metric}, window {self.window}, minimum {self.min_stops}"


CANCEL_DEFAULT_MIN, CANCEL_ALTERNATIVE_MIN = CANCEL_MIN_STOPS_MENU
ALTERNATIVE_WINDOW = "B" if DEFAULT_WINDOW == "A" else "A"
# The menus August decides (rules note, sections 1 and 11): menu -> (default, alternative).
MENUS = {
    "P(late) window": (Setting("late", DEFAULT_WINDOW, MIN_LATE_STOPS),
                       Setting("late", ALTERNATIVE_WINDOW, MIN_LATE_STOPS)),
    "P(cancelled) window": (Setting("cancel", DEFAULT_WINDOW, CANCEL_DEFAULT_MIN),
                            Setting("cancel", ALTERNATIVE_WINDOW, CANCEL_DEFAULT_MIN)),
    "P(cancelled) minimum": (Setting("cancel", DEFAULT_WINDOW, CANCEL_DEFAULT_MIN),
                             Setting("cancel", DEFAULT_WINDOW, CANCEL_ALTERNATIVE_MIN)),
}
# Scored for information only: the pair the cancel procedure can combine to, never tested.
REPORTED_ONLY = [Setting("cancel", ALTERNATIVE_WINDOW, CANCEL_ALTERNATIVE_MIN)]
SETTINGS = list(dict.fromkeys(
    [setting for pair in MENUS.values() for setting in pair] + REPORTED_ONLY))


# ---------- stops and groups ----------

def scoring_tables(base: pd.DataFrame, judged: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Slim the cleaned month down to what scoring needs.

    stops: one row per base stop with group_id, day, is_cancelled, is_judged, is_late.
    groups: one row per finest group (group_id = row number) with the finest keys.
    """
    assert base.index.is_unique and judged.index.isin(base.index).all()
    group_id = base.groupby(FINEST_KEYS, sort=False).ngroup()
    stops = pd.DataFrame({
        "group_id": group_id.to_numpy(),
        "day": planned_day(base).to_numpy(),
        "is_cancelled": base["is_cancelled"].to_numpy(dtype=bool),
        "is_judged": base.index.isin(judged.index),
        "is_late": judged["is_late"].reindex(base.index, fill_value=False).to_numpy(dtype=bool),
    })
    first_rows = ~group_id.duplicated()
    groups = (base.loc[first_rows, FINEST_KEYS].assign(group_id=group_id[first_rows])
              .sort_values("group_id").reset_index(drop=True))
    assert (groups["group_id"].to_numpy() == np.arange(len(groups))).all()
    return stops, groups


def metric_outcomes(stops: pd.DataFrame, metric: str) -> pd.DataFrame:
    """The stops a metric is scored on, with the event: late on judged stops, cancelled on all."""
    if metric == "late":
        rows = stops[stops["is_judged"]]
        return pd.DataFrame({"group_id": rows["group_id"], "day": rows["day"],
                             "event": rows["is_late"]})
    return pd.DataFrame({"group_id": stops["group_id"], "day": stops["day"],
                         "event": stops["is_cancelled"]})


# ---------- history and the ladder ----------

def window_history(months: list[str], target: str, window: str, folder: Path) -> dict:
    """Per level: the history counts of the window's months, summed (one level at a time)."""
    used = history_months(months, target, window)
    return {level: add_counts(load_counts(used, level, folder), keys)
            for level, keys in LOOKUP_LEVELS.items()}


def group_history(groups: pd.DataFrame, history: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """History counts for every finest group at one level; 0 where the group has no history.

    Groups are on the left, so none is dropped. keys=[] is the overall level.
    """
    if not keys:
        totals = history[COUNT_COLUMNS].sum()
        return pd.DataFrame({column: np.full(len(groups), totals[column])
                             for column in COUNT_COLUMNS})
    check_key_dtypes(groups, history, keys)
    joined = groups[keys].merge(history[[*keys, *COUNT_COLUMNS]], on=keys, how="left",
                                validate="many_to_one")
    assert len(joined) == len(groups), "join changed the number of groups"
    return joined[COUNT_COLUMNS].fillna(0)


def level_rates(counts_by_level: dict[str, pd.DataFrame], metric: str,
                min_stops: int) -> pd.DataFrame:
    """Per finest group and level: the history rate, or NaN where the level has too few stops."""
    n_col, k_col = METRIC_COLUMNS[metric]
    rates = pd.DataFrame({
        level: (counts[k_col] / counts[n_col]).where(counts[n_col] >= min_stops)
        for level, counts in counts_by_level.items()})
    assert rates["overall"].notna().all(), "the overall level must always have enough stops"
    return rates[LEVELS]


def ladder(rates: pd.DataFrame, levels: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Walk the levels in order; each group takes the first rate that exists.

    Returns the predicted probability and the rung used (its position in LEVELS) per group.
    """
    usable = rates[levels]
    prob = usable.bfill(axis=1).iloc[:, 0].to_numpy()
    assert not np.isnan(prob).any(), "a group got no prediction (the last level must cover)"
    first = usable.notna().to_numpy().argmax(axis=1)
    rung = np.array([LEVELS.index(level) for level in levels])[first]
    return prob, rung


# ---------- scoring ----------

def score_prediction(outcomes: pd.DataFrame,
                     group_prob: np.ndarray) -> tuple[dict, pd.Series, pd.DataFrame]:
    """Monthly scores, daily Brier and calibration table of one prediction per finest group."""
    prob = pd.Series(group_prob[outcomes["group_id"].to_numpy()], index=outcomes.index)
    event = outcomes["event"]
    loss, clipped = log_loss(event, prob)
    calibration = calibration_table(event, prob)
    scores = {"stops": len(event), "brier": float(((prob - event) ** 2).mean()),
              "log_loss": loss, "clipped": clipped,
              "calibration_gap": calibration_gap(calibration)}
    return scores, brier_by_day(event, prob, outcomes["day"]), calibration


def rung_shares(outcomes: pd.DataFrame, group_rung: np.ndarray) -> pd.DataFrame:
    """Share of the scored stops predicted at each rung, and cumulative (that rung or finer)."""
    stops = np.bincount(group_rung[outcomes["group_id"].to_numpy()], minlength=len(LEVELS))
    shares = pd.DataFrame({"level": LEVELS, "stops": stops, "share": stops / stops.sum()})
    shares["cumulative_share"] = shares["share"].cumsum()
    return shares


def score_setting(outcomes: pd.DataFrame, rates: pd.DataFrame, setting: Setting) -> dict:
    """Score the ladder started at every level (overall = naive ... finest = full lookup).

    All methods are scored on the same stops. Returns small tables plus the full lookup's
    prediction per group (kept for the choices).
    """
    labels = setting._asdict()
    method_rows, daily_rows, calibration_rows = [], [], []
    for start, level in enumerate(LEVELS):
        prob, rung = ladder(rates, LEVELS[start:])
        scores, daily, calibration = score_prediction(outcomes, prob)
        method = {**labels, "start_level": level, "method": METHOD_LABELS.get(level, "")}
        method_rows.append({**method, **scores})
        daily_rows.append(pd.DataFrame({**method, "day": daily.index, "brier": daily.to_numpy(),
                                        "stops": outcomes.groupby("day").size().to_numpy()}))
        calibration_rows.append(calibration.reset_index().assign(**method))
        if start == 0:
            lookup_prob, lookup_rung = prob, rung
    methods = pd.DataFrame(method_rows)
    naive_brier = methods.loc[methods["start_level"] == "overall", "brier"].item()
    methods["improvement_vs_naive"] = 1 - methods["brier"] / naive_brier
    return {"methods": methods, "daily": pd.concat(daily_rows, ignore_index=True),
            "calibration": pd.concat(calibration_rows, ignore_index=True),
            "rungs": rung_shares(outcomes, lookup_rung).assign(**labels),
            "lookup_prob": lookup_prob}


def score_month(stops: pd.DataFrame, groups: pd.DataFrame, months: list[str], target: str,
                folder: Path, settings: list[Setting] = SETTINGS) -> dict:
    """Score every setting on the target month, one history window in memory at a time."""
    results: dict[Setting, dict] = {}
    for window in dict.fromkeys(setting.window for setting in settings):
        history = window_history(months, target, window, folder)
        counts_by_level = {level: group_history(groups, history[level], keys)
                           for level, keys in LOOKUP_LEVELS.items()}
        del history
        for setting in [s for s in settings if s.window == window]:
            rates = level_rates(counts_by_level, setting.metric, setting.min_stops)
            outcomes = metric_outcomes(stops, setting.metric)
            results[setting] = score_setting(outcomes, rates, setting)
            print(f"scored: {setting.label()}")
    return results


def combine(results: dict, table: str) -> pd.DataFrame:
    """Stack one small table (methods, daily, calibration, rungs) across settings."""
    return pd.concat([result[table] for result in results.values()], ignore_index=True)


# ---------- choices (rules note, sections 1, 3 and 11) ----------

def alternative_replaces(b_wins: int, wins_needed: int) -> bool:
    """The alternative replaces the default only if it wins enough days (sign test)."""
    return b_wins >= wins_needed


def choose(outcomes: pd.DataFrame, default_prob: np.ndarray,
           alternative_prob: np.ndarray) -> dict:
    """Daily sign test of the alternative (B) against the default (A) on the same stops."""
    group_id = outcomes["group_id"].to_numpy()
    daily = compare_by_day(outcomes["event"],
                           pd.Series(default_prob[group_id], index=outcomes.index),
                           pd.Series(alternative_prob[group_id], index=outcomes.index),
                           outcomes["day"])
    summary = summarise_days(daily)
    replaces = alternative_replaces(summary["b_wins"], summary["wins_needed"])
    return {**summary, "days": len(daily), "alternative_replaces": replaces}


def menu_choices(stops: pd.DataFrame, results: dict) -> pd.DataFrame:
    """One row per menu: default, alternative, the sign test and what is chosen."""
    rows = []
    for menu, (default, alternative) in MENUS.items():
        test = choose(metric_outcomes(stops, default.metric),
                      results[default]["lookup_prob"], results[alternative]["lookup_prob"])
        chosen = alternative if test["alternative_replaces"] else default
        rows.append({"menu": menu, "default": default.label(),
                     "alternative": alternative.label(), **test, "chosen": chosen.label()})
    return pd.DataFrame(rows)


def final_cancel_setting(choices: pd.DataFrame) -> Setting:
    """P(cancelled) procedure (rules note, section 11): each menu was tested on its own;
    the final setting takes the window from one test and the minimum from the other."""
    by_menu = choices.set_index("menu")["alternative_replaces"]
    window = ALTERNATIVE_WINDOW if by_menu["P(cancelled) window"] else DEFAULT_WINDOW
    minimum = CANCEL_ALTERNATIVE_MIN if by_menu["P(cancelled) minimum"] else CANCEL_DEFAULT_MIN
    return Setting("cancel", window, minimum)


def final_late_setting(choices: pd.DataFrame) -> Setting:
    """P(late): the window chosen on August, at the fixed minimum."""
    replaced = choices.set_index("menu").loc["P(late) window", "alternative_replaces"]
    return Setting("late", ALTERNATIVE_WINDOW if replaced else DEFAULT_WINDOW, MIN_LATE_STOPS)
