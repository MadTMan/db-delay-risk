"""Scoring predictions: Brier score, log loss, calibration, and the daily sign test."""

import numpy as np
import pandas as pd
from scipy.stats import binom

from dbdelay.config import ALPHA, CALIBRATION_BINS, LOG_LOSS_CLIP


def planned_day(stops: pd.DataFrame) -> pd.Series:
    """Calendar day of each stop: planned departure, or planned arrival at final stops."""
    planned = stops["departure_planned_time"].fillna(stops["arrival_planned_time"])
    return planned.dt.normalize()


def brier_by_day(is_late: pd.Series, prob: pd.Series, day: pd.Series) -> pd.Series:
    """Average squared gap between predicted probability and what happened, per day."""
    squared_error = (prob - is_late.astype(float)) ** 2
    return squared_error.groupby(day).mean()


def brier_from_counts(n: pd.Series, k: pd.Series, p: pd.Series | float) -> float:
    """Brier score from group counts: n stops, k events, predicted probability p per group.

    Each group adds k * (1 - p)^2 (events) + (n - k) * p^2 (non-events); the sum is
    divided by all stops. p may also be one number for every group. Same answer as
    scoring stop by stop, without the stops.
    """
    squared_errors = k * (1 - p) ** 2 + (n - k) * p ** 2
    return float(squared_errors.sum() / n.sum())


def compare_by_day(is_late: pd.Series, prob_a: pd.Series, prob_b: pd.Series,
                   day: pd.Series) -> pd.DataFrame:
    """Score two methods on the same stops each day. Positive gap means B was better."""
    daily = pd.DataFrame({
        "brier_a": brier_by_day(is_late, prob_a, day),
        "brier_b": brier_by_day(is_late, prob_b, day),
    })
    daily["gap"] = daily["brier_a"] - daily["brier_b"]
    return daily


def min_wins_needed(n_days: int, alpha: float = ALPHA) -> int:
    """Fewest wins out of n_days that a fair coin reaches less than alpha of the time."""
    for wins in range(n_days + 1):
        if binom.sf(wins - 1, n_days, 0.5) < alpha:   # chance of >= wins heads
            return wins
    return n_days + 1   # too few days: no result can be convincing


def summarise_days(daily: pd.DataFrame) -> dict:
    """Count B's wins (tied days are dropped, as in a standard sign test)."""
    decided = daily[daily["gap"] != 0]
    return {
        "days_decided": len(decided),
        "b_wins": int((decided["gap"] > 0).sum()),
        "wins_needed": min_wins_needed(len(decided)),
        "mean_daily_gap": daily["gap"].mean(),
    }


def log_loss(is_event: pd.Series, prob: pd.Series,
             clip: float = LOG_LOSS_CLIP) -> tuple[float, int]:
    """Average log loss, and how many probabilities had to be clipped.

    A history rate can be exactly 0 or 1, and log(0) is minus infinity, so probabilities
    are kept inside [clip, 1 - clip] first.
    """
    p = prob.to_numpy(dtype=float)
    clipped = int(((p < clip) | (p > 1 - clip)).sum())
    p = np.clip(p, clip, 1 - clip)
    y = is_event.to_numpy(dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), clipped


def calibration_table(is_event: pd.Series, prob: pd.Series,
                      bins: int = CALIBRATION_BINS) -> pd.DataFrame:
    """Per equal-width bin of predicted probability: stops, mean prediction, share that happened.

    A prediction of exactly 1.0 goes into the last bin. Empty bins are left out.
    """
    bin_index = np.clip(np.floor(prob.to_numpy(dtype=float) * bins).astype(int), 0, bins - 1)
    table = pd.DataFrame({"bin": bin_index, "prob": prob.to_numpy(dtype=float),
                          "event": is_event.to_numpy(dtype=float)})
    table = table.groupby("bin").agg(stops=("prob", "size"), mean_prob=("prob", "mean"),
                                     share_event=("event", "mean"))
    table["gap"] = (table["mean_prob"] - table["share_event"]).abs()
    return table


def calibration_gap(table: pd.DataFrame) -> float:
    """Calibration gap (rules note, section 4): bin gaps averaged with stops as weights."""
    return float((table["gap"] * table["stops"]).sum() / table["stops"].sum())


def prediction_scores(is_event: pd.Series, prob: pd.Series) -> tuple[dict, pd.DataFrame]:
    """Monthly scores of one prediction per stop (Brier, log loss, calibration gap),
    plus its calibration table."""
    loss, clipped = log_loss(is_event, prob)
    calibration = calibration_table(is_event, prob)
    scores = {"stops": len(is_event),
              "brier": float(((prob - is_event.astype(float)) ** 2).mean()),
              "log_loss": loss, "clipped": clipped,
              "calibration_gap": calibration_gap(calibration)}
    return scores, calibration
