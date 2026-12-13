"""Fake-data tests for the model inputs, training and the comparison with the lookup (task 18).

They never read data/. Run with:  python tests/test_ml.py
"""

import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss as sk_log_loss

from dbdelay.config import ML_FEATURES, ML_RATE_LEVELS
from dbdelay.counts import clean_month, counts_from_rows, save_counts
from dbdelay.features import (
    features_path, month_features, rate_features, row_features, train_type_categories,
)
from dbdelay.lookup import LEVELS, Setting, score_month, scoring_tables
from dbdelay.ml import compare_methods, predict, train_model, training_summary, validation_mask
from test_lookup import fake_month, quiet

MONTHS = ["2026-05", "2026-06", "2026-07", "2026-08"]   # July: 2 history months, August: 3


def save_fake_counts(raw: dict[str, pd.DataFrame], folder: Path) -> None:
    """Count every fake month with the real steps and save the tables, as notebook 03 does."""
    for month, rows in raw.items():
        quiet(save_counts, quiet(counts_from_rows, rows), month, folder)


def fake_judged(rows: pd.DataFrame) -> pd.DataFrame:
    """The judged stops of fake raw rows (real cleaning steps)."""
    return quiet(clean_month, rows)[1]


def test_rates_nan_without_history_and_scaled_per_month() -> None:
    """No judged history stops: rate missing, stops per month 0. 6 stops over 3 vs 4 months."""
    counts = pd.DataFrame({"base_stops": [0, 8], "cancelled": [0, 2],
                           "judged_stops": [0, 6], "late_stops": [0, 3]})
    by_level = {level: counts for level in ML_RATE_LEVELS}
    level = ML_RATE_LEVELS[0]
    three = rate_features(by_level, 3)
    assert math.isnan(three[f"{level}_late_rate"].iloc[0])
    assert three[f"{level}_late_rate"].iloc[1] == 0.5
    assert three[f"{level}_stops_per_month"].tolist() == [0, 2]
    assert rate_features(by_level, 4)[f"{level}_stops_per_month"].tolist() == [0, 1.5]


def test_validation_days_by_planned_day() -> None:
    """The last 7 calendar days of July are validation; July 24 is training."""
    day = pd.Series(pd.date_range("2026-07-24", "2026-07-31", freq="D"))
    assert validation_mask(day, "2026-07").tolist() == [False] + [True] * 7


def test_train_type_categories() -> None:
    """A type unseen in training becomes missing; more than 255 types stops the run."""
    training = fake_judged(fake_month("2026-07", 1))
    types = quiet(train_type_categories, training)
    later = training.head(3).copy()
    later["train_type"] = ["RE", "NEW", "ICE"]
    got = quiet(row_features, later, types)["train_type"]
    assert got.isna().tolist() == [False, True, False]

    too_many = pd.DataFrame({"train_type": [f"T{i}" for i in range(256)]})
    try:
        quiet(train_type_categories, too_many)
    except AssertionError:
        pass
    else:
        raise AssertionError("256 train types should have stopped the run")


def test_inputs_ignore_the_months_own_outcomes() -> None:
    """Leakage test: change July's delays (and July's saved counts); July's inputs stay equal."""
    raw = {month: fake_month(month, seed) for seed, month in enumerate(MONTHS)}
    changed = raw["2026-07"].copy()
    changed["delay_in_min"] = changed["delay_in_min"] * 3 + 5     # same rows, other outcomes
    with tempfile.TemporaryDirectory() as folder:
        save_fake_counts(raw, Path(folder))
        judged = fake_judged(raw["2026-07"])
        types = quiet(train_type_categories, judged)
        before = quiet(month_features, judged, MONTHS, "2026-07", Path(folder), types)

        save_fake_counts({"2026-07": changed}, Path(folder))
        after = quiet(month_features, fake_judged(changed), MONTHS, "2026-07", Path(folder), types)
    assert not before["is_late"].equals(after["is_late"])         # the outcomes did change
    assert before[ML_FEATURES].equals(after[ML_FEATURES])
    assert before["lookup_prob"].equals(after["lookup_prob"])


def test_train_and_compare_end_to_end() -> None:
    """Train on fake July, score fake August: same stops for both methods, and the lookup
    column equals task 17's lookup (score_month) on the same rows."""
    raw = {month: fake_month(month, seed) for seed, month in enumerate(MONTHS)}
    with tempfile.TemporaryDirectory() as folder:
        save_fake_counts(raw, Path(folder))
        july_judged = fake_judged(raw["2026-07"])
        types = quiet(train_type_categories, july_judged)
        july = quiet(month_features, july_judged, MONTHS, "2026-07", Path(folder), types)
        base, august_judged = quiet(clean_month, raw["2026-08"])
        august = quiet(month_features, august_judged, MONTHS, "2026-08", Path(folder), types)
        stops, groups = scoring_tables(base, august_judged)
        task17 = quiet(score_month, stops, groups, MONTHS, "2026-08", Path(folder),
                       [Setting("late", "B", 30)])
        path = features_path(Path(folder), "2026-07")        # the notebook trains from disk
        july.to_parquet(path, index=False)
        assert pd.read_parquet(path).equals(july)

    assert august["train_type"].dtype == types                         # still categorical
    assert august[ML_FEATURES[1:]].dtypes.eq("float32").all()
    is_validation = validation_mask(july["day"], "2026-07")
    model = train_model(july, is_validation)
    summary = training_summary(model, july, is_validation)
    assert summary["training_rows"] + summary["validation_rows"] == len(july_judged)
    assert str(summary["first_validation_day"]) == "2026-07-25"      # fake July ends on the 28th
    assert july.loc[~is_validation, "day"].max() < july.loc[is_validation, "day"].min()
    assert len(model.validation_score_) == summary["iterations"] + 1    # early stopping ran
    assert summary["best_iteration"] <= summary["iterations"]
    # The losses sklearn reports are on exactly our rows: every row of July 1-24 trained on
    # (no hidden internal split) and July 25-31 used for early stopping.
    for rows, name in [(~is_validation, "training_log_loss"), (is_validation,
                                                               "validation_log_loss")]:
        expected = sk_log_loss(july.loc[rows, "is_late"], predict(model, july.loc[rows]))
        assert math.isclose(summary[name], expected, rel_tol=1e-6), name

    result = compare_methods(august, predict(model, august))
    methods = result["methods"].set_index("method")
    assert (methods["stops"] == len(august_judged)).all()
    assert result["daily"]["stops"].sum() == len(august_judged)
    assert len(result["daily"]) == 28                                  # fake August has 28 days
    lookup_brier = task17[Setting("late", "B", 30)]["methods"].set_index("start_level").loc[
        LEVELS[0], "brier"]
    assert math.isclose(methods.loc["lookup", "brier"], lookup_brier, rel_tol=1e-12)
    assert methods.loc["lookup", "brier_ratio_to_lookup"] == 1
    assert 0 < methods.loc["ml", "brier"] < 1


if __name__ == "__main__":
    for test in [test_rates_nan_without_history_and_scaled_per_month,
                 test_validation_days_by_planned_day, test_train_type_categories,
                 test_inputs_ignore_the_months_own_outcomes, test_train_and_compare_end_to_end]:
        test()
        print(f"passed: {test.__name__}")
    print("All checks passed")
