"""Gradient boosting for P(late): train, predict, and compare with the lookup (task 18).

Every setting is fixed in config.py (rules note section 12) before any model is trained.
Validation rows serve early stopping only; nothing is tuned or chosen on August.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from dbdelay.config import ML_BRIER_BAR, ML_FEATURES, ML_MODEL_SETTINGS, VALIDATION_DAYS
from dbdelay.evaluation import compare_by_day, prediction_scores, summarise_days
from dbdelay.lookup import alternative_replaces


def validation_mask(day: pd.Series, month: str, days: int = VALIDATION_DAYS) -> np.ndarray:
    """True for rows planned on the last `days` calendar days of the month (a time split)."""
    last_day = pd.Period(month, freq="M").end_time.normalize()
    first_validation_day = last_day - pd.Timedelta(days=days - 1)
    return (day >= first_validation_day).to_numpy()


def train_model(table: pd.DataFrame, is_validation: np.ndarray) -> HistGradientBoostingClassifier:
    """Fit on the earlier days; the validation days only decide when to stop adding trees.

    The model fitted on the earlier days is the final model (no refit on the full month).
    """
    inputs, target = table[ML_FEATURES], table["is_late"]
    model = HistGradientBoostingClassifier(**ML_MODEL_SETTINGS)
    model.fit(inputs[~is_validation], target[~is_validation],
              X_val=inputs[is_validation], y_val=target[is_validation])
    return model


def training_summary(model: HistGradientBoostingClassifier, table: pd.DataFrame,
                     is_validation: np.ndarray) -> dict:
    """Rows, validation days, iterations and losses of the fitted model.

    scikit-learn stores losses as negative scores, with one entry before the first tree.
    It does not roll back: the model keeps the trees added after the best validation loss
    (up to n_iter_no_change of them), so iterations >= best_iteration.
    """
    validation_days = table.loc[is_validation, "day"]
    return {
        "training_rows": int((~is_validation).sum()),
        "validation_rows": int(is_validation.sum()),
        "first_validation_day": validation_days.min().date(),
        "last_validation_day": validation_days.max().date(),
        "iterations": model.n_iter_,
        "best_iteration": int(np.argmax(model.validation_score_)),
        "training_log_loss": float(-model.train_score_[-1]),
        "validation_log_loss": float(-model.validation_score_[-1]),
        "best_validation_log_loss": float(-model.validation_score_.max()),
    }


def predict(model: HistGradientBoostingClassifier, table: pd.DataFrame) -> np.ndarray:
    """Predicted probability of a late departure for every row."""
    assert list(model.classes_) == [False, True], f"unexpected classes {model.classes_}"
    return model.predict_proba(table[ML_FEATURES])[:, 1]


def compare_methods(table: pd.DataFrame, ml_prob: np.ndarray) -> dict[str, pd.DataFrame]:
    """Lookup (method A) vs ML (method B) on the same stops.

    Returns one row per method (scores, Brier ratio to the lookup and rule 1's bar; on the
    ML row also the daily sign test (rule 2) and calibrated_as_well (rule 3)), the daily
    Brier of both, and both calibration tables. ml_wins turns the ML row into the verdict.
    """
    is_late, day = table["is_late"], table["day"]
    probs = {"lookup": table["lookup_prob"],
             "ml": pd.Series(ml_prob, index=table.index)}
    rows, calibrations = [], []
    for method, prob in probs.items():
        scores, calibration = prediction_scores(is_late, prob)
        rows.append({"method": method, **scores})
        calibrations.append(calibration.reset_index().assign(method=method))
    methods = pd.DataFrame(rows).set_index("method")
    methods["brier_ratio_to_lookup"] = methods["brier"] / methods.loc["lookup", "brier"]
    methods["meets_brier_bar"] = methods["brier_ratio_to_lookup"] <= ML_BRIER_BAR

    daily = compare_by_day(is_late, probs["lookup"], probs["ml"], day)
    daily["stops"] = is_late.groupby(day).size()
    sign_test = summarise_days(daily)
    for column, value in {**sign_test, "days": len(daily),
                          "passes_sign_test": alternative_replaces(sign_test["b_wins"],
                                                                   sign_test["wins_needed"])
                          }.items():
        methods.loc["ml", column] = value
    gaps = methods["calibration_gap"]
    methods.loc["ml", "calibrated_as_well"] = gaps["ml"] <= gaps["lookup"]   # equal gaps pass
    daily = daily.rename(columns={"brier_a": "brier_lookup", "brier_b": "brier_ml"})
    return {"methods": methods.reset_index(),
            "daily": daily.rename_axis("day").reset_index(),
            "calibration": pd.concat(calibrations, ignore_index=True)}


# Rules note section 4: machine learning replaces the lookup only if all three hold.
ML_RULES = {
    "meets_brier_bar": f"1. ML Brier <= {ML_BRIER_BAR} x lookup Brier",
    "passes_sign_test": "2. ML wins enough days in the daily sign test",
    "calibrated_as_well": "3. ML calibration gap <= lookup calibration gap",
}


def ml_rule_results(methods: pd.DataFrame) -> dict[str, bool]:
    """Each rule of rules note 4, read from the ML row of compare_methods (plain True/False).

    The lookup row holds no rule values, so only the ML row is read.
    """
    ml_row = methods.set_index("method").loc["ml"]
    results = {}
    for rule in ML_RULES:
        assert ml_row[rule] in (True, False), f"{rule} is {ml_row[rule]!r}, not True or False"
        results[rule] = bool(ml_row[rule])
    return results


def ml_wins(methods: pd.DataFrame) -> bool:
    """The verdict: True only if all three rules hold."""
    return all(ml_rule_results(methods).values())


def verdict_lines(methods: pd.DataFrame) -> list[str]:
    """Each rule with yes/no, then the verdict in one plain line."""
    lines = [f"{ML_RULES[rule]}: {'yes' if passed else 'no'}"
             for rule, passed in ml_rule_results(methods).items()]
    lines.append(f"ML replaces the lookup: {'yes' if ml_wins(methods) else 'no'}")
    return lines
