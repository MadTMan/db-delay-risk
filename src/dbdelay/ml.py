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
    """Lookup (method A) vs ML (method B) on the same stops. Reported only; decides nothing.

    Returns one row per method (scores, Brier ratio to the lookup, the 0.95 bar and the
    daily sign test on the ML row), the daily Brier of both, and both calibration tables.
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
    daily = daily.rename(columns={"brier_a": "brier_lookup", "brier_b": "brier_ml"})
    return {"methods": methods.reset_index(),
            "daily": daily.rename_axis("day").reset_index(),
            "calibration": pd.concat(calibrations, ignore_index=True)}
