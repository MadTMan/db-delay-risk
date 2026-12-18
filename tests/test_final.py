"""Fake-data tests for the September test (task 19): verdict, gate, controls, end to end.

They never read data/. The gate test uses a throwaway git repo in a temporary folder.
Run with:  python tests/test_final.py
"""

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from dbdelay.config import ML_DIR, ML_TEST_DIR
from dbdelay.counts import clean_month
from dbdelay.features import features_path, month_features, train_type_categories
from dbdelay.final import (
    base_breakdown, check_code_is_committed, chosen_settings, compare_rebuilt_table,
    daily_stops_add_up, lookup_paths_agree, prediction_table,
)
from dbdelay.lookup import combine, score_month, scoring_tables
from dbdelay.ml import (
    ML_RULES, compare_methods, ml_wins, predict, train_model, validation_mask, verdict_lines,
)
from test_lookup import fake_month, quiet
from test_ml import save_fake_counts

MONTHS = ["2026-06", "2026-07", "2026-08", "2026-09"]
FAKE_IDENTITY = ["-c", "user.name=test", "-c", "user.email=test@example.com"]


def fake_scored_table(days: int = 30, seed: int = 0) -> pd.DataFrame:
    """A table as compare_methods needs it: outcome, day and the lookup prediction."""
    rng = np.random.default_rng(seed)
    day = pd.Timestamp("2026-09-01") + pd.to_timedelta(np.repeat(np.arange(days), 20), unit="D")
    return pd.DataFrame({"is_late": rng.random(len(day)) < 0.3, "day": day,
                         "lookup_prob": 0.5})


def test_ml_wins_needs_all_three_rules() -> None:
    """Perfect ML passes all three; switching off any one rule makes the verdict "no"."""
    table = fake_scored_table()
    methods = compare_methods(table, table["is_late"].to_numpy(dtype=float))["methods"]
    assert ml_wins(methods) and verdict_lines(methods)[-1] == "ML replaces the lookup: yes"
    for rule in ML_RULES:
        failed = methods.copy()
        failed.loc[failed["method"] == "ml", rule] = False
        assert not ml_wins(failed), rule
        assert verdict_lines(failed)[-1] == "ML replaces the lookup: no"


def test_equal_calibration_passes_rule_three() -> None:
    """ML = lookup: equal gaps pass rule 3 ("at least as well"); ratio 1 fails rule 1; all
    days tie, so the sign test fails; the verdict is no."""
    table = fake_scored_table()
    methods = compare_methods(table, table["lookup_prob"].to_numpy())["methods"]
    ml_row = methods.set_index("method").loc["ml"]
    assert ml_row["calibrated_as_well"] and not ml_row["meets_brier_bar"]
    assert ml_row["days_decided"] == 0 and not ml_row["passes_sign_test"]
    assert not ml_wins(methods)


def git(repo: Path, *args: str) -> None:
    """Run git in a throwaway repo with a fake identity."""
    subprocess.run(["git", *FAKE_IDENTITY, *args], cwd=repo, check=True, capture_output=True)


def test_gate_stops_on_dirty_or_unpushed_code() -> None:
    """Clean and pushed passes; a changed file in src/ stops; an unpushed commit stops."""
    with tempfile.TemporaryDirectory() as folder:
        origin, repo = Path(folder) / "origin.git", Path(folder) / "repo"
        subprocess.run(["git", "init", "--bare", "-b", "main", str(origin)], check=True,
                       capture_output=True)
        subprocess.run(["git", "clone", str(origin), str(repo)], check=True,
                       capture_output=True)
        (repo / "src").mkdir()
        (repo / "src" / "code.py").write_text("x = 1\n")
        git(repo, "checkout", "-b", "main")
        git(repo, "add", "src/code.py")
        git(repo, "commit", "-m", "first")
        git(repo, "push", "-u", "origin", "main")
        assert len(quiet(check_code_is_committed, repo)) == 40       # passes, returns the id

        (repo / "src" / "code.py").write_text("x = 2\n")
        assert stops(repo), "a changed file in src/ must stop the gate"
        git(repo, "commit", "-am", "second")                          # committed, not pushed
        assert stops(repo), "an unpushed commit must stop the gate"
        git(repo, "push")
        quiet(check_code_is_committed, repo)                          # passes again


def stops(repo: Path) -> bool:
    """True if the gate stops the run for this repo."""
    try:
        quiet(check_code_is_committed, repo)
    except AssertionError:
        return True
    return False


def test_test_tables_never_go_to_ml_dir() -> None:
    """Task 19's tables have their own folder, so task 18's files are never overwritten."""
    assert ML_TEST_DIR.parent == ML_DIR
    assert features_path(ML_TEST_DIR, "2026-08") != features_path(ML_DIR, "2026-08")


def test_compare_rebuilt_table() -> None:
    """Old type missing, new present: counted, not a difference; other columns must match."""
    old = pd.DataFrame({"train_type": pd.Categorical(["RE", None, "S"], categories=["RE", "S"]),
                        "planned_hour": [1.0, np.nan, 3.0]})
    new = old.assign(train_type=pd.Categorical(["RE", "NEW", "S"],
                                               categories=["NEW", "RE", "S"]))
    result = compare_rebuilt_table(old, new)
    assert result == {"unequal_columns": [], "type_differs_where_old_present": 0,
                      "old_missing_new_present": 1, "new_missing": 0}
    assert compare_rebuilt_table(old, new.assign(planned_hour=[1.0, 2.0, 3.0]))[
        "unequal_columns"] == ["planned_hour"]


def test_september_end_to_end() -> None:
    """The notebook 07 steps on fake months: August rebuilt with its own types, September
    scored by both code paths, the controls the notebook asserts all hold."""
    raw = {month: fake_month(month, seed) for seed, month in enumerate(MONTHS)}
    raw["2026-09"].loc[::50, "delay_in_min"] = np.nan                 # running, no delay
    final_settings = pd.DataFrame({"metric": ["late", "cancel"], "window": ["B", "B"],
                                   "min_stops": [30, 100]})
    settings = chosen_settings(final_settings)
    with tempfile.TemporaryDirectory() as folder:
        save_fake_counts({m: raw[m] for m in MONTHS[:-1]}, Path(folder))   # no September counts
        august_judged = quiet(clean_month, raw["2026-08"])[1]
        august_types = quiet(train_type_categories, august_judged)
        august = quiet(month_features, august_judged, MONTHS, "2026-08", Path(folder),
                       august_types)
        base, judged = quiet(clean_month, raw["2026-09"])
        stops_table, groups = scoring_tables(base, judged)
        september = quiet(month_features, judged, MONTHS, "2026-09", Path(folder), august_types)
        results = quiet(score_month, stops_table, groups, MONTHS, "2026-09", Path(folder),
                        list(settings.values()))

    parts = base_breakdown(base, judged)
    assert parts["running_no_delay"] > 0
    assert parts["base"] == parts["cancelled"] + parts["judged"] + parts["running_no_delay"]

    is_validation = validation_mask(august["day"], "2026-08")
    model = train_model(august, is_validation)
    ml_prob = predict(model, september)
    compared = compare_methods(september, ml_prob)
    assert lookup_paths_agree(results[settings["late"]]["methods"], compared["methods"])
    assert daily_stops_add_up(compared["daily"], len(judged))
    daily = combine(results, "daily")
    assert daily_stops_add_up(daily[daily["metric"] == "late"], len(judged), by="start_level")
    assert daily_stops_add_up(daily[daily["metric"] == "cancel"], len(base), by="start_level")
    assert isinstance(ml_wins(compared["methods"]), bool)

    predictions = prediction_table(september, ml_prob)
    assert len(predictions) == len(judged) and predictions["weekday"].between(0, 6).all()


if __name__ == "__main__":
    for test in [test_ml_wins_needs_all_three_rules, test_equal_calibration_passes_rule_three,
                 test_gate_stops_on_dirty_or_unpushed_code, test_test_tables_never_go_to_ml_dir,
                 test_compare_rebuilt_table, test_september_end_to_end]:
        test()
        print(f"passed: {test.__name__}")
    print("All checks passed")
