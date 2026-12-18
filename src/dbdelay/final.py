"""The September test (task 19): the gate, code controls, data facts and saved predictions.

September is scored once. The gate makes sure the code that scores it is exactly the code
committed and pushed. Code controls can stop the run before any score is shown; data facts
are printed only (rules note 9 drops no day), never a reason to rerun.
"""

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from dbdelay.config import DELAY_COLUMN
from dbdelay.evaluation import planned_day
from dbdelay.lookup import LEVELS, Setting

GATE_PATHS = ["src", "tests", "docs/rules_note.md"]   # the notebook itself is not checked
UPSTREAM = "origin/main"
TYPE_COLUMN = "train_type"
PREDICTION_COLUMNS = ["day", "weekday", "train_type", "is_late", "lookup_prob", "ml_prob"]


# ---------- the gate ----------

def run_git(args: list[str], repo: Path) -> str:
    """Run one git command in the repo folder; a git failure stops the run."""
    done = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)
    return done.stdout.strip()


def check_code_is_committed(repo: Path) -> str:
    """Stop unless src/, tests/ and the rules note have no uncommitted change and every
    commit is pushed. Returns the commit id (code_commit).

    "Pushed" is judged against the local origin/main, i.e. what the last push or fetch
    saw; it does not ask GitHub (the reviewer checks GitHub).
    """
    changed = run_git(["status", "--porcelain", "--", *GATE_PATHS], repo)
    assert not changed, f"Uncommitted changes; commit and push them first:\n{changed}"
    ahead = int(run_git(["rev-list", "--count", f"{UPSTREAM}..HEAD"], repo))
    assert ahead == 0, f"{ahead} commit(s) not pushed to {UPSTREAM}; push first"
    commit = run_git(["rev-parse", "HEAD"], repo)
    print(f"Code is committed and pushed. code_commit = {commit}")
    return commit


# ---------- settings ----------

def chosen_settings(final_settings: pd.DataFrame) -> dict[str, Setting]:
    """The settings chosen on August, per metric, typed like the ones score_month uses."""
    return {str(row.metric): Setting(str(row.metric), str(row.window), int(row.min_stops))
            for row in final_settings.itertuples(index=False)}


# ---------- code controls ----------

def record_control(controls: dict[str, bool], name: str, passed: bool) -> None:
    """Print one code control as OK or MISMATCH (never a score) and keep it for the assert."""
    controls[name] = bool(passed)
    print(f"{name}: {'OK' if passed else 'MISMATCH'}")


def compare_rebuilt_table(old: pd.DataFrame, new: pd.DataFrame) -> dict:
    """Rebuilt table vs a saved one: every column but train_type must be identical;
    train_type is compared by value where the old one is present (the category lists differ).
    """
    assert list(old.columns) == list(new.columns) and len(old) == len(new)
    others = [column for column in old.columns if column != TYPE_COLUMN]
    old_type = old[TYPE_COLUMN].astype(object).to_numpy()
    new_type = new[TYPE_COLUMN].astype(object).to_numpy()
    old_present, new_present = pd.notna(old_type), pd.notna(new_type)
    return {
        "unequal_columns": [column for column in others if not old[column].equals(new[column])],
        "type_differs_where_old_present": int((old_type[old_present]
                                               != new_type[old_present]).sum()),
        "old_missing_new_present": int((~old_present & new_present).sum()),
        "new_missing": int((~new_present).sum()),
    }


def base_breakdown(base: pd.DataFrame, judged: pd.DataFrame) -> dict[str, int]:
    """Base stops, and its three parts counted separately: cancelled, judged, and running
    stops with no delay recorded. The parts must add up to the base."""
    running = ~base["is_cancelled"].astype(bool)
    return {"base": len(base), "cancelled": int((~running).sum()), "judged": len(judged),
            "running_no_delay": int((running & base[DELAY_COLUMN].isna()).sum())}


def lookup_paths_agree(score_month_methods: pd.DataFrame, compare_methods_methods: pd.DataFrame,
                       rel_tol: float = 1e-9) -> bool:
    """The full lookup's Brier from score_month (lookup.py) equals the lookup column's Brier
    from compare_methods (features.py): two code paths, the same stops and history."""
    from_lookup = score_month_methods.set_index("start_level").loc[LEVELS[0], "brier"]
    from_features = compare_methods_methods.set_index("method").loc["lookup", "brier"]
    return bool(np.isclose(from_lookup, from_features, rtol=rel_tol, atol=0))


def daily_stops_add_up(daily: pd.DataFrame, stops: int, by: str | None = None) -> bool:
    """Daily stops add up to the scored stops (for every method, when by names the column)."""
    totals = daily.groupby(by)["stops"].sum() if by else pd.Series([daily["stops"].sum()])
    return bool((totals == stops).all())


# ---------- data facts (printed, never blocking) ----------

def day_facts(base: pd.DataFrame) -> dict:
    """Days with stops and stops per day (lowest day named): September was never checked."""
    per_day = planned_day(base).value_counts().sort_index()
    return {"days_with_stops": len(per_day), "min_stops_per_day": int(per_day.min()),
            "median_stops_per_day": float(per_day.median()),
            "max_stops_per_day": int(per_day.max()),
            "lowest_day": per_day.idxmin().date()}


# ---------- saved predictions ----------

def prediction_table(table: pd.DataFrame, ml_prob: np.ndarray) -> pd.DataFrame:
    """Per scored stop: day, weekday, train type, outcome and both predictions (gitignored),
    so later limitation checks need no retraining."""
    predictions = table[["day", "train_type", "is_late", "lookup_prob"]].copy()
    predictions["weekday"] = predictions["day"].dt.dayofweek
    predictions["ml_prob"] = ml_prob
    return predictions[PREDICTION_COLUMNS]


def predictions_path(folder: Path, month: str) -> Path:
    """File of one month's saved predictions, e.g. ml/test/predictions_2026-09.parquet."""
    return folder / f"predictions_{month}.parquet"
