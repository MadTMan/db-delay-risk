"""Tests for the final figures (task 20), on tiny made-up tables only. No real CSVs, no data/."""
import matplotlib
import matplotlib.colors

matplotlib.use("Agg")   # draw without a screen; must come before the figures import

import pandas as pd
from matplotlib.figure import Figure

from dbdelay.figures import (
    LADDER_LABELS, LOOKUP_COLOR, ML_COLOR, ML_LABEL, SQUARE_FIGURE_SIZE, calibration_chart,
    daily_gap_chart, method_ladder,
)

MONTH = "2026-09"


def fake_methods() -> pd.DataFrame:
    """Five lookup levels, naive Brier 0.20, lookup (finest level) 0.16."""
    return pd.DataFrame({
        "start_level": ["service_station_daytype", "service_station", "type_station", "type", "overall"],
        "brier": [0.16, 0.17, 0.18, 0.19, 0.20],
        "stops": [1000] * 5,
    })


def fake_compare() -> pd.DataFrame:
    """Lookup 0.16 and ML 0.152."""
    return pd.DataFrame({"method": ["lookup", "ml"], "brier": [0.16, 0.152], "stops": [1000, 1000]})


def all_text(fig: Figure) -> list[str]:
    """Every text drawn on the figure's axes (labels and annotations)."""
    return [text.get_text() for text in fig.axes[0].texts]


def test_method_ladder() -> None:
    """Six bars in order, ML bar orange, computed labels, the ML bar line and a title."""
    fig = method_ladder(fake_methods(), fake_compare(), MONTH)
    ax = fig.axes[0]
    bars = ax.containers[0]
    assert isinstance(fig, Figure)
    assert len(bars) == 6
    labels = [tick.get_text() for tick in ax.get_yticklabels()]
    assert labels == list(LADDER_LABELS.values()) + [ML_LABEL]
    widths = [round(bar.get_width(), 6) for bar in bars]
    assert widths == [0.0, 5.0, 10.0, 15.0, 20.0, 24.0]           # (1 - brier / 0.20) x 100
    assert matplotlib.colors.to_hex(bars[-1].get_facecolor()) == ML_COLOR
    texts = all_text(fig)
    assert "baseline" in texts
    assert "24.0% (5.0% better than the lookup)" in texts         # 1 - 0.152 / 0.16 = 5%
    assert "ML had to be 5% better\nthan the lookup: here" in texts
    bar_line = ax.lines[0].get_xdata()[0]
    assert round(bar_line, 6) == 24.0                             # 1 - 0.95 x 0.16 / 0.20
    assert ax.get_title("left") == "A lookup of past late rates did most of the work"
    assert "September 2026, 0.0M stops" in all_text(fig)[0]


def test_calibration_chart() -> None:
    """Diagonal plus one line per method, square axes 0-1, legend, two direct labels."""
    calibration = pd.DataFrame({
        "bin": [0, 1, 0, 1],
        "mean_prob": [0.1, 0.8, 0.12, 0.7],
        "share_event": [0.1, 0.7, 0.11, 0.75],
        "method": ["lookup", "lookup", "ml", "ml"],
    })
    fig = calibration_chart(calibration, MONTH)
    ax = fig.axes[0]
    assert isinstance(fig, Figure)
    assert len(ax.lines) == 3                                     # diagonal, lookup, ML
    assert ax.get_xlim() == (0, 1) and ax.get_ylim() == (0, 1)
    assert tuple(fig.get_size_inches()) == SQUARE_FIGURE_SIZE
    assert ax.get_legend() is not None
    texts = all_text(fig)
    assert {"perfect", "Lookup", "Machine learning"} <= set(texts)
    assert "2 bins" in texts[0]
    assert ax.get_title("left") == "Both are close to honest; the lookup is too sure at the top"


def test_daily_gap_chart() -> None:
    """One bar per day, sign sets the color, won days counted from the data, weekend shaded."""
    daily = pd.DataFrame({
        "day": ["2026-09-04", "2026-09-05", "2026-09-06", "2026-09-07"],   # Fri, Sat, Sun, Mon
        "brier_lookup": [0.10, 0.10, 0.10, 0.10],
        "gap": [0.001, -0.002, 0.003, 0.004],
    })
    fig = daily_gap_chart(daily, MONTH)
    ax = fig.axes[0]
    bars = ax.containers[0]
    assert isinstance(fig, Figure)
    assert len(bars) == 4
    assert [round(bar.get_height(), 6) for bar in bars] == [1.0, -2.0, 3.0, 4.0]
    colors = [matplotlib.colors.to_hex(bar.get_facecolor()) for bar in bars]
    assert colors[0] == ML_COLOR and colors[1] != ML_COLOR
    weekend_bands = len(ax.patches) - len(bars)
    assert weekend_bands == 2
    assert ax.get_title("left") == "ML won 3 of 4 days, by small margins"
    assert "ML better ↑ / lookup better ↓" in ax.get_ylabel()
    assert len(ax.lines) == 1                                     # zero line only: no tiny days
    assert "Dot" not in all_text(fig)[0]


def test_daily_gap_dots_for_tiny_days() -> None:
    """A day with |gain| < NEAR_ZERO_PERCENT keeps its bar and gets a dot in its color."""
    daily = pd.DataFrame({
        "day": ["2026-09-07", "2026-09-08", "2026-09-09"],
        "brier_lookup": [0.10, 0.10, 0.10],
        "gap": [0.00001, -0.00002, 0.003],                       # 0.01%, -0.02%, 3%
    })
    fig = daily_gap_chart(daily, MONTH)
    ax = fig.axes[0]
    assert len(ax.containers[0]) == 3                             # bar heights unchanged
    dots = ax.lines[1:]                                           # after the zero line
    assert [matplotlib.colors.to_hex(dot.get_color()) for dot in dots] == [ML_COLOR, LOOKUP_COLOR]
    assert "Dot = a win too small to see" in all_text(fig)[0]


if __name__ == "__main__":
    test_method_ladder()
    test_calibration_chart()
    test_daily_gap_chart()
    test_daily_gap_dots_for_tiny_days()
    print("All figure tests passed.")
