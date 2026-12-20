"""The final figures (task 20): three charts of the September result for P(late).

Each chart function takes small result tables and returns a matplotlib Figure. No function
reads or saves a file; the notebook does that. Every number shown is computed from the tables.
"""
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.transforms import offset_copy

from dbdelay.config import ML_BRIER_BAR

FIGURE_SIZE = (8, 4.5)        # inches; with DPI gives 1200 x 675 px
SQUARE_FIGURE_SIZE = (7.2, 7.2)   # chart B (square plot): 1080 x 1080 px
DPI = 150
LOOKUP_COLOR = "#257de0"
ML_COLOR = "#f47230"
OTHER_COLOR = "#b3b3b3"
TEXT_COLOR = "#191919"
MUTED_TEXT_COLOR = "#666666"
GRID_COLOR = "#e6e6e6"
WEEKEND_COLOR = "#f2f2f2"     # weekend band in chart C (lighter than the grid, so grid lines stay visible)
BACKGROUND_COLOR = "white"

# Sizes in points (matplotlib's unit; 1 pt = DPI / 72 px).
LINE_WIDTH = 2                # data lines
THIN_LINE_WIDTH = 1           # grid, zero line, diagonal, the ML bar line
MARKER_SIZE = 8
TITLE_SIZE = 13
SUBTITLE_SIZE = 9.5
LABEL_SIZE = 9
LABEL_OFFSET_POINTS = 4       # gap between a bar end or point and its label
X_ROOM = 1.4                  # chart A x axis ends at 1.4 x the ML bar line, room for the ML label
TITLE_PAD_POINTS = 24          # room between the title and the plot, for the subtitle
SUBTITLE_OFFSET_POINTS = 8    # subtitle height above the plot
DIRECT_LABEL_OFFSET_POINTS = 8   # chart B: line-end labels sit this far from the last point
BAR_HEIGHT = 0.6              # chart A, share of a row
BAR_WIDTH = 0.7               # chart C, share of a day
MILLION = 1_000_000
NEAR_ZERO_PERCENT = 0.05      # chart C: a day with |gain| below this gets a dot, its bar is too small to see
NEAR_ZERO_MARKER_SIZE = 4
NEAR_ZERO_OFFSET_POINTS = 4   # dot sits this far above (ML) or below (lookup) the zero line

NAIVE_LEVEL = "overall"
LOOKUP_LEVEL = "service_station_daytype"
# Chart A rows, top to bottom: start_level -> label (the method column is blank on some rows).
LADDER_LABELS = {
    "overall": "One overall rate",
    "type": "Train type",
    "type_station": "Train type x station",
    "service_station": "Service x station",
    "service_station_daytype": "Lookup with fallback",
}
ML_LABEL = "Machine learning"
METHOD_COLORS = {"lookup": LOOKUP_COLOR, "ml": ML_COLOR}
METHOD_NAMES = {"lookup": "Lookup", "ml": ML_LABEL}
WEEKEND_DAYS = (5, 6)         # Saturday, Sunday (pandas dayofweek)


def month_name(month: str) -> str:
    """'2026-09' -> 'September 2026'."""
    return pd.Period(month, freq="M").strftime("%B %Y")


def new_chart(title: str, subtitle: str,
              size: tuple[float, float] = FIGURE_SIZE) -> tuple[Figure, Axes]:
    """Shared style: white figure of the given size, left title and muted subtitle, no top/right
    spines, solid light grid behind the marks."""
    fig = Figure(figsize=size, dpi=DPI, layout="constrained", facecolor=BACKGROUND_COLOR)
    ax = fig.subplots()
    ax.set_facecolor(BACKGROUND_COLOR)
    ax.set_title(title, loc="left", color=TEXT_COLOR, fontsize=TITLE_SIZE, fontweight="bold",
                 pad=TITLE_PAD_POINTS)
    ax.annotate(subtitle, xy=(0, 1), xycoords="axes fraction", xytext=(0, SUBTITLE_OFFSET_POINTS),
                textcoords="offset points", ha="left", va="bottom",
                color=MUTED_TEXT_COLOR, fontsize=SUBTITLE_SIZE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED_TEXT_COLOR)
    ax.tick_params(colors=MUTED_TEXT_COLOR, labelcolor=TEXT_COLOR, labelsize=LABEL_SIZE)
    ax.set_axisbelow(True)
    ax.grid(color=GRID_COLOR, linewidth=THIN_LINE_WIDTH, linestyle="-")
    return fig, ax


def method_ladder(methods: pd.DataFrame, ml_compare: pd.DataFrame, month: str) -> Figure:
    """Chart A: % lower Brier than one overall late rate, per lookup level and for ML.

    methods: final_methods rows for metric "late" (columns start_level, brier, stops).
    ml_compare: final_ml_compare (column method with "lookup" and "ml"; brier, stops).
    """
    brier = methods.set_index("start_level")["brier"]
    compare = ml_compare.set_index("method")
    naive, lookup, ml = brier[NAIVE_LEVEL], brier[LOOKUP_LEVEL], compare.loc["ml", "brier"]

    labels = list(LADDER_LABELS.values()) + [ML_LABEL]
    gains = [(1 - brier[level] / naive) * 100 for level in LADDER_LABELS] + [(1 - ml / naive) * 100]
    colors = [LOOKUP_COLOR if level == LOOKUP_LEVEL else OTHER_COLOR for level in LADDER_LABELS]
    colors.append(ML_COLOR)
    ml_vs_lookup = (1 - ml / lookup) * 100
    bar_needed = (1 - ML_BRIER_BAR * lookup / naive) * 100
    stops = compare.loc["ml", "stops"]

    fig, ax = new_chart(
        "A lookup of past late rates did most of the work",
        f"{month_name(month)}, {stops / MILLION:.1f}M stops. "
        "Improvement over one overall late rate (Brier score)",
    )
    ax.grid(axis="y", visible=False)
    positions = range(len(labels))
    ax.barh(positions, gains, color=colors, height=BAR_HEIGHT)
    ax.set_yticks(list(positions), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, bar_needed * X_ROOM)
    ax.set_xlabel("% lower Brier than one overall late rate", color=TEXT_COLOR, fontsize=LABEL_SIZE)

    texts = ["baseline"] + [f"{gain:.1f}%" for gain in gains[1:]]
    texts[-1] = f"{gains[-1]:.1f}% ({ml_vs_lookup:.1f}% better than the lookup)"
    for position, gain, text in zip(positions, gains, texts):
        ax.annotate(text, xy=(gain, position), xytext=(LABEL_OFFSET_POINTS, 0),
                    textcoords="offset points", ha="left", va="center", color=TEXT_COLOR,
                    fontsize=LABEL_SIZE, zorder=4,
                    bbox={"facecolor": BACKGROUND_COLOR, "edgecolor": "none", "pad": 1})

    ax.axvline(bar_needed, color=TEXT_COLOR, linewidth=THIN_LINE_WIDTH, zorder=3)
    # Label at the top of the line, to its right, so it does not read as part of a row.
    ax.annotate(f"ML had to be {(1 - ML_BRIER_BAR) * 100:.0f}% better\nthan the lookup: here",
                xy=(bar_needed, 1), xycoords=ax.get_xaxis_transform(),
                xytext=(LABEL_OFFSET_POINTS, 0), textcoords="offset points",
                ha="left", va="top", color=TEXT_COLOR, fontsize=LABEL_SIZE)
    return fig


def calibration_chart(calibration: pd.DataFrame, month: str) -> Figure:
    """Chart B: predicted probability vs actual share late per bin, lookup and ML.

    calibration: final_ml_calibration in long format (bin, mean_prob, share_event, method).
    """
    bins = calibration.groupby("method")["bin"].nunique().max()
    fig, ax = new_chart(
        "Both are close to honest; the lookup is too sure at the top",
        f"{month_name(month)}, {bins} bins. Points below the diagonal = predicted too high",
        size=SQUARE_FIGURE_SIZE,
    )
    ax.plot([0, 1], [0, 1], color=OTHER_COLOR, linewidth=THIN_LINE_WIDTH)
    ax.annotate("perfect", xy=(0.5, 0.5), xytext=(-LABEL_OFFSET_POINTS, LABEL_OFFSET_POINTS),
                textcoords="offset points", rotation=45, rotation_mode="anchor",
                ha="center", va="bottom", color=MUTED_TEXT_COLOR, fontsize=LABEL_SIZE)

    ends = {}
    for method, color in METHOD_COLORS.items():
        rows = calibration[calibration["method"] == method].sort_values("bin")
        ax.plot(rows["mean_prob"], rows["share_event"], color=color, linewidth=LINE_WIDTH,
                marker="o", markersize=MARKER_SIZE, label=METHOD_NAMES[method])
        ends[method] = (rows["mean_prob"].iloc[-1], rows["share_event"].iloc[-1])

    # Direct labels at the last points: the higher end gets its label above, the other below.
    highest = max(ends, key=lambda method: ends[method][1])
    for method, (x, y) in ends.items():
        above = method == highest
        ax.annotate(METHOD_NAMES[method], xy=(x, y),
                    xytext=(DIRECT_LABEL_OFFSET_POINTS,
                            DIRECT_LABEL_OFFSET_POINTS if above else -DIRECT_LABEL_OFFSET_POINTS),
                    textcoords="offset points", ha="left", va="bottom" if above else "top",
                    color=TEXT_COLOR, fontsize=LABEL_SIZE)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("Predicted probability of being late", color=TEXT_COLOR, fontsize=LABEL_SIZE)
    ax.set_ylabel("Actual share late", color=TEXT_COLOR, fontsize=LABEL_SIZE)
    ax.legend(loc="upper left", frameon=False, labelcolor=TEXT_COLOR, fontsize=LABEL_SIZE)
    return fig


def daily_gap_chart(daily: pd.DataFrame, month: str) -> Figure:
    """Chart C: per day, % lower Brier for ML than the lookup (positive = ML better).

    daily: final_ml_daily_brier (day, brier_lookup, gap), gap = lookup Brier - ML Brier.
    """
    days = pd.to_datetime(daily["day"])
    gain = daily["gap"] / daily["brier_lookup"] * 100
    ml_won = int((daily["gap"] > 0).sum())
    near_zero = gain.abs() < NEAR_ZERO_PERCENT
    subtitle = f"{month_name(month)}. Shaded = weekend"
    if near_zero.any():
        subtitle += ". Dot = a win too small to see"
    fig, ax = new_chart(f"ML won {ml_won} of {len(daily)} days, by small margins", subtitle)
    ax.grid(axis="x", visible=False)
    positions = list(range(len(daily)))
    for position, day in zip(positions, days):
        if day.dayofweek in WEEKEND_DAYS:
            ax.axvspan(position - 0.5, position + 0.5, color=WEEKEND_COLOR, linewidth=0, zorder=0)
    ax.bar(positions, gain, color=[ML_COLOR if value > 0 else LOOKUP_COLOR for value in gain],
           width=BAR_WIDTH, zorder=2)
    ax.axhline(0, color=TEXT_COLOR, linewidth=THIN_LINE_WIDTH, zorder=3)
    for position, value, tiny in zip(positions, gain, near_zero):
        if tiny:   # bar too small to see: a dot just above (ML better) or below (lookup better) zero
            shift = NEAR_ZERO_OFFSET_POINTS if value > 0 else -NEAR_ZERO_OFFSET_POINTS
            ax.plot(position, 0, marker="o", markersize=NEAR_ZERO_MARKER_SIZE, linestyle="none",
                    color=ML_COLOR if value > 0 else LOOKUP_COLOR, zorder=4,
                    transform=offset_copy(ax.transData, fig=fig, y=shift, units="points"))
    ax.set_xticks(positions, [str(day.day) for day in days])
    ax.set_xlim(-0.5, len(daily) - 0.5)
    ax.set_xlabel(f"Day of {month_name(month)}", color=TEXT_COLOR, fontsize=LABEL_SIZE)
    ax.set_ylabel("% lower Brier for ML that day\nML better ↑ / lookup better ↓",
                  color=TEXT_COLOR, fontsize=LABEL_SIZE)
    return fig
