"""Where the monthly data files live, and loading one month by planned day."""

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from dbdelay.config import DATA_DIR, MONTHS


def month_path(month: str) -> Path:
    """Path of the Parquet file for one month, e.g. "2026-07"."""
    if month not in MONTHS:
        raise ValueError(f"Unknown month {month!r}; expected one of {MONTHS}")
    return DATA_DIR / f"data-{month}.parquet"


def month_file(folder: Path, stem: str, extension: str, month: str) -> Path:
    """Output path with the month in its name, e.g. late_rate_by_train_type_2026-07.csv."""
    return folder / f"{stem}_{month}.{extension}"


def neighbour_months(month: str) -> list[str]:
    """The months just before and after, if their files exist (no March, no October)."""
    position = MONTHS.index(month)
    return [MONTHS[i] for i in (position - 1, position + 1) if 0 <= i < len(MONTHS)]


def planned_in_month(month: str) -> ds.Expression:
    """Parquet filter: rows whose planned day falls in the month.

    Same rule as evaluation.planned_day: the planned departure, or the planned
    arrival when there is no planned departure (final stops).
    """
    start = pd.Period(month, freq="M").start_time
    end = start + pd.offsets.MonthBegin(1)
    departure = ds.field("departure_planned_time")
    arrival = ds.field("arrival_planned_time")
    departs_in_month = (departure >= start) & (departure < end)
    arrives_in_month = departure.is_null() & (arrival >= start) & (arrival < end)
    return departs_in_month | arrives_in_month


def no_planned_time() -> ds.Expression:
    """Parquet filter: rows with neither a planned departure nor a planned arrival."""
    return ds.field("departure_planned_time").is_null() & ds.field("arrival_planned_time").is_null()


def load_month(month: str, columns: list[str] | None = None) -> pd.DataFrame:
    """Load one month by planned day, not by file (rules note, section 10).

    Takes file M's rows planned in M, plus the neighbour files' rows planned in M.
    File M also keeps its rows with no planned time at all: they belong to no day,
    and the cleaning step removes and counts them. Only the matching rows of the
    neighbour files are read, thanks to the Parquet filter.
    """
    in_month = planned_in_month(month)
    own_path = month_path(month)
    own = pq.read_table(own_path, columns=columns, filters=in_month | no_planned_time())
    file_rows = pq.ParquetFile(own_path).metadata.num_rows
    print(f"Rows in the {month} file:              {file_rows:,}")
    print(f"Moved out (planned in another month): {file_rows - own.num_rows:,}")

    tables = [own]  # own file first, so "keep the first copy" later prefers it
    for neighbour in neighbour_months(month):
        rows = pq.read_table(month_path(neighbour), columns=columns, filters=in_month)
        print(f"Moved in from the {neighbour} file:       {rows.num_rows:,}")
        tables.append(rows)

    month_rows = pa.concat_tables(tables)
    print(f"Rows in month {month} (planned day):  {month_rows.num_rows:,}")
    return month_rows.to_pandas()
