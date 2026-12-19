from typing import Annotated, cast

import pandas as pd
from ecoscope.platform.annotations import AnyDataFrame  # type: ignore[import-untyped]
from pydantic import Field
from wt_registry import register

from ._config import TrendSettings

_COLUMNS = ["name", "time", "value", "observations"]


def remove_seasonal_cycle(df: pd.DataFrame) -> pd.DataFrame:
    """Subtract each region's average for the same calendar month from every value."""
    out = df.copy()
    month = out["time"].dt.month
    climatology = out.groupby(["name", month])["value"].transform("mean")
    out["value"] = out["value"] - climatology
    return out


def aggregate_series(
    df: pd.DataFrame, aggregation: str, remove_cycle: bool
) -> pd.DataFrame:
    """Prepare one or more regions' NDVI series for the trend fit.

    Missing values are dropped. If remove_cycle is on, the same-month average is subtracted first, then the
    values are averaged per month or per year (or kept as they are). Times are the first day of each period,
    as UTC dates without a timezone, which is what the trend fit expects.
    """
    if aggregation not in ("month", "year", "none"):
        raise ValueError(f"Unknown aggregation: {aggregation!r}")
    data = df[["name", "time", "value"]].dropna(subset=["value"]).copy()
    data["time"] = pd.to_datetime(data["time"], utc=True).dt.tz_localize(None)
    if data.empty:
        return pd.DataFrame(columns=_COLUMNS)
    if remove_cycle:
        data = remove_seasonal_cycle(data)

    if aggregation == "none":
        data["observations"] = 1
        return data[_COLUMNS].sort_values(["name", "time"]).reset_index(drop=True)

    period = data["time"].dt.to_period("M" if aggregation == "month" else "Y")
    data["period_start"] = period.dt.start_time
    grouped = (
        data.groupby(["name", "period_start"], sort=True)["value"]
        .agg(["mean", "size"])
        .reset_index()
        .rename(columns={"period_start": "time", "mean": "value", "size": "observations"})
    )
    return grouped[_COLUMNS].reset_index(drop=True)


@register()
def aggregate_ndvi_series(
    df: Annotated[
        AnyDataFrame,
        Field(
            description="Output of get_ndvi_series: name, time and value.", exclude=True
        ),
    ],
    settings: Annotated[
        TrendSettings,
        Field(description="Aggregation and seasonal-cycle settings.", exclude=True),
    ],
) -> Annotated[
    AnyDataFrame, Field(description="name, time, value and observations per period.")
]:
    """Average the NDVI series per month or year, optionally after removing the seasonal cycle."""
    return cast(
        AnyDataFrame,
        aggregate_series(
            df, settings.aggregation, settings.remove_seasonal_cycle  # type: ignore[arg-type]
        ),
    )
