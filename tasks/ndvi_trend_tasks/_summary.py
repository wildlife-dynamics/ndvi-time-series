from typing import Annotated, Any, cast

import numpy as np
import pandas as pd
from ecoscope.platform.annotations import AnyDataFrame  # type: ignore[import-untyped]
from pydantic import Field
from wt_registry import register

from ecoscope.platform.tasks.analysis._trend_analysis import (  # type: ignore[import-untyped]
    TrendModel,
)

from ._config import TrendSettings

CAVEAT = (
    "Neighbouring NDVI values are strongly correlated, so the interval is narrower than the real uncertainty."
)

_COLUMNS = [
    "name",
    "model",
    "aggregation",
    "period_start",
    "period_end",
    "observations",
    "fitted_start",
    "fitted_end",
    "fitted_end_lower",
    "fitted_end_upper",
    "change",
    "change_per_year",
    "r_squared",
]


def model_label(model: Any) -> str:
    """Short name of a trend model object: linear, gam or gamm."""
    label = getattr(model, "model", None)
    return str(label) if label else type(model).__name__


def summarize_one(
    name: str,
    series: pd.DataFrame,
    predictions: pd.DataFrame,
    model: str,
    aggregation: str,
) -> dict:
    """One summary row from a region's series and its fitted predictions.

    Change per year is the least-squares slope of the fitted values against time, in NDVI units per year. For a
    straight line this is its slope. For a GAM or GAMM it describes the whole period, so a steep bend at the very
    end of the curve does not dominate it. Change is the plain difference between the fitted end and start values.
    """
    pred = predictions.dropna(subset=["predicted"]).sort_values("time")
    row: dict = {
        "name": name,
        "model": model,
        "aggregation": aggregation,
        "observations": int(series["value"].notna().sum()) if len(series) else 0,
    }
    if pred.empty:
        return {**row, **{c: np.nan for c in _COLUMNS if c not in row}}
    first, last = pred.iloc[0], pred.iloc[-1]
    years = (pd.Timestamp(last["time"]) - pd.Timestamp(first["time"])).days / 365.25
    change = float(last["predicted"] - first["predicted"])
    slope = np.nan
    if years > 0:
        t_years = (pd.to_datetime(pred["time"]) - pd.Timestamp(first["time"])).dt.days.to_numpy(dtype=float) / 365.25
        slope = float(np.polyfit(t_years, pred["predicted"].to_numpy(dtype=float), 1)[0])
    observed = pred["y"].to_numpy(dtype=float) if "y" in pred.columns else None
    r_squared = np.nan
    if observed is not None and len(observed) > 1:
        ss_tot = float(np.nansum((observed - np.nanmean(observed)) ** 2))
        ss_res = float(np.nansum((observed - pred["predicted"].to_numpy()) ** 2))
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return {
        **row,
        "period_start": pd.Timestamp(first["time"]).date().isoformat(),
        "period_end": pd.Timestamp(last["time"]).date().isoformat(),
        "fitted_start": float(first["predicted"]),
        "fitted_end": float(last["predicted"]),
        "fitted_end_lower": float(last["ci_lower"]) if "ci_lower" in pred else np.nan,
        "fitted_end_upper": float(last["ci_upper"]) if "ci_upper" in pred else np.nan,
        "change": change,
        "change_per_year": slope,
        "r_squared": r_squared,
    }


@register()
def summarize_ndvi_trend(
    inputs: Annotated[
        list[Any],
        Field(
            description="[series, predictions] for one region: the aggregated series, then the fitted predictions.",
            exclude=True,
        ),
    ],
    model: Annotated[
        TrendModel, Field(description="The trend model that was fitted.", exclude=True)
    ],
    settings: Annotated[
        TrendSettings,
        Field(description="Aggregation settings.", exclude=True),
    ],
) -> Annotated[AnyDataFrame, Field(description="One row for the region.")]:
    """One row per region: model, period, observations, fitted NDVI at start and end, change and change per year."""
    series, predictions = inputs[0], inputs[1]
    name = str(series["name"].iloc[0]) if len(series) else ""
    row = summarize_one(
        name, series, predictions, model_label(model), settings.aggregation
    )
    return cast(AnyDataFrame, pd.DataFrame([row], columns=_COLUMNS))
