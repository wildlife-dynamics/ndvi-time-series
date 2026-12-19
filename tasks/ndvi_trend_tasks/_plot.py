from typing import Annotated, Any

import pandas as pd
from ecoscope.platform.annotations import AnyDataFrame  # type: ignore[import-untyped]
from ecoscope.platform.tasks.filter._filter import (
    TimeRange,  # type: ignore[import-untyped]
)
from ecoscope.platform.tasks.results._ecoplot import (  # type: ignore[import-untyped]
    PlotlyJsonSpec,
    PlotOutputType,
    _render_figure,
)
from pydantic import Field
from wt_registry import register

from ecoscope.platform.tasks.analysis._trend_analysis import (  # type: ignore[import-untyped]
    TrendModel,
)

from ._config import TrendSettings
from ._summary import CAVEAT, model_label

_AGG_TEXT = {"month": "monthly mean", "year": "yearly mean", "none": "every image"}


def _fmt(ts) -> str:
    t = pd.Timestamp(ts)
    return f"{t.day} {t.strftime('%b %Y')}"


def trend_subtitle(model: str, settings: TrendSettings, time_range: TimeRange) -> list[str]:
    """Lines printed under the title: model, aggregation, period and the independence caveat."""
    cycle = ", seasonal cycle removed" if settings.remove_seasonal_cycle else ""
    water = ", water masked" if settings.mask_water else ""
    return [
        f"Model: {model.upper()}. Series: {_AGG_TEXT[settings.aggregation]}{cycle}{water}.",
        f"Period: {_fmt(time_range.since)} to {_fmt(time_range.until)}.",
        CAVEAT,
    ]


def trend_figure_spec(
    predictions: pd.DataFrame, title: str, subtitle: list[str], y_title: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Traces (observed points, fitted line, interval band) and layout for the trend chart."""
    df = predictions.sort_values("time")
    x = list(df["time"])
    traces: list[dict[str, Any]] = []
    if "ci_lower" in df.columns and "ci_upper" in df.columns:
        traces.append(
            {
                "type": "scatter",
                "mode": "lines",
                "x": x + x[::-1],
                "y": list(df["ci_upper"]) + list(df["ci_lower"])[::-1],
                "fill": "toself",
                "fillcolor": "rgba(26,152,80,0.2)",
                "line": {"width": 0},
                "name": "Interval",
                "hoverinfo": "skip",
            }
        )
    traces.append(
        {
            "type": "scatter",
            "mode": "markers",
            "x": x,
            "y": list(df["y"]),
            "name": "Observed NDVI",
            "marker": {"size": 5, "color": "#7f7f7f"},
        }
    )
    traces.append(
        {
            "type": "scatter",
            "mode": "lines",
            "x": x,
            "y": list(df["predicted"]),
            "name": "Trend",
            "line": {"color": "#1a9850", "width": 2.5},
        }
    )
    layout: dict[str, Any] = {
        "title": {
            "text": title + "".join(f"<br><sup>{line}</sup>" for line in subtitle),
            "x": 0.02,
            "xanchor": "left",
            "y": 0.97,
            "yanchor": "top",
            "yref": "container",
        },
        "margin": {"t": 70 + 20 * len(subtitle)},
        "xaxis": {"title": {"text": "Date"}},
        "yaxis": {"title": {"text": y_title}},
        "showlegend": True,
    }
    return traces, layout


@register()
def draw_ndvi_trend_chart(
    dataframe: Annotated[
        AnyDataFrame,
        Field(
            description="Predictions from predict_trend_model: y, time, predicted, ci_lower and ci_upper.",
            exclude=True,
        ),
    ],
    model: Annotated[
        TrendModel, Field(description="The trend model that was fitted.", exclude=True)
    ],
    settings: Annotated[
        TrendSettings, Field(description="Series settings, printed under the title.", exclude=True)
    ],
    time_range: Annotated[
        TimeRange, Field(description="The period, printed under the title.", exclude=True)
    ],
    title: Annotated[str, Field(description="Chart title.")] = "NDVI Long-term Trend",
    y_axis_title: Annotated[str, Field(description="Title of the vertical axis.")] = "NDVI",
    output_type: Annotated[
        PlotOutputType,
        Field(description="Whether to return rendered HTML or a Plotly figure JSON spec."),
    ] = "html",
) -> Annotated[str | PlotlyJsonSpec, Field()]:
    """Observed NDVI as points, the fitted trend as a line with its interval band.

    The title is followed by the model, how the series was averaged, the period, and a note that the interval
    understates the uncertainty because neighbouring NDVI values are correlated.
    """
    import plotly.graph_objects as go

    traces, layout = trend_figure_spec(
        dataframe,  # type: ignore[arg-type]
        title,
        trend_subtitle(model_label(model), settings, time_range),
        y_axis_title,
    )
    fig = go.Figure(data=traces, layout=layout)
    return _render_figure(fig, output_type, None)
