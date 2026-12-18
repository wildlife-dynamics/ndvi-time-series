from typing import Annotated, Literal

from pydantic import BaseModel, Field
from wt_registry import register

NDVIMethod = Literal["MODIS MYD13A1 16-Day Composite", "MODIS MCD43A4 Daily NBAR"]
Aggregation = Literal["month", "year", "none"]


class TrendSettings(BaseModel):
    """What NDVI to extract and how to prepare it for the trend fit. Shared by every task in the workflow."""

    ndvi_method: NDVIMethod = "MODIS MYD13A1 16-Day Composite"
    mask_water: bool = False
    aggregation: Aggregation = "month"
    remove_seasonal_cycle: bool = False


@register(
    description="Choose the NDVI source, the water mask, how to aggregate the series and whether to remove the seasonal cycle."
)
def set_trend_settings(
    ndvi_method: Annotated[
        NDVIMethod,
        Field(
            title="NDVI Method",
            description=(
                "MYD13A1: ready-made NDVI in 16-day composites at 500 m. Quality-filtered, one value every 16 days. "
                "MCD43A4: NDVI worked out from daily corrected reflectance. More images, but more gaps from cloud."
            ),
        ),
    ] = "MODIS MYD13A1 16-Day Composite",
    mask_water: Annotated[
        bool,
        Field(
            title="Mask Water Bodies",
            description="Leave lakes, rivers and other water out of the series and the map. Turn on when the region includes water.",
        ),
    ] = False,
    aggregation: Annotated[
        Aggregation,
        Field(
            title="Aggregation",
            description=(
                "Average the series before fitting. 'month' (default) gives one value per calendar month, 'year' one per year, "
                "'none' fits every image. A daily series fitted with GAM is slow."
            ),
        ),
    ] = "month",
    remove_seasonal_cycle: Annotated[
        bool,
        Field(
            title="Remove Seasonal Cycle",
            description=(
                "Subtract the average of the same calendar month (across the whole period) from every value before fitting, "
                "so the trend is fitted to departures from the usual season. Off by default."
            ),
        ),
    ] = False,
) -> Annotated[TrendSettings, Field(description="NDVI and series settings")]:
    """Collect the NDVI and aggregation choices into one settings object for the other tasks."""
    return TrendSettings(
        ndvi_method=ndvi_method,
        mask_water=mask_water,
        aggregation=aggregation,
        remove_seasonal_cycle=remove_seasonal_cycle,
    )
