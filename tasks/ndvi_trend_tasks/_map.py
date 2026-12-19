import hashlib
from datetime import date
from typing import Annotated

from ecoscope.platform.annotations import (  # type: ignore[import-untyped]
    AdvancedField,
    AnyGeoDataFrame,
)
from ecoscope.platform.connections import (
    EarthEngineClient,  # type: ignore[import-untyped]
)
from ecoscope.platform.serde import _persist_bytes  # type: ignore[import-untyped]
from ecoscope.platform.tasks.filter._filter import (
    TimeRange,  # type: ignore[import-untyped]
)
from ecoscope.platform.tasks.results._pydeck import (  # type: ignore[import-untyped]
    BitmapLayerDefinition,
    LegendSegment,
    LegendValue,
)
from pydantic import Field
from pydantic.json_schema import SkipJsonSchema
from wt_registry import register

from ._config import TrendSettings
from ._ndvi import ndvi_collection

# brown (browning, negative slope) through near-white (no change) to green (greening, positive slope)
DEFAULT_PALETTE = [
    "#8c510a",
    "#bf812d",
    "#dfc27d",
    "#f5f5f5",
    "#a6d96a",
    "#4daf4a",
    "#1a7a2e",
]

MIN_YEARS = 3


def complete_years(since, until) -> list[int]:
    """Calendar years that lie wholly inside the period (1 January to 31 December both included)."""
    first = date(since.year, 1, 1)
    start = since.year if since.date() <= first else since.year + 1
    end = until.year if until.date() >= date(until.year, 12, 31) else until.year - 1
    return list(range(start, end + 1))


def check_years(years: list[int]) -> None:
    """A slope needs several whole years; say so clearly."""
    if len(years) < MIN_YEARS:
        raise ValueError(
            f"The change map needs at least {MIN_YEARS} complete calendar years in the period; "
            f"this period has {len(years)}. Widen the period so it covers whole years."
        )


def symmetric_limits(vmin: float | None, vmax: float | None) -> tuple[float, float]:
    """Colour limits centred on zero, so equal greening and browning get equal colours."""
    values = [abs(v) for v in (vmin, vmax) if v is not None]
    limit = max(values) if values else 1.0
    if limit == 0:
        limit = 1.0
    return -limit, limit


def legend_labels(limit: float, palette: list[str]) -> list[tuple[str, str]]:
    """(label, colour) pairs from -limit to +limit, one per palette colour."""
    n = len(palette)
    if n == 1:
        return [("0", palette[0])]
    lo = -limit
    return [
        (f"{lo + 2 * limit * i / (n - 1):.3g}", colour)
        for i, colour in enumerate(palette)
    ]


def _slope_image(ee, roi, time_range, settings):  # noqa: ANN001, ANN202
    """NDVI change per year at every pixel of the region, from a straight-line fit through the yearly means.

    Yearly means leave the seasonal cycle out of the slope. Returns the image, the region as an Earth Engine
    geometry and a GeoDataFrame in EPSG:4326, and the years used.
    """
    years = complete_years(time_range.since, time_range.until)
    check_years(years)

    roi_gdf = roi.to_crs("EPSG:4326")  # type: ignore[operator]
    ee_geometry = ee.Geometry(roi_gdf.dissolve().geometry.iloc[0].__geo_interface__)

    coll = ndvi_collection(ee, settings.ndvi_method, settings.mask_water).filterDate(
        f"{years[0]}-01-01", f"{years[-1] + 1}-01-01"
    )

    def yearly(y):  # noqa: ANN001, ANN202
        y = ee.Number(y)
        mean = coll.filter(ee.Filter.calendarRange(y, y, "year")).mean()
        t = ee.Image.constant(y).float().rename("year")
        return ee.Image.cat([t, mean.rename("ndvi")])

    stack = ee.ImageCollection.fromImages(ee.List(years).map(yearly))
    slope = stack.reduce(ee.Reducer.linearFit()).select("scale").clip(ee_geometry)
    return slope, ee_geometry, roi_gdf, years


@register(tags=["io"])
def create_ndvi_trend_tile(
    client: EarthEngineClient,
    roi: AnyGeoDataFrame,
    time_range: Annotated[
        TimeRange, Field(description="The period.", exclude=True)
    ],
    settings: Annotated[
        TrendSettings, Field(description="NDVI source and water-mask settings.", exclude=True)
    ],
    scale: Annotated[
        int,
        AdvancedField(default=500, description="Resolution in metres for the map."),
    ] = 500,
    palette: Annotated[
        list[str] | SkipJsonSchema[None],
        AdvancedField(
            default=None,
            description="Colour palette, browning colour first, as hex strings.",
        ),
    ] = None,
    opacity: Annotated[
        float, Field(description="Opacity of the layer (0.0 to 1.0).", ge=0.0, le=1.0)
    ] = 0.7,
) -> Annotated[BitmapLayerDefinition, Field()]:
    """Per-pixel NDVI change per year over the period, brown where NDVI fell and green where it rose.

    A straight line is fitted through each pixel's yearly mean NDVI. Only complete calendar years are used, so
    the seasonal cycle does not tilt the slope. Colours are centred on zero. Large regions can exceed Earth
    Engine's memory limits; use a coarser scale or a smaller region.
    """
    import base64

    import ee
    import requests

    palette = palette or DEFAULT_PALETTE
    slope, ee_geometry, roi_gdf, _ = _slope_image(ee, roi, time_range, settings)

    stats = slope.reduceRegion(
        reducer=ee.Reducer.minMax(), geometry=ee_geometry, bestEffort=True, scale=scale
    ).getInfo()
    values = [v for v in stats.values() if v is not None]
    vmin, vmax = symmetric_limits(
        min(values) if values else None, max(values) if values else None
    )

    bounds = list(roi_gdf.total_bounds)
    # Compute at the dataset's resolution, then smooth for display (see the anomaly map for why).
    display = (
        ee.Image(slope)
        .reproject(ee.Projection("EPSG:3857").atScale(scale))
        .resample("bilinear")
    )
    thumb_url = display.getThumbURL(
        {
            "region": ee_geometry,
            "dimensions": "1024x1024",
            "format": "png",
            "min": vmin,
            "max": vmax,
            "palette": palette,
        }
    )
    response = requests.get(thumb_url)
    if not response.ok:
        raise RuntimeError(
            f"Earth Engine could not draw the map ({response.status_code}): {response.text[:500]}"
        )
    data_uri = "data:image/png;base64," + base64.b64encode(response.content).decode()

    legend = LegendSegment(
        values=[
            LegendValue(label=label, color=colour)
            for label, colour in legend_labels(vmax, palette)
        ],
        title="NDVI change per year",
    )
    return BitmapLayerDefinition(
        image=data_uri, bounds=bounds, opacity=opacity, legend=legend
    )


@register(tags=["io"])
def export_ndvi_trend_geotiff(
    client: EarthEngineClient,
    roi: AnyGeoDataFrame,
    time_range: Annotated[
        TimeRange, Field(description="The period.", exclude=True)
    ],
    settings: Annotated[
        TrendSettings, Field(description="NDVI source and water-mask settings.", exclude=True)
    ],
    root_path: Annotated[
        str, Field(description="Root path for persisting the GeoTIFF.", exclude=True)
    ],
    scale: Annotated[
        int, AdvancedField(default=500, description="Resolution in metres of the GeoTIFF.")
    ] = 500,
    filename_prefix: Annotated[
        str | SkipJsonSchema[None],
        AdvancedField(default=None, description="Optional filename prefix for the GeoTIFF."),
    ] = None,
) -> Annotated[str, Field(description="Path of the saved GeoTIFF.")]:
    """Save the per-pixel NDVI change per year of one region as a GeoTIFF."""
    import ee
    import requests

    slope, ee_geometry, _, _ = _slope_image(ee, roi, time_range, settings)
    download_url = slope.getDownloadURL(
        {"region": ee_geometry, "scale": scale, "format": "GEO_TIFF", "crs": "EPSG:4326"}
    )
    response = requests.get(download_url)
    if not response.ok:
        raise RuntimeError(
            f"Earth Engine could not export the GeoTIFF ({response.status_code}): {response.text[:500]}"
        )
    prefix = filename_prefix or "ndvi_trend"
    return _persist_bytes(
        response.content,
        root_path,
        f"{prefix}_{hashlib.sha256(response.content).hexdigest()[:7]}.tif",
    )
