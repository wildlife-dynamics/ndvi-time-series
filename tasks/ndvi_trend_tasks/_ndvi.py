"""NDVI image collections and the full NDVI series over each region."""

from typing import Annotated, cast

import pandas as pd
from ecoscope.platform.annotations import (  # type: ignore[import-untyped]
    AnyDataFrame,
    AnyGeoDataFrame,
)
from ecoscope.platform.connections import (
    EarthEngineClient,  # type: ignore[import-untyped]
)
from ecoscope.platform.tasks.filter._filter import (
    TimeRange,  # type: ignore[import-untyped]
)
from pydantic import Field
from wt_registry import register

from ._config import NDVIMethod, TrendSettings

_MYD13A1 = "MODIS/061/MYD13A1"
_MCD43A4 = "MODIS/061/MCD43A4"
_NIR_BAND = "Nadir_Reflectance_Band2"
_RED_BAND = "Nadir_Reflectance_Band1"
_MYD_SCALE = 0.0001
_BAND = "NDVI"
_MYD_METHOD = "MODIS MYD13A1 16-Day Composite"


def ndvi_collection(ee, ndvi_method: NDVIMethod, mask_water: bool):  # noqa: ANN001, ANN201
    """Earth Engine collection of single-band NDVI images, with water masked out when asked.

    The land/water mask is the one the NDVI map in ecoscope-platform uses, so the trend and the map
    leave out the same pixels.
    """
    from ecoscope.platform.tasks.io._earthengine import (  # type: ignore[import-untyped]
        _land_mask,
    )

    if ndvi_method == _MYD_METHOD:
        bands = [_BAND, "DetailedQA"] if mask_water else [_BAND]

        def to_ndvi(img):  # noqa: ANN001, ANN202
            ndvi = img.select(_BAND).multiply(_MYD_SCALE)
            if mask_water:
                ndvi = ndvi.updateMask(_land_mask(img, ndvi_method))
            return ndvi.rename(_BAND).copyProperties(img, ["system:time_start"])

        return ee.ImageCollection(_MYD13A1).select(bands).map(to_ndvi)

    def to_ndvi_calc(img):  # noqa: ANN001, ANN202
        ndvi = img.normalizedDifference([_NIR_BAND, _RED_BAND]).rename(_BAND)
        if mask_water:
            ndvi = ndvi.updateMask(_land_mask(img, ndvi_method))
        return ndvi.copyProperties(img, ["system:time_start"])

    return (
        ee.ImageCollection(_MCD43A4).select([_NIR_BAND, _RED_BAND]).map(to_ndvi_calc)
    )


def series_from_ee_frame(
    ee_df: pd.DataFrame, region_names: dict | None = None
) -> pd.DataFrame:
    """Turn the table eetools returns (region index, img_date, NDVI) into name, time, value."""
    out = ee_df.reset_index()
    if _BAND not in out.columns:
        raise ValueError(
            f"Band {_BAND!r} not in Earth Engine result; got columns {list(out.columns)}."
        )
    names = out[out.columns[0]]
    if region_names:
        names = names.map(lambda key: region_names.get(key, key))
    frame = pd.DataFrame(
        {
            "name": names,
            "time": pd.to_datetime(out["img_date"], utc=True),
            "value": pd.to_numeric(out[_BAND], errors="coerce"),
        }
    )
    return frame.sort_values(["name", "time"]).reset_index(drop=True)


@register(tags=["io"])
def get_ndvi_series(
    client: EarthEngineClient,
    roi: AnyGeoDataFrame,
    time_range: Annotated[
        TimeRange,
        Field(description="Start and end of the period to extract.", exclude=True),
    ],
    settings: Annotated[
        TrendSettings,
        Field(description="NDVI source and water-mask settings.", exclude=True),
    ],
    scale: Annotated[
        float,
        Field(
            description="Resolution in metres at which each image is averaged over the region."
        ),
    ] = 500.0,
) -> AnyDataFrame:
    """Mean NDVI over each region for every image between the start and the end of the period.

    Returns columns name, time (UTC) and value. Images where the whole region is masked give a missing value.
    The date range follows Earth Engine's filterDate: the start is included and the end is not.
    """
    import ee
    from ecoscope.io import eetools  # type: ignore[import-untyped]

    img_coll = (
        ndvi_collection(ee, settings.ndvi_method, settings.mask_water)
        .filterDate(time_range.since.isoformat(), time_range.until.isoformat())
        .sort("system:time_start")
    )

    roi_with_time = roi.reset_index(drop=True)
    region_names = (
        {i: str(n) for i, n in roi_with_time["name"].items()}
        if "name" in roi_with_time.columns
        else None
    )
    roi_with_time["tmp_time"] = time_range.until

    ee_df = eetools.label_gdf_with_temporal_image_collection_by_feature(
        gdf=roi_with_time,
        time_col_name="tmp_time",
        n_before=img_coll.size().getInfo(),
        n_after=0,
        img_coll=img_coll,
        region_reducer=ee.Reducer.mean(),
        scale=scale,
    )
    return cast(AnyDataFrame, series_from_ee_frame(ee_df, region_names))
