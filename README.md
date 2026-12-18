# NDVI Time Series

An Ecoscope workflow that shows whether vegetation greenness (NDVI) has been rising or falling over the years in each of your regions, and where on the map. It takes the full MODIS NDVI record, averages it per month or year, fits a trend through it, and maps the change per year for every pixel.

Status: in QA. The calculation lives in `tasks/ndvi_trend_tasks` for now and will move to the Ecoscope task library after approval.

## What you get

For every region of interest:

- **NDVI long-term trend (chart).** Observed NDVI as points, the fitted trend as a line, and its interval as a band. The subtitle states the model, how the series was averaged, the period, and a note that the interval is too narrow (see below).
- **NDVI trend summary (table).** One row per region: model, period, number of observations, fitted NDVI at the start and end, the change, the change per year, and R².
- **NDVI change map.** NDVI change per year at every pixel, in brown where NDVI fell and green where it rose, centred on zero, with a legend.
- **Files** (Files tab, and the results folder): the trend predictions as CSV and/or Parquet, the summary as CSV, the change map as a GeoTIFF (open it in QGIS or similar) and the map and chart as HTML pages.

## Before you start

- An **EarthRanger** data source that holds your regions as a **spatial features group of polygons**.
- An **Earth Engine** data source (service account with Earth Engine access).

## Running it in the Ecoscope desktop app

1. Add the template (**Workflow Templates**) and create a workflow from it.
2. Choose your Earth Engine and EarthRanger data sources.
3. Fill in the settings below and run. Start with the **Linear** model for a quick first look: GAM and GAMM run a Bayesian sampler and can take several minutes.

### Settings

| Setting | What to enter |
|---|---|
| **Spatial Features Group** | The EarthRanger group whose polygons are the regions. Each polygon is analysed on its own. |
| **Period** | Start and end of the series. Use **whole calendar years** (for example 1 Jan 2003 to 31 Dec 2024). A series that starts in a dry season and ends in a wet one shows greening that is only the calendar. |
| **NDVI Method** | *MODIS MYD13A1 16-Day Composite*: ready-made, quality-filtered NDVI, one value every 16 days, from July 2002. The usual choice. *MODIS MCD43A4 Daily NBAR*: NDVI worked out from daily reflectance, from 2000. More images, but more gaps from cloud. |
| **Mask Water Bodies** | Off by default. Turn it on when a region includes lakes, rivers or coast. It leaves water out of the series and the map, using the same masks as the NDVI workflow. |
| **Aggregation** | *month* (default): one value per month. *year*: one value per year. *none*: every image. Monthly or yearly is much faster, and a daily series fitted with GAM can be very slow. |
| **Remove Seasonal Cycle** | Off by default. On, each value has the average of its calendar month taken off, so the trend is fitted to departures from the usual season. Use it when the period is not whole years, or when you want only the slow change. |
| **Model** | *Linear*: a straight line. Quick, and the simplest to explain. *GAM* (default): a smooth curve, fitted with a Bayesian sampler. Shows bends in the trend, but is slower. *GAMM*: like GAM, but fits all regions together with a separate offset for each, which suits several similar regions. |
| **Group by** | Leave as Region of Interest. |
| **Files to save** | CSV, Parquet or both, for the predictions file. |
| **Map opacity and base layers** | Appearance of the map. |

## Reading the results

- **Change per year** comes from the fitted line, in NDVI units: the fitted value at the end minus the value at the start, divided by the years between. It does not come from the model's own coefficients, which are in standardised units.
- **Look at the line, not only the number.** A straight line through a curve that rose then fell can show no change at all.
- **The interval is too narrow.** NDVI values next to each other in time are strongly correlated, so the model has fewer independent observations than it thinks. Treat a small change whose band excludes zero with care.
- **The map** fits a straight line through each pixel's **yearly mean** NDVI, using whole calendar years only, so the season does not tilt it. It needs at least three complete years. It shows where change happened, not whether it is statistically significant.
- Causes such as rainfall, fire, grazing or land-use change are for you to check against other data.

## Limits and tips

- The map and the series are calculated at 500 m (the MODIS resolution), so small regions look coarse.
- Very large regions can exceed Earth Engine's limits. Use a smaller region if a run fails on the map step. The error message states Earth Engine's reason.
- Runs over a long period can take several minutes, and GAM and GAMM longer.
- Images only exist up to the latest available date. The last (part) year is dropped from the map unless it is complete.
