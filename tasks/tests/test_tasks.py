import sys
import types
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace

from ndvi_trend_tasks._aggregate import aggregate_series, remove_seasonal_cycle
from ndvi_trend_tasks._config import TrendSettings, set_trend_settings
from ndvi_trend_tasks._map import (
    check_years,
    complete_years,
    legend_labels,
    symmetric_limits,
)
from ndvi_trend_tasks._ndvi import ndvi_collection, series_from_ee_frame
from ndvi_trend_tasks._plot import trend_figure_spec, trend_subtitle
from ndvi_trend_tasks._summary import summarize_one


def _series(months=24, name="A", start="2020-01-01", slope=0.0):
    t = pd.date_range(start, periods=months * 2, freq="15D", tz="UTC")
    seasonal = 0.1 * np.sin(2 * np.pi * (t.dayofyear / 365.25))
    return pd.DataFrame(
        {
            "name": name,
            "time": t,
            "value": 0.5 + seasonal + slope * (np.arange(len(t)) / 24.0),
        }
    )


def test_series_from_ee_frame_names_and_sorts():
    ee_df = pd.DataFrame(
        {
            "img_date": ["2020-02-01", "2020-01-01", "2020-01-01"],
            "NDVI": [0.4, 0.5, 0.6],
        },
        index=pd.Index([0, 0, 1]),
    )
    out = series_from_ee_frame(ee_df, {0: "A", 1: "B"})
    assert list(out.columns) == ["name", "time", "value"]
    assert out["name"].tolist() == ["A", "A", "B"]
    assert out["time"].iloc[0] < out["time"].iloc[1]


def test_series_needs_the_ndvi_band():
    with pytest.raises(ValueError, match="NDVI"):
        series_from_ee_frame(pd.DataFrame({"img_date": ["2020-01-01"], "x": [1]}))


def test_monthly_aggregation_gives_one_row_per_month():
    out = aggregate_series(_series(24), "month", False)
    assert out["time"].is_monotonic_increasing
    assert out["time"].dt.day.eq(1).all()
    assert out["time"].dt.tz is None
    assert out["observations"].min() >= 1
    assert len(out) == out["time"].nunique()


def test_yearly_aggregation_is_january_first():
    out = aggregate_series(_series(36), "year", False)
    assert out["time"].dt.month.eq(1).all() and out["time"].dt.day.eq(1).all()
    assert out["time"].dt.year.tolist() == sorted(set(out["time"].dt.year))


def test_none_keeps_every_image_and_drops_missing():
    df = _series(12)
    df.loc[3, "value"] = np.nan
    out = aggregate_series(df, "none", False)
    assert len(out) == len(df) - 1
    assert (out["observations"] == 1).all()


def test_regions_are_aggregated_separately():
    df = pd.concat([_series(12, "A"), _series(12, "B", slope=0.1)])
    out = aggregate_series(df, "month", False)
    assert set(out["name"]) == {"A", "B"}
    assert out.groupby("name").size().nunique() == 1


def test_seasonal_cycle_removed_leaves_no_wave():
    df = _series(48)
    plain = aggregate_series(df, "month", False)
    flat = aggregate_series(df, "month", True)
    assert flat["value"].std() < plain["value"].std() / 5


def test_seasonal_removal_keeps_a_real_trend():
    df = _series(72, slope=0.2)
    out = aggregate_series(df, "month", True)
    first, last = out["value"].iloc[:12].mean(), out["value"].iloc[-12:].mean()
    assert last > first + 0.1


def test_remove_seasonal_cycle_is_per_region():
    df = pd.concat([_series(24, "A"), _series(24, "B")])
    df.loc[df["name"] == "B", "value"] += 1.0
    out = remove_seasonal_cycle(df.assign(time=df["time"]))
    assert abs(out.loc[out["name"] == "B", "value"].mean()) < 0.05


def test_empty_series_gives_empty_table():
    df = pd.DataFrame({"name": ["A"], "time": [pd.Timestamp("2020-01-01", tz="UTC")], "value": [np.nan]})
    assert aggregate_series(df, "month", False).empty


def test_unknown_aggregation_rejected():
    with pytest.raises(ValueError, match="aggregation"):
        aggregate_series(_series(6), "decade", False)


def _predictions(slope_per_year=0.02, years=10):
    t = pd.date_range("2015-01-01", periods=years * 12, freq="MS")
    fitted = 0.5 + slope_per_year * (np.arange(len(t)) / 12.0)
    return pd.DataFrame(
        {
            "y": fitted + 0.01,
            "time": t,
            "predicted": fitted,
            "ci_lower": fitted - 0.02,
            "ci_upper": fitted + 0.02,
        }
    )


def test_change_per_year_is_the_fitted_slope_in_ndvi_units():
    pred = _predictions(0.02, 10)
    series = pd.DataFrame({"name": ["A"] * 120, "value": [0.5] * 120})
    row = summarize_one("A", series, pred, "gam", "month")
    assert row["change_per_year"] == pytest.approx(0.02, rel=0.02)
    assert row["change"] == pytest.approx(row["fitted_end"] - row["fitted_start"])
    assert row["observations"] == 120
    assert row["period_start"] == "2015-01-01"
    assert row["fitted_end_lower"] < row["fitted_end"] < row["fitted_end_upper"]


def test_end_bend_does_not_dominate_change_per_year():
    times = pd.date_range("2020-01-01", periods=84, freq="MS")
    predicted = np.zeros(84)
    predicted[-3:] = [-0.1, -0.2, -0.3]  # steep drop in the last months only
    pred = pd.DataFrame({"time": times, "predicted": predicted, "y": predicted, "ci_lower": predicted, "ci_upper": predicted})
    row = summarize_one("A", pd.DataFrame({"value": predicted}), pred, "gam", "month")
    end_point_per_year = row["change"] / ((times[-1] - times[0]).days / 365.25)
    assert abs(row["change_per_year"]) < abs(end_point_per_year) / 5


def test_flat_fit_gives_zero_change():
    row = summarize_one("A", pd.DataFrame({"value": [0.5]}), _predictions(0.0), "linear", "year")
    assert row["change_per_year"] == pytest.approx(0.0, abs=1e-12)


def test_empty_predictions_give_a_row_of_missing_values():
    row = summarize_one("A", pd.DataFrame({"value": []}), pd.DataFrame(columns=["time", "predicted"]), "gam", "month")
    assert row["name"] == "A" and np.isnan(row["change_per_year"])


def test_subtitle_states_model_aggregation_period_and_caveat():
    tr = SimpleNamespace(since=datetime(2003, 1, 1), until=datetime(2024, 12, 31))
    lines = trend_subtitle(
        "gam", TrendSettings(aggregation="month", remove_seasonal_cycle=True, mask_water=True), tr
    )
    text = " ".join(lines)
    assert "GAM" in text and "monthly mean" in text and "seasonal cycle removed" in text
    assert "water masked" in text and "1 Jan 2003" in text and "31 Dec 2024" in text
    assert "correlated" in text


def test_figure_has_points_line_and_band():
    traces, layout = trend_figure_spec(_predictions(), "T", ["a", "b"], "NDVI")
    assert [t["name"] for t in traces] == ["Interval", "Observed NDVI", "Trend"]
    assert "<sup>a</sup>" in layout["title"]["text"]


def test_figure_without_interval_has_no_band():
    pred = _predictions().drop(columns=["ci_lower", "ci_upper"])
    traces, _ = trend_figure_spec(pred, "T", [], "NDVI")
    assert [t["name"] for t in traces] == ["Observed NDVI", "Trend"]


def test_settings_defaults():
    s = set_trend_settings()
    assert s.aggregation == "month" and not s.remove_seasonal_cycle and not s.mask_water
    assert s.ndvi_method == "MODIS MYD13A1 16-Day Composite"


def test_complete_years_only_whole_years():
    assert complete_years(datetime(2003, 1, 1), datetime(2005, 12, 31)) == [2003, 2004, 2005]
    assert complete_years(datetime(2003, 3, 1), datetime(2005, 6, 30)) == [2004]


def test_too_few_years_rejected():
    with pytest.raises(ValueError, match="complete calendar years"):
        check_years([2020, 2021])
    check_years([2020, 2021, 2022])


def test_colour_limits_are_symmetric_and_legend_is_ordered():
    assert symmetric_limits(-0.02, 0.05) == (-0.05, 0.05)
    assert symmetric_limits(None, None) == (-1.0, 1.0)
    labels = legend_labels(0.05, ["a", "b", "c"])
    assert [c for _, c in labels] == ["a", "b", "c"]
    assert labels[0][0] == "-0.05" and labels[-1][0] == "0.05"


class _Chain:
    def __init__(self, calls, name):
        self._calls, self._name = calls, name

    def __getattr__(self, method):
        def call(*args, **kwargs):
            self._calls.append((self._name, method, args))
            if method == "map":
                args[0](_Chain(self._calls, "img"))
            return self

        return call


class _EE:
    def __init__(self):
        self.calls = []

    def ImageCollection(self, cid):  # noqa: N802
        self.calls.append(("collection", cid))
        return _Chain(self.calls, f"coll:{cid}")


@pytest.fixture()
def fake_land_mask(monkeypatch):
    seen = []
    mod = types.ModuleType("ecoscope.platform.tasks.io._earthengine")
    mod._land_mask = lambda img, method: seen.append(method) or img
    monkeypatch.setitem(sys.modules, "ecoscope.platform.tasks.io", types.ModuleType("ecoscope.platform.tasks.io"))
    monkeypatch.setitem(sys.modules, "ecoscope.platform.tasks.io._earthengine", mod)
    return seen


def test_myd13a1_collection_without_mask_selects_ndvi_only(fake_land_mask):
    ee = _EE()
    ndvi_collection(ee, "MODIS MYD13A1 16-Day Composite", False)
    selects = [c[2][0] for c in ee.calls if len(c) == 3 and c[1] == "select"]
    assert selects[0] == ["NDVI"] and fake_land_mask == []


def test_myd13a1_collection_with_mask_adds_detailed_qa(fake_land_mask):
    ee = _EE()
    ndvi_collection(ee, "MODIS MYD13A1 16-Day Composite", True)
    selects = [c[2][0] for c in ee.calls if len(c) == 3 and c[1] == "select"]
    assert ["NDVI", "DetailedQA"] in selects
    assert fake_land_mask == ["MODIS MYD13A1 16-Day Composite"]


def test_mcd43a4_collection_computes_ndvi_from_reflectance(fake_land_mask):
    ee = _EE()
    ndvi_collection(ee, "MODIS MCD43A4 Daily NBAR", True)
    assert ("collection", "MODIS/061/MCD43A4") in ee.calls
    diffs = [c[2][0] for c in ee.calls if len(c) == 3 and c[1] == "normalizedDifference"]
    assert diffs == [["Nadir_Reflectance_Band2", "Nadir_Reflectance_Band1"]]
    assert fake_land_mask == ["MODIS MCD43A4 Daily NBAR"]
