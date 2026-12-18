from ndvi_trend_tasks import collect_result_files


def test_lists_and_single_paths_become_one_flat_list():
    out = collect_result_files([["/r/a.csv", "/r/a.parquet"], "/r/chart.html", "/r/map.html"])
    assert out == ["/r/a.csv", "/r/a.parquet", "/r/chart.html", "/r/map.html"]


def test_empties_and_repeats_are_dropped():
    assert collect_result_files([["/r/a.csv"], None, "/r/a.csv", []]) == ["/r/a.csv"]
