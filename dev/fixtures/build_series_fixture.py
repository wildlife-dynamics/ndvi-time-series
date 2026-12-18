"""Build dev/fixtures/series/series.parquet, the mocked output of get_ndvi_series.

One region with a 16-day NDVI series from 2003 to 2024: a seasonal cycle, a steady rise of 0.004 a year and
a little noise. Run from the repo root:
    python dev/fixtures/build_series_fixture.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(11)
t = pd.date_range("2003-01-01", "2024-12-31", freq="16D", tz="UTC")
years = (t - t[0]).days.values / 365.25
value = (
    0.45
    + 0.12 * np.sin(t.dayofyear.values / 365.25 * 2 * np.pi)
    + 0.004 * years
    + rng.normal(0, 0.01, len(t))
)

out = Path(__file__).parent / "series" / "series.parquet"
out.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"name": "Zone A", "time": t, "value": value}).to_parquet(out, index=False)
print(f"wrote {out}")
