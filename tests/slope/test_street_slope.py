import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
import shapely

from urban_accessibility_ml.slope.street_slope import StreetSlope


@pytest.fixture
def slope(tmp_path):
    """MDT02-like sheet of 100 x 100 m (2 m cells) that rises 5 % towards the east."""
    x = np.arange(50) * 2.0
    data = np.tile(x * 0.05, (50, 1)).astype("float32")
    path = tmp_path / "sheet.tif"
    with rasterio.open(
        path, "w", driver="GTiff", height=50, width=50, count=1, dtype="float32",
        crs="EPSG:25830", transform=from_origin(0, 100, 2, 2),
    ) as dst:
        dst.write(data, 1)
    street_slope = StreetSlope([path])
    yield street_slope
    street_slope.close()


def test_slope_by_window():
    elevation = pd.Series([0.0, 0.1, 0.2, 0.3, 0.4])
    assert StreetSlope.slope_by_window(elevation, 2).round(1).tolist() == [10.0, 10.0, 10.0]


def test_elevation_one_point_per_metre(slope):
    elevation = slope.elevation(shapely.LineString([(10, 50), (30, 50)]))
    assert len(elevation) == 20
    assert elevation.diff().dropna().abs().mean() == pytest.approx(0.05, abs=0.01)


def test_check_flat_street_meets_and_steep_fails(slope):
    assert slope.check(pd.Series(np.zeros(30)))["cumple"].all()
    steep = pd.Series(np.arange(30) * 0.12)  # 12 %
    assert not slope.check(steep)["cumple"].any()


def test_failing_mask_marks_only_the_steep_part(slope):
    elevation = pd.Series(np.r_[np.zeros(20), np.arange(1, 11) * 0.5, np.full(20, 5.0)])
    mask = slope.failing_mask(elevation)
    assert not mask[:10].any() and mask[20:30].all() and not mask[-5:].any()
    assert slope.failing_share(elevation) == pytest.approx(mask.mean() * 100)


def test_failing_stretches_one_line_per_zone():
    geometry = shapely.LineString([(0, 0), (100, 0)])
    mask = np.zeros(100, dtype=bool)
    mask[10:20] = mask[50:60] = True
    stretches = StreetSlope.failing_stretches(geometry, mask)
    assert len(stretches) == 2
    assert [round(s.length) for s in stretches] == [10, 10]


def test_reason_is_empty_when_street_meets(slope):
    assert StreetSlope.reason(slope.check(pd.Series(np.zeros(30)))) == ""


def test_run_returns_table_and_stretches(slope):
    import geopandas as gpd

    streets = gpd.GeoDataFrame(
        {"REFER": ["A"], "NOMBRE": ["CALLE A"]},
        geometry=[shapely.LineString([(10, 50), (60, 50)])], crs="EPSG:25830",
    )
    results, stretches = slope.run(streets)
    assert results.loc[0, "longitud_m"] == 50
    assert results.loc[0, "cumple"]  # 5 % is under every limit
    assert stretches == []


def test_total_slope_is_height_difference_over_length():
    elevation = pd.Series([10.0, 10.5, 11.0, 10.8])
    assert StreetSlope.total_slope(elevation, 50) == pytest.approx(2.0)
