import geopandas as gpd
import pytest
from shapely.geometry import LineString, box

from urban_accessibility_ml.catastro.sidewalk_width import compliance, point_widths, sidewalk_points, street_widths, width_between_blocks

CRS = "EPSG:25830"


@pytest.fixture
def width_points():
    """A street along y=0, a block whose outline is at y=3, and a 10 m sidewalk line at y=1 (width 2 m)."""
    streets = gpd.GeoDataFrame({"referencia": ["A"]}, geometry=[LineString([(0, 0), (20, 0)])], crs=CRS)
    blocks = gpd.GeoDataFrame(geometry=[box(0, 3, 20, 10)], crs=CRS)
    sidewalks = gpd.GeoDataFrame(geometry=[LineString([(0, 1), (10, 1)])], crs=CRS)
    return point_widths(sidewalk_points(sidewalks), streets, blocks)


def test_one_point_per_metre():
    sidewalks = gpd.GeoDataFrame(geometry=[LineString([(0, 1), (10, 1)])], crs=CRS)
    assert len(sidewalk_points(sidewalks)) == 10


def test_width_is_distance_to_block(width_points):
    assert width_points["width"].tolist() == pytest.approx([2.0] * 10)
    assert set(width_points["referencia"]) == {"A"}


def test_compliance_depends_on_reserve(width_points):
    assert compliance(width_points, 0.0, 1.8, 0.1).loc["A", "meets"]
    assert compliance(width_points, 0.5, 1.8, 0.1).loc["A", "share"] == 0


def test_width_between_blocks():
    street = LineString([(0, 0), (20, 0)])
    blocks = gpd.GeoDataFrame(geometry=[box(0, 3, 20, 10), box(0, -10, 20, -4)], crs=CRS)
    widths = width_between_blocks(street, blocks)
    assert widths["left"].tolist() == pytest.approx([3.0] * 20)
    assert widths["right"].tolist() == pytest.approx([4.0] * 20)
    assert widths["width"].tolist() == pytest.approx([7.0] * 20)


@pytest.fixture
def street_layers():
    """A street along y=0, blocks at 3 m on the left and 4 m on the right, sidewalk lines at 1,5 m and 2 m."""
    street = LineString([(0, 0), (20, 0)])
    blocks = gpd.GeoDataFrame(geometry=[box(0, 3, 20, 10), box(0, -10, 20, -4)], crs=CRS)
    sidewalks = gpd.GeoSeries([LineString([(0, 1.5), (20, 1.5)]), LineString([(0, -2), (20, -2)])], crs=CRS)
    return street, sidewalks, blocks.boundary


def test_street_widths_measures_both_sidewalks(street_layers):
    widths = street_widths(*street_layers)
    assert set(widths["kind"]) == {"sidewalk"}
    assert sorted(set(widths["width"].round(2))) == [1.5, 2.0]


def test_street_widths_goes_block_to_block_without_sidewalks(street_layers):
    street, sidewalks, outlines = street_layers
    widths = street_widths(street, sidewalks.iloc[:1], outlines)
    assert set(widths["kind"]) == {"between blocks"}
    assert widths["width"].tolist() == pytest.approx([7.0] * 20)
