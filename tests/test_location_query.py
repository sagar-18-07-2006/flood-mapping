import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

from scripts.check_flood_location import assess_location, save_map


@pytest.fixture
def candidate_raster(tmp_path):
    path = tmp_path / "candidates.tif"
    data = np.zeros((100, 100), dtype="uint8")
    data[50, 50] = 1
    profile = {
        "driver": "GTiff",
        "height": data.shape[0],
        "width": data.shape[1],
        "count": 1,
        "dtype": data.dtype,
        "crs": "EPSG:32643",
        "transform": from_origin(760100, 1461030, 10, 10),
        "nodata": 255,
    }
    with rasterio.open(path, "w", **profile) as destination:
        destination.write(data, 1)
    return path


def test_coordinate_query_measures_candidate_overlap(candidate_raster):
    to_wgs84 = Transformer.from_crs("EPSG:32643", "EPSG:4326", always_xy=True)
    longitude, latitude = to_wgs84.transform(760605, 1460525)

    result = assess_location(latitude, longitude, 50, candidate_raster)

    assert result.candidate_pixels == 1
    assert result.candidate_area_m2 == 100
    assert result.assessed_pixels > result.candidate_pixels
    assert 0 < result.overlap_percent < 100


def test_coordinate_query_rejects_outside_raster(candidate_raster):
    with pytest.raises(ValueError, match="outside the flood-candidate raster"):
        assess_location(0, 0, 250, candidate_raster)


def test_coordinate_query_rejects_nonpositive_radius(candidate_raster):
    with pytest.raises(ValueError, match="greater than zero"):
        assess_location(12.95, 77.60, 0, candidate_raster)


def test_coordinate_query_rejects_subpixel_radius(candidate_raster):
    with pytest.raises(ValueError, match="at least one raster pixel"):
        assess_location(12.95, 77.60, 5, candidate_raster)


def test_location_map_displays_analysis_area_and_intersection(
    candidate_raster, tmp_path, monkeypatch
):
    import scripts.check_flood_location as location_query

    to_wgs84 = Transformer.from_crs("EPSG:32643", "EPSG:4326", always_xy=True)
    longitude, latitude = to_wgs84.transform(760605, 1460525)
    assessment = assess_location(latitude, longitude, 50, candidate_raster)
    monkeypatch.setattr(location_query, "BUILDINGS", tmp_path / "no-buildings.gpkg")
    monkeypatch.setattr(location_query, "HYDROGRAPHY", tmp_path / "no-hydrography.gpkg")
    output = tmp_path / "location-map.html"

    save_map(assessment, output)

    html = output.read_text(encoding="utf-8")
    assert "Selected radius:" in html
    assert "Candidate overlap:" in html
    assert "Flood-candidate intersection" in html
    assert "Flood-candidate overlap" in html
    assert "sqmeters" in html
    assert "OSM buildings" not in html
