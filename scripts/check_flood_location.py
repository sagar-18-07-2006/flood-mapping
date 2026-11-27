import argparse
from dataclasses import dataclass
from pathlib import Path

import folium
import geopandas as gpd
import numpy as np
import rasterio
from folium.plugins import Fullscreen, MeasureControl
from pyproj import CRS, Transformer
from rasterio.features import geometry_mask, shapes
from rasterio.windows import Window, from_bounds, transform as window_transform
from shapely.geometry import Point, mapping, shape
from shapely.geometry.base import BaseGeometry

from src.config import CONFIG, ROOT


RASTER = ROOT / CONFIG["paths"]["processed"] / "flood_detection" / "flood_candidate_no_osm_water.tif"
DEFAULT_MAP = ROOT / CONFIG["paths"]["outputs"] / "location_flood_check.html"
BUILDINGS = ROOT / CONFIG["paths"]["processed"] / "infrastructure" / "bengaluru_buildings.gpkg"
HYDROGRAPHY = ROOT / CONFIG["paths"]["processed"] / "bengaluru_hydrography.gpkg"


@dataclass(frozen=True)
class LocationAssessment:
    latitude: float
    longitude: float
    radius_m: float
    raster_crs: str
    candidate_pixels: int
    assessed_pixels: int
    pixel_area_m2: float
    candidate_geometries: tuple[BaseGeometry, ...]
    circle: BaseGeometry
    raster_edge_intersection: bool

    @property
    def candidate_area_m2(self) -> float:
        return self.candidate_pixels * self.pixel_area_m2

    @property
    def assessed_area_m2(self) -> float:
        return self.assessed_pixels * self.pixel_area_m2

    @property
    def overlap_percent(self) -> float:
        return 100 * self.candidate_pixels / self.assessed_pixels


def assess_location(
    latitude: float,
    longitude: float,
    radius_m: float,
    raster_path: Path = RASTER,
) -> LocationAssessment:
    if not np.isfinite(latitude) or not -90 <= latitude <= 90:
        raise ValueError("Latitude must be a finite value between -90 and 90.")
    if not np.isfinite(longitude) or not -180 <= longitude <= 180:
        raise ValueError("Longitude must be a finite value between -180 and 180.")
    if not np.isfinite(radius_m) or radius_m <= 0:
        raise ValueError("Radius must be a finite value greater than zero.")
    if not raster_path.is_file():
        raise FileNotFoundError(f"Flood-candidate raster not found: {raster_path}")

    with rasterio.open(raster_path) as source:
        if source.crs is None:
            raise ValueError("Flood-candidate raster has no coordinate reference system.")
        raster_crs = CRS.from_user_input(source.crs)
        if not raster_crs.is_projected or raster_crs.axis_info[0].unit_conversion_factor != 1:
            raise ValueError("Flood-candidate raster must use a projected CRS with metre units.")
        pixel_size_m = max(
            np.hypot(source.transform.a, source.transform.d),
            np.hypot(source.transform.b, source.transform.e),
        )
        if radius_m < pixel_size_m:
            raise ValueError(
                f"Radius must be at least one raster pixel ({pixel_size_m:g} m)."
            )

        to_raster = Transformer.from_crs("EPSG:4326", raster_crs, always_xy=True)
        x, y = to_raster.transform(longitude, latitude)
        bounds = source.bounds
        if not (bounds.left <= x <= bounds.right and bounds.bottom <= y <= bounds.top):
            raise ValueError("The coordinate is outside the flood-candidate raster coverage.")

        circle = Point(x, y).buffer(radius_m, quad_segs=32)
        requested_window = from_bounds(*circle.bounds, transform=source.transform)
        requested_window = requested_window.round_offsets().round_lengths()
        raster_window = Window(0, 0, source.width, source.height)
        window = requested_window.intersection(raster_window)
        data = source.read(1, window=window)
        valid = source.read_masks(1, window=window) > 0
        valid &= np.isfinite(data)
        if source.nodata is not None:
            valid &= data != source.nodata

        inside_circle = geometry_mask(
            [mapping(circle)],
            out_shape=data.shape,
            transform=window_transform(window, source.transform),
            invert=True,
            all_touched=False,
        )
        selected = inside_circle & valid
        assessed_pixels = int(selected.sum())
        if assessed_pixels == 0:
            raise ValueError(
                "No valid raster pixels fall within this radius. Try a larger radius."
            )

        candidate = selected & (data == 1)
        candidate_pixels = int(candidate.sum())
        pixel_area_m2 = abs(
            source.transform.a * source.transform.e
            - source.transform.b * source.transform.d
        )
        pixel_transform = window_transform(window, source.transform)
        candidate_geometries = tuple(
            shape(geometry)
            for geometry, value in shapes(
                candidate.astype("uint8"),
                mask=candidate,
                transform=pixel_transform,
                connectivity=8,
            )
            if value == 1
        )
        raster_edge_intersection = (
            circle.bounds[0] < bounds.left
            or circle.bounds[1] < bounds.bottom
            or circle.bounds[2] > bounds.right
            or circle.bounds[3] > bounds.top
        )

    return LocationAssessment(
        latitude=latitude,
        longitude=longitude,
        radius_m=radius_m,
        raster_crs=str(raster_crs),
        candidate_pixels=candidate_pixels,
        assessed_pixels=assessed_pixels,
        pixel_area_m2=pixel_area_m2,
        candidate_geometries=candidate_geometries,
        circle=circle,
        raster_edge_intersection=raster_edge_intersection,
    )


def load_context_layer(
    path: Path,
    layer: str | None,
    circle: BaseGeometry,
    raster_crs: str,
) -> gpd.GeoDataFrame | None:
    if not path.is_file():
        return None

    context = gpd.read_file(
        path,
        layer=layer,
        bbox=circle.bounds,
        engine="pyogrio",
    )
    if context.crs is None:
        raise ValueError(f"Context layer has no CRS: {path}")
    context = context.to_crs(raster_crs)
    context = context[context.geometry.notna() & ~context.geometry.is_empty].copy()
    context = context[context.geometry.intersects(circle)].copy()
    if context.empty:
        return context

    context.geometry = context.geometry.intersection(circle)
    return context[context.geometry.notna() & ~context.geometry.is_empty].copy()


def add_context_layer(
    map_object: folium.Map,
    data: gpd.GeoDataFrame | None,
    name: str,
    color: str,
    weight: float,
    fill_opacity: float = 0,
) -> None:
    if data is None or data.empty:
        return

    tooltip_fields = [
        field for field in ("name", "building", "amenity", "highway", "water")
        if field in data.columns
    ]
    folium.GeoJson(
        data.to_crs("EPSG:4326"),
        name=f"{name} ({len(data):,})",
        style_function=lambda feature: {
            "color": color,
            "weight": weight,
            "fillColor": color,
            "fillOpacity": fill_opacity,
        },
        tooltip=folium.GeoJsonTooltip(fields=tooltip_fields) if tooltip_fields else None,
    ).add_to(map_object)


def save_map(assessment: LocationAssessment, output_path: Path) -> None:
    buildings = load_context_layer(
        BUILDINGS, "buildings", assessment.circle, assessment.raster_crs
    )
    waterbodies = load_context_layer(
        HYDROGRAPHY, "waterbodies", assessment.circle, assessment.raster_crs
    )
    waterways = load_context_layer(
        HYDROGRAPHY, "waterways", assessment.circle, assessment.raster_crs
    )

    map_object = folium.Map(
        location=[assessment.latitude, assessment.longitude],
        zoom_start=16,
        tiles="OpenStreetMap",
    )
    add_context_layer(map_object, buildings, "OSM buildings", "#666666", 1, 0.06)
    add_context_layer(map_object, waterbodies, "OSM waterbodies", "#0878b9", 1, 0.42)
    add_context_layer(map_object, waterways, "OSM waterways", "#00a6ca", 2)

    folium.Circle(
        location=[assessment.latitude, assessment.longitude],
        radius=assessment.radius_m,
        color="#225ea8",
        weight=3,
        fill=True,
        fill_color="#2b8cbe",
        fill_opacity=0.08,
        tooltip=f"Selected check area: {assessment.radius_m:g} m radius",
    ).add_to(map_object)

    if assessment.candidate_geometries:
        candidates = gpd.GeoDataFrame(
            geometry=list(assessment.candidate_geometries),
            crs=assessment.raster_crs,
        )
        candidates.geometry = candidates.geometry.intersection(assessment.circle)
        candidates = candidates[candidates.geometry.notna() & ~candidates.geometry.is_empty]
        if not candidates.empty:
            folium.GeoJson(
                candidates.to_crs("EPSG:4326"),
                name=f"Flood-candidate overlap ({assessment.candidate_pixels:,} pixels)",
                style_function=lambda feature: {
                    "fillColor": "#e31a1c",
                    "color": "#8f0010",
                    "weight": 1.5,
                    "fillOpacity": 0.78,
                },
                tooltip="Flood-candidate pixels inside the selected area",
            ).add_to(map_object)

    folium.Marker(
        [assessment.latitude, assessment.longitude],
        tooltip="Input coordinate",
        icon=folium.Icon(color="blue", icon="info-sign"),
    ).add_to(map_object)

    legend_items = [
        '<span style="color:#225ea8;">&#9632;</span> Selected analysis area',
        '<span style="color:#e31a1c;">&#9632;</span> Flood-candidate intersection',
    ]
    if buildings is not None and not buildings.empty:
        legend_items.append('<span style="color:#666;">&#9632;</span> OSM buildings')
    if (
        (waterbodies is not None and not waterbodies.empty)
        or (waterways is not None and not waterways.empty)
    ):
        legend_items.append('<span style="color:#0878b9;">&#9632;</span> OSM water features')

    summary_html = f"""
    <div style="
        position: fixed; top: 14px; left: 50px; z-index: 1000;
        background: white; padding: 12px 14px; border-radius: 8px;
        box-shadow: 0 1px 8px rgba(0,0,0,.3); font-family: Arial, sans-serif;
        line-height: 1.55; min-width: 230px;
    ">
      <b style="font-size: 15px;">Location flood check</b><br>
      <span style="color:#555;">{assessment.latitude:.5f}, {assessment.longitude:.5f}</span><br>
      Selected radius: <b>{assessment.radius_m:,.0f} m</b><br>
      Valid area sampled: <b>{assessment.assessed_area_m2:,.0f} m²</b><br>
      Candidate overlap: <b style="color:#c51b1d;">{assessment.candidate_area_m2:,.0f} m²
      ({assessment.overlap_percent:.1f}%)</b><br>
      <small>Area uses {assessment.candidate_pixels:,} candidate cells at 10 m resolution.</small><br>
      <small>2022 image comparison; this is not a flood prediction.</small>
    </div>
    """
    map_object.get_root().html.add_child(folium.Element(summary_html))
    legend_html = f"""
    <div style="
        position: fixed; bottom: 28px; left: 14px; z-index: 1000;
        background: white; padding: 10px 12px; border-radius: 7px;
        box-shadow: 0 1px 8px rgba(0,0,0,.28); font-family: Arial, sans-serif;
        font-size: 12px; line-height: 1.8;
    ">
      <b>Map key</b><br>
        {"<br>".join(legend_items)}
    </div>
    """
    map_object.get_root().html.add_child(folium.Element(legend_html))
    MeasureControl(
        position="bottomright",
        primary_length_unit="meters",
        secondary_length_unit="kilometers",
        primary_area_unit="sqmeters",
        secondary_area_unit="sqkilometers",
    ).add_to(map_object)
    Fullscreen(position="topright").add_to(map_object)
    folium.LayerControl().add_to(map_object)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    map_object.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check the mapped flood-candidate overlap around a Bengaluru coordinate."
    )
    parser.add_argument("--lat", type=float, required=True, help="Latitude in decimal degrees")
    parser.add_argument("--lon", type=float, required=True, help="Longitude in decimal degrees")
    parser.add_argument(
        "--radius-m",
        type=float,
        default=CONFIG["location_query"]["default_radius_m"],
        help=f"Check radius in metres (default: {CONFIG['location_query']['default_radius_m']})",
    )
    parser.add_argument(
        "--map-output",
        type=Path,
        default=DEFAULT_MAP,
        help=f"HTML map output (default: {DEFAULT_MAP})",
    )
    args = parser.parse_args()

    try:
        assessment = assess_location(args.lat, args.lon, args.radius_m)
        save_map(assessment, args.map_output)
    except (FileNotFoundError, ValueError, rasterio.errors.RasterioError) as error:
        parser.error(str(error))

    print("Flood-candidate location check")
    print(f"Coordinate: {assessment.latitude:.6f}, {assessment.longitude:.6f}")
    print(f"Radius: {assessment.radius_m:,.0f} m")
    print(f"Flood-candidate area: {assessment.candidate_area_m2:,.0f} m²")
    print(f"Assessed raster area: {assessment.assessed_area_m2:,.0f} m²")
    print(f"Candidate overlap: {assessment.overlap_percent:.1f}%")
    print(f"Raster pixels checked: {assessment.assessed_pixels:,} (10 m raster)")
    if assessment.raster_edge_intersection:
        print("Warning: part of the selected radius is outside raster coverage.")
    print("This is an overlap with 2022 flood-candidate pixels, not a flood prediction.")
    print(f"Map saved to: {args.map_output}")


if __name__ == "__main__":
    main()
