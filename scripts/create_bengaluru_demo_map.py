from pathlib import Path

import folium
import geopandas as gpd
from folium.features import GeoJsonTooltip
from shapely import make_valid


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
OUTPUT = ROOT / "data" / "outputs" / "bengaluru_flood_demo.html"


def load(path, layer=None):
    gdf = gpd.read_file(path, layer=layer, engine="pyogrio")
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    return gdf.to_crs("EPSG:4326")


def clean_columns(gdf, keep=()):
    return gdf[[*keep, "geometry"]] if keep else gdf


candidates = load(
    PROCESSED / "infrastructure" / "exposure" / "sar_flood_candidate_polygons.gpkg",
    "flood_candidates",
)

buildings = load(
    PROCESSED / "infrastructure" / "exposure" / "potentially_exposed_buildings.gpkg",
    "exposed_buildings",
)

roads = load(
    PROCESSED / "infrastructure" / "exposure" / "potentially_exposed_roads.gpkg",
    "exposed_roads",
)

waterbodies = gpd.read_file(
    PROCESSED / "bengaluru_hydrography.gpkg",
    layer="waterbodies",
    engine="pyogrio",
).to_crs("EPSG:4326")
waterways = gpd.read_file(
    PROCESSED / "bengaluru_hydrography.gpkg",
    layer="waterways",
    engine="pyogrio",
).to_crs("EPSG:4326")

clusters = load(
    PROCESSED / "terrain_susceptibility" / "high_hand_clusters_osm.gpkg",
    "high_hand_clusters",
)

candidates = candidates.to_crs("EPSG:32643")
candidates["geometry"] = candidates.geometry.buffer(0)
candidates_union = candidates.dissolve()
candidates_union["geometry"] = candidates_union.geometry.simplify(25)
candidates_union = candidates_union.to_crs("EPSG:4326")
candidates_union["geometry"] = gpd.GeoSeries(
    make_valid(candidates_union.geometry.array),
    crs=candidates_union.crs,
)
candidates_union = candidates_union.explode(index_parts=False)

minx, miny, maxx, maxy = candidates_union.total_bounds
center = [(miny + maxy) / 2, (minx + maxx) / 2]
map_object = folium.Map(
    location=center,
    zoom_start=11,
    tiles="OpenStreetMap",
)

folium.TileLayer(
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    attr="Esri",
    name="Satellite imagery",
).add_to(map_object)

folium.GeoJson(
    waterbodies,
    name="OSM waterbodies",
    style_function=lambda feature: {
        "fillColor": "#2c7fb8",
        "color": "#08306b",
        "weight": 1,
        "fillOpacity": 0.55,
    },
    tooltip=GeoJsonTooltip(fields=["name"] if "name" in waterbodies else [], aliases=["Name"]),
).add_to(map_object)

folium.GeoJson(
    waterways,
    name="OSM waterways",
    style_function=lambda feature: {
        "color": "#41b6c4",
        "weight": 2,
        "opacity": 0.8,
    },
).add_to(map_object)

folium.GeoJson(
    candidates_union,
    name="SAR flood candidates",
    style_function=lambda feature: {
        "fillColor": "#e31a1c",
        "color": "#b10026",
        "weight": 1,
        "fillOpacity": 0.55,
    },
).add_to(map_object)

folium.GeoJson(
    clusters,
    name="High-HAND terrain clusters",
    style_function=lambda feature: {
        "fillColor": "#ff7f00",
        "color": "#a65628",
        "weight": 1,
        "fillOpacity": 0.25,
    },
    tooltip=GeoJsonTooltip(
        fields=["cluster_id", "area_km2", "median_hand_m", "median_sar_fraction"],
        aliases=["Cluster", "Area km2", "Median HAND m", "Median SAR fraction"],
        localize=True,
    ) if "cluster_id" in clusters else None,
).add_to(map_object)

folium.GeoJson(
    buildings,
    name="Potentially exposed buildings",
    style_function=lambda feature: {
        "fillColor": "#984ea3",
        "color": "#6a1b9a",
        "weight": 0.5,
        "fillOpacity": 0.65,
    },
    tooltip=GeoJsonTooltip(
        fields=["name", "type", "overlap_percent"],
        aliases=["Name", "Type", "Flood overlap %"],
        localize=True,
    ) if set(["name", "type", "overlap_percent"]).issubset(buildings.columns) else None,
).add_to(map_object)

folium.GeoJson(
    roads,
    name="Potentially exposed roads",
    style_function=lambda feature: {
        "color": "#ffcc00",
        "weight": 3,
        "opacity": 0.9,
    },
).add_to(map_object)

summary_html = f"""
<div style="
    position: fixed; bottom: 24px; left: 24px; z-index: 1000;
    background: white; padding: 12px 14px; border-radius: 8px;
    box-shadow: 0 1px 8px rgba(0,0,0,.35); font-family: Arial, sans-serif;
">
  <b>Bengaluru flood prototype</b><br>
  SAR candidate polygons: {len(candidates):,}<br>
  OSM waterbodies: {len(waterbodies):,}<br>
  Exposed buildings: {len(buildings):,}<br>
  Exposed roads: {len(roads):,}<br>
  <small>Candidate areas are SAR/terrain analysis results, not an operational warning.</small>
</div>
"""
map_object.get_root().html.add_child(folium.Element(summary_html))

folium.LayerControl(collapsed=False).add_to(map_object)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
map_object.save(OUTPUT)

print("Bengaluru interactive map")
print(f"SAR candidate polygons: {len(candidates):,}")
print(f"OSM waterbodies: {len(waterbodies):,}")
print(f"Potentially exposed buildings: {len(buildings):,}")
print(f"Potentially exposed roads: {len(roads):,}")
print(f"Saved: {OUTPUT}")
