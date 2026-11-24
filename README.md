# Bengaluru Flood Area Mapping

GIS + Remote Sensing + AI prototype for flood extent mapping.

## Pipeline
Sentinel-1 SAR -> preprocessing -> flood/change detection -> DEM/slope filtering
-> OSM exposure analysis -> GeoTIFF/GeoJSON outputs -> web GIS visualization.

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline --demo
pytest
```

The demo creates synthetic before/after SAR data and runs the detection pipeline.
Replace the synthetic inputs with real Sentinel-1 data in the next phase.

To make the demo result more visible, run it with a simulated backscatter drop:

```bash
source .venv/bin/activate
python -m src.pipeline --demo --drop-db -8
```

The command prints a flood-candidate level and writes:

- `data/outputs/demo_flood_mask.tif`
- `data/outputs/demo_sar_change_db.tif`
- `data/outputs/demo_flood_preview.png`

You can also run the same detector on two aligned GeoTIFF rasters in dB:

```bash
python -m src.pipeline --before before.tif --after after.tif --slope slope.tif
```

The raster mode writes `custom_flood_mask.tif` and `custom_sar_change_db.tif` in
`data/outputs`. The printed result is a prototype flood-candidate assessment,
not an operational probability or flood warning.

## Bengaluru data map

Create an interactive map using the processed real-data products and OSM layers:

```bash
source .venv/bin/activate
python scripts/create_bengaluru_demo_map.py
```

Open `data/outputs/bengaluru_flood_demo.html`. The map combines:

- Real-data SAR flood-candidate polygons
- OSM waterbodies and waterways
- OSM buildings and roads with candidate-area exposure
- High-HAND terrain clusters

The existing demo oval is only synthetic; it is not used in this real-data map.

## Initial AOI
Bengaluru, Karnataka. The bounding box in `config.yaml` is an approximate starting AOI.
Use the final project AOI before producing scientific results.

## Data sources planned
- Sentinel-1 GRD: Copernicus Data Space / Sentinel Hub
- DEM: Copernicus DEM or authoritative equivalent
- Rainfall: IMD / ERA5-Land / GPM
- River/lake levels: authoritative local sources and/or GloFAS
- OSM: Geofabrik / Overpass

A simple backscatter threshold is only a baseline detector and must be validated before
being treated as an operational flood product.
