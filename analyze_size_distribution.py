#!/usr/bin/env python3
import json
import math
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyproj
import rasterio
from shapely.geometry import Polygon

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)-8s] %(message)s")
logger = logging.getLogger(__name__)

# GDAL/QGIS missing int32 field sentinel
_INT32_NODATA = -2147483647

def _find_geojson(raw_dir: Path, stem: str) -> Optional[Path]:
    """Find the corresponding GeoJSON file for a given image stem."""
    for ext in (".geojson", ".json"):
        candidate = raw_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None

def _obb_corners_wgs84(feature: dict) -> Optional[List[Tuple[float, float]]]:
    """Extract 4 corners (lon, lat) fixing it via Shapely's minimum_rotated_rectangle."""
    try:
        coords = feature["geometry"]["coordinates"][0]
        poly = Polygon(coords)
        if not poly.is_valid:
            poly = poly.buffer(0)
            if not poly.is_valid:
                return None

        pts = list(poly.minimum_rotated_rectangle.exterior.coords)
        if pts[0] == pts[-1]:
            pts = pts[:-1]
        if len(pts) != 4:
            return None
        return [(float(p[0]), float(p[1])) for p in pts]
    except Exception as exc:
        logger.debug("Could not extract OBB: %s", exc)
        return None

def _project_corners(
    corners_wgs84: List[Tuple[float, float]],
    transformer: Optional[pyproj.Transformer],
) -> List[Tuple[float, float]]:
    """Project WGS84 corners to the target CRS."""
    if transformer is None:
        return corners_wgs84
    xs, ys = [c[0] for c in corners_wgs84], [c[1] for c in corners_wgs84]
    tx, ty = transformer.transform(xs, ys)
    return list(zip(tx, ty))

def calculate_obb_dimensions(corners: List[Tuple[float, float]]) -> Tuple[float, float]:
    """Calculate length and width of the OBB from its 4 corners."""
    p0, p1, p2 = corners[0], corners[1], corners[2]
    
    # Calculate lengths of two adjacent edges
    edge1 = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    edge2 = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    
    length = max(edge1, edge2)
    width = min(edge1, edge2)
    return length, width

def analyze_size_distribution(raw_dir: Path) -> pd.DataFrame:
    raw_images = sorted(raw_dir.glob("*.tif"))
    if not raw_images:
        raise RuntimeError(f"No .tif files found in '{raw_dir}'.")

    records = []

    for image_path in raw_images:
        geojson_path = _find_geojson(raw_dir, image_path.stem)
        
        if geojson_path is None:
            logger.warning("No GeoJSON for '%s' - skipping.", image_path.name)
            continue

        with open(geojson_path) as fh:
            features = json.load(fh).get("features", [])

        # Read CRS for accurate physical distance calculation
        with rasterio.open(image_path) as ds:
            crs_str = str(ds.crs)
            
        transformer = None if crs_str == "EPSG:4326" else pyproj.Transformer.from_crs(
            "EPSG:4326", crs_str, always_xy=True
        )

        for feature in features:
            raw_cls_value = feature.get("properties", {}).get("class_id")
            if raw_cls_value is None or int(raw_cls_value) == _INT32_NODATA:
                continue
            
            cls_id = int(raw_cls_value)
            
            corners_wgs84 = _obb_corners_wgs84(feature)
            if corners_wgs84 is None:
                continue

            # Project corners to image CRS (usually a metric projection like UTM)
            corners_crs = _project_corners(corners_wgs84, transformer)
            
            length, width = calculate_obb_dimensions(corners_crs)
            area = length * width

            records.append({
                "image_name": image_path.name,
                "class_id": cls_id,
                "length": length,
                "width": width,
                "area": area,
                "aspect_ratio": length / width if width > 0 else 0
            })

    return pd.DataFrame(records)

def main():
    # Setup raw data path (matching configs/preprocessing.yaml)
    raw_dir = Path("data/raw")
    
    logger.info("Starting size distribution analysis...")
    df = analyze_size_distribution(raw_dir)
    
    if df.empty:
        logger.error("No valid annotations found.")
        return

    # Generate rich distribution statistics via pandas
    logger.info("Analysis complete. Generating distribution metrics...")
    
    for cls_id, group in df.groupby("class_id"):
        print(f"\n" + "="*50)
        print(f" CLASS ID: {cls_id} | TOTAL OBJECTS: {len(group)} ")
        print("="*50)
        
        # We drop the class_id column for the summary table
        summary = group[["length", "width", "area", "aspect_ratio"]].describe(
            percentiles=[.05, .25, .5, .75, .95]
        ).T
        
        # Round for cleaner console output
        print(summary.round(2).to_string())
        
    # Optional: Save the raw dataset to CSV for plotting histograms later
    out_csv = Path("size_distribution_raw_data.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nRaw data saved to {out_csv} for further plotting/analysis.")

if __name__ == "__main__":
    main()