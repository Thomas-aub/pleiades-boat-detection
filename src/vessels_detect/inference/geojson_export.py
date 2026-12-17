"""
src/vessels_detect/inference/geojson_export.py
----------------------------------------------------
Converts per-tile YOLO-OBB predictions back into georeferenced detections.

Coordinate flow per detection - the inverse of
``preprocessing/label_conversion.py``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
::

    "cls x1 y1 x2 y2 x3 y3 x4 y4 conf"   (tile-normalised; YoloPredictor output)
        -> pixel (col, row) in the tile          [x * tile_w, y * tile_h]
        -> tile CRS coords                       [tile affine transform, geodata.csv]
        -> WGS 84 (lon, lat)                      [pyproj]
        -> GeoJSON Feature (class_id, confidence)

One GeoJSON ``FeatureCollection`` is written per *source* image, aggregating
detections from every tile that was cut from it.
"""

from __future__ import annotations

import csv
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pyproj
from affine import Affine
from shapely.geometry import Polygon, mapping

logger = logging.getLogger(__name__)


class _TileInfo:
    """Georeferencing for one tile, as loaded from ``geodata.csv``."""

    __slots__ = ("source_image", "width", "height", "transform", "crs")

    def __init__(self, source_image: str, width: int, height: int, transform: Affine, crs: str) -> None:
        self.source_image = source_image
        self.width = width
        self.height = height
        self.transform = transform
        self.crs = crs


# ---------------------------------------------------------------------------
# geodata.csv loading
# ---------------------------------------------------------------------------

def _load_geodata(geodata_csv: Path) -> Dict[str, _TileInfo]:
    """Load ``geodata.csv`` into ``{tile_stem: _TileInfo}``."""
    registry: Dict[str, _TileInfo] = {}
    with open(geodata_csv, newline="") as fh:
        for row in csv.DictReader(fh):
            transform = Affine(
                float(row["transform_a"]), float(row["transform_b"]), float(row["transform_c"]),
                float(row["transform_d"]), float(row["transform_e"]), float(row["transform_f"]),
            )
            registry[Path(row["tile_name"]).stem] = _TileInfo(
                source_image=row["source_image"],
                width=int(row["width"]),
                height=int(row["height"]),
                transform=transform,
                crs=row["crs"],
            )
    return registry


# ---------------------------------------------------------------------------
# Prediction parsing
# ---------------------------------------------------------------------------

def _parse_obb_prediction_line(line: str) -> Optional[Tuple[int, float, List[Tuple[float, float]]]]:
    """Parse one Ultralytics OBB line: ``cls x1 y1 x2 y2 x3 y3 x4 y4 conf`` (10 fields)."""
    parts = line.strip().split()
    if len(parts) != 10:
        return None
    try:
        cls_id = int(float(parts[0]))
        conf = float(parts[-1])
        coords = [float(v) for v in parts[1:-1]]
        corners_norm = [(coords[i], coords[i + 1]) for i in range(0, 8, 2)]
        return cls_id, conf, corners_norm
    except ValueError:
        return None


def _corners_to_wgs84(
    corners_norm: List[Tuple[float, float]],
    tile: _TileInfo,
    transformer_cache: Dict[str, pyproj.Transformer],
) -> List[Tuple[float, float]]:
    """Tile-normalised corners -> pixel -> tile CRS -> WGS 84."""
    corners_px = [(x * tile.width, y * tile.height) for x, y in corners_norm]
    corners_crs = [tile.transform * (px, py) for px, py in corners_px]

    if tile.crs in ("EPSG:4326", ""):
        return corners_crs

    if tile.crs not in transformer_cache:
        transformer_cache[tile.crs] = pyproj.Transformer.from_crs(tile.crs, "EPSG:4326", always_xy=True)
    transformer = transformer_cache[tile.crs]

    xs, ys = zip(*corners_crs)
    lons, lats = transformer.transform(xs, ys)
    return list(zip(lons, lats))


# ---------------------------------------------------------------------------
# Public entry point - used by scripts/inference.py
# ---------------------------------------------------------------------------

def export_predictions_to_geojson(geodata_csv: Path, labels_dir: Path, out_dir: Path) -> int:
    """Convert every tile's YOLO-OBB prediction ``.txt`` into per-image GeoJSON.

    Args:
        geodata_csv: Registry produced by
            :func:`~src.vessels_detect.inference.tile_registry.build_geodata_csv`.
        labels_dir: Directory of Ultralytics OBB prediction ``.txt`` files
            (output of ``YoloPredictor.predict_directory``).
        out_dir: Directory where ``<source_image_stem>.geojson`` files are
            written, one per original (pre-tiling) image.

    Returns:
        Total number of detections written across all output files.
    """
    registry = _load_geodata(geodata_csv)
    out_dir.mkdir(parents=True, exist_ok=True)

    features_by_source: Dict[str, List[dict]] = defaultdict(list)
    transformer_cache: Dict[str, pyproj.Transformer] = {}
    n_skipped = 0

    for label_path in sorted(labels_dir.glob("*.txt")):
        tile = registry.get(label_path.stem)
        if tile is None:
            logger.warning("  [geojson] No geodata entry for tile '%s' - skipping.", label_path.name)
            continue

        for line in label_path.read_text(encoding="utf-8").splitlines():
            parsed = _parse_obb_prediction_line(line)
            if parsed is None:
                n_skipped += 1
                continue
            cls_id, conf, corners_norm = parsed

            corners_wgs84 = _corners_to_wgs84(corners_norm, tile, transformer_cache)
            polygon = Polygon(corners_wgs84)
            if polygon.area < 1e-12:
                continue

            source_stem = Path(tile.source_image).stem or "unknown_source"
            features_by_source[source_stem].append({
                "type": "Feature",
                "geometry": mapping(polygon),
                "properties": {
                    "class_id": cls_id,
                    "confidence": round(conf, 4),
                    "tile_name": label_path.stem,
                },
            })

    total_written = 0
    for source_stem, features in features_by_source.items():
        feature_collection = {"type": "FeatureCollection", "features": features}
        out_path = out_dir / f"{source_stem}.geojson"
        with open(out_path, "w") as fh:
            json.dump(feature_collection, fh)
        logger.info("  [geojson] '%s': %d detection(s) -> %s", source_stem, len(features), out_path)
        total_written += len(features)

    if n_skipped:
        logger.warning("  [geojson] Skipped %d malformed prediction line(s).", n_skipped)

    return total_written
