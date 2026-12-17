"""
src/vessels_detect/inference/tile_registry.py
--------------------------------------------------
Builds ``geodata.csv`` - the registry that lets predictions made on
individual tiles be projected back onto their source image.

Every tile written by :func:`slicing.slice_image` already carries its own
CRS and affine transform in its GeoTIFF header, plus a ``source_tif`` tag
identifying the enhanced image it was cut from (see
``preprocessing/slicing.py::_write_tiles``). This module only reads that
header back out and flattens it to CSV - no tiling logic is duplicated.

Memory safety
~~~~~~~~~~~~~
Only one tile's (small) metadata header is open at a time; pixel data is
never read.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import List

import rasterio

logger = logging.getLogger(__name__)

_IMAGE_GLOBS = ("*.tif", "*.tiff")

_CSV_FIELDS = [
    "tile_name", "source_image", "width", "height", "crs",
    "transform_a", "transform_b", "transform_c",
    "transform_d", "transform_e", "transform_f",
]


def _iter_tile_paths(tiles_dir: Path) -> List[Path]:
    tile_paths: List[Path] = []
    for pattern in _IMAGE_GLOBS:
        tile_paths.extend(tiles_dir.glob(pattern))
    return sorted(tile_paths)


# ---------------------------------------------------------------------------
# Public entry point - used by scripts/inference_preprocessing.py
# ---------------------------------------------------------------------------

def build_geodata_csv(tiles_dir: Path, out_csv: Path) -> int:
    """Scan every tile GeoTIFF in *tiles_dir* and record its georeferencing.

    Args:
        tiles_dir: Directory of tile GeoTIFFs (output of
            ``slicing.slice_image``).
        out_csv: Destination path for ``geodata.csv``.

    Returns:
        Number of tiles registered.
    """
    tile_paths = _iter_tile_paths(tiles_dir)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    n_written = 0
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDS)
        writer.writeheader()

        for tile_path in tile_paths:
            with rasterio.open(tile_path) as ds:
                source_image = ds.tags().get("source_tif", "")
                if not source_image:
                    logger.warning("  [geodata] '%s' has no 'source_tif' tag.", tile_path.name)

                a, b, c, d, e, f = ds.transform[:6]
                writer.writerow({
                    "tile_name": tile_path.name,
                    "source_image": source_image,
                    "width": ds.width,
                    "height": ds.height,
                    "crs": str(ds.crs),
                    "transform_a": a, "transform_b": b, "transform_c": c,
                    "transform_d": d, "transform_e": e, "transform_f": f,
                })
            n_written += 1

    logger.info("  [geodata] Registered %d tile(s) -> %s", n_written, out_csv)
    return n_written
