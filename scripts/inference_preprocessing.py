"""
scripts/inference_preprocessing.py
----------------------------------------
Preprocessing for inference: turns raw GeoTIFFs into tiled images ready for
prediction, and builds the georeferencing registry (``geodata.csv``) needed
to project detections back onto the original imagery.

Reuses the training pipeline's stages directly - nothing is duplicated:

    1. image_enhancement.enhance_image  - radiometric stretch + upsampling
    2. slicing.slice_image              - tiling (label_path=None: no
                                           annotations exist at inference time)
    3. tile_registry.build_geodata_csv  - tile -> source image + georeferencing

Parallelism strategy
~~~~~~~~~~~~~~~~~~~~
Steps 1-2 run in a ProcessPoolExecutor, worker count capped the same way as
``scripts/preprocessing.py``:

    max_workers = min(cpu_count, floor(available_RAM_GB / RAM_PER_WORKER_GB))

No CLI: edit configs/inference_preprocessing.yaml and run this file directly.

    PYTHONPATH=. python scripts/inference_preprocessing.py
"""

from __future__ import annotations

import concurrent.futures
import logging
import math
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional

import psutil
import yaml

from src.vessels_detect.preprocessing.image_enhancement import enhance_image
from src.vessels_detect.preprocessing.slicing import slice_image
from src.vessels_detect.inference.tile_registry import build_geodata_csv

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)-8s] %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Directory management
# ---------------------------------------------------------------------------

def _reset_directory(dir_path: Path) -> None:
    """Wipes a directory clean and recreates it to prevent file conflicts."""
    if dir_path.exists():
        logger.info("  Cleaning existing directory: %s", dir_path)
        shutil.rmtree(dir_path)
    dir_path.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Worker count helper
# ---------------------------------------------------------------------------

def _safe_worker_count(ram_per_worker_gb: float) -> int:
    available_gb = psutil.virtual_memory().available / (1024 ** 3)
    ram_cap = max(1, math.floor(available_gb / ram_per_worker_gb))
    cpu_cap = os.cpu_count() or 1
    n = min(cpu_cap, ram_cap)
    logger.info(
        "Worker cap: %d  (%.1f GB available / %.1f GB per worker, %d CPUs)",
        n, available_gb, ram_per_worker_gb, cpu_cap,
    )
    return n


# ---------------------------------------------------------------------------
# Stage 1 & 2 - enhancement + tiling
# ---------------------------------------------------------------------------

def process_single_image(
    image_path: Path, enhanced_dir: Path, tiled_dir: Path, split_name: str, cfg: Dict,
) -> Path:
    """Enhance one raw image, then tile it. Returns the enhanced image path."""
    enhanced_path = enhance_image(image_path, enhanced_dir, cfg)
    slice_image(enhanced_path, None, tiled_dir, split_name, cfg)
    return enhanced_path


def _run_parallel_with_fallback(
    image_paths: List[Path], enhanced_dir: Path, tiled_dir: Path,
    split_name: str, cfg: Dict, max_workers: int,
) -> List[Path]:
    results: Dict[Path, Optional[Path]] = {p: None for p in image_paths}
    failed: List[Path] = []

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_single_image, image_path, enhanced_dir, tiled_dir, split_name, cfg): image_path
            for image_path in image_paths
        }
        for future in concurrent.futures.as_completed(futures):
            image_path = futures[future]
            try:
                results[image_path] = future.result()
            except Exception as exc:
                logger.warning("Worker failed for %s (%s) - will retry sequentially.", image_path.name, exc)
                failed.append(image_path)

    if failed:
        logger.info("Retrying %d image(s) sequentially...", len(failed))
        for image_path in failed:
            try:
                results[image_path] = process_single_image(image_path, enhanced_dir, tiled_dir, split_name, cfg)
                logger.info("  [retry OK] %s", image_path.name)
            except Exception as exc:
                logger.error("  [retry FAILED] %s: %s", image_path.name, exc)

    return [v for v in results.values() if v is not None]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    config_path = Path("configs/inference_preprocessing.yaml")
    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)

    paths = {k: Path(v) for k, v in cfg["paths"].items()}
    raw_dir      = paths["raw_dir"]
    enhanced_dir = paths["enhanced_dir"]
    tiled_dir    = paths["tiled_dir"]
    geodata_csv  = paths["geodata_csv"]

    raw_images = sorted(raw_dir.glob("*.TIF")) + sorted(raw_dir.glob("*.tif"))
    if not raw_images:
        raise RuntimeError(f"No .tif files found in '{raw_dir}'.")

    ram_per_worker_gb = cfg.get("pipeline", {}).get("ram_per_worker_gb", 20.0)
    max_workers = _safe_worker_count(ram_per_worker_gb)
    split_name = cfg["tiling"].get("split_name", "tiles")

    logger.info("Starting Enhancement & Tiling (%d image(s))...", len(raw_images))
    _reset_directory(enhanced_dir)
    _reset_directory(tiled_dir)

    enhanced_paths = _run_parallel_with_fallback(
        raw_images, enhanced_dir, tiled_dir, split_name, cfg, max_workers
    )
    if not enhanced_paths:
        raise RuntimeError("All images failed during enhancement/tiling. Aborting.")

    tiled_images_dir = tiled_dir / cfg["tiling"].get("images_subdir", "images") / split_name
    n_tiles = build_geodata_csv(tiled_images_dir, geodata_csv)

    logger.info(
        "Pipeline complete. %d image(s) processed -> %d tile(s) registered in '%s'.",
        len(enhanced_paths), n_tiles, geodata_csv,
    )


if __name__ == "__main__":
    main()