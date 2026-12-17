#!/usr/bin/env python3
"""
scripts/inference.py
-------------------------
Entry-point for running a trained YOLO-OBB checkpoint over pre-tiled
inference imagery and exporting georeferenced detections.

Reads ``configs/inference.yaml`` and runs:

    1. YoloPredictor.predict_directory      - model weights -> per-tile .txt
    2. geojson_export.export_predictions_to_geojson
                                             - .txt + geodata.csv -> per-source-image .geojson

Expects ``scripts/inference_preprocessing.py`` to have already produced the
tiled images and ``geodata.csv``.

Usage::

    PYTHONPATH=. python scripts/inference.py
    PYTHONPATH=. python scripts/inference.py --config configs/inference.yaml
    PYTHONPATH=. python scripts/inference.py --weights weights/best.pt
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

import yaml

from src.vessels_detect.inference.yolo_predictor import YoloPredictor
from src.vessels_detect.inference.geojson_export import export_predictions_to_geojson


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)-8s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    logging.getLogger("ultralytics").setLevel(logging.WARNING)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Parsed :class:`argparse.Namespace`.
    """
    parser = argparse.ArgumentParser(
        description="Run YOLO-OBB inference on pre-tiled imagery and export GeoJSON.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/inference.yaml"),
        help="Path to the inference config YAML (default: configs/inference.yaml).",
    )
    parser.add_argument(
        "--weights", type=Path, default=None,
        help="Override model.weights from the YAML.",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    """Load config, run inference on every tile, then export GeoJSON per source image.

    Args:
        argv: Optional argument list (for testing).

    Returns:
        Exit code: ``0`` on success, ``1`` on failure.
    """
    _configure_logging()
    args = _parse_args(argv)

    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)

    weights = args.weights or Path(cfg["model"]["weights"])
    if not weights.exists():
        logger.critical("Weights file not found: %s", weights)
        return 1

    paths = {k: Path(v) for k, v in cfg["paths"].items()}
    tiled_images_dir = paths["tiled_images_dir"]
    geodata_csv       = paths["geodata_csv"]
    predictions_dir   = paths["predictions_dir"]
    geojson_dir        = paths["geojson_dir"]

    if not geodata_csv.exists():
        logger.critical(
            "geodata.csv not found at '%s' - run scripts/inference_preprocessing.py first.", geodata_csv
        )
        return 1

    predict_cfg = cfg.get("predict", {})
    predictor = YoloPredictor(
        weights=weights,
        imgsz=int(predict_cfg.get("imgsz", 1536)),
        conf=float(predict_cfg.get("conf", 0.25)),
        iou=float(predict_cfg.get("iou", 0.45)),
        device=predict_cfg.get("device", 0),
    )

    logger.info("YOLO-OBB Inference")
    logger.info("  Weights : %s", weights)
    logger.info("  Tiles   : %s", tiled_images_dir)

    try:
        predictor.load_model()
        labels_dir = predictor.predict_directory(tiled_images_dir, predictions_dir)
    except FileNotFoundError as exc:
        logger.critical("File not found: %s", exc)
        return 1
    except Exception as exc:  # noqa: BLE001
        logger.critical("Inference failed: %s", exc, exc_info=True)
        return 1

    n_detections = export_predictions_to_geojson(geodata_csv, labels_dir, geojson_dir)
    logger.info("Done. %d detection(s) exported to '%s'.", n_detections, geojson_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
