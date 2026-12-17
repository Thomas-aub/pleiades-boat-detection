"""
src/vessels_detect/models/yolo_predictor.py
------------------------------------------------
Runs a trained YOLO-OBB checkpoint over a directory of inference tiles.

Companion to :class:`~src.vessels_detect.models.yolo_trainer.YoloTrainer`:
where the trainer owns the *training* loop, this class owns *inference*.
Both are thin wrappers around the Ultralytics ``YOLO`` object so the
project's business logic (georeferencing, dataset layout, ...) never
depends on Ultralytics internals directly.

Design decisions
-----------------
- **Streaming.** ``model.predict(..., stream=True)`` yields results one
  tile at a time instead of materialising a full list - consistent with
  the "one array in memory at a time" rule used throughout
  ``preprocessing/``.
- **Manual array loading.** Tiles are read with ``cv2.imread`` and passed
  as arrays rather than file paths, to force RGB decoding regardless of a
  tile's GeoTIFF photometric tag (see the grayscale-decode bug this
  worked around). The cost: Ultralytics has no filename to attach to an
  array source, so every call's label file is written under the same
  generic name. Each is renamed to the tile's own stem right after the
  call (see ``_rename_predicted_label``) - without this, every tile's
  output silently overwrites the last, and downstream georeferencing in
  :mod:`geojson_export` can't match anything.
- **Native txt export.** Predictions are written with Ultralytics'
  ``save_txt=True, save_conf=True``, which for the ``obb`` task produces
  ``cls x1 y1 x2 y2 x3 y3 x4 y4 conf`` lines (coordinates normalised to
  the tile) - the exact format consumed by
  :mod:`src.vessels_detect.inference.geojson_export`.
- **Logging only.** No ``print`` statements; all output goes through the
  standard ``logging`` module.
- **Quiet native libraries.** Both Ultralytics and OpenCV log outside of
  this project's logging config and reset their own level on nearly every
  call, so both are silenced via environment variables set before import
  *and* re-asserted on every predict call - see module-level setup below
  and the loop in ``predict_directory``.

Typical usage::

    predictor = YoloPredictor(weights="weights/best.pt", imgsz=1536, conf=0.25)
    labels_dir = predictor.predict_directory(tiles_dir, out_dir)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional, Union

# Must be set before `cv2`/`ultralytics` are imported anywhere in the
# process: both libraries read their verbosity from these env vars at
# import time, and runtime-only suppression (e.g. cv2.utils.logging.
# setLogLevel) doesn't reliably reach OpenCV's statically-registered
# "global" log tag used by the TIFF decoder in all builds.
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
os.environ.setdefault("YOLO_VERBOSE", "False")

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class YoloPredictor:
    """Loads a YOLO-OBB checkpoint and runs inference on a tile directory.

    Args:
        weights: Path to a trained ``.pt`` checkpoint.
        imgsz: Inference image size - should match the tile size used at
            training time (``training.imgsz`` in ``configs/train.yaml``).
        conf: Confidence threshold below which detections are discarded.
        iou: IoU threshold used by NMS.
        device: GPU index, ``"cpu"``, or a list of GPU indices.

    Raises:
        ImportError: If the ``ultralytics`` package is not installed.
    """

    def __init__(
        self,
        weights: Union[str, Path],
        imgsz: int = 1536,
        conf: float = 0.25,
        iou: float = 0.45,
        device: Any = 0,
    ) -> None:
        try:
            from ultralytics import YOLO  # noqa: F401 - validate at init time
        except ImportError as exc:
            raise ImportError(
                "The 'ultralytics' package is required for YoloPredictor. "
                "Install it with:  pip install ultralytics"
            ) from exc

        self._weights = Path(weights)
        self._imgsz   = imgsz
        self._conf    = conf
        self._iou     = iou
        self._device  = device
        self._model: Optional[Any] = None  # ultralytics.YOLO, typed as Any for mypy

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_model(self) -> None:
        """Load the checkpoint given at construction time.

        Raises:
            FileNotFoundError: If the checkpoint path does not exist.
        """
        from ultralytics import YOLO

        if not self._weights.exists():
            raise FileNotFoundError(f"Checkpoint not found: '{self._weights}'.")

        logger.info("Loading checkpoint: %s", self._weights)
        self._model = YOLO(str(self._weights))

    def predict_directory(self, tiles_dir: Path, out_dir: Path) -> Path:
        """Run inference on every tile in *tiles_dir* and write OBB label ``.txt`` files.

        Args:
            tiles_dir: Directory of tile GeoTIFFs (output of
                ``slicing.slice_image`` / the inference preprocessing pipeline).
            out_dir: Root directory for Ultralytics' run output.

        Returns:
            Path to the directory containing the written label ``.txt`` files,
            one per tile that had at least one detection, named after that
            tile's own stem.

        Raises:
            FileNotFoundError: If *tiles_dir* does not exist.
        """
        if self._model is None:
            self.load_model()
        if not tiles_dir.exists():
            raise FileNotFoundError(f"Tiles directory not found: '{tiles_dir}'.")

        run_name = "labels_run"
        labels_dir = out_dir / run_name / "labels"
        tile_paths = list(tiles_dir.glob("*.tif"))
        logger.info("Running inference on %d tile(s) from '%s'", len(tile_paths), tiles_dir)

        # Snapshot of whatever already sits in labels_dir (e.g. leftovers
        # from a previous run - nothing cleans this directory between runs)
        # so those files can never be misattributed to the first new tile.
        known_labels = {p.name for p in labels_dir.glob("*.txt")} if labels_dir.exists() else set()

        n_with_detections = 0
        n_decoded_grayscale = 0
        debug_counter = 0  # We will print extreme debug info for the first 3 tiles

        for i, tile_path in enumerate(tile_paths):
            # IMREAD_UNCHANGED preserves bit depth (e.g. 16-bit) if present.
            img = cv2.imread(str(tile_path), cv2.IMREAD_UNCHANGED)
            if img is None:
                logger.warning("Could not read tile, skipping: %s", tile_path.name)
                continue

            if i == 0:
                logger.info("First tile decoded as shape=%s dtype=%s", img.shape, img.dtype)

            # --- PRE-PROCESSING & CHANNEL ALIGNMENT ---
            if img.ndim == 2 or img.shape[2] == 1:
                n_decoded_grayscale += 1
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            elif img.shape[2] == 3:
                # Force BGR to RGB
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Safety Net: Force to uint8 if it somehow survived as uint16
            if img.dtype == np.uint16:
                img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

            # --- DEBUGGING PRINTS (Only for first 3 tiles) ---
            if debug_counter < 280:
                logger.info(f"\n--- TILE DEBUG [{debug_counter+1}/3]: {tile_path.name} ---")
                logger.info(f"  Final Image Shape: {img.shape}")
                logger.info(f"  Final Image Dtype: {img.dtype}")
                logger.info(f"  Image Min/Max/Mean: {img.min()} / {img.max()} / {img.mean():.2f}")
                logger.info(f"  Center Pixel (RGB): {img[img.shape[0]//2, img.shape[1]//2]}")
                
                # Check for completely black/blank images
                if img.max() == 0:
                    logger.warning("  !!! WARNING: Image is completely black (all zeros) !!!")

            # Reasserted every call
            logging.getLogger("ultralytics").setLevel(logging.ERROR)

            results = self._model.predict(
                source=img,
                imgsz=self._imgsz,
                conf=self._conf,
                iou=self._iou,
                device=self._device,
                task="obb",
                save=False,
                save_txt=True,
                save_conf=True,
                project=str(out_dir),
                name=run_name,
                exist_ok=True,
                stream=True,
                verbose=False,
            )
            
            for result in results:
                if result.obb is not None and len(result.obb) > 0:
                    labels_dir.mkdir(parents=True, exist_ok=True)
                    target_txt = labels_dir / f"{tile_path.stem}.txt"
                    
                    with open(target_txt, "w") as f:
                        for i in range(len(result.obb)):
                            cls_id = int(result.obb.cls[i].item())
                            conf = result.obb.conf[i].item()
                            
                            # xyxyxyxn gives the 8 normalized coordinates (x1 y1 ... x4 y4)
                            # TO THIS:
                            corners = result.obb.xyxyxyxyn[i].cpu().numpy().flatten()
                            
                            # Format exactly how geojson_export expects it: 
                            # cls x1 y1 x2 y2 x3 y3 x4 y4 conf
                            line = f"{cls_id} " + " ".join([f"{v:.6f}" for v in corners]) + f" {conf:.6f}\n"
                            f.write(line)
                            
                    n_with_detections += 1


        logger.info(
            "Inference complete: %d/%d tile(s) had detections, %d/%d decoded grayscale -> %s",
            n_with_detections, len(tile_paths), n_decoded_grayscale, len(tile_paths), labels_dir,
        )
        return labels_dir

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _find_new_label(labels_dir: Path, known_names: set) -> Optional[Path]:
        """Return the label file ``predict()`` just wrote for the current tile, if any.

        Array sources carry no filename, so Ultralytics writes every call's
        output under the same generic name. Diffing against *known_names*
        (rather than a plain glob) is what makes this safe to call
        repeatedly in a loop: a zero-detection tile leaves no new file, and
        an already-renamed file from an earlier tile is never picked up
        again as if it belonged to the current one.

        Returns:
            Path to the newly written file, or ``None`` if the tile had no
            detections (a normal outcome, not an error).
        """
        if not labels_dir.exists():
            return None

        new_files = [p for p in labels_dir.glob("*.txt") if p.name not in known_names]
        if not new_files:
            return None
        if len(new_files) > 1:
            logger.warning(
                "Expected at most 1 new label file, found %d in '%s' - keeping the first.",
                len(new_files), labels_dir,
            )
        return new_files[0]