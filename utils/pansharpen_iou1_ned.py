#!/usr/bin/env python3
"""Find matching PAN tiles for NED files with IoU == 1, Brovey-pansharpen them,
and save all outputs into one folder named <rgb_stem>_NED<rgb_ext>.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)-8s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("pansharpen_ned_iou1")

TILE_SUFFIX_RE = re.compile(r"_(NED|RGB|P)_(R\d+C\d+)$", re.IGNORECASE)


@dataclass(frozen=True)
class PansharpenConfig:
    matches_json: Path
    ned_root: Path
    output_dir: Path
    iou_tol: float = 1e-6
    resample_algo: str = "cubic"
    output_dtype: str = "uint16"
    compress: str = "lzw"
    block_size: int = 512
    max_workers: int = 8
    overwrite: bool = False


def resolve_pan_for_ned(ned_path: Path, ned_root: Path) -> Optional[Path]:
    """Find the PAN counterpart for a NED tile by Pléiades Neo naming/folder rules."""
    pan_dir = Path(str(ned_path.parent).replace("_MS-FS", "_PAN"))

    candidate_names = [
        ned_path.name.replace("_MS-FS_", "_PAN_").replace("_NED_", "_P_"),
        re.sub(
            r"_NED_(R\d+C\d+)(?=\.tif(?:f)?$)",
            r"_P_\1",
            ned_path.name,
            flags=re.IGNORECASE,
        ).replace("_MS-FS_", "_PAN_"),
    ]

    for cname in dict.fromkeys(candidate_names):
        direct = pan_dir / cname
        if direct.is_file():
            return direct

    m = TILE_SUFFIX_RE.search(ned_path.stem)
    if m:
        tile_tag = f"_P_{m.group(2).upper()}{ned_path.suffix}"
        for p in ned_root.rglob("*"):
            if (
                p.is_file()
                and p.name.upper().endswith(tile_tag.upper())
                and "_PAN" in str(p.parent).upper()
            ):
                return p

    return None


def build_output_path(rgb_path: Path, output_dir: Path) -> Path:
    """Build <output_dir>/<rgb_stem>_NED<rgb_suffix>."""
    suffix = rgb_path.suffix if rgb_path.suffix else ".tif"
    return output_dir / f"{rgb_path.stem}_NED{suffix}"


def collect_iou1_tasks(
    matches_json: Path,
    ned_root: Path,
    output_dir: Path,
    iou_tol: float,
) -> List[Tuple[Path, Path, Path]]:
    """Extract (ned_path, pan_path, out_path) tuples for matches with IoU == 1."""
    data = json.loads(matches_json.read_text(encoding="utf-8"))
    tasks: List[Tuple[Path, Path, Path]] = []
    seen_out: set[Path] = set()

    for entry in data:
        rgb_raw = entry.get("rgb_path")
        if not rgb_raw:
            continue
        rgb_path = Path(rgb_raw)

        for match in entry.get("matches", []):
            iou = float(match.get("iou", 0.0))
            if abs(iou - 1.0) > iou_tol:
                continue

            ned_path = Path(match["ned_path"])
            if not ned_path.is_file():
                logger.warning("NED file from JSON does not exist: %s", ned_path)
                continue

            pan_path = resolve_pan_for_ned(ned_path, ned_root)
            if pan_path is None:
                logger.warning("No matching PAN file found for NED: %s", ned_path)
                continue

            out_path = build_output_path(rgb_path, output_dir)
            if out_path in seen_out:
                logger.warning("Duplicate output path '%s' skipped; check JSON matches.", out_path)
                continue
            seen_out.add(out_path)

            tasks.append((ned_path, pan_path, out_path))

    return sorted(tasks, key=lambda t: str(t[2]))


def _apply_brovey_block(
    ms_block: np.ndarray,
    pan_block: np.ndarray,
    dtype: np.dtype,
) -> np.ndarray:
    """Brovey transform: PS = (MS / mean(MS)) * PAN."""
    ms_float = ms_block.astype(np.float32)
    pan_float = pan_block.astype(np.float32)

    pseudo_pan = np.mean(ms_float, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(pseudo_pan > 0, pan_float / pseudo_pan, 0.0)

    ps_float = ms_float * ratio
    dtype_max = np.iinfo(dtype).max if np.issubdtype(dtype, np.integer) else 1.0
    return np.clip(ps_float, 0, dtype_max).astype(dtype)


def process_single_task(
    ned_path: Path,
    pan_path: Path,
    out_path: Path,
    cfg: PansharpenConfig,
) -> Tuple[bool, str]:
    """Brovey-pansharpen a single (NED, PAN) pair and write to out_path."""
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if out_path.exists() and not cfg.overwrite:
            return True, f"Skipped (exists): {out_path.name}"

        resampling_map = {
            "nearest": Resampling.nearest,
            "bilinear": Resampling.bilinear,
            "cubic": Resampling.cubic,
            "lanczos": Resampling.lanczos,
        }
        resample_enum = resampling_map.get(cfg.resample_algo.lower(), Resampling.cubic)
        out_dtype = np.dtype(cfg.output_dtype)

        with rasterio.open(pan_path) as pan_src, rasterio.open(ned_path) as ned_src:
            profile = pan_src.profile.copy()
            profile.update(
                dtype=cfg.output_dtype,
                count=ned_src.count,
                compress=cfg.compress,
                predictor=2,
                tiled=True,
                blockxsize=cfg.block_size,
                blockysize=cfg.block_size,
                BIGTIFF="YES",
            )

            vrt_options = {
                "resampling": resample_enum,
                "transform": pan_src.transform,
                "height": pan_src.height,
                "width": pan_src.width,
                "crs": pan_src.crs,
            }

            tmp_path = out_path.with_suffix(f"{out_path.suffix}.tmp")
            with WarpedVRT(ned_src, **vrt_options) as vrt_ned:
                with rasterio.open(tmp_path, "w", **profile) as dst:
                    for _, window in dst.block_windows(1):
                        pan_data = pan_src.read(1, window=window)
                        ned_data = vrt_ned.read(window=window)

                        if pan_data.max() == 0 and ned_data.max() == 0:
                            dst.write(np.zeros_like(ned_data, dtype=out_dtype), window=window)
                            continue

                        ps_data = _apply_brovey_block(ned_data, pan_data, out_dtype)
                        dst.write(ps_data, window=window)

                    dst.update_tags(
                        **ned_src.tags(),
                        pansharpened="true",
                        source_product="NED",
                        method="brovey",
                    )

            tmp_path.replace(out_path)
            return True, f"Success: {out_path.name}"

    except Exception as exc:
        return False, f"Failed {ned_path.name}: {exc}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pansharpen IoU==1 NED matches and save all outputs in one folder as <rgb_name>_NED.tif."
    )
    parser.add_argument(
        "--matches-json",
        type=Path,
        default=Path("rgb_to_ned_corner_matches.json"),
        help="Path to JSON generated by match_rgb_to_ned_by_corners.py.",
    )
    parser.add_argument(
        "--ned-root",
        type=Path,
        default=Path("/mnt/DATA/thomas/data_center/Madagascar/PL_NEO/zone1_2"),
        help="Root directory of Pléiades Neo acquisitions.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("./pansharpened_ned_flat"),
        help="Single output folder for all generated <rgb_name>_NED.tif files.",
    )
    parser.add_argument(
        "--iou-tol",
        type=float,
        default=1e-6,
        help="Tolerance around iou == 1.0 (default: 1e-6).",
    )
    parser.add_argument(
        "--resample",
        choices=["nearest", "bilinear", "cubic", "lanczos"],
        default="cubic",
        help="Resampling algorithm for WarpedVRT (default: cubic).",
    )
    parser.add_argument(
        "--dtype",
        default="uint16",
        help="Output raster dtype (default: uint16).",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=512,
        help="Tiled block width/height (default: 512).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of worker processes (default: 8).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files.",
    )
    args = parser.parse_args()

    cfg = PansharpenConfig(
        matches_json=args.matches_json,
        ned_root=args.ned_root,
        output_dir=args.output_dir,
        iou_tol=args.iou_tol,
        resample_algo=args.resample,
        output_dtype=args.dtype,
        block_size=args.block_size,
        max_workers=args.workers,
        overwrite=args.overwrite,
    )

    t0 = time.perf_counter()
    tasks = collect_iou1_tasks(cfg.matches_json, cfg.ned_root, cfg.output_dir, cfg.iou_tol)
    if not tasks:
        logger.warning("No IoU == 1 NED + PAN pairs found.")
        return

    logger.info("Found %d task(s) -> saving all to %s", len(tasks), cfg.output_dir)
    ok, fail = 0, 0

    with concurrent.futures.ProcessPoolExecutor(max_workers=cfg.max_workers) as pool:
        futures = {
            pool.submit(process_single_task, ned_p, pan_p, out_p, cfg): out_p
            for ned_p, pan_p, out_p in tasks
        }
        with tqdm(total=len(tasks), desc="Pansharpening NED", unit="tif") as pbar:
            for fut in concurrent.futures.as_completed(futures):
                success, msg = fut.result()
                if success:
                    ok += 1
                else:
                    fail += 1
                    logger.error(msg)
                pbar.update(1)

    elapsed = time.perf_counter() - t0
    logger.info("Done in %.1fs — %d succeeded, %d failed.", elapsed, ok, fail)


if __name__ == "__main__":
    main()