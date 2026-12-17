#!/usr/bin/env python3
"""Match RGB GeoTIFFs in a raw folder to NED GeoTIFFs by geographic corners/bounds."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import rasterio
from rasterio.warp import transform_bounds
from shapely.geometry import box

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)-8s] %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class RasterFootprint:
    path: Path
    crs: Optional[str]
    bounds_native: Tuple[float, float, float, float]  # (left, bottom, right, top)
    bounds_wgs84: Tuple[float, float, float, float]   # (minx, miny, maxx, maxy)
    corners_wgs84: List[Tuple[float, float]]          # [NW, NE, SE, SW]

    @property
    def polygon_wgs84(self):
        minx, miny, maxx, maxy = self.bounds_wgs84
        return box(minx, miny, maxx, maxy)


def _bounds_to_corners(bounds: Tuple[float, float, float, float]) -> List[Tuple[float, float]]:
    left, bottom, right, top = bounds
    return [
        (left, top),     # NW
        (right, top),    # NE
        (right, bottom), # SE
        (left, bottom),  # SW
    ]


def read_footprint(tif_path: Path) -> Optional[RasterFootprint]:
    """Read geographic bounds and corners (converted to EPSG:4326 when CRS exists)."""
    try:
        with rasterio.open(tif_path) as src:
            if src.crs is None or src.bounds is None:
                logger.warning("Missing CRS or bounds for %s; skipping.", tif_path)
                return None

            b_native = (src.bounds.left, src.bounds.bottom, src.bounds.right, src.bounds.top)
            b_wgs84 = transform_bounds(src.crs, "EPSG:4326", *b_native, densify_pts=21)
            return RasterFootprint(
                path=tif_path,
                crs=str(src.crs),
                bounds_native=b_native,
                bounds_wgs84=tuple(b_wgs84),
                corners_wgs84=_bounds_to_corners(tuple(b_wgs84)),
            )
    except Exception as exc:
        logger.error("Failed reading footprint from %s: %s", tif_path, exc)
        return None


def find_tifs(folder: Path, recursive: bool = True) -> List[Path]:
    iterator = folder.rglob("*") if recursive else folder.glob("*")
    return sorted(
        p for p in iterator if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}
    )


def is_ned_candidate(tif_path: Path) -> bool:
    """Filter for NED files when scanning the acquisition archive."""
    name_upper = tif_path.name.upper()
    if "_RGB_" in name_upper or "_P_" in name_upper:
        return False
    return "_NED_" in name_upper or "NED" in name_upper


def match_footprints(
    rgb_list: List[RasterFootprint],
    ned_list: List[RasterFootprint],
    min_overlap_ratio: float = 0.0,
) -> List[dict]:
    """Find overlapping NED footprints for each RGB footprint, ranked by overlap."""
    results: List[dict] = []

    for rgb in rgb_list:
        rgb_poly = rgb.polygon_wgs84
        rgb_area = rgb_poly.area
        if rgb_area <= 0:
            continue

        matches = []
        for ned in ned_list:
            ned_poly = ned.polygon_wgs84
            if not rgb_poly.intersects(ned_poly):
                continue

            inter_area = rgb_poly.intersection(ned_poly).area
            overlap_of_rgb = inter_area / rgb_area
            union_area = rgb_poly.union(ned_poly).area
            iou = inter_area / union_area if union_area > 0 else 0.0

            # Max corner-to-corner distance in degrees (rough indicator of exact tile match)
            max_corner_delta = max(
                ((r_pt[0] - n_pt[0]) ** 2 + (r_pt[1] - n_pt[1]) ** 2) ** 0.5
                for r_pt, n_pt in zip(rgb.corners_wgs84, ned.corners_wgs84)
            )

            if overlap_of_rgb >= min_overlap_ratio:
                matches.append(
                    {
                        "ned_path": str(ned.path),
                        "overlap_of_rgb": round(overlap_of_rgb, 6),
                        "iou": round(iou, 6),
                        "max_corner_delta_deg": round(max_corner_delta, 8),
                        "ned_corners_wgs84": ned.corners_wgs84,
                    }
                )

        matches.sort(key=lambda m: (-m["overlap_of_rgb"], m["max_corner_delta_deg"]))
        results.append(
            {
                "rgb_path": str(rgb.path),
                "rgb_crs": rgb.crs,
                "rgb_corners_wgs84": rgb.corners_wgs84,
                "num_matches": len(matches),
                "matches": matches,
            }
        )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Find matching NED GeoTIFFs for RGB GeoTIFFs based on geographic corners."
    )
    parser.add_argument(
        "--rgb-dir",
        type=Path,
        default=Path("/home/thomas/Documents/code/pleiades-boat-detection/data/raw"),
        help="Directory containing RGB GeoTIFFs.",
    )
    parser.add_argument(
        "--ned-dir",
        type=Path,
        default=Path("/mnt/DATA/thomas/data_center/Madagascar/PL_NEO/zone1_2"),
        help="Root directory to search recursively for NED GeoTIFFs.",
    )
    parser.add_argument(
        "--min-overlap",
        type=float,
        default=0.0,
        help="Minimum fraction of RGB area overlapped by NED (0.0 = any intersection).",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("rgb_to_ned_corner_matches.json"),
        help="Output JSON file path.",
    )
    args = parser.parse_args()

    rgb_files = find_tifs(args.rgb_dir, recursive=True)
    all_ned_candidates = [p for p in find_tifs(args.ned_dir, recursive=True) if is_ned_candidate(p)]

    logger.info("Found %d TIFF(s) in %s", len(rgb_files), args.rgb_dir)
    logger.info("Found %d NED candidate TIFF(s) under %s", len(all_ned_candidates), args.ned_dir)

    rgb_fps = [fp for p in rgb_files if (fp := read_footprint(p)) is not None]
    ned_fps = [fp for p in all_ned_candidates if (fp := read_footprint(p)) is not None]

    matched = match_footprints(rgb_fps, ned_fps, min_overlap_ratio=args.min_overlap)

    for item in matched:
        top = item["matches"][0] if item["matches"] else None
        if top:
            logger.info(
                "%s -> %d match(es); best: %s (overlap=%.2f%%, max_corner_diff=%.6f deg)",
                Path(item["rgb_path"]).name,
                item["num_matches"],
                Path(top["ned_path"]).name,
                top["overlap_of_rgb"] * 100,
                top["max_corner_delta_deg"],
            )
        else:
            logger.warning("No overlapping NED found for %s", item["rgb_path"])

    args.out_json.write_text(json.dumps(matched, indent=2), encoding="utf-8")
    logger.info("Wrote match report to %s", args.out_json)


if __name__ == "__main__":
    main()