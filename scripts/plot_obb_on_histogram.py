"""
plot_obb_on_histogram.py
----------------------------------------------------------------------------
Diagnostic: does the 16-bit -> 8-bit radiometric stretch compress or erase
pirogue signal relative to the water/land background?

For one raw GeoTIFF + its matching GeoJSON annotations, this script:

  1. Reads the RAW (16-bit) pixel data and plots the full-scene histogram,
     per band.
  2. Extracts the pixel values that fall *inside* each pirogue's OBB
     (rasterised mask, not just the bounding box) and overlays their
     distribution on top of the scene histogram.
  3. Repeats the same two steps for the ENHANCED (8-bit, post-stretch)
     version of the same image, if you point it at one, so you can
     visually compare separation before vs. after the stretch.

This deliberately mirrors the coordinate-handling logic already used in
label_conversion.py (GeoJSON -> pixel via inverse affine) rather than
reimplementing it differently, so results are consistent with what your
actual pipeline does.

No CLI - edit the CONFIG block below and run directly.

    PYTHONPATH=. python plot_obb_on_histogram.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pyproj
import rasterio
from rasterio.features import rasterize
from shapely.geometry import Polygon

# =============================================================================
# CONFIG
# =============================================================================

CONFIG = {
    # Raw 16-bit source GeoTIFF and its matching GeoJSON (same stem, as
    # used by label_conversion.py's _find_geojson).
    "raw_image_path": "data/raw/IMG_PNEO4_STD_202307110731005_MS-FS_ORT_PWOI_000373520_5_3_F_1_RGB_R1C1.tif",
    "raw_geojson_path": "data/raw/IMG_PNEO4_STD_202307110731005_MS-FS_ORT_PWOI_000373520_5_3_F_1_RGB_R1C1.geojson",  # None -> auto-match "<stem>.geojson" / "<stem>.json" next to raw_image_path

    # Optional: the *enhanced* (8-bit, post radiometric-stretch) version of
    # the same scene, to compare before/after. Set to None to skip.
    "enhanced_image_path": None,

    # 1-based band indices to analyse (matches cfg["radiometric"]["bands"]
    # in preprocessing.yaml).
    "bands": [1, 2, 3],
    "band_names": ["Band 1 (R)", "Band 2 (G)", "Band 3 (B)"],
    "band_colors": ["red", "green", "blue"],

    # Same annotation-filtering semantics as label_conversion.py, so the
    # set of pirogues you're checking here matches what actually reaches
    # the model.
    "class_map": {0: 0, 1: 0},
    "skip_classes": [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
    "pirogue_class_ids": [0, 1],  # which *yolo* class ids (post class_map) count as "pirogue" for this plot

    # Histogram bin count for the full-scene distribution.
    "n_bins": 300,

    "output_dir": "outputs",
}

_INT32_NODATA = -2147483647  # same sentinel handled in label_conversion.py


# =============================================================================
# GeoJSON -> pixel-space OBB polygons (mirrors label_conversion.py)
# =============================================================================

def _load_features(geojson_path: Path) -> List[dict]:
    with open(geojson_path) as fh:
        return json.load(fh).get("features", [])


def _obb_corners_wgs84(feature: dict) -> Optional[List[Tuple[float, float]]]:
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
    except Exception:
        return None


def _find_geojson(raw_image_path: Path) -> Optional[Path]:
    for ext in (".geojson", ".json"):
        candidate = raw_image_path.with_suffix(ext)
        if candidate.exists():
            return candidate
    return None


def _pirogue_pixel_polygons(
    geojson_path: Path,
    img_transform,
    img_crs: str,
    class_map: dict,
    skip_classes: set,
    pirogue_class_ids: set,
) -> List[Polygon]:
    """Return one Shapely polygon (in *pixel* coordinates) per pirogue OBB."""
    features = _load_features(geojson_path)
    transformer = None if img_crs == "EPSG:4326" else pyproj.Transformer.from_crs(
        "EPSG:4326", img_crs, always_xy=True
    )
    inv_transform = ~img_transform

    polygons: List[Polygon] = []
    for feature in features:
        raw_cls_value = feature.get("properties", {}).get("class_id")
        if raw_cls_value is None or int(raw_cls_value) == _INT32_NODATA:
            continue
        raw_cls = int(raw_cls_value)
        if raw_cls in skip_classes:
            continue
        yolo_cls = class_map.get(raw_cls)
        if yolo_cls is None or yolo_cls not in pirogue_class_ids:
            continue

        corners_wgs84 = _obb_corners_wgs84(feature)
        if corners_wgs84 is None:
            continue

        if transformer is not None:
            xs, ys = [c[0] for c in corners_wgs84], [c[1] for c in corners_wgs84]
            tx, ty = transformer.transform(xs, ys)
            corners_crs = list(zip(tx, ty))
        else:
            corners_crs = corners_wgs84

        corners_px = [inv_transform * (x, y) for x, y in corners_crs]
        poly = Polygon(corners_px)
        if poly.is_valid and poly.area > 1e-9:
            polygons.append(poly)

    return polygons


# =============================================================================
# Pixel extraction
# =============================================================================

def _extract_obb_pixels(
    image_path: Path,
    obb_polygons_px: List[Polygon],
    bands: List[int],
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Read the full raster + rasterise all OBBs into one boolean mask.

    Returns:
        full_data: (n_bands, H, W) array, native dtype.
        obb_mask:  (H, W) bool array, True inside any pirogue OBB.
        meta: dict with dtype / shape info for reporting.
    """
    with rasterio.open(image_path) as src:
        full_data = src.read(bands)  # (n_bands, H, W), native dtype
        shape = (src.height, src.width)

        if obb_polygons_px:
            obb_mask = rasterize(
                [(poly, 1) for poly in obb_polygons_px],
                out_shape=shape,
                fill=0,
                dtype="uint8",
            ).astype(bool)
        else:
            obb_mask = np.zeros(shape, dtype=bool)

        meta = {
            "dtype": src.dtypes[0],
            "shape": shape,
            "n_obb_px": int(obb_mask.sum()),
        }

    return full_data, obb_mask, meta


# =============================================================================
# Plotting
# =============================================================================

def _plot_histogram_with_obb_overlay(
    full_data: np.ndarray,
    obb_mask: np.ndarray,
    bands: List[int],
    band_names: List[str],
    band_colors: List[str],
    n_bins: int,
    title: str,
    out_path: Path,
) -> None:
    """Two-panel figure: top = full-scene histogram (log y),
    bottom = pirogue-only pixel histogram, same x-range, for direct
    visual comparison of where the pirogue population sits relative to
    the background distribution."""
    fig, (ax_full, ax_obb) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    vmin = float(full_data.min())
    vmax = float(full_data.max())
    bin_edges = np.linspace(vmin, vmax, n_bins + 1)

    for i, (name, color) in enumerate(zip(band_names, band_colors)):
        band_data = full_data[i].ravel()
        # Exclude exact-zero / nodata pixels from the background histogram,
        # matching the "valid = row[row > 0]" filtering already used in
        # image_enhancement.py's stretch-parameter computation, so this
        # plot reflects the same population your stretch is fit against.
        band_data = band_data[band_data > 0]
        ax_full.hist(band_data, bins=bin_edges, histtype="step", color=color,
                     label=name, linewidth=1.2)

        pirogue_vals = full_data[i][obb_mask]
        pirogue_vals = pirogue_vals[pirogue_vals > 0]
        if pirogue_vals.size > 0:
            ax_obb.hist(pirogue_vals, bins=bin_edges, histtype="stepfilled",
                        color=color, alpha=0.5, label=f"{name} (n={pirogue_vals.size})")
            # Mark the median as a vertical line - easier to eyeball overlap
            # against the background peak than reading histogram shape alone.
            ax_obb.axvline(np.median(pirogue_vals), color=color, linestyle="--", linewidth=1)

    ax_full.set_ylabel("Frequency (log scale)")
    ax_full.set_yscale("log")
    ax_full.set_title(f"{title} - full scene (valid pixels)")
    ax_full.legend(loc="upper right")
    ax_full.grid(True, alpha=0.3)

    ax_obb.set_xlabel("Pixel value (DN)")
    ax_obb.set_ylabel("Frequency")
    ax_obb.set_title("Pirogue OBB pixels only (dashed = median)")
    ax_obb.legend(loc="upper right")
    ax_obb.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  -> wrote {out_path}")


def _report_separation(
    full_data: np.ndarray,
    obb_mask: np.ndarray,
    bands: List[int],
    band_names: List[str],
    label: str,
) -> None:
    """Print a compact numeric summary: where do pirogue pixels sit
    relative to the background distribution's percentiles, per band."""
    print(f"\n--- {label} ---")
    for i, name in enumerate(band_names):
        bg = full_data[i][~obb_mask]
        bg = bg[bg > 0]
        obb_vals = full_data[i][obb_mask]
        obb_vals = obb_vals[obb_vals > 0]

        if obb_vals.size == 0:
            print(f"  {name}: no valid pirogue pixels found (check geometry/CRS alignment).")
            continue

        bg_p1, bg_p50, bg_p99 = np.percentile(bg, [1, 50, 99])
        obb_p10, obb_p50, obb_p90 = np.percentile(obb_vals, [10, 50, 90])

        # Cheap separation signal: how many background pixels have a value
        # within the pirogue population's [p10, p90] band. High overlap
        # fraction = pirogues are not distinguishable from background by
        # intensity alone in this band.
        overlap_frac = float(np.mean((bg >= obb_p10) & (bg <= obb_p90)))

        print(
            f"  {name}: background p1/p50/p99 = {bg_p1:.1f}/{bg_p50:.1f}/{bg_p99:.1f}  |  "
            f"pirogue p10/p50/p90 = {obb_p10:.1f}/{obb_p50:.1f}/{obb_p90:.1f}  |  "
            f"background overlap with pirogue range = {overlap_frac * 100:.1f}%"
        )


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    cfg = CONFIG
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    bands = cfg["bands"]
    band_names = cfg["band_names"]
    band_colors = cfg["band_colors"]
    class_map = {int(k): int(v) for k, v in cfg["class_map"].items()}
    skip_classes = set(cfg["skip_classes"])
    pirogue_class_ids = set(cfg["pirogue_class_ids"])
    n_bins = cfg["n_bins"]

    raw_image_path = Path(cfg["raw_image_path"])
    geojson_path = (
        Path(cfg["raw_geojson_path"]) if cfg["raw_geojson_path"]
        else _find_geojson(raw_image_path)
    )
    if geojson_path is None or not geojson_path.exists():
        raise FileNotFoundError(f"No matching GeoJSON found for {raw_image_path}")

    # ---- RAW (16-bit) ----
    with rasterio.open(raw_image_path) as src:
        img_transform, img_crs = src.transform, str(src.crs)

    obb_polygons_raw = _pirogue_pixel_polygons(
        geojson_path, img_transform, img_crs, class_map, skip_classes, pirogue_class_ids
    )
    print(f"Found {len(obb_polygons_raw)} pirogue OBB(s) in {geojson_path.name}")

    raw_data, raw_mask, raw_meta = _extract_obb_pixels(raw_image_path, obb_polygons_raw, bands)
    print(f"RAW image: dtype={raw_meta['dtype']}, shape={raw_meta['shape']}, "
          f"pirogue px={raw_meta['n_obb_px']}, scene max value={raw_data.max()}")

    _report_separation(raw_data, raw_mask, bands, band_names, "RAW (16-bit)")
    _plot_histogram_with_obb_overlay(
        raw_data, raw_mask, bands, band_names, band_colors, n_bins,
        title="RAW 16-bit", out_path=out_dir / f"{raw_image_path.stem}_raw_obb_histogram.png",
    )

    # ---- ENHANCED (8-bit, post-stretch) ----
    enhanced_image_path = cfg.get("enhanced_image_path")
    if enhanced_image_path:
        enhanced_image_path = Path(enhanced_image_path)
        if not enhanced_image_path.exists():
            print(f"\n[skip] enhanced_image_path set but not found: {enhanced_image_path}")
            return

        with rasterio.open(enhanced_image_path) as src:
            enh_transform, enh_crs = src.transform, str(src.crs)

        # Recompute OBB polygons against the enhanced image's own transform -
        # it may have a different resolution/affine after upsampling
        # (Stage 1b), so pixel coordinates are NOT interchangeable with the
        # raw image's.
        obb_polygons_enh = _pirogue_pixel_polygons(
            geojson_path, enh_transform, enh_crs, class_map, skip_classes, pirogue_class_ids
        )

        enh_data, enh_mask, enh_meta = _extract_obb_pixels(enhanced_image_path, obb_polygons_enh, bands)
        print(f"\nENHANCED image: dtype={enh_meta['dtype']}, shape={enh_meta['shape']}, "
              f"pirogue px={enh_meta['n_obb_px']}, scene max value={enh_data.max()}")

        _report_separation(enh_data, enh_mask, bands, band_names, "ENHANCED (8-bit)")
        _plot_histogram_with_obb_overlay(
            enh_data, enh_mask, bands, band_names, band_colors, n_bins,
            title="ENHANCED 8-bit", out_path=out_dir / f"{raw_image_path.stem}_enhanced_obb_histogram.png",
        )

        print(
            "\nCompare the two '--- ... ---' overlap-fraction blocks above: "
            "if 'background overlap with pirogue range' is much higher in the "
            "ENHANCED block than in the RAW block, the 8-bit stretch is "
            "compressing pirogues into the background distribution."
        )


if __name__ == "__main__":
    main()