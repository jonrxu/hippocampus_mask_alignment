#!/usr/bin/env python3
"""
Quick QC for warped annotations against a reference slide.

Computes how much annotation area overlaps tissue on a low-resolution thumbnail.
Optionally saves an overlay image for visual inspection.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import openslide
import zarr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="QC warped annotations by tissue-overlap on reference slide."
    )
    parser.add_argument("--reference-svs", required=True, type=str, help="Reference slide path (.svs)")
    parser.add_argument("--annotations-zarr", required=True, type=str, help="CustomAnnotations directory")
    parser.add_argument("--thumb-level", type=int, default=-1, help="Slide level for QC thumbnail (default: lowest)")
    parser.add_argument("--save-overlay", type=str, default=None, help="Optional path for overlay PNG")
    return parser.parse_args()


def load_reference_thumbnail(svs_path: Path, thumb_level: int):
    slide = openslide.OpenSlide(str(svs_path))
    if thumb_level < 0:
        level = slide.level_count - 1
    else:
        level = min(max(0, thumb_level), slide.level_count - 1)
    dims = slide.level_dimensions[level]
    ds = float(slide.level_downsamples[level])
    img_rgba = slide.read_region((0, 0), level, dims)
    slide.close()
    bgr = cv2.cvtColor(np.array(img_rgba), cv2.COLOR_RGBA2BGR)
    return bgr, dims, ds


def get_tissue_mask(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (15, 15), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kern)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kern)
    return mask


def load_polygons(custom_ann_dir: Path):
    polygons = []
    for ann_dir in sorted(custom_ann_dir.iterdir()):
        if not ann_dir.is_dir() or ann_dir.name.startswith("."):
            continue
        ann_json_dir = ann_dir / "annotation_json"
        if not ann_json_dir.exists():
            continue
        try:
            arr = zarr.open(str(ann_json_dir), mode="r")
            payload = arr[()]
            if isinstance(payload, bytes):
                payload = payload.decode("utf-8")
            ann_obj = json.loads(payload)
            pts = ann_obj["target"]["selector"]["geometry"]["points"]
            if isinstance(pts, list) and len(pts) >= 3:
                polygons.append(pts)
        except Exception:
            continue
    return polygons


def rasterize_polygons(polygons, width: int, height: int, ann_to_thumb_scale: float):
    mask = np.zeros((height, width), dtype=np.uint8)
    for poly in polygons:
        pts = np.asarray(poly, dtype=np.float64) / ann_to_thumb_scale
        pts_i = np.round(pts).astype(np.int32)
        if pts_i.shape[0] >= 3:
            cv2.fillPoly(mask, [pts_i], 255)
    return mask


def main() -> None:
    args = parse_args()
    ref_svs = Path(args.reference_svs)
    ann_dir = Path(args.annotations_zarr)

    if not ref_svs.exists():
        raise FileNotFoundError(f"Reference SVS not found: {ref_svs}")
    if not ann_dir.exists():
        raise FileNotFoundError(f"Annotations directory not found: {ann_dir}")

    bgr, dims, ds = load_reference_thumbnail(ref_svs, args.thumb_level)
    h, w = bgr.shape[:2]

    tissue = get_tissue_mask(bgr)
    polygons = load_polygons(ann_dir)
    if not polygons:
        print("No polygons found.")
        return

    # Annotation coords are in level0 * 16 space in this repo.
    ann_to_thumb_scale = 16.0 * ds
    ann_mask = rasterize_polygons(polygons, w, h, ann_to_thumb_scale)

    tissue_px = int(np.count_nonzero(tissue))
    ann_px = int(np.count_nonzero(ann_mask))
    overlap_px = int(np.count_nonzero((tissue > 0) & (ann_mask > 0)))

    overlap_over_ann = overlap_px / ann_px if ann_px > 0 else 0.0
    overlap_over_tissue = overlap_px / tissue_px if tissue_px > 0 else 0.0

    print(f"Reference level dims: {dims}, downsample={ds:.4f}")
    print(f"Polygons: {len(polygons)}")
    print(f"Annotation pixels: {ann_px}")
    print(f"Tissue pixels: {tissue_px}")
    print(f"Overlap pixels: {overlap_px}")
    print(f"Overlap/annotation: {overlap_over_ann:.4f}")
    print(f"Overlap/tissue: {overlap_over_tissue:.4f}")

    if args.save_overlay:
        overlay = bgr.copy()
        ann_red = np.zeros_like(overlay)
        ann_red[:, :, 2] = ann_mask
        tissue_green = np.zeros_like(overlay)
        tissue_green[:, :, 1] = tissue
        overlay = cv2.addWeighted(overlay, 0.65, tissue_green, 0.35, 0)
        overlay = cv2.addWeighted(overlay, 0.75, ann_red, 0.45, 0)

        out_path = Path(args.save_overlay)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), overlay)
        print(f"Saved overlay: {out_path}")


if __name__ == "__main__":
    main()
