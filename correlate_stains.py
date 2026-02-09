#!/usr/bin/env python3
"""
Compute ECC correlation between each stain and LFB for a given sample.
Tests both orientations (no-flip and both-axis flip) and ranks results.

Usage:
    python correlate_stains.py <sample_folder>
    python correlate_stains.py /Volumes/SSK\ SSD/TissueLab\ Revision/Session2/H20.33.029

Optional flags:
    --target-size N   Downsample size for ECC (default: 500)
    --stains S1 S2    Specific stains to test (default: all found)
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import openslide


def get_tissue_mask(bgr, kern):
    """Create binary tissue mask from BGR image."""
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (15, 15), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kern)
    return mask


def load_thumbnail(svs_path):
    """Load the lowest-resolution thumbnail from an SVS file."""
    slide = openslide.OpenSlide(str(svs_path))
    level = slide.level_count - 1
    dims = slide.level_dimensions[level]
    ds = slide.level_downsamples[level]
    img = slide.read_region((0, 0), level, dims)
    slide.close()
    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGBA2BGR)
    return bgr, dims, ds


def compute_correlation(src_mask_small, lfb_mask_small):
    """Run ECC and return correlation coefficient and warp matrix."""
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 500, 1e-6)
    try:
        cc, warp_out = cv2.findTransformECC(
            src_mask_small, lfb_mask_small, warp,
            cv2.MOTION_AFFINE, criteria, None, 5
        )
        a, b, tx = warp_out[0]
        c, d, ty = warp_out[1]
        sx = np.sqrt(a**2 + c**2)
        sy = np.sqrt(b**2 + d**2)
        rot = np.degrees(np.arctan2(c, a))
        return cc, sx, sy, rot
    except cv2.error:
        return None, None, None, None


def find_stains(sample_dir, sample_id):
    """Auto-detect available stains (excluding LFB) in a sample folder."""
    stains = []
    for svs in sorted(sample_dir.glob(f"{sample_id}-A12-*.svs")):
        stain = svs.stem.replace(f"{sample_id}-A12-", "")
        if stain != "LFB":
            stains.append(stain)
    return stains


def main():
    parser = argparse.ArgumentParser(
        description="Compute ECC correlation between stains and LFB"
    )
    parser.add_argument("sample_folder", type=str, help="Path to sample folder")
    parser.add_argument("--target-size", type=int, default=500,
                        help="Downsample target size for ECC (default: 500)")
    parser.add_argument("--stains", nargs="+", default=None,
                        help="Specific stains to test (default: auto-detect all)")
    args = parser.parse_args()

    sample_dir = Path(args.sample_folder)
    if not sample_dir.exists():
        print(f"Error: {sample_dir} does not exist")
        sys.exit(1)

    # Detect sample ID from folder name
    sample_id = sample_dir.name

    # Find LFB
    lfb_svs = sample_dir / f"{sample_id}-A12-LFB.svs"
    if not lfb_svs.exists():
        print(f"Error: LFB not found at {lfb_svs}")
        sys.exit(1)

    # Find stains
    stains = args.stains or find_stains(sample_dir, sample_id)
    if not stains:
        print("Error: No stains found")
        sys.exit(1)

    TARGET_SIZE = args.target_size

    # Load LFB
    print(f"Sample: {sample_id}")
    print(f"Loading LFB thumbnail...")
    lfb_bgr, lfb_dims, lfb_ds = load_thumbnail(lfb_svs)
    print(f"  LFB thumb: {lfb_dims}")

    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    lfb_mask = get_tissue_mask(lfb_bgr, kern)
    aspect = lfb_mask.shape[1] / lfb_mask.shape[0]
    lm_small = cv2.resize(lfb_mask, (int(TARGET_SIZE * aspect), TARGET_SIZE)).astype(np.float32)

    # Header
    print(f"\n{'Stain':<8} {'Orientation':<14} {'Correlation':>12} {'Scale X':>10} {'Scale Y':>10} {'Rotation':>10}")
    print("-" * 66)

    results = []

    for stain in stains:
        svs_path = sample_dir / f"{sample_id}-A12-{stain}.svs"
        if not svs_path.exists():
            print(f"{stain:<8} SVS not found")
            continue

        bgr, _, _ = load_thumbnail(svs_path)

        for flip_mode, flip_label in [(-1, "both-flip"), (None, "no-flip")]:
            test = cv2.flip(bgr, flip_mode) if flip_mode is not None else bgr
            mask = get_tissue_mask(test, kern)
            mask_small = cv2.resize(mask, (int(TARGET_SIZE * aspect), TARGET_SIZE)).astype(np.float32)

            cc, sx, sy, rot = compute_correlation(mask_small, lm_small)

            if cc is not None:
                print(f"{stain:<8} {flip_label:<14} {cc:>12.4f} {sx:>10.4f} {sy:>10.4f} {rot:>9.2f}°")
                results.append((stain, flip_label, cc))
            else:
                print(f"{stain:<8} {flip_label:<14} {'FAILED':>12}")
                results.append((stain, flip_label, 0))

    # Rank by best orientation per stain
    print(f"\n{'='*42}")
    print("RANKED BY CORRELATION (best per stain):")
    print(f"{'='*42}")

    best = {}
    for stain, flip, cc in results:
        if stain not in best or cc > best[stain][1]:
            best[stain] = (flip, cc)

    ranked = sorted(best.items(), key=lambda x: x[1][1], reverse=True)
    print(f"\n{'Rank':<6} {'Stain':<8} {'Orientation':<14} {'Correlation':>12}")
    print("-" * 42)
    for i, (stain, (flip, cc)) in enumerate(ranked, 1):
        print(f"{i:<6} {stain:<8} {flip:<14} {cc:>12.4f}")


if __name__ == "__main__":
    main()
