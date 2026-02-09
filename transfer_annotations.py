#!/usr/bin/env python3
"""
Transfer annotations from a source stain to LFB using per-hippocampus
image registration (k-means tissue clustering + per-cluster ECC alignment).

Usage:
    python transfer_annotations.py <sample_folder> --stain NEUN
    python transfer_annotations.py <sample_folder> --stain I6 --flip both
    python transfer_annotations.py <sample_folder> --stain NEUN --no-cluster

Options:
    --stain         Source stain to transfer from (required)
    --flip          Flip mode: 'none', 'both', 'x', 'y' (default: none)
    --no-cluster    Use whole-image registration instead of per-hippocampus
    --invert-output Invert final coords (x'=maxX-x, y'=maxY-y) in LFB space
    --coord-flip    Flip annotation coords to match source image (without
                    flipping the image for ECC). Use when raw XML coords are
                    inverted relative to the source image.
    --clusters N    Number of tissue clusters (default: 2)
    --target-size N Downsample size for ECC (default: 500)
"""

import argparse
import json
import shutil
import sys
import uuid
from pathlib import Path

import cv2
import numpy as np
import openslide

# Import from convert_annotations.py (must be in same directory)
sys.path.insert(0, str(Path(__file__).parent))
from convert_annotations import parse_xml_annotations, create_zarr_annotation


# =============================================================================
# Image utilities
# =============================================================================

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


def get_tissue_mask(bgr, kern):
    """Create binary tissue mask from BGR image."""
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (15, 15), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kern)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kern)
    return mask


# =============================================================================
# Clustering
# =============================================================================

def cluster_tissue(mask, kern, k=2):
    """Find k tissue clusters using k-means on pixel coordinates.
    Returns cluster masks and centroids, sorted left-to-right by centroid x."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None, None

    coords = np.column_stack([xs, ys]).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1.0)
    _, labels, centers = cv2.kmeans(coords, k, None, criteria, 10, cv2.KMEANS_PP_CENTERS)

    cluster_masks = []
    for i in range(k):
        cm = np.zeros_like(mask)
        pix = coords[labels.ravel() == i].astype(int)
        cm[pix[:, 1], pix[:, 0]] = 255
        cm = cv2.morphologyEx(cm, cv2.MORPH_CLOSE, kern)
        cluster_masks.append(cm)

    centroids = [(centers[i][0], centers[i][1]) for i in range(k)]

    # Sort left to right by centroid x
    order = sorted(range(k), key=lambda i: centroids[i][0])
    return [cluster_masks[i] for i in order], [centroids[i] for i in order]


def assign_to_cluster(ann, cluster_masks, centroids, ds, src_dims_thumb=None, flip_mode=None):
    """Assign an annotation to a cluster based on its centroid position.
    If flip_mode is set, centroid is flipped into the same space as cluster_masks."""
    cx = np.mean([v[0] for v in ann['vertices']])
    cy = np.mean([v[1] for v in ann['vertices']])
    # Convert annotation coords to thumbnail coords
    tx = int(cx / (16.0 * ds))
    ty = int(cy / (16.0 * ds))

    if flip_mode and src_dims_thumb is not None:
        w, h = src_dims_thumb[0], src_dims_thumb[1]
        if flip_mode == "both":
            tx, ty = w - tx, h - ty
        elif flip_mode == "x":
            tx = w - tx
        elif flip_mode == "y":
            ty = h - ty
        tx = max(0, min(tx, w - 1))
        ty = max(0, min(ty, h - 1))

    # Check which cluster mask the centroid falls in
    for ci, cm in enumerate(cluster_masks):
        if 0 <= ty < cm.shape[0] and 0 <= tx < cm.shape[1]:
            if cm[ty, tx] > 0:
                return ci

    # Fallback: nearest centroid
    dists = [np.sqrt((tx - c[0])**2 + (ty - c[1])**2) for c in centroids]
    return int(np.argmin(dists))


# =============================================================================
# Registration
# =============================================================================

def compute_cluster_transform(src_cluster_mask, lfb_cluster_mask,
                              src_ds, lfb_ds, target_size=500,
                              src_dims_thumb=None, flip_mode=None):
    """Compute affine transform for a single cluster (annotation space -> annotation space).
    Crops to bounding box, downsamples, runs ECC, then composes full transform.
    If flip_mode is 'both', 'x', or 'y', inserts flip matrix (in src thumbnail space) before S1."""
    ny, nx = np.where(src_cluster_mask > 0)
    ly, lx = np.where(lfb_cluster_mask > 0)

    if len(nx) == 0 or len(lx) == 0:
        return None, 0.0

    pad = 30
    n_x1 = max(0, nx.min() - pad)
    n_x2 = min(src_cluster_mask.shape[1], nx.max() + pad)
    n_y1 = max(0, ny.min() - pad)
    n_y2 = min(src_cluster_mask.shape[0], ny.max() + pad)
    l_x1 = max(0, lx.min() - pad)
    l_x2 = min(lfb_cluster_mask.shape[1], lx.max() + pad)
    l_y1 = max(0, ly.min() - pad)
    l_y2 = min(lfb_cluster_mask.shape[0], ly.max() + pad)

    nm_crop = src_cluster_mask[n_y1:n_y2, n_x1:n_x2]
    lm_crop = lfb_cluster_mask[l_y1:l_y2, l_x1:l_x2]

    aspect = max(nm_crop.shape[1], lm_crop.shape[1]) / max(nm_crop.shape[0], lm_crop.shape[0])
    sw, sh = int(target_size * aspect), target_size
    nm_small = cv2.resize(nm_crop, (sw, sh)).astype(np.float32)
    lm_small = cv2.resize(lm_crop, (sw, sh)).astype(np.float32)

    warp_init = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 500, 1e-6)

    try:
        cc, warp_ecc = cv2.findTransformECC(
            nm_small, lm_small, warp_init,
            cv2.MOTION_AFFINE, criteria, None, 5
        )
    except cv2.error:
        return None, 0.0

    # Compose full transform: annotation coords -> annotation coords
    # ann -> src_thumb -> crop -> small -> ECC -> small_lfb -> crop_lfb -> lfb_thumb -> ann
    s1 = 1.0 / (16.0 * src_ds)
    S1 = np.array([[s1, 0, 0], [0, s1, 0], [0, 0, 1]])

    # If flip was applied to the image before clustering/ECC, we need to
    # include the flip in the coordinate transform so annotation coords
    # (which are in the ORIGINAL unflipped space) get mapped to the
    # flipped space that the ECC operates in.
    # The flip is applied AFTER converting to thumbnail space but BEFORE cropping.
    F = np.eye(3, dtype=np.float64)
    if flip_mode and src_dims_thumb is not None:
        w, h = src_dims_thumb[0], src_dims_thumb[1]
        if flip_mode == "both":
            F = np.array([[-1, 0, w], [0, -1, h], [0, 0, 1]], dtype=np.float64)
        elif flip_mode == "x":
            F = np.array([[-1, 0, w], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
        elif flip_mode == "y":
            F = np.array([[1, 0, 0], [0, -1, h], [0, 0, 1]], dtype=np.float64)

    T_crop_src = np.array([[1, 0, -n_x1], [0, 1, -n_y1], [0, 0, 1]], dtype=np.float64)

    n_sx = sw / nm_crop.shape[1]
    n_sy = sh / nm_crop.shape[0]
    S_to_small = np.array([[n_sx, 0, 0], [0, n_sy, 0], [0, 0, 1]])

    T_ecc = np.eye(3)
    T_ecc[:2, :] = warp_ecc

    l_sx = lm_crop.shape[1] / sw
    l_sy = lm_crop.shape[0] / sh
    S_from_small = np.array([[l_sx, 0, 0], [0, l_sy, 0], [0, 0, 1]])

    T_uncrop_lfb = np.array([[1, 0, l_x1], [0, 1, l_y1], [0, 0, 1]], dtype=np.float64)

    s2 = 16.0 * lfb_ds
    S2 = np.array([[s2, 0, 0], [0, s2, 0], [0, 0, 1]])

    M = S2 @ T_uncrop_lfb @ S_from_small @ T_ecc @ S_to_small @ T_crop_src @ F @ S1
    return M, cc


def compute_whole_image_transform(src_mask, lfb_mask, src_dims_thumb,
                                  src_ds, lfb_ds, flip_mode=None,
                                  target_size=500):
    """Compute affine transform using the whole image (no clustering).
    Handles optional flipping."""
    aspect = lfb_mask.shape[1] / lfb_mask.shape[0]
    sw, sh = int(target_size * aspect), target_size
    sm_small = cv2.resize(src_mask, (sw, sh)).astype(np.float32)
    lm_small = cv2.resize(lfb_mask, (sw, sh)).astype(np.float32)

    warp_init = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 500, 1e-6)

    try:
        cc, warp_ecc = cv2.findTransformECC(
            sm_small, lm_small, warp_init,
            cv2.MOTION_AFFINE, criteria, None, 5
        )
    except cv2.error:
        return None, 0.0

    # Convert small-space ECC to thumbnail space
    src_sy = src_mask.shape[0] / sh
    src_sx = src_mask.shape[1] / sw
    lm_sy = lfb_mask.shape[0] / sh
    lm_sx = lfb_mask.shape[1] / sw

    S_src_down = np.array([[1 / src_sx, 0, 0], [0, 1 / src_sy, 0], [0, 0, 1]])
    S_lm_up = np.array([[lm_sx, 0, 0], [0, lm_sy, 0], [0, 0, 1]])
    T_ecc = np.eye(3)
    T_ecc[:2, :] = warp_ecc
    T_thumb = S_lm_up @ T_ecc @ S_src_down

    # Build full annotation-space transform
    s1 = 1.0 / (16.0 * src_ds)
    S1 = np.array([[s1, 0, 0], [0, s1, 0], [0, 0, 1]])
    s2 = 16.0 * lfb_ds
    S2 = np.array([[s2, 0, 0], [0, s2, 0], [0, 0, 1]])

    # Flip matrix (in thumbnail space, applied before ECC)
    if flip_mode == "both":
        F = np.array([[-1, 0, src_dims_thumb[0]],
                       [0, -1, src_dims_thumb[1]],
                       [0, 0, 1]], dtype=np.float64)
        M = S2 @ T_thumb @ F @ S1
    elif flip_mode == "x":
        F = np.array([[-1, 0, src_dims_thumb[0]],
                       [0, 1, 0],
                       [0, 0, 1]], dtype=np.float64)
        M = S2 @ T_thumb @ F @ S1
    elif flip_mode == "y":
        F = np.array([[1, 0, 0],
                       [0, -1, src_dims_thumb[1]],
                       [0, 0, 1]], dtype=np.float64)
        M = S2 @ T_thumb @ F @ S1
    else:
        M = S2 @ T_thumb @ S1

    return M, cc


# =============================================================================
# Annotation transformation and writing
# =============================================================================

def transform_annotation(ann, M):
    """Apply affine transform M to an annotation's vertices."""
    verts = []
    for x, y in ann['vertices']:
        pt = M @ np.array([x, y, 1.0])
        verts.append([float(pt[0]), float(pt[1])])

    xs = [v[0] for v in verts]
    ys = [v[1] for v in verts]

    t = ann.copy()
    t['vertices'] = verts
    t['bounds'] = {'minX': min(xs), 'minY': min(ys),
                   'maxX': max(xs), 'maxY': max(ys)}
    return t


def write_zarr_annotations(lfb_zarr_path, lfb_svs, annotations, file_counts):
    """Write transformed annotations to LFB zarr."""
    if lfb_zarr_path.exists():
        shutil.rmtree(lfb_zarr_path, ignore_errors=True)

    lfb_zarr_path.mkdir(parents=True, exist_ok=True)
    with open(lfb_zarr_path / '.zgroup', 'w') as f:
        json.dump({"zarr_format": 2}, f)

    zarr_root = lfb_zarr_path.parent
    if not (zarr_root / '.zgroup').exists():
        with open(zarr_root / '.zgroup', 'w') as f:
            json.dump({"zarr_format": 2}, f)

    idx = 0
    for xml_file, count in file_counts:
        if count == 0:
            continue
        print(f"  {xml_file.name}: {count} regions")
        for i in range(count):
            ann = annotations[idx]
            ann_id = str(uuid.uuid4())
            create_zarr_annotation(lfb_zarr_path, ann, ann_id, lfb_svs)
            idx += 1


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Transfer annotations from a source stain to LFB via registration"
    )
    parser.add_argument("sample_folder", type=str, help="Path to sample folder")
    parser.add_argument("--stain", type=str, required=True,
                        help="Source stain (e.g., NEUN, I6, ASYN)")
    parser.add_argument("--flip", type=str, default="none",
                        choices=["none", "both", "x", "y"],
                        help="Flip mode for whole-image registration (default: none)")
    parser.add_argument("--no-cluster", action="store_true",
                        help="Use whole-image registration instead of per-hippocampus")
    parser.add_argument("--invert-output", action="store_true",
                        help="Invert final coords in LFB space (x'=W-x, y'=H-y)")
    parser.add_argument("--coord-flip", action="store_true",
                        help="Flip annotation coords to match source image space (use when raw XML coords are inverted relative to source image)")
    parser.add_argument("--clusters", type=int, default=2,
                        help="Number of tissue clusters (default: 2)")
    parser.add_argument("--target-size", type=int, default=500,
                        help="Downsample target size for ECC (default: 500)")
    args = parser.parse_args()

    sample_dir = Path(args.sample_folder)
    sample_id = sample_dir.name
    stain = args.stain.upper()

    # Paths
    src_svs = sample_dir / f"{sample_id}-A12-{stain}.svs"
    lfb_svs = sample_dir / f"{sample_id}-A12-LFB.svs"
    src_masks_dir = sample_dir / f"{sample_id}-{stain}"
    if not src_masks_dir.exists():
        # Fallback: try with -A12- in the name
        src_masks_dir = sample_dir / f"{sample_id}-A12-{stain}"
    lfb_zarr_path = sample_dir / f"{sample_id}-A12-LFB.svs.zarr/CustomAnnotations"

    # Validate
    for p, label in [(src_svs, "Source SVS"), (lfb_svs, "LFB SVS"), (src_masks_dir, "Source masks")]:
        if not p.exists():
            print(f"Error: {label} not found at {p}")
            sys.exit(1)

    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    print("=" * 80)
    mode = "whole-image" if args.no_cluster else f"per-hippocampus (k={args.clusters})"
    flip_label = args.flip if args.flip != "none" else "no-flip"
    print(f"Annotation transfer: {stain} -> LFB ({sample_id})")
    print(f"  Mode: {mode} | Flip: {flip_label}")
    print("=" * 80)

    # --- Load thumbnails ---
    print("\n--- Loading thumbnails ---")
    src_bgr, src_dims_thumb, src_ds = load_thumbnail(src_svs)
    lfb_bgr, lfb_dims_thumb, lfb_ds = load_thumbnail(lfb_svs)

    # Apply flip to source when needed (for both whole-image and per-cluster)
    flip_mode_cv = {"none": None, "both": -1, "x": 1, "y": 0}.get(args.flip)
    if flip_mode_cv is not None:
        src_proc = cv2.flip(src_bgr, flip_mode_cv)
    else:
        src_proc = src_bgr

    src_mask = get_tissue_mask(src_proc, kern)
    lfb_mask = get_tissue_mask(lfb_bgr, kern)

    # --- Read all annotations ---
    print("\n--- Reading annotations ---")
    annotation_files = sorted([
        f for f in src_masks_dir.glob('*.annotations')
        if not f.name.startswith('._')
    ])
    print(f"  Found {len(annotation_files)} annotation files")

    all_raw = []
    file_counts = []
    for xml_file in annotation_files:
        try:
            annotations = parse_xml_annotations(xml_file)
            file_counts.append((xml_file, len(annotations)))
            all_raw.extend(annotations)
        except Exception as e:
            print(f"  Warning: {xml_file.name}: {e}")
            file_counts.append((xml_file, 0))

    print(f"  Total annotations: {len(all_raw)}")

    if not all_raw:
        print("No annotations found, exiting.")
        sys.exit(1)

    # --- Flip annotation coordinates if needed ---
    if args.coord_flip:
        print("\n--- Flipping annotation coords to match source image space ---")
        src_slide = openslide.OpenSlide(str(src_svs))
        src_w0, src_h0 = src_slide.level_dimensions[0]
        src_slide.close()
        ann_w = src_w0 * 16  # annotation space = level0 * 16
        ann_h = src_h0 * 16
        print(f"  Source annotation-space: {ann_w} x {ann_h}")
        for ann in all_raw:
            ann['vertices'] = [[ann_w - x, ann_h - y] for x, y in ann['vertices']]
            xs = [v[0] for v in ann['vertices']]
            ys = [v[1] for v in ann['vertices']]
            ann['bounds'] = {'minX': min(xs), 'minY': min(ys),
                             'maxX': max(xs), 'maxY': max(ys)}
        print(f"  Flipped {len(all_raw)} annotations (both X and Y)")

    # --- Compute transforms ---
    if args.no_cluster:
        # Whole-image registration
        print("\n--- Whole-image ECC registration ---")
        flip_arg = args.flip if args.flip != "none" else None
        M, cc = compute_whole_image_transform(
            src_mask, lfb_mask, src_dims_thumb,
            src_ds, lfb_ds, flip_mode=flip_arg,
            target_size=args.target_size
        )
        if M is None:
            print("  ECC FAILED")
            sys.exit(1)
        print(f"  ECC correlation: {cc:.4f}")

        # Transform all annotations with the same matrix
        transformed = [transform_annotation(ann, M) for ann in all_raw]

    else:
        # Per-hippocampus registration
        print(f"\n--- Detecting tissue clusters (k={args.clusters}) ---")
        src_clusters, src_centroids = cluster_tissue(src_mask, kern, k=args.clusters)
        lfb_clusters, lfb_centroids = cluster_tissue(lfb_mask, kern, k=args.clusters)

        if src_clusters is None or lfb_clusters is None:
            print("  Clustering failed, falling back to whole-image")
            M, cc = compute_whole_image_transform(
                src_mask, lfb_mask, src_dims_thumb,
                src_ds, lfb_ds, target_size=args.target_size
            )
            if M is None:
                print("  ECC FAILED")
                sys.exit(1)
            print(f"  ECC correlation: {cc:.4f}")
            transformed = [transform_annotation(ann, M) for ann in all_raw]
        else:
            for i in range(args.clusters):
                print(f"  Cluster {i}: src=({src_centroids[i][0]:.0f},{src_centroids[i][1]:.0f}), "
                      f"LFB=({lfb_centroids[i][0]:.0f},{lfb_centroids[i][1]:.0f})")

            print(f"\n--- Per-cluster ECC registration ---")
            cluster_transforms = []
            flip_arg = args.flip if args.flip != "none" else None
            for ci in range(args.clusters):
                M, cc = compute_cluster_transform(
                    src_clusters[ci], lfb_clusters[ci],
                    src_ds, lfb_ds, target_size=args.target_size,
                    src_dims_thumb=src_dims_thumb, flip_mode=flip_arg
                )
                if M is not None:
                    print(f"  Cluster {ci}: cc={cc:.4f}")
                else:
                    print(f"  Cluster {ci}: FAILED")
                cluster_transforms.append(M)

            # Assign annotations to clusters
            print(f"\n--- Assigning annotations to clusters ---")
            # Use same (possibly flipped) source as used for registration
            src_clusters_orig = src_clusters
            src_centroids_orig = src_centroids

            flip_arg = args.flip if args.flip != "none" else None
            cluster_assignments = [
                assign_to_cluster(ann, src_clusters_orig, src_centroids_orig, src_ds,
                                  src_dims_thumb=src_dims_thumb, flip_mode=flip_arg)
                for ann in all_raw
            ]

            for ci in range(args.clusters):
                count = sum(1 for c in cluster_assignments if c == ci)
                print(f"  Cluster {ci}: {count} annotations")

            # Transform per cluster
            transformed = []
            for ann, ci in zip(all_raw, cluster_assignments):
                M = cluster_transforms[ci]
                if M is not None:
                    transformed.append(transform_annotation(ann, M))
                else:
                    # Fallback: use any working transform
                    fallback = next((t for t in cluster_transforms if t is not None), None)
                    if fallback is not None:
                        transformed.append(transform_annotation(ann, fallback))
                    else:
                        transformed.append(ann)  # No transform available

    # --- Invert output coords if requested ---
    if args.invert_output:
        print("\n--- Inverting output coordinates in LFB space ---")
        lfb_slide = openslide.OpenSlide(str(lfb_svs))
        lfb_w0, lfb_h0 = lfb_slide.level_dimensions[0]  # full-res level 0
        lfb_slide.close()
        # Annotation coords are at level0 * 16 scale (parse_xml_annotations scales by 16)
        lfb_w = lfb_w0 * 16
        lfb_h = lfb_h0 * 16
        print(f"  LFB annotation-space dimensions: {lfb_w} x {lfb_h}")

        inverted = []
        for ann in transformed:
            new_verts = [[lfb_w - x, lfb_h - y] for x, y in ann['vertices']]
            xs = [v[0] for v in new_verts]
            ys = [v[1] for v in new_verts]
            a = ann.copy()
            a['vertices'] = new_verts
            a['bounds'] = {'minX': min(xs), 'minY': min(ys),
                           'maxX': max(xs), 'maxY': max(ys)}
            inverted.append(a)
        transformed = inverted
        print(f"  Inverted {len(transformed)} annotations")

    # --- Write to LFB zarr ---
    print(f"\n--- Writing to LFB zarr ---")
    write_zarr_annotations(lfb_zarr_path, lfb_svs, transformed, file_counts)

    print(f"\n{'='*80}")
    print(f"Done! {len(transformed)} annotations transferred to LFB zarr")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
