#!/usr/bin/env python3
"""
Run one multi-stain VALIS registration, pick the best-aligned stain, and warp
that stain's annotations to the reference slide space.

This script is designed to avoid recomputing registration twice.
"""

import argparse
import copy
import csv
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import openslide  # type: ignore
    HAS_OPENSLIDE = True
except ImportError:
    HAS_OPENSLIDE = False

# Local project imports
sys.path.insert(0, str(Path(__file__).parent))
from valis_warp_annotations import (
    find_slide_obj_by_suffix,
    maybe_flip_source_coords,
    read_raw_annotations,
    resolve_source_annotations_dir,
    warp_annotations_with_valis,
    write_custom_annotations,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run VALIS on multiple stains, select best, and warp annotations."
    )
    parser.add_argument("sample_folder", type=str, help="Path to sample folder (e.g., H20.33.034)")
    parser.add_argument("--reference-stain", default="LFB", type=str, help="Reference stain (default: LFB)")
    parser.add_argument(
        "--candidate-stains",
        nargs="+",
        default=["ASYN", "AT", "GFAP", "I6", "NEUN"],
        help="Candidate source stains to evaluate (default: ASYN AT GFAP I6 NEUN)",
    )
    parser.add_argument(
        "--score-mode",
        choices=["non-rigid", "rigid"],
        default="non-rigid",
        help="Metric used to choose best stain (default: non-rigid)",
    )
    parser.add_argument("--max-image-dim", default=1024, type=int, help="VALIS max_image_dim_px")
    parser.add_argument("--max-processed-dim", default=512, type=int, help="VALIS max_processed_image_dim_px")
    parser.add_argument("--max-non-rigid-dim", default=1024, type=int, help="VALIS max_non_rigid_registration_dim_px")
    parser.add_argument("--thumbnail-size", default=512, type=int, help="VALIS thumbnail size")
    parser.add_argument(
        "--valis-output-dir",
        default=None,
        type=str,
        help="VALIS output root directory (default: <sample>/valis_auto_select)",
    )
    parser.add_argument(
        "--valis-name",
        default=None,
        type=str,
        help="VALIS run name (default: <sample>_best_to_<ref>)",
    )
    parser.add_argument(
        "--output-zarr",
        default=None,
        type=str,
        help="Output CustomAnnotations directory for best stain warp "
             "(default: <sample>/<sample>-A12-<ref>.svs.zarr/CustomAnnotations)",
    )
    parser.add_argument(
        "--coord-mode",
        choices=["auto", "none", "flip"],
        default="auto",
        help="Coordinate orientation mode for selected stain (default: auto)",
    )
    parser.add_argument(
        "--coord-flip",
        action="store_true",
        help="Legacy alias for --coord-mode flip",
    )
    parser.add_argument(
        "--keep-existing-output",
        action="store_true",
        help="Do not delete existing output CustomAnnotations",
    )
    return parser.parse_args()


def norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def to_float(v: Optional[str]) -> Optional[float]:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def extract_metrics(row: Dict[str, str]) -> Tuple[Optional[float], Optional[float]]:
    rigid = None
    non_rigid = None
    for k, v in row.items():
        nk = norm_key(k)
        fv = to_float(v)
        if fv is None:
            continue
        if "non" in nk and "rigid" in nk and ("rtre" in nk or nk.endswith("d")):
            non_rigid = fv if non_rigid is None else non_rigid
        elif "rigid" in nk and "non" not in nk and ("rtre" in nk or nk.endswith("d")):
            rigid = fv if rigid is None else rigid
    return rigid, non_rigid


def infer_slide_name(row: Dict[str, str]) -> str:
    for v in row.values():
        if isinstance(v, str) and v.lower().endswith(".svs"):
            return Path(v).name
    for k in ("moving", "slide", "name", "img"):
        for rk, rv in row.items():
            if k in norm_key(rk):
                return str(rv)
    return ""


def slide_name_to_stain(sample_id: str, slide_name: str) -> Optional[str]:
    prefix = f"{sample_id}-A12-"
    if not slide_name.startswith(prefix) or not slide_name.endswith(".svs"):
        return None
    return slide_name[len(prefix):-4].upper()


def find_summary_csv(dst_dir: Path) -> Path:
    candidates = sorted(dst_dir.glob("**/*_summary.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(f"No *_summary.csv found under: {dst_dir}")
    return candidates[0]


def choose_best_stain(
    summary_csv: Path,
    sample_id: str,
    reference_stain: str,
    candidate_stains: List[str],
    score_mode: str,
) -> Tuple[str, float, Dict[str, Dict[str, Optional[float]]]]:
    candidate_set = {s.upper() for s in candidate_stains}
    scores: Dict[str, Dict[str, Optional[float]]] = {}

    with open(summary_csv, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            slide_name = infer_slide_name(row)
            stain = slide_name_to_stain(sample_id, slide_name)
            if stain is None or stain == reference_stain or stain not in candidate_set:
                continue
            rigid, non_rigid = extract_metrics(row)
            scores[stain] = {"rigid": rigid, "non_rigid": non_rigid}

    if not scores:
        raise RuntimeError("No candidate stain scores found in summary CSV.")

    metric_key = "non_rigid" if score_mode == "non-rigid" else "rigid"
    ranked = []
    for stain, vals in scores.items():
        v = vals[metric_key]
        if v is not None:
            ranked.append((stain, float(v)))

    if not ranked:
        raise RuntimeError(f"No usable '{metric_key}' scores found for candidate stains.")

    ranked.sort(key=lambda x: x[1])  # lower is better
    best_stain, best_score = ranked[0]
    return best_stain, best_score, scores


def _tissue_mask_from_bgr(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (15, 15), 0)
    _, tissue = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    tissue = cv2.morphologyEx(tissue, cv2.MORPH_CLOSE, kern)
    tissue = cv2.morphologyEx(tissue, cv2.MORPH_OPEN, kern)
    return tissue


def load_reference_tissue_mask(ref_svs: Path, ref_slide_obj) -> Tuple[np.ndarray, float, float]:
    if HAS_OPENSLIDE:
        slide = openslide.OpenSlide(str(ref_svs))
        level = slide.level_count - 1
        dims = slide.level_dimensions[level]
        ds = float(slide.level_downsamples[level])
        img_rgba = slide.read_region((0, 0), level, dims)
        slide.close()
        bgr = cv2.cvtColor(np.array(img_rgba), cv2.COLOR_RGBA2BGR)
        tissue = _tissue_mask_from_bgr(bgr)
        scale_x = 16.0 * ds
        scale_y = 16.0 * ds
        return tissue, scale_x, scale_y

    # Fallback if openslide is unavailable in current env:
    # use VALIS processed image and derive scale from level-0 dimensions.
    proc = ref_slide_obj.processed_img
    if proc.ndim == 2:
        bgr = cv2.cvtColor(proc, cv2.COLOR_GRAY2BGR)
    else:
        bgr = proc.copy()
    if bgr.dtype != np.uint8:
        bgr = np.clip(bgr, 0, 255).astype(np.uint8)

    tissue = _tissue_mask_from_bgr(bgr)
    h, w = tissue.shape
    w0, h0 = ref_slide_obj.slide_dimensions_wh[0]
    scale_x = 16.0 * (w0 / float(w))
    scale_y = 16.0 * (h0 / float(h))
    return tissue, scale_x, scale_y


def rasterize_annotations(
    annotations: List[dict],
    mask_shape: Tuple[int, int],
    ann_to_thumb_scale_x: float,
    ann_to_thumb_scale_y: float,
) -> np.ndarray:
    h, w = mask_shape
    ann_mask = np.zeros((h, w), dtype=np.uint8)
    for ann in annotations:
        pts = np.asarray(ann["vertices"], dtype=np.float64)
        pts[:, 0] = pts[:, 0] / ann_to_thumb_scale_x
        pts[:, 1] = pts[:, 1] / ann_to_thumb_scale_y
        pts = np.round(pts).astype(np.int32)
        if pts.shape[0] >= 3:
            cv2.fillPoly(ann_mask, [pts], 255)
    return ann_mask


def score_warped_overlap(
    warped_annotations: List[dict],
    tissue_mask: np.ndarray,
    ann_to_thumb_scale_x: float,
    ann_to_thumb_scale_y: float,
) -> float:
    ann_mask = rasterize_annotations(
        warped_annotations, tissue_mask.shape, ann_to_thumb_scale_x, ann_to_thumb_scale_y
    )
    ann_px = int(np.count_nonzero(ann_mask))
    if ann_px == 0:
        return 0.0
    overlap_px = int(np.count_nonzero((ann_mask > 0) & (tissue_mask > 0)))
    return overlap_px / ann_px


def main() -> None:
    args = parse_args()
    sample_dir = Path(args.sample_folder)
    if not sample_dir.exists():
        print(f"Error: sample folder does not exist: {sample_dir}")
        sys.exit(1)

    if args.coord_flip:
        args.coord_mode = "flip"

    sample_id = sample_dir.name
    reference_stain = args.reference_stain.upper()
    candidate_stains = [s.upper() for s in args.candidate_stains if s.upper() != reference_stain]

    ref_svs = sample_dir / f"{sample_id}-A12-{reference_stain}.svs"
    if not ref_svs.exists():
        print(f"Error: reference slide not found: {ref_svs}")
        sys.exit(1)

    available_sources: List[Tuple[str, Path]] = []
    for stain in candidate_stains:
        p = sample_dir / f"{sample_id}-A12-{stain}.svs"
        if p.exists():
            available_sources.append((stain, p))

    if not available_sources:
        print("Error: no candidate source slides found.")
        sys.exit(1)

    valis_out_root = Path(args.valis_output_dir) if args.valis_output_dir else (sample_dir / "valis_auto_select")
    valis_name = args.valis_name or f"{sample_id}_best_to_{reference_stain}"
    valis_out_root.mkdir(parents=True, exist_ok=True)

    if args.output_zarr:
        output_custom_ann = Path(args.output_zarr)
    else:
        output_custom_ann = sample_dir / f"{sample_id}-A12-{reference_stain}.svs.zarr/CustomAnnotations"

    print("=" * 96)
    print(f"VALIS auto-select + warp ({sample_id})")
    print(f"Reference stain: {reference_stain}")
    print(f"Candidates:      {', '.join([s for s, _ in available_sources])}")
    print(f"Score mode:      {args.score_mode}")
    print(f"VALIS output:    {valis_out_root}")
    print(f"VALIS run name:  {valis_name}")
    print(f"Output zarr:     {output_custom_ann}")
    print("=" * 96)

    try:
        from valis import registration
    except ImportError as exc:
        print("Error: could not import VALIS. Run in the valis conda environment.")
        print(f"Details: {exc}")
        sys.exit(1)

    img_list = [str(ref_svs)] + [str(p) for _, p in available_sources]
    print("\n--- Running one VALIS registration for all candidates ---")
    registrar = registration.Valis(
        src_dir=str(sample_dir),
        dst_dir=str(valis_out_root),
        name=valis_name,
        img_list=img_list,
        reference_img_f=str(ref_svs),
        align_to_reference=True,
        max_image_dim_px=args.max_image_dim,
        max_processed_image_dim_px=args.max_processed_dim,
        max_non_rigid_registration_dim_px=args.max_non_rigid_dim,
        thumbnail_size=args.thumbnail_size,
    )
    registrar.register()

    summary_csv = find_summary_csv(Path(registrar.dst_dir))
    best_stain, best_score, scores = choose_best_stain(
        summary_csv=summary_csv,
        sample_id=sample_id,
        reference_stain=reference_stain,
        candidate_stains=[s for s, _ in available_sources],
        score_mode=args.score_mode,
    )

    print("\n--- Candidate scores ---")
    print(f"{'Stain':<8} {'Rigid':>12} {'Non-rigid':>12}")
    for stain in sorted(scores.keys()):
        r = scores[stain]["rigid"]
        nr = scores[stain]["non_rigid"]
        r_txt = f"{r:.4f}" if r is not None else "-"
        nr_txt = f"{nr:.4f}" if nr is not None else "-"
        print(f"{stain:<8} {r_txt:>12} {nr_txt:>12}")

    print(f"\nSelected best stain by {args.score_mode}: {best_stain} ({best_score:.4f})")

    src_ann_dir = resolve_source_annotations_dir(
        sample_dir=sample_dir,
        sample_id=sample_id,
        stain=best_stain,
        explicit=None,
    )
    all_raw, file_counts = read_raw_annotations(src_ann_dir)
    if not all_raw:
        print(f"Error: no annotations found in {src_ann_dir}")
        sys.exit(1)

    src_slide_obj = find_slide_obj_by_suffix(registrar.slide_dict, sample_id, best_stain)
    ref_slide_obj = find_slide_obj_by_suffix(registrar.slide_dict, sample_id, reference_stain)

    print("\n--- Warping selected stain annotations ---")
    orientation_scores: Dict[str, float] = {}

    if args.coord_mode == "none":
        selected_coord_mode = "none"
        warped = warp_annotations_with_valis(
            annotations=all_raw,
            src_slide_obj=src_slide_obj,
            ref_slide_obj=ref_slide_obj,
            non_rigid=True,
        )
    elif args.coord_mode == "flip":
        selected_coord_mode = "flip"
        src_w0, src_h0 = src_slide_obj.slide_dimensions_wh[0]
        anns_flip = copy.deepcopy(all_raw)
        maybe_flip_source_coords(anns_flip, (src_w0, src_h0))
        warped = warp_annotations_with_valis(
            annotations=anns_flip,
            src_slide_obj=src_slide_obj,
            ref_slide_obj=ref_slide_obj,
            non_rigid=True,
        )
    else:
        # Auto mode: evaluate both orientations and choose best tissue overlap.
        if not HAS_OPENSLIDE:
            raise RuntimeError(
                "--coord-mode auto requires openslide in this Python environment. "
                "Install openslide-python in the valis env, or run with "
                "--coord-mode flip / --coord-mode none."
            )
        tissue_mask, scale_x, scale_y = load_reference_tissue_mask(ref_svs, ref_slide_obj)

        warped_none = warp_annotations_with_valis(
            annotations=all_raw,
            src_slide_obj=src_slide_obj,
            ref_slide_obj=ref_slide_obj,
            non_rigid=True,
        )
        score_none = score_warped_overlap(warped_none, tissue_mask, scale_x, scale_y)
        orientation_scores["none"] = score_none

        src_w0, src_h0 = src_slide_obj.slide_dimensions_wh[0]
        anns_flip = copy.deepcopy(all_raw)
        maybe_flip_source_coords(anns_flip, (src_w0, src_h0))
        warped_flip = warp_annotations_with_valis(
            annotations=anns_flip,
            src_slide_obj=src_slide_obj,
            ref_slide_obj=ref_slide_obj,
            non_rigid=True,
        )
        score_flip = score_warped_overlap(warped_flip, tissue_mask, scale_x, scale_y)
        orientation_scores["flip"] = score_flip

        if score_flip > score_none:
            selected_coord_mode = "flip"
            warped = warped_flip
        else:
            selected_coord_mode = "none"
            warped = warped_none

        print(f"Auto coord check: none={score_none:.4f}, flip={score_flip:.4f} -> selected={selected_coord_mode}")

    print(f"Warped {len(warped)} regions from {best_stain} -> {reference_stain}")

    print("\n--- Writing output CustomAnnotations ---")
    write_custom_annotations(
        zarr_custom_ann_dir=output_custom_ann,
        reference_svs=ref_svs,
        annotations=warped,
        file_counts=file_counts,
        keep_existing=args.keep_existing_output,
    )

    meta = {
        "sample_id": sample_id,
        "reference_stain": reference_stain,
        "candidate_stains": [s for s, _ in available_sources],
        "selected_stain": best_stain,
        "score_mode": args.score_mode,
        "selected_score": best_score,
        "coord_mode_requested": args.coord_mode,
        "coord_mode_selected": selected_coord_mode,
        "coord_orientation_scores": orientation_scores,
        "summary_csv": str(summary_csv),
        "output_custom_annotations": str(output_custom_ann),
        "valis_dst_dir": str(registrar.dst_dir),
    }
    meta_path = output_custom_ann.parent / "auto_select_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print("\n" + "=" * 96)
    print(f"Done. Selected {best_stain} and wrote warped annotations:")
    print(f"  {output_custom_ann}")
    print(f"Metadata:")
    print(f"  {meta_path}")
    print("=" * 96)


if __name__ == "__main__":
    main()
