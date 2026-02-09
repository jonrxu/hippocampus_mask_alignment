#!/usr/bin/env python3
"""
Run a reproducible VALIS alignment test and summarize key metrics.

Examples:
    python valis_alignment_test.py /path/to/H20.33.012 --stains I6 NEUN
    python valis_alignment_test.py /path/to/H20.33.012 --rigid-only --max-dim 256
"""

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run VALIS test registration and print a compact metrics summary."
    )
    parser.add_argument("sample_folder", type=str, help="Path to sample folder (e.g., H20.33.012)")
    parser.add_argument(
        "--reference-stain",
        type=str,
        default="LFB",
        help="Reference stain suffix in slide name (default: LFB)",
    )
    parser.add_argument(
        "--stains",
        nargs="+",
        default=None,
        help="Optional stains to include (e.g., I6 NEUN). Default: all found except reference",
    )
    parser.add_argument(
        "--slides",
        nargs="+",
        default=None,
        help="Optional explicit slide paths. If set, overrides --stains discovery.",
    )
    parser.add_argument(
        "--dst-dir",
        type=str,
        default=None,
        help="Output directory for VALIS results (default: <sample>/valis_test_run)",
    )
    parser.add_argument(
        "--feature-detector",
        choices=["orb", "akaze"],
        default="orb",
        help="VALIS feature detector (default: orb)",
    )
    parser.add_argument(
        "--rigid-only",
        action="store_true",
        help="Disable non-rigid stage.",
    )
    parser.add_argument(
        "--max-dim",
        type=int,
        default=256,
        help="max_image_dim_px and max_processed_image_dim_px (default: 256)",
    )
    parser.add_argument(
        "--max-non-rigid-dim",
        type=int,
        default=256,
        help="max_non_rigid_registration_dim_px (default: 256)",
    )
    parser.add_argument(
        "--thumbnail-size",
        type=int,
        default=256,
        help="VALIS thumbnail size (default: 256)",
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


def choose_detector(feature_detectors, name: str):
    if name == "orb":
        return feature_detectors.OrbFD
    if name == "akaze":
        return feature_detectors.AkazeFD
    raise ValueError(f"Unsupported detector: {name}")


def discover_slides(sample_dir: Path, sample_id: str, reference_stain: str, stains: Optional[List[str]]) -> Tuple[Path, List[Path]]:
    reference_slide = sample_dir / f"{sample_id}-A12-{reference_stain}.svs"
    if not reference_slide.exists():
        raise FileNotFoundError(f"Reference slide not found: {reference_slide}")

    if stains:
        moving = []
        for s in stains:
            slide = sample_dir / f"{sample_id}-A12-{s.upper()}.svs"
            if not slide.exists():
                raise FileNotFoundError(f"Requested stain slide not found: {slide}")
            moving.append(slide)
        return reference_slide, moving

    all_svs = sorted(sample_dir.glob(f"{sample_id}-A12-*.svs"))
    moving = [p for p in all_svs if p != reference_slide]
    if not moving:
        raise RuntimeError("No moving slides found. Check naming pattern and folder.")
    return reference_slide, moving


def find_summary_csv(dst_dir: Path) -> Path:
    candidates = sorted(dst_dir.glob("**/*_summary.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(f"No *_summary.csv found under: {dst_dir}")
    return candidates[0]


def infer_slide_name(row: Dict[str, str]) -> str:
    for v in row.values():
        if isinstance(v, str) and v.lower().endswith(".svs"):
            return Path(v).name
    for k in ("moving", "slide", "name", "img"):
        for rk, rv in row.items():
            if k in norm_key(rk):
                return str(rv)
    return "<unknown>"


def extract_metrics(row: Dict[str, str]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    original = None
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
        elif "original" in nk and ("rtre" in nk or nk.endswith("d")):
            original = fv if original is None else original

    return original, rigid, non_rigid


def format_gain(before: Optional[float], after: Optional[float]) -> str:
    if before is None or after is None or after == 0:
        return "-"
    return f"{before / after:.2f}x"


def read_and_print_summary(summary_csv: Path) -> None:
    print("\nMetrics summary")
    print("-" * 96)
    print(f"{'Slide':<32} {'Original':>10} {'Rigid':>10} {'Non-rigid':>12} {'Orig->Rigid':>14} {'Orig->NonRigid':>16}")
    print("-" * 96)

    with open(summary_csv, "r", newline="") as f:
        reader = csv.DictReader(f)
        any_rows = False
        for row in reader:
            any_rows = True
            slide = infer_slide_name(row)
            original, rigid, non_rigid = extract_metrics(row)
            o = f"{original:.4f}" if original is not None else "-"
            r = f"{rigid:.4f}" if rigid is not None else "-"
            nr = f"{non_rigid:.4f}" if non_rigid is not None else "-"
            g1 = format_gain(original, rigid)
            g2 = format_gain(original, non_rigid)
            print(f"{slide:<32} {o:>10} {r:>10} {nr:>12} {g1:>14} {g2:>16}")

    if not any_rows:
        print("(No rows found in summary CSV)")
    print("-" * 96)
    print(f"Summary CSV: {summary_csv}")


def main() -> None:
    args = parse_args()
    sample_dir = Path(args.sample_folder)
    if not sample_dir.exists():
        print(f"Error: sample folder does not exist: {sample_dir}")
        sys.exit(1)

    sample_id = sample_dir.name
    dst_dir = Path(args.dst_dir) if args.dst_dir else (sample_dir / "valis_test_run")
    dst_dir.mkdir(parents=True, exist_ok=True)

    try:
        from valis import feature_detectors, feature_matcher, registration
    except ImportError as exc:
        print("Error: VALIS is not installed in this Python environment.")
        print("Run this script with your VALIS conda env, e.g. `conda run -n valis python ...`.")
        print(f"Details: {exc}")
        sys.exit(1)

    if args.slides:
        slide_paths = [Path(s) for s in args.slides]
        for p in slide_paths:
            if not p.exists():
                print(f"Error: slide path does not exist: {p}")
                sys.exit(1)
        reference_slide = next(
            (p for p in slide_paths if p.name.endswith(f"-{args.reference_stain.upper()}.svs")),
            None,
        )
        if reference_slide is None:
            print("Error: --slides provided, but no slide matches --reference-stain.")
            sys.exit(1)
        img_list = slide_paths
    else:
        reference_slide, moving = discover_slides(
            sample_dir=sample_dir,
            sample_id=sample_id,
            reference_stain=args.reference_stain.upper(),
            stains=args.stains,
        )
        img_list = [reference_slide] + moving

    detector_cls = choose_detector(feature_detectors, args.feature_detector)

    print("=" * 96)
    print(f"VALIS test run for sample: {sample_id}")
    print(f"Reference slide: {reference_slide}")
    print(f"Slides ({len(img_list)}):")
    for p in img_list:
        print(f"  - {p.name}")
    print(f"Destination: {dst_dir}")
    print(f"Feature detector: {args.feature_detector}")
    print(f"Mode: {'rigid-only' if args.rigid_only else 'rigid + non-rigid'}")
    print("=" * 96)

    valis_kwargs = dict(
        src_dir=str(sample_dir),
        dst_dir=str(dst_dir),
        img_list=[str(p) for p in img_list],
        reference_img_f=str(reference_slide),
        align_to_reference=True,
        feature_detector_cls=detector_cls,
        matcher=feature_matcher.Matcher(),
        matcher_for_sorting=feature_matcher.Matcher(),
        max_image_dim_px=args.max_dim,
        max_processed_image_dim_px=args.max_dim,
        max_non_rigid_registration_dim_px=args.max_non_rigid_dim,
        thumbnail_size=args.thumbnail_size,
    )
    if args.rigid_only:
        valis_kwargs["non_rigid_registrar_cls"] = None

    v = registration.Valis(**valis_kwargs)
    v.register()

    summary_csv = find_summary_csv(dst_dir)
    read_and_print_summary(summary_csv)


if __name__ == "__main__":
    main()
