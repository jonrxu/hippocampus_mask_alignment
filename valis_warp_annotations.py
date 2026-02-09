#!/usr/bin/env python3
"""
Warp hippocampal subregion annotations from one stain to a reference stain
using VALIS registration, then write output as TissueLab CustomAnnotations zarr.

Example:
    conda run -n valis python valis_warp_annotations.py \
      "/Volumes/SSK SSD/TissueLab Revision/Session2/H20.33.012" \
      --source-stain I6 --reference-stain LFB --coord-flip
"""

import argparse
import json
import shutil
import sys
import uuid
from pathlib import Path

import numpy as np

# Local project imports
sys.path.insert(0, str(Path(__file__).parent))
from convert_annotations import create_zarr_annotation, parse_xml_annotations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Warp raw annotation polygons to reference stain using VALIS."
    )
    parser.add_argument("sample_folder", type=str, help="Path to sample folder (e.g., H20.33.012)")
    parser.add_argument("--source-stain", required=True, type=str, help="Source stain (e.g., I6, NEUN)")
    parser.add_argument("--reference-stain", default="LFB", type=str, help="Reference stain (default: LFB)")
    parser.add_argument(
        "--source-annotations-dir",
        default=None,
        type=str,
        help="Optional path to source .annotations folder (auto-detected if omitted)",
    )
    parser.add_argument(
        "--output-zarr",
        default=None,
        type=str,
        help="Output CustomAnnotations directory (default: <sample>/<sample>-A12-<ref>.svs.zarr/CustomAnnotations)",
    )
    parser.add_argument(
        "--valis-output-dir",
        default=None,
        type=str,
        help="VALIS output root directory (default: <sample>/valis_mask_warp)",
    )
    parser.add_argument(
        "--valis-name",
        default=None,
        type=str,
        help="VALIS run name (default: <sample>_<source>_to_<ref>)",
    )
    parser.add_argument("--max-image-dim", default=1024, type=int, help="VALIS max_image_dim_px")
    parser.add_argument("--max-processed-dim", default=512, type=int, help="VALIS max_processed_image_dim_px")
    parser.add_argument("--max-non-rigid-dim", default=1024, type=int, help="VALIS max_non_rigid_registration_dim_px")
    parser.add_argument("--thumbnail-size", default=512, type=int, help="VALIS thumbnail size")
    parser.add_argument(
        "--coord-flip",
        action="store_true",
        help="Flip raw annotation coordinates in source annotation space (x'=W-x, y'=H-y)",
    )
    parser.add_argument(
        "--rigid-only",
        action="store_true",
        help="Disable non-rigid stage and use rigid-only point warping",
    )
    parser.add_argument(
        "--keep-existing-output",
        action="store_true",
        help="Do not delete existing output CustomAnnotations (default behavior deletes it)",
    )
    parser.add_argument(
        "--save-warped-slides",
        action="store_true",
        help="Also save warped slides from VALIS (slower, optional)",
    )
    parser.add_argument(
        "--save-level",
        default=1,
        type=int,
        help="Pyramid level used when --save-warped-slides is set (default: 1)",
    )
    return parser.parse_args()


def resolve_source_annotations_dir(sample_dir: Path, sample_id: str, stain: str, explicit: str | None) -> Path:
    if explicit is not None:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"Provided --source-annotations-dir does not exist: {p}")
        return p

    candidates = [
        sample_dir / f"{sample_id}-{stain}",
        sample_dir / f"{sample_id}-A12-{stain}",
    ]
    for c in candidates:
        if c.exists():
            return c

    raise FileNotFoundError(
        "Could not find source annotations folder. Tried: "
        + ", ".join(str(c) for c in candidates)
    )


def read_raw_annotations(src_ann_dir: Path) -> tuple[list[dict], list[tuple[Path, int]]]:
    annotation_files = sorted(
        [f for f in src_ann_dir.glob("*.annotations") if not f.name.startswith("._")]
    )

    all_raw: list[dict] = []
    file_counts: list[tuple[Path, int]] = []
    for xml_file in annotation_files:
        try:
            anns = parse_xml_annotations(xml_file)
            file_counts.append((xml_file, len(anns)))
            all_raw.extend(anns)
        except Exception as exc:
            print(f"  Warning: failed to parse {xml_file.name}: {exc}")
            file_counts.append((xml_file, 0))

    return all_raw, file_counts


def maybe_flip_source_coords(annotations: list[dict], src_level0_wh: tuple[int, int]) -> None:
    w0, h0 = src_level0_wh
    ann_w = w0 * 16
    ann_h = h0 * 16

    for ann in annotations:
        flipped = [[ann_w - x, ann_h - y] for x, y in ann["vertices"]]
        xs = [v[0] for v in flipped]
        ys = [v[1] for v in flipped]
        ann["vertices"] = flipped
        ann["bounds"] = {
            "minX": min(xs),
            "minY": min(ys),
            "maxX": max(xs),
            "maxY": max(ys),
        }


def find_slide_obj_by_suffix(slide_dict: dict, sample_id: str, stain: str):
    target = f"{sample_id}-A12-{stain}"
    if target in slide_dict:
        return slide_dict[target]

    matches = [v for k, v in slide_dict.items() if k.endswith(f"-{stain}")]
    if len(matches) == 1:
        return matches[0]

    raise KeyError(
        f"Could not uniquely resolve slide for stain {stain}. "
        f"Available keys: {list(slide_dict.keys())}"
    )


def warp_annotations_with_valis(
    annotations: list[dict],
    src_slide_obj,
    ref_slide_obj,
    non_rigid: bool,
) -> list[dict]:
    warped_annotations: list[dict] = []

    for ann in annotations:
        src_pts_ann = np.asarray(ann["vertices"], dtype=np.float64)
        src_pts_lvl0 = src_pts_ann / 16.0

        dst_pts_lvl0 = src_slide_obj.warp_xy_from_to(
            xy=src_pts_lvl0,
            to_slide_obj=ref_slide_obj,
            src_slide_level=0,
            src_pt_level=0,
            dst_slide_level=0,
            non_rigid=non_rigid,
        )
        dst_pts_ann = dst_pts_lvl0 * 16.0

        dst_vertices = [[float(x), float(y)] for x, y in dst_pts_ann]
        xs = [p[0] for p in dst_vertices]
        ys = [p[1] for p in dst_vertices]

        warped = ann.copy()
        warped["vertices"] = dst_vertices
        warped["bounds"] = {
            "minX": min(xs),
            "minY": min(ys),
            "maxX": max(xs),
            "maxY": max(ys),
        }
        warped_annotations.append(warped)

    return warped_annotations


def write_custom_annotations(
    zarr_custom_ann_dir: Path,
    reference_svs: Path,
    annotations: list[dict],
    file_counts: list[tuple[Path, int]],
    keep_existing: bool,
) -> None:
    if zarr_custom_ann_dir.exists() and not keep_existing:
        shutil.rmtree(zarr_custom_ann_dir, ignore_errors=True)

    zarr_custom_ann_dir.mkdir(parents=True, exist_ok=True)
    with open(zarr_custom_ann_dir / ".zgroup", "w") as f:
        json.dump({"zarr_format": 2}, f)

    zarr_root = zarr_custom_ann_dir.parent
    if not (zarr_root / ".zgroup").exists():
        with open(zarr_root / ".zgroup", "w") as f:
            json.dump({"zarr_format": 2}, f)

    idx = 0
    for xml_file, count in file_counts:
        if count == 0:
            continue
        print(f"  {xml_file.name}: {count} regions")
        for _ in range(count):
            ann = annotations[idx]
            ann_id = str(uuid.uuid4())
            create_zarr_annotation(zarr_custom_ann_dir, ann, ann_id, reference_svs)
            idx += 1


def main() -> None:
    args = parse_args()
    sample_dir = Path(args.sample_folder)
    if not sample_dir.exists():
        print(f"Error: sample folder not found: {sample_dir}")
        sys.exit(1)

    sample_id = sample_dir.name
    source_stain = args.source_stain.upper()
    reference_stain = args.reference_stain.upper()

    src_svs = sample_dir / f"{sample_id}-A12-{source_stain}.svs"
    ref_svs = sample_dir / f"{sample_id}-A12-{reference_stain}.svs"
    if not src_svs.exists():
        print(f"Error: source slide not found: {src_svs}")
        sys.exit(1)
    if not ref_svs.exists():
        print(f"Error: reference slide not found: {ref_svs}")
        sys.exit(1)

    try:
        src_ann_dir = resolve_source_annotations_dir(
            sample_dir=sample_dir,
            sample_id=sample_id,
            stain=source_stain,
            explicit=args.source_annotations_dir,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        sys.exit(1)

    if args.output_zarr:
        output_custom_ann = Path(args.output_zarr)
    else:
        output_custom_ann = sample_dir / f"{sample_id}-A12-{reference_stain}.svs.zarr/CustomAnnotations"

    valis_out_root = Path(args.valis_output_dir) if args.valis_output_dir else (sample_dir / "valis_mask_warp")
    valis_name = args.valis_name or f"{sample_id}_{source_stain}_to_{reference_stain}"
    valis_out_root.mkdir(parents=True, exist_ok=True)

    print("=" * 96)
    print(f"VALIS annotation warp: {source_stain} -> {reference_stain} ({sample_id})")
    print(f"Source annotations: {src_ann_dir}")
    print(f"Source slide:       {src_svs}")
    print(f"Reference slide:    {ref_svs}")
    print(f"Output zarr:        {output_custom_ann}")
    print(f"VALIS output root:  {valis_out_root}")
    print(f"VALIS run name:     {valis_name}")
    print(f"Mode:               {'rigid-only' if args.rigid_only else 'rigid + non-rigid'}")
    print("=" * 96)

    print("\n--- Reading raw annotations ---")
    all_raw, file_counts = read_raw_annotations(src_ann_dir)
    print(f"  Files: {len(file_counts)}")
    print(f"  Regions: {len(all_raw)}")
    if not all_raw:
        print("No annotations found. Exiting.")
        sys.exit(1)

    try:
        from valis import registration
    except ImportError as exc:
        print("Error: could not import VALIS.")
        print("Run in the VALIS environment, e.g.: conda run -n valis python ...")
        print(f"Details: {exc}")
        sys.exit(1)

    print("\n--- Running VALIS registration ---")
    valis_kwargs = dict(
        src_dir=str(sample_dir),
        dst_dir=str(valis_out_root),
        img_list=[str(ref_svs), str(src_svs)],
        reference_img_f=str(ref_svs),
        align_to_reference=True,
        name=valis_name,
        max_image_dim_px=args.max_image_dim,
        max_processed_image_dim_px=args.max_processed_dim,
        max_non_rigid_registration_dim_px=args.max_non_rigid_dim,
        thumbnail_size=args.thumbnail_size,
    )
    if args.rigid_only:
        valis_kwargs["non_rigid_registrar_cls"] = None

    registrar = registration.Valis(**valis_kwargs)
    registrar.register()

    if args.save_warped_slides:
        print("\n--- Saving warped slides (optional) ---")
        registrar.warp_and_save_slides(
            str(registrar.dst_dir),
            level=args.save_level,
            non_rigid=not args.rigid_only,
            crop=True,
            tile_wh=(2048, 2048),
        )

    src_slide_obj = find_slide_obj_by_suffix(registrar.slide_dict, sample_id, source_stain)
    ref_slide_obj = find_slide_obj_by_suffix(registrar.slide_dict, sample_id, reference_stain)

    if args.coord_flip:
        print("\n--- Flipping source annotation coordinates (both X and Y) ---")
        src_w0, src_h0 = src_slide_obj.slide_dimensions_wh[0]
        maybe_flip_source_coords(all_raw, (src_w0, src_h0))
        print(f"  Source level-0 dimensions: {src_w0} x {src_h0}")
        print(f"  Flipped {len(all_raw)} regions")

    print("\n--- Warping annotation vertices ---")
    warped = warp_annotations_with_valis(
        annotations=all_raw,
        src_slide_obj=src_slide_obj,
        ref_slide_obj=ref_slide_obj,
        non_rigid=not args.rigid_only,
    )
    print(f"  Warped {len(warped)} regions")

    print("\n--- Writing LFB CustomAnnotations zarr ---")
    write_custom_annotations(
        zarr_custom_ann_dir=output_custom_ann,
        reference_svs=ref_svs,
        annotations=warped,
        file_counts=file_counts,
        keep_existing=args.keep_existing_output,
    )

    print("\n" + "=" * 96)
    print(f"Done: wrote {len(warped)} warped annotations to:")
    print(f"  {output_custom_ann}")
    print("=" * 96)


if __name__ == "__main__":
    main()
