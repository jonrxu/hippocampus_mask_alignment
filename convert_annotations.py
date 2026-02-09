#!/usr/bin/env python3
"""
Convert XML annotation files to zarr CustomAnnotations format
General purpose script that can process single samples or entire directories
"""

import xml.etree.ElementTree as ET
import json
import uuid
import os
import argparse
from datetime import datetime
from pathlib import Path
import zarr
import numcodecs

try:
    import openslide
    HAS_OPENSLIDE = True
    HAS_PIL = False
except ImportError:
    HAS_OPENSLIDE = False
    try:
        from PIL import Image
        HAS_PIL = True
    except ImportError:
        HAS_PIL = False

def parse_xml_annotations(xml_file):
    """Parse XML annotation file and extract regions"""
    tree = ET.parse(xml_file)
    root = tree.getroot()
    
    annotations = []
    for annotation_elem in root.findall('Annotation'):
        name = annotation_elem.get('Name', '')
        line_color = annotation_elem.get('LineColor', '65535')
        
        for region in annotation_elem.findall('.//Region'):
            region_type = region.get('Type', '')
            negative_roa = region.get('NegativeROA', '0')
            
            if region_type == 'Polygon':
                vertices = []
                for vertex in region.findall('.//V'):
                    x = float(vertex.get('X')) * 16  # Scale by 16
                    y = float(vertex.get('Y')) * 16  # Scale by 16
                    vertices.append([x, y])
                
                if vertices:
                    # Calculate bounds (already scaled since vertices are scaled)
                    xs = [v[0] for v in vertices]
                    ys = [v[1] for v in vertices]
                    bounds = {
                        'minX': min(xs),
                        'minY': min(ys),
                        'maxX': max(xs),
                        'maxY': max(ys)
                    }
                    
                    annotations.append({
                        'name': name,
                        'line_color': line_color,
                        'negative_roa': negative_roa,
                        'vertices': vertices,
                        'bounds': bounds
                    })
    
    return annotations

def create_w3c_annotation(annotation_data, annotation_id):
    """Create W3C annotation format from polygon data"""
    vertices = annotation_data['vertices']
    bounds = annotation_data['bounds']
    name = annotation_data['name']
    line_color = annotation_data['line_color']
    
    # Convert hex color (LineColor="65535" is yellow #FFFF00)
    # LineColor is a decimal representation, need to convert
    color_decimal = int(line_color)
    # Convert to hex (assuming it's a 16-bit color)
    hex_color = f"#{color_decimal:06x}" if color_decimal < 0xFFFFFF else f"#{color_decimal & 0xFFFFFF:06x}"
    
    now = datetime.utcnow().isoformat() + 'Z'
    
    w3c_annotation = {
        "id": annotation_id,
        "bodies": [
            {
                "id": str(uuid.uuid4()),
                "annotation": annotation_id,
                "type": "TextualBody",
                "purpose": "style",
                "value": hex_color,
                "created": now,
                "creator": {
                    "id": "default",
                    "type": "Person"
                }
            },
            {
                "id": str(uuid.uuid4()),
                "annotation": annotation_id,
                "type": "TextualBody",
                "purpose": "comment",
                "value": name,
                "created": now,
                "creator": {
                    "id": "default",
                    "type": "Person"
                }
            }
        ],
        "target": {
            "annotation": annotation_id,
            "selector": {
                "type": "POLYGON",
                "geometry": {
                    "bounds": bounds,
                    "points": vertices
                }
            },
            "creator": {
                "isGuest": True,
                "id": "converted"
            },
            "created": now
        },
        "type": "Annotation",
        "created": now,
        "creator": {
            "id": "default",
            "type": "AI"
        },
        "isBackend": False,
        "__tl_custom_annotation": True
    }
    
    return w3c_annotation

def create_zarr_annotation(zarr_path, annotation_data, annotation_id, svs_path):
    """Create zarr structure for an annotation"""
    ann_dir = Path(zarr_path) / annotation_id
    ann_dir.mkdir(parents=True, exist_ok=True)
    
    # Create .zgroup
    zgroup_file = ann_dir / '.zgroup'
    with open(zgroup_file, 'w') as f:
        json.dump({"zarr_format": 2}, f)
    
    # Create .zattrs
    zattrs = {
        "annotation_id": annotation_id,
        "created_at": datetime.utcnow().isoformat() + 'Z',
        "instance_id": str(uuid.uuid4()),
        "schema": "w3c-annotation",
        "source": "annotorious",
        "updated_at": datetime.utcnow().isoformat() + 'Z',
        "wsi_path": str(svs_path)
    }
    zattrs_file = ann_dir / '.zattrs'
    with open(zattrs_file, 'w') as f:
        json.dump(zattrs, f, indent=4)
    
    # Create annotation_json zarr array
    annotation_json_dir = ann_dir / 'annotation_json'
    # Remove directory if it exists to avoid conflicts with zarr
    if annotation_json_dir.exists():
        import shutil
        shutil.rmtree(annotation_json_dir, ignore_errors=True)
    
    # Create the annotation JSON string
    w3c_ann = create_w3c_annotation(annotation_data, annotation_id)
    annotation_json_str = json.dumps(w3c_ann)
    
    # Write to zarr array (as a scalar) - let zarr create the structure
    import numcodecs
    codec = numcodecs.VLenUTF8()
    z = zarr.open(str(annotation_json_dir), mode='w', shape=(), dtype='|O', object_codec=codec)
    z[()] = annotation_json_str
    
    # Create comment zarr array
    comment_dir = ann_dir / 'comment'
    # Remove directory if it exists to avoid conflicts with zarr
    if comment_dir.exists():
        import shutil
        shutil.rmtree(comment_dir, ignore_errors=True)
    
    # Write comment (empty string or annotation name) - let zarr create the structure
    z_comment = zarr.open(str(comment_dir), mode='w', shape=(), dtype='|O', object_codec=codec)
    z_comment[()] = annotation_data['name']

def flip_coordinates(annotations, max_x, max_y):
    """Flip all coordinates: new_x = max_x - old_x, new_y = max_y - old_y"""
    flipped_annotations = []
    for ann_data in annotations:
        flipped_vertices = []
        for x, y in ann_data['vertices']:
            flipped_x = max_x - x
            flipped_y = max_y - y
            flipped_vertices.append([flipped_x, flipped_y])
        
        # Recalculate bounds for flipped vertices
        xs = [v[0] for v in flipped_vertices]
        ys = [v[1] for v in flipped_vertices]
        flipped_bounds = {
            'minX': min(xs),
            'minY': min(ys),
            'maxX': max(xs),
            'maxY': max(ys)
        }
        
        flipped_ann = ann_data.copy()
        flipped_ann['vertices'] = flipped_vertices
        flipped_ann['bounds'] = flipped_bounds
        flipped_annotations.append(flipped_ann)
    
    return flipped_annotations

def flip_x_then_y_coords(annotations, max_x, max_y):
    """First flip X (bottom-left -> bottom-right), then flip Y (bottom-right -> top-right)"""
    # Step 1: Flip X to get bottom-right origin
    step1 = flip_x_axis(annotations, max_x, max_y)
    # Step 2: Flip Y to get top-right origin
    step2 = flip_y_axis(step1, max_x, max_y)
    return step2

def flip_x_axis(annotations, max_x, max_y):
    """Flip only X axis: new_x = max_x - old_x, new_y = old_y
    Converts from bottom-left origin to bottom-right origin"""
    flipped_annotations = []
    for ann_data in annotations:
        flipped_vertices = []
        for x, y in ann_data['vertices']:
            # Flip only X axis: bottom-left -> bottom-right origin
            flipped_x = max_x - x
            flipped_y = y  # Keep Y unchanged
            flipped_vertices.append([flipped_x, flipped_y])
        
        # Recalculate bounds for flipped vertices
        xs = [v[0] for v in flipped_vertices]
        ys = [v[1] for v in flipped_vertices]
        flipped_bounds = {
            'minX': min(xs),
            'minY': min(ys),
            'maxX': max(xs),
            'maxY': max(ys)
        }
        
        flipped_ann = ann_data.copy()
        flipped_ann['vertices'] = flipped_vertices
        flipped_ann['bounds'] = flipped_bounds
        flipped_annotations.append(flipped_ann)
    
    return flipped_annotations

def flip_y_axis(annotations, max_x, max_y):
    """Flip only Y axis: new_x = old_x, new_y = max_y - old_y
    Converts from bottom-left origin to top-left origin"""
    flipped_annotations = []
    for ann_data in annotations:
        flipped_vertices = []
        for x, y in ann_data['vertices']:
            # Flip only Y axis: bottom-left -> top-left origin
            flipped_x = x  # Keep X unchanged
            flipped_y = max_y - y
            flipped_vertices.append([flipped_x, flipped_y])
        
        # Recalculate bounds for flipped vertices
        xs = [v[0] for v in flipped_vertices]
        ys = [v[1] for v in flipped_vertices]
        flipped_bounds = {
            'minX': min(xs),
            'minY': min(ys),
            'maxX': max(xs),
            'maxY': max(ys)
        }
        
        flipped_ann = ann_data.copy()
        flipped_ann['vertices'] = flipped_vertices
        flipped_ann['bounds'] = flipped_bounds
        flipped_annotations.append(flipped_ann)
    
    return flipped_annotations

def swap_xy_coords(annotations, max_x, max_y):
    """Swap X and Y coordinates: new_x = old_y, new_y = old_x"""
    swapped_annotations = []
    for ann_data in annotations:
        swapped_vertices = []
        for x, y in ann_data['vertices']:
            # Swap X and Y: [x, y] -> [y, x]
            swapped_x = y
            swapped_y = x
            swapped_vertices.append([swapped_x, swapped_y])
        
        # Recalculate bounds for swapped vertices
        xs = [v[0] for v in swapped_vertices]
        ys = [v[1] for v in swapped_vertices]
        swapped_bounds = {
            'minX': min(xs),
            'minY': min(ys),
            'maxX': max(xs),
            'maxY': max(ys)
        }
        
        swapped_ann = ann_data.copy()
        swapped_ann['vertices'] = swapped_vertices
        swapped_ann['bounds'] = swapped_bounds
        swapped_annotations.append(swapped_ann)
    
    return swapped_annotations

def swap_and_flip_x_coords(annotations, max_x, max_y):
    """Swap X and Y coordinates, then flip X: [x, y] -> [max_y - y, x]"""
    transformed_annotations = []
    for ann_data in annotations:
        transformed_vertices = []
        for x, y in ann_data['vertices']:
            # Swap then flip X: [x, y] -> [y, x] -> [max_y - y, x]
            # After swap, X is original Y, so flip using max_y
            transformed_x = max_y - y
            transformed_y = x
            transformed_vertices.append([transformed_x, transformed_y])
        
        # Recalculate bounds
        xs = [v[0] for v in transformed_vertices]
        ys = [v[1] for v in transformed_vertices]
        transformed_bounds = {
            'minX': min(xs),
            'minY': min(ys),
            'maxX': max(xs),
            'maxY': max(ys)
        }
        
        transformed_ann = ann_data.copy()
        transformed_ann['vertices'] = transformed_vertices
        transformed_ann['bounds'] = transformed_bounds
        transformed_annotations.append(transformed_ann)
    
    return transformed_annotations

def swap_and_flip_y_coords(annotations, max_x, max_y):
    """Swap X and Y coordinates: [x, y] -> [max_x - y, x]
    Converts from bottom-left origin to top-left origin:
    - Old X axis (horizontal, increasing right) becomes new Y axis (vertical, pointing down from top-left)
    - Old Y axis (vertical, increasing upward) becomes new X axis (horizontal, but flipped: pointing left from top-right)
    Actually: Old X → New Y (no flip), Old Y → New X (flipped for top-left origin)
    So: new_x = max_x - old_y, new_y = old_x"""
    transformed_annotations = []
    for ann_data in annotations:
        transformed_vertices = []
        for x, y in ann_data['vertices']:
            # Old X becomes new Y (no flip, just swap)
            # Old Y becomes new X, but needs to be flipped for top-left origin
            # In bottom-left: old_y=0 is bottom, old_y=max_y is top
            # In top-left: new_x should be 0 at left, max_x at right
            # But we're swapping, so old Y (vertical) becomes new X (horizontal)
            # So: new_x = max_x - old_y (flip the old Y axis using max_x)
            transformed_x = max_x - y  # Old Y becomes new X (flipped, pointing right from left)
            transformed_y = x  # Old X becomes new Y (pointing down from top)
            transformed_vertices.append([transformed_x, transformed_y])
        
        # Recalculate bounds
        xs = [v[0] for v in transformed_vertices]
        ys = [v[1] for v in transformed_vertices]
        transformed_bounds = {
            'minX': min(xs),
            'minY': min(ys),
            'maxX': max(xs),
            'maxY': max(ys)
        }
        
        transformed_ann = ann_data.copy()
        transformed_ann['vertices'] = transformed_vertices
        transformed_ann['bounds'] = transformed_bounds
        transformed_annotations.append(transformed_ann)
    
    return transformed_annotations

def rotate_90_cw_coords(annotations, max_x, max_y):
    """Rotate all coordinates 90 degrees clockwise: (x, y) -> (max_y - y, x)"""
    rotated_annotations = []
    for ann_data in annotations:
        rotated_vertices = []
        for x, y in ann_data['vertices']:
            # 90° clockwise rotation: new_x = max_y - old_y, new_y = old_x
            rotated_x = max_y - y
            rotated_y = x
            rotated_vertices.append([rotated_x, rotated_y])
        
        # Recalculate bounds for rotated vertices
        xs = [v[0] for v in rotated_vertices]
        ys = [v[1] for v in rotated_vertices]
        rotated_bounds = {
            'minX': min(xs),
            'minY': min(ys),
            'maxX': max(xs),
            'maxY': max(ys)
        }
        
        rotated_ann = ann_data.copy()
        rotated_ann['vertices'] = rotated_vertices
        rotated_ann['bounds'] = rotated_bounds
        rotated_annotations.append(rotated_ann)
    
    return rotated_annotations

def get_image_dimensions(svs_path):
    """Get image dimensions from SVS file and scale by 16"""
    if HAS_OPENSLIDE:
        try:
            slide = openslide.OpenSlide(str(svs_path))
            width, height = slide.dimensions
            slide.close()
            # Scale by 16 to match coordinate scaling
            return width * 16, height * 16
        except Exception as e:
            print(f"Warning: Could not read SVS with openslide: {e}")
    
    if HAS_PIL:
        try:
            # Increase PIL's decompression bomb limit temporarily
            Image.MAX_IMAGE_PIXELS = None
            img = Image.open(str(svs_path))
            width, height = img.size
            img.close()
            # Scale by 16 to match coordinate scaling
            return width * 16, height * 16
        except Exception as e:
            print(f"Warning: Could not read SVS with PIL: {e}")
    
    raise RuntimeError("Could not read SVS file. Please install openslide-python or Pillow")

def process_single_sample(annotations_dir, svs_path, zarr_path, flip_coords=True, rotate_90_cw=False, flip_x_only=False, flip_y_only=False, swap_xy=False, swap_and_flip_x=False, flip_x_then_y=False, swap_and_flip_y=False):
    """Process a single sample's annotations
    
    Args:
        annotations_dir: Directory containing .annotations files
        svs_path: Path to .svs image file
        zarr_path: Output zarr path for CustomAnnotations
        flip_coords: Whether to flip both X and Y coordinates (default True)
        rotate_90_cw: Whether to rotate coordinates 90° clockwise (default False)
        flip_x_only: Whether to flip only X axis (bottom-left -> bottom-right origin) (default False)
        flip_y_only: Whether to flip only Y axis (bottom-left -> top-left origin) (default False)
        swap_xy: Whether to swap X and Y coordinates (default False)
        swap_and_flip_x: Whether to swap X and Y then flip X (default False)
        flip_x_then_y: Whether to flip X then Y (bottom-left -> bottom-right -> top-right) (default False)
        swap_and_flip_y: Whether to swap X and Y then flip Y (bottom-left -> top-left, axes swapped) (default False)
    """
    # Get image dimensions
    print(f"Reading image dimensions from {svs_path}...")
    max_x, max_y = get_image_dimensions(svs_path)
    print(f"  Image dimensions (scaled by 16): X={max_x}, Y={max_y}")
    
    # Process each annotation file (skip macOS metadata files)
    annotation_files = sorted([f for f in annotations_dir.glob('*.annotations') 
                             if not f.name.startswith('._')])
    
    if not annotation_files:
        print(f"  No .annotations files found in {annotations_dir}")
        return
    
    print(f"\nFound {len(annotation_files)} annotation files")
    
    # First pass: collect all annotations
    all_annotations = []
    
    print("\nFirst pass: Collecting all annotations...")
    for xml_file in annotation_files:
        try:
            annotations = parse_xml_annotations(xml_file)
            all_annotations.extend(annotations)
        except Exception as e:
            print(f"  Warning: Failed to parse {xml_file.name}: {e}")
            continue
    
    print(f"  Total regions found: {len(all_annotations)}")
    
    if not all_annotations:
        print("  No annotations found, skipping...")
        return
    
    # Second pass: optionally transform coordinates and create zarr entries
    if swap_and_flip_y:
        print(f"\nSecond pass: Swapping X and Y, then flipping Y (bottom-left -> top-left, axes swapped) (using image dimensions: {max_x}x{max_y})...")
        processed_annotations = swap_and_flip_y_coords(all_annotations, max_x, max_y)
    elif flip_x_then_y:
        print(f"\nSecond pass: Flipping X (bottom-left -> bottom-right), then Y (bottom-right -> top-right) (using image dimensions: {max_x}x{max_y})...")
        processed_annotations = flip_x_then_y_coords(all_annotations, max_x, max_y)
    elif swap_and_flip_x:
        print(f"\nSecond pass: Swapping X and Y coordinates, then flipping X (using image dimensions: {max_x}x{max_y})...")
        processed_annotations = swap_and_flip_x_coords(all_annotations, max_x, max_y)
    elif swap_xy:
        print(f"\nSecond pass: Swapping X and Y coordinates (using image dimensions: {max_x}x{max_y})...")
        processed_annotations = swap_xy_coords(all_annotations, max_x, max_y)
    elif rotate_90_cw:
        print(f"\nSecond pass: Rotating coordinates 90° clockwise (using image dimensions: {max_x}x{max_y})...")
        processed_annotations = rotate_90_cw_coords(all_annotations, max_x, max_y)
    elif flip_y_only:
        print(f"\nSecond pass: Flipping Y axis only (bottom-left -> top-left origin, using image dimensions: {max_x}x{max_y})...")
        processed_annotations = flip_y_axis(all_annotations, max_x, max_y)
    elif flip_x_only:
        print(f"\nSecond pass: Flipping X axis only (bottom-left -> bottom-right origin, using image dimensions: {max_x}x{max_y})...")
        processed_annotations = flip_x_axis(all_annotations, max_x, max_y)
    elif flip_coords:
        print(f"\nSecond pass: Flipping both X and Y coordinates (using image dimensions: {max_x}x{max_y})...")
        processed_annotations = flip_coordinates(all_annotations, max_x, max_y)
    else:
        print(f"\nSecond pass: Using original coordinates (no transformation)...")
        processed_annotations = all_annotations
    
    # Create CustomAnnotations directory if it doesn't exist
    zarr_path.mkdir(parents=True, exist_ok=True)
    
    # Create .zgroup file for CustomAnnotations directory (required for zarr group)
    zgroup_file = zarr_path / '.zgroup'
    with open(zgroup_file, 'w') as f:
        json.dump({"zarr_format": 2}, f)
    
    # Create .zgroup file for the zarr root directory if it doesn't exist
    zarr_root = zarr_path.parent
    zarr_root_zgroup = zarr_root / '.zgroup'
    if not zarr_root_zgroup.exists():
        with open(zarr_root_zgroup, 'w') as f:
            json.dump({"zarr_format": 2}, f)
    
    # Group by original file for reporting
    region_index = 0
    
    for xml_file in annotation_files:
        annotations = parse_xml_annotations(xml_file)
        num_regions = len(annotations)
        
        print(f"\nProcessing {xml_file.name}...")
        print(f"  Found {num_regions} regions")
        
        # Create zarr entry for each region
        for i in range(num_regions):
            ann_data = processed_annotations[region_index]
            annotation_id = str(uuid.uuid4())
            print(f"  Creating annotation {i+1}: {ann_data['name']} (ID: {annotation_id[:8]}...)")
            
            create_zarr_annotation(zarr_path, ann_data, annotation_id, svs_path)
            region_index += 1
    
    print(f"\n✓ Conversion complete! Annotations saved to {zarr_path}")
    if swap_and_flip_y:
        print(f"  X and Y coordinates swapped, then Y flipped (bottom-left -> top-left, axes swapped)")
    elif flip_x_then_y:
        print(f"  X flipped (bottom-left -> bottom-right), then Y flipped (bottom-right -> top-right)")
    elif swap_and_flip_x:
        print(f"  X and Y coordinates swapped, then X flipped")
    elif swap_xy:
        print(f"  X and Y coordinates swapped")
    elif rotate_90_cw:
        print(f"  All coordinates rotated 90° clockwise")
    elif flip_y_only:
        print(f"  Y axis flipped: bottom-left -> top-left origin")
    elif flip_x_only:
        print(f"  X axis flipped: bottom-left -> bottom-right origin")
    elif flip_coords:
        print(f"  All coordinates flipped: X and Y axes inverted")
    else:
        print(f"  Coordinates used as-is (no transformation)")

def find_stain_folders(base_dir):
    """Find all stain folders in Session2 structure"""
    base_path = Path(base_dir)
    stain_folders = []
    
    # Find all sample directories (H*.*.* pattern)
    for sample_dir in sorted(base_path.glob('H*.*.*')):
        if not sample_dir.is_dir():
            continue
        
        # Find all stain subdirectories (H*-STAIN pattern)
        for stain_dir in sorted(sample_dir.glob('H*-*')):
            if not stain_dir.is_dir():
                continue
            
            # Check if this directory contains .annotations files (skip macOS metadata files)
            annotation_files = [f for f in stain_dir.glob('*.annotations') 
                               if not f.name.startswith('._')]
            if not annotation_files:
                continue  # Skip directories without annotation files
            
            # Extract sample ID and stain from folder name
            # e.g., H20.33.004-ASYN -> sample: H20.33.004, stain: ASYN
            folder_name = stain_dir.name
            if '-' in folder_name:
                parts = folder_name.split('-')
                if len(parts) >= 2:
                    sample_id = parts[0]
                    stain = '-'.join(parts[1:])
                    
                    # Find corresponding .svs file (H*-A12-STAIN.svs)
                    svs_pattern = f"{sample_id}-A12-{stain}.svs"
                    svs_file = sample_dir / svs_pattern
                    
                    if svs_file.exists():
                        stain_folders.append({
                            'sample_id': sample_id,
                            'stain': stain,
                            'annotations_dir': stain_dir,
                            'svs_path': svs_file,
                            'zarr_path': sample_dir / f"{sample_id}-A12-{stain}.svs.zarr" / "CustomAnnotations"
                        })
                    else:
                        print(f"Warning: Could not find {svs_pattern} for {stain_dir}")
    
    return stain_folders

def main():
    parser = argparse.ArgumentParser(
        description='Convert XML annotation files to zarr CustomAnnotations format'
    )
    parser.add_argument(
        '--base-dir',
        type=str,
        help='Base directory containing sample folders (e.g., Session2). Will process all stain folders found.'
    )
    parser.add_argument(
        '--annotations-dir',
        type=str,
        help='Directory containing .annotations files (for single sample processing)'
    )
    parser.add_argument(
        '--svs-path',
        type=str,
        help='Path to .svs file (for single sample processing)'
    )
    parser.add_argument(
        '--zarr-path',
        type=str,
        help='Output zarr path (for single sample processing)'
    )
    
    args = parser.parse_args()
    
    # Process all samples in base directory
    if args.base_dir:
        print(f"Processing all samples in: {args.base_dir}")
        stain_folders = find_stain_folders(args.base_dir)
        
        if not stain_folders:
            print("No stain folders found!")
            return
        
        print(f"\nFound {len(stain_folders)} stain folders to process\n")
        print("=" * 80)
        
        for i, folder_info in enumerate(stain_folders, 1):
            print(f"\n[{i}/{len(stain_folders)}] Processing {folder_info['sample_id']}-{folder_info['stain']}")
            print("=" * 80)
            # Special case: H21.33.036 NEUN should not have coordinates flipped
            flip_coords = not (folder_info['sample_id'] == 'H21.33.036' and folder_info['stain'] == 'NEUN')
            process_single_sample(
                folder_info['annotations_dir'],
                folder_info['svs_path'],
                folder_info['zarr_path'],
                flip_coords=flip_coords
            )
            print("=" * 80)
        
        print(f"\n\n✓ All {len(stain_folders)} samples processed!")
    
    # Process single sample
    elif args.annotations_dir and args.svs_path and args.zarr_path:
        process_single_sample(
            Path(args.annotations_dir),
            Path(args.svs_path),
            Path(args.zarr_path),
            flip_coords=True  # Default to flipping unless specified
        )
    
    else:
        parser.print_help()
        print("\nError: Either provide --base-dir OR provide all of --annotations-dir, --svs-path, --zarr-path")

if __name__ == '__main__':
    main()
