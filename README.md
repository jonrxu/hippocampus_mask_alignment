# Hippocampus Mask Alignment Tools

This repository contains scripts for converting raw XML annotations, comparing stain alignment, and transferring hippocampal subregion masks across stains.

## **Scripts Overview**

### **1. `convert_annotations.py`**
**Converts raw XML polygons to TissueLab `CustomAnnotations` zarr format.**
- Parses `.annotations` XML files and scales coordinates to annotation space.
- Writes W3C-compatible annotation payloads into per-annotation zarr groups.
- Supports coordinate operations (flip/rotate/swap) used for legacy orientation fixes.

### **2. `correlate_stains.py`**
**Ranks stain-to-reference similarity using ECC.**
- Compares each candidate stain against a reference (typically `LFB`).
- Tests orientation variants and reports correlation/transform stats.
- Useful for selecting likely source stains before mask transfer.

### **3. `transfer_annotations.py`**
**ECC-based annotation transfer pipeline (non-VALIS).**
- Transfers source stain masks to reference stain space.
- Supports whole-image and per-hippocampus modes.
- Includes options such as image flip modes and coordinate flip handling.

### **4. `valis_alignment_test.py`**
**Quick VALIS registration QC runner.**
- Runs configurable VALIS rigid/non-rigid alignment.
- Prints a compact metrics summary from `*_summary.csv`.
- Designed for fast comparison of registration settings and stain pairs.

### **5. `valis_warp_annotations.py`**
**VALIS-based polygon warping and zarr writing.**
- Registers source/reference slides with VALIS.
- Warps raw source annotation vertices into reference slide space.
- Writes warped annotations to target `CustomAnnotations`.
- Supports `--coord-flip` when raw XML coordinates are inverted relative to source image space.

## **Environment**

### **Recommended VALIS environment**
Use a dedicated conda env (example name: `valis`) for VALIS workflows:

```bash
conda create -n valis python=3.10
conda run -n valis python -m pip install valis-wsi zarr numcodecs
```

Run VALIS scripts with:

```bash
conda run -n valis python valis_alignment_test.py --help
conda run -n valis python valis_warp_annotations.py --help
```

## **Common Workflows**

### **A) Quick stain ranking (ECC)**
```bash
python correlate_stains.py "/path/to/Session2/H20.33.029"
```

### **B) Fast VALIS QC run**
```bash
conda run -n valis python valis_alignment_test.py "/path/to/Session2/H20.33.029" --stains I6 NEUN
```

### **C) Warp one stain's raw masks to LFB (VALIS)**
```bash
conda run -n valis python valis_warp_annotations.py \
  "/path/to/Session2/H20.33.029" \
  --source-stain NEUN \
  --reference-stain LFB
```

### **D) Handle inverted raw coordinates**
```bash
conda run -n valis python valis_warp_annotations.py \
  "/path/to/Session2/H20.33.012" \
  --source-stain I6 \
  --reference-stain LFB \
  --coord-flip
```

## **Notes**

- **Fast vs full export:** For annotation transfer, full level-0 warped slide export is usually unnecessary. Vertex warping + zarr write is much faster.
- **Best-stain strategy:** A practical approach is to rank stains by registration quality, then transfer only the top-ranked stain's subregion masks.
- **Overwrite behavior:** Writing to `<sample>-A12-LFB.svs.zarr/CustomAnnotations` replaces prior masks unless you choose an alternate output path.
