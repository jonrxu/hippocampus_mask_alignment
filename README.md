# Hippocampus Mask Alignment Tools

This repository contains scripts for converting raw XML annotations, comparing stain alignment, and transferring hippocampal subregion masks across stains.

## **Current Recommended Pipeline (Production)**

Use **one-pass VALIS auto-select + auto-orientation**:

- Run one VALIS registration across candidate stains (`ASYN/AT/GFAP/I6/NEUN`) to reference (`LFB`).
- Select the best source stain by registration error (default: non-rigid score, lower is better).
- Auto-check annotation orientation (`none` vs `flip`) using tissue-overlap QC on the reference.
- Warp selected source masks to reference and write to `CustomAnnotations`.

Primary script:
- `valis_select_best_and_warp.py`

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

### **6. `valis_select_best_and_warp.py`**
**One-pass production pipeline (recommended).**
- Runs one multi-stain VALIS registration.
- Selects best stain by `Rigid` or `Non-rigid` metric from summary CSV.
- Auto-selects annotation coord mode (`none`/`flip`) via tissue-overlap scoring.
- Warps selected masks and writes directly to reference `CustomAnnotations`.

### **7. `qc_annotation_alignment.py`**
**Lightweight mask-to-tissue QC utility.**
- Rasterizes warped polygons on a reference thumbnail.
- Computes overlap metrics (annotation-on-tissue fraction).
- Optional overlay PNG export for visual QC.

## **Environment**

### **Recommended VALIS environment**
Use a dedicated conda env (example name: `valis`) for VALIS workflows:

```bash
conda create -n valis python=3.10
conda install -n valis -c conda-forge openslide openslide-python
conda run -n valis python -m pip install -r requirements.txt
```

Run VALIS scripts with:

```bash
conda run -n valis python valis_alignment_test.py --help
conda run -n valis python valis_warp_annotations.py --help
conda run -n valis python valis_select_best_and_warp.py --help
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

### **C) Recommended: auto-select best stain and overwrite LFB masks**
```bash
conda run -n valis python valis_select_best_and_warp.py \
  "/path/to/Session2/H20.33.029" \
  --valis-output-dir "/path/to/Session2/H20.33.029/valis_auto_select"
```

Output:
- Overwrites `/path/to/.../<sample>-A12-LFB.svs.zarr/CustomAnnotations`
- Writes metadata to `/path/to/.../<sample>-A12-LFB.svs.zarr/auto_select_metadata.json`

### **D) Safe test run without overwriting LFB**
```bash
conda run -n valis python valis_select_best_and_warp.py \
  "/path/to/Session2/H20.33.029" \
  --valis-output-dir "/path/to/Session2/H20.33.029/valis_auto_select_test" \
  --output-zarr "/path/to/Session2/H20.33.029/valis_auto_select_test/CustomAnnotations_best"
```

### **E) Warp one specific stain manually (fallback)**
```bash
conda run -n valis python valis_warp_annotations.py \
  "/path/to/Session2/H20.33.029" \
  --source-stain NEUN \
  --reference-stain LFB
```

### **F) Force coord-flip in manual mode**
```bash
conda run -n valis python valis_warp_annotations.py \
  "/path/to/Session2/H20.33.012" \
  --source-stain I6 \
  --reference-stain LFB \
  --coord-flip
```

## **Notes**

- **Fast vs full export:** For annotation transfer, full level-0 warped slide export is usually unnecessary. Vertex warping + zarr write is much faster.
- **Best-stain strategy:** Use `valis_select_best_and_warp.py` for one-pass select+warp; it avoids duplicate registration compute.
- **Orientation handling:** Auto mode compares `none` vs `flip` and chooses the higher annotation-on-tissue overlap.
- **Overwrite behavior:** Default output path replaces existing `<sample>-A12-LFB.svs.zarr/CustomAnnotations`. Use `--output-zarr` to avoid overwrite.
