# Hippocampus Mask Alignment Tools

This repository contains a suite of Python scripts for processing, aligning, and transferring histological annotations between different tissue stains.

## **Scripts Overview**

### **1. `convert_annotations.py`**
**Converts XML annotations to Zarr format.**
- Transforms raw XML polygon data into the `CustomAnnotations` Zarr format used by TissueLab.
- Supports coordinate scaling (16x) and various orientation adjustments (flips, rotations, swaps).
- Can be run on individual files or recursively across a directory of samples.

### **2. `correlate_stains.py`**
**Evaluates alignment between stains.**
- Uses Enhanced Correlation Coefficient (ECC) to measure how well a stain (e.g., NEUN, ASYN) aligns with the reference LFB stain.
- Automatically tests multiple orientations to find the best match.
- Provides a ranked list of correlation scores to help identify orientation issues.

### **3. `transfer_annotations.py`**
**Transfers annotations from one stain to another via registration.**
- Maps annotations from a source stain to the LFB reference stain.
- **Per-Hippocampus Registration:** Uses K-Means clustering to segment tissue and performs local ECC alignment for better accuracy.
- **Whole-Image Registration:** Alternative mode for global alignment.
- Outputs results directly into the target Zarr structure for immediate use.

## **Usage**

Each script includes a command-line interface. Use the `--help` flag for detailed options:

```bash
python convert_annotations.py --help
python correlate_stains.py --help
python transfer_annotations.py --help
```
