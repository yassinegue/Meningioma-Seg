# Inference Scripts

This project provides two scripts for running inference: `inference.py` for single files and `multi_inference.py` for batch processing.

## Performance

Processing time is approximately **1 minute 30 seconds per T1-post scan** when using 4 CPU workers for data loading and preprocessing.

## Single-File Inference

Use `inference.py` to process a single T1-post NIfTI file.

**Command:**
```bash
python3 -m inference.inference \
    --input_file /path/to/your_scan.nii.gz \
    --output_dir /path/to/your_outputs \
    --models_dir /path/to/your/models
```

**Output:**
-   `segmentation_th-low.nii.gz`
-   `segmentation_th-mean.nii.gz`
-   `segmentation_th-high.nii.gz`

## Batch Inference (Multi-GPU)

Use `multi_inference.py` to process a directory of T1-post NIfTI files. It supports distributed execution via `torchrun`.

**Command (2 GPUs):**
```bash
torchrun --nproc_per_node=2 -m inference.multi_inference \
    --input_dir /path/to/input_directory \
    --output_dir /path/to/output_directory \
    --models_dir /path/to/your/models
```

**Output Structure:**
A subdirectory is created for each case:
```
output_directory/
├── accession_1/
│   ├── T1post_preprocessed.nii.gz
│   ├── segmentation_th-low.nii.gz
│   └── ...
```

---
**Optional Arguments:**
-   `--decomp`: Generate a PNG plot of uncertainty decomposition.
-   `--num_workers <N>`: Set the number of CPU workers for data loading/preprocessing.