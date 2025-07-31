# Meningioma Segmentation Container

This repository provides a single, unified Apptainer container to run inference for meningioma segmentation.

## How it Works

The project is structured to be built from the **root of the repository**. The `apptainer/meningioma_seg.def` file defines the container environment. It copies all necessary code (`inference/`, `common/`, etc.), models (`models/`), and Python requirements (`requirements.txt`) into a self-contained `/app` directory inside the container.

When you run the container, a script intelligently selects the correct inference mode (single file vs. batch) based on your command-line arguments.

## 1. Build the Container

From the **root directory** of this project, run:

```bash
 apptainer build meningioma_inference.sif apptainer/meningioma_seg.def
```

This will create a `meningioma_inference.sif` file in your current directory.

## 2. Run Inference

The container intelligently selects the right script based on your input arguments. The input files are expected to be T1-weighted post-contrast MRI scans in NIfTI format (`.nii` or `.nii.gz`).

### Use Case A: Single Image Inference

To process one NIfTI file, use the `--input_file` argument.

**Command:**
```bash
apptainer run --nv \
    --bind /path/to/data:/data,path/to/outputs:/outputs \
    meningioma_inference.sif \
    --input_file /data/your_scan.nii.gz \
    --output_dir /outputs
```

**Output Files:**
For each input file, the script generates three segmentation files in the output directory:
- `segmentation_th-low.nii.gz`: More inclusive segmentation (lower confidence threshold)
- `segmentation_th-mean.nii.gz`: Mean prediction segmentation
- `segmentation_th-high.nii.gz`: More conservative segmentation (higher confidence threshold)

### Use Case B: Batch Inference (Multi-GPU)

To process a whole directory of NIfTI files, use the `--input_dir` argument. The container will automatically use `torchrun` for multi-GPU execution if you set the `NGPUS` environment variable directly in the run command.

**Command:**
```bash
NGPUS=2 apptainer run --nv \
    --bind /path/to/input_dir:/data,path/to/output_dir:/outputs \
    meningioma_inference.sif \
    --input_dir /data \
    --output_dir /outputs
```
*You can set `NGPUS` to the number of GPUs you want to use for the batch processing.*

**Output Structure:**
For batch processing, each case gets its own subdirectory in the output directory:
```
output_dir/
├── accession_1/
│   ├── T1post_preprocessed.nii.gz  # Preprocessed file
│   ├── segmentation_th-low.nii.gz           # Low confidence segmentation
│   ├── segmentation_th-mean.nii.gz         # Mean prediction segmentation
│   └── segmentation_th-high.nii.gz             # High confidence segmentation
├── accession_2/
│   └── ...
```

---
**Optional Arguments:**
- Add `--decomp` to any run command to generate uncertainty plots.
- Add `--num_workers <N>` to specify the number of CPU dataloader workers. 