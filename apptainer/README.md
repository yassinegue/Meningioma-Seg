## Meningioma Segmentation Inference (Apptainer)

Run a single-case meningioma segmentation inside an Apptainer container. The script expects one T1-weighted post-contrast MRI NIfTI file whose filename contains `T1post` inside the provided input directory.

### Quick start (from host)

```bash
apptainer run --nv \
  --bind /path/to/input_dir:/data \
  --bind /path/to/output_dir:/out \
  meningioma_retrospective.sif \
  --input_dir /data \
  --output_dir /out
```

- **Input**: `/data` must contain exactly one T1post NIfTI (filename contains `T1post`, extension `.nii` or `.nii.gz`). The script will pick the first match.
- **Output**: Three segmentations are written to `/out`:
  - `segmentation_th-low.nii.gz`
  - `segmentation_th-mean.nii.gz`
  - `segmentation_th-high.nii.gz`

### Build the container

Run from the repository root:

```bash
apptainer build meningioma_retrospective.sif meningioma_seg.def
```

Notes:
- The definition file installs Python and copies your code into `/app`.
- It expects `requirements.txt` and a `models/` directory to be available at build time. Models are copied to `/app/models` inside the container.

### Run inside the container (alternative)

If you are already inside the container shell:

```bash
python3 /app/inference_retrospective.py \
  --input_dir /data \
  --output_dir /out
```

### Arguments

- `--input_dir` (required): Directory containing the T1post NIfTI file (filename must contain `T1post`).
- `--output_dir` (required): Directory where output segmentations will be saved.
- `--models_dir` (optional): Directory with model checkpoints inside the container. Defaults to `/app/models`.

### GPU

- The script requires an NVIDIA GPU and will always use the first GPU (`cuda:0`). If no GPU is available, it will exit with an error. Ensure you pass `--nv` when running the container. 