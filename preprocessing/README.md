# Preprocessing

The `preprocessing.py` script handles the initial preparation of NIfTI files, making them suitable for the segmentation model.

## Functionality

The script performs the following steps on each input image:
1.  **Reorientation:** Orients the image to RAS (Right-Anterior-Superior) coordinate system.
2.  **Cropping:** Finds the bounding box of the brain and crops the image to that region to remove empty space.
3.  **Resampling:** Resamples the cropped image to a target voxel spacing of the median value of the dataset.

This script is not typically run directly but is called by the inference and training pipelines. However, it can be executed standalone for preprocessing a dataset before training

## Standalone Usage

**Command:**
```bash
python3 -m preprocessing.preprocessing \
    --images_dir /path/to/raw_data \
    --output_base /path/to/preprocessed_data \
    [--labels_dir /path/to/labels]
```

-   `--images_dir`: Directory containing the raw *_T1post.nii.gz files.
-   `--output_base`: Base directory where the preprocessed images will be saved. The script will create subdirectories `images/` and `labels/` under this path.
-   `--labels_dir` (optional): Directory containing *_GT.nii.gz files for preprocessing corresponding labels.