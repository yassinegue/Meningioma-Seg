# Meningioma Segmentation Project

This repository provides a full pipeline for 3D meningioma segmentation in post-contrast T1-weighted brain MRI, leveraging the MONAI framework and a deep ensemble of SegResNet models. The project integrates uncertainty-aware segmentation, where each voxel prediction is modeled as a Beta distribution, allowing for  quantification of both within-model and between-models uncertainties. We include tools for uncertainty decomposition, confidence interval estimation, and volumetric analysis, enabling more robust and interpretable predictions—especially useful in clinical scenarios.
## Code Structure

-   `common/`: Shared utility files: distributed setup and image processing helpers
-   `docs/`: Markdown files documenting each folder, including usage instructions and parameter descriptions
-   `preprocessing/`: Contains the main script for reorienting, cropping, and resampling NIfTI files to a standard space
-   `training/`: Includes scripts for model training (`training.py`) and fine-tuning (`finetuning.py`). The main training script supports both single-model and ensemble training modes
-   `inference/`: Provides scripts for running inference on a single image (`inference.py`) or a batch of images (`multi_inference.py`), with options for uncertainty decomposition
-   `apptainer/`: Contains the Apptainer definition file to build a portable inference container


