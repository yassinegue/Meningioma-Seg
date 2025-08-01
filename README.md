# Meningioma Segmentation Project

This repository contains the code for training, fine-tuning, and running inference with a meningioma segmentation model, with an ensemble of SegResNet architecture from MONAI.

## Code Structure

-   `common/`: Shared utility files: distributed setup and image processing helpers.
-   `preprocessing/`: Contains the main script for reorienting, cropping, and resampling NIfTI files to a standard space.
-   `training/`: Includes scripts for model training (`training.py`) and fine-tuning (`finetuning.py`). The main training script supports both single-model and ensemble training modes.
-   `inference/`: Provides scripts for running inference on a single image (`inference.py`) or a batch of images (`multi_inference.py`), with options for uncertainty decomposition.
-   `apptainer/`: Contains the Apptainer definition file to build a portable inference container.

## Training Reproducibility

The ensemble consists of 5 models, each trained on a different fold of the data with a unique set of hyperparameters to encourage diversity.

### Core Hyperparameters
-   **Learning Rate**: `2e-5` (folds 0, 1, 2, 4), `1e-5` (fold 3)
-   **Weight Decay**: `5e-4` (all folds)
-   **Optimizer**: AdamW
-   **Epochs**: 1000
-   **Batch Size**: 1 per GPU

### Fold-Specific Parameters
Each fold (0 to 4) was trained with a corresponding policy ID (0 to 4) for augmentations and KL loss.

**Augmentation Policies (`--aug_policy_id`):**
| Policy ID | Flip | Rotate | Zoom | Scale Int. | Shift Int. | Gaussian Noise | Gaussian Smooth | Adjust Contrast |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **0** | 0.50 | 0.30 | 0.30 | 0.50 | 0.50 | 0.15 | 0.15 | 0.15 |
| **1** | 0.60 | 0.40 | 0.40 | 0.20 | 0.20 | 0.10 | 0.10 | 0.20 |
| **2** | 0.20 | 0.10 | 0.10 | 0.70 | 0.70 | 0.30 | 0.30 | 0.60 |
| **3** | 0.40 | 0.50 | 0.20 | 0.40 | 0.30 | 0.25 | 0.20 | 0.40 |
| **4** | 0.30 | 0.20 | 0.50 | 0.30 | 0.40 | 0.50 | 0.40 | 0.30 |

**KL Divergence Loss (`--kl_coeff` & `--kl_anneal_epochs`):**
| Policy ID | KL Coefficient | Anneal Epochs |
|:---:|:---|:---|
| **0** | `1.0 / 250.0`  | 100 |
| **1** | `1.0 / 300.0`  | 80  |
| **2** | `1.0 / 200.0`  | 120 |
| **3** | `1.0 / 500.0`  | 150 |
| **4** | `1.0 / 280.0`  | 110 |

**Attention Mask:**
The `boundary_pixels` parameter for the KL divergence attention mask was set equal to the fold ID (e.g., `boundary_pixels=3` for fold 3).

## Performance Notes
-   **Inference Time:** Approximately 1 minute 30 seconds per image on a single NVIDIA A100 GPU.
-   **Training Time:** For a full 5-model ensemble run (with 2 GPUs per model running in parallel):
    -   **Time per epoch (per model):** ~12 minutes
    -   **Total training time (1000 epochs):** ~9 days

> **Note:** Due to mixed precision training (fp16), high learning rates or KL coefficients can cause numerical instabilities and fp16 overflow, potentially stopping training. The hyperparameters above were carefully tuned to avoid these issues. 

