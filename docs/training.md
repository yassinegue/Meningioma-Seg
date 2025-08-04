# Training Configuration Details

This document explains the rationale behind the key hyperparameters used in the meningioma segmentation training and how to use it.

## Standalone Usage

The training script `training.py` must be run on preprocessed data.

### Input Data Structure (`--data_dir`)
The script expects a specific directory structure for the input data:
```
data_dir/
├── imagesTr/
│   ├── 001_T1post.nii.gz
│   ├── 002_T1post.nii.gz
│   └── ...
└── labelsTr/
    ├── 001_GT.nii.gz
    ├── 002_GT.nii.gz
    └── ...
```
The file names in `imagesTr` and `labelsTr` must correspond to each other.

### Output Directory Structure (`--save_dir`)
The script will save all outputs into a structured directory:
```
save_dir/
├── fold_X/  # Where X is the fold number
│   ├── checkpoint_epoch_XXX.pth
│   ├── best_model.pth
│   └── training_curves.png
```

### Example: Ensemble Training (Fold 2)
For ensemble mode, the script uses bootstrapping and fold-specific hyperparameters defined by the `--fold` argument.
```bash
torchrun --nproc_per_node=2 -m training.training \
    --mode ensemble \
    --fold 2 \
    --data_dir /path/to/preprocessed_data \
    --save_dir /path/to/training_outputs \
```

---


## Critical Hyperparameters

### Data Loading
- **`num_workers`: 4-8**
  - CPU bottleneck during training due to heavy T1-post loading
  - Higher values (4-8) significantly speed up data loading
  - Essential for efficient training pipeline

### Memory Management
- **`batch_size`: 1**
  - CUDA OOM occurs when exceeding batch_size=1 on Juno
  - Memory constraint is the primary limiting factor
  - Forces use of gradient accumulation for effective larger batches

- **`accumulation_steps`: 4**
  - Compensates for small batch_size by accumulating gradients
  - Effective batch size = num_GPUs × accumulation_steps
  - Stabilizes training with small individual batches
  - **Note:** This is why GroupNorm is used instead of BatchNorm (batch size too small for BN)

### Model Architecture
- **`roi_size`: Maximum possible before CUDA OOM**
  - Largest ROI size that fits in GPU memory on Juno
  - Smaller ROI sizes lead to performance degradation
  - Memory-constrained optimization

### Ensemble Diversity
- **`bootstrap`: True**
  - Enables sampling with replacement during data loading
  - Creates diverse training sets for each model
  - Maximizes independence between ensemble members
  - Critical for robust ensemble performance


## Training Stability Considerations
The combination of small batch sizes and gradient accumulation requires careful attention to:
- Learning rate scaling (reduced for stability)
- Mixed precision training (fp16 overflow risks)
- GroupNorm layers (instead of BatchNorm)
- Gradient clipping implementation 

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

