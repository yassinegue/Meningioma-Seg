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

## How to Finetune a Pre-trained Segmentation Model

This document provides a guide for using the `finetuning.py` script to adapt a pre-trained `SegResNetDS` model to a new dataset.

## 1. Finetuning Strategies

The `finetuning.py` script supports three different strategies, controlled by the `--strategy` command-line argument.

### Strategy 1: `full`
-   **What it does:** Unfreezes all layers of the model. The entire network is trained on the new data.
-   **When to use it:**
    -   When your new dataset is large.
    -   When the new data is significantly different from the original training data.
-   **Pros:** Maximum flexibility to adapt to the new data.
-   **Cons:** Highest risk of "catastrophic forgetting," where the model forgets the useful features it learned from the original data. Requires a very low learning rate.

### Strategy 2: `decoder-only` (Default)
-   **What it does:** Freezes the encoder part of the `SegResNetDS` (the `down` blocks) and only trains the decoder (the `up` blocks) and the final output convolution (`conv_out`).
-   **When to use it:**
    -   When your new dataset is similar to the original data, but targets might have slightly different shapes or appearances.
    -   This is often the most effective and recommended strategy for finetuning segmentation models.
-   **Pros:** Good balance between preserving learned features (in the encoder) and adapting to new specifics (in the decoder). Reduces the risk of overfitting on a small dataset.
-   **Cons:** Less flexible than full finetuning if the core features of the new data are very different.

### Strategy 3: `last-layer`
-   **What it does:** Freezes all layers except for the very last 
-   **When to use it:**
    -   When your new dataset is very small and very similar to the original data.
    -   When you want to make minimal changes to the model.
-   **Pros:** Lowest risk of overfitting. Very fast to train as very few parameters are updated.
-   **Cons:** Least flexible. May not be powerful enough if the new data requires more adaptation than just re-mapping the high-level features.

## 3. Discussion: LoRA and Model Size

#### Is LoRA a good fit for `SegResNet`?

**LoRA (Low-Rank Adaptation)** works very well with large Transformer-based models. For a model like `SegResNet`, which is a Convolutional Neural Network (CNN) and relatively small compared to modern foundation models, **LoRA is likely overkill**.


## 4. How to Use `finetuning.py`

The script is designed to be run from the command line using `torchrun`.

### Basic Command Structure:
```bash
torchrun --nproc_per_node=<num_gpus> -m training.finetuning \
    --model_in /path/to/your/best_model.pth \
    --data_in /path/to/your/new_preprocessed_data \
    --output_dir /path/to/save/finetuned_models \
    --strategy <strategy_name> \
    --epochs <num_epochs> \
    --lr <learning_rate>
```

### Required Arguments:
-   `--model_in`: The absolute path to the `.pth` file of the pre-trained model you want to finetune. This is typically the `best_model.pth` from a previous training run.
-   `--data_in`: The absolute path to the root directory containing the new preprocessed data, which should have the same `images`/`labels` subdirectory structure as the original data.

