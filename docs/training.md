# Training Configuration Details

This document explains the rationale behind the key hyperparameters used in the meningioma segmentation training.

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

## Training Stability Considerations
The combination of small batch sizes and gradient accumulation requires careful attention to:
- Learning rate scaling (reduced for stability)
- Mixed precision training (fp16 overflow risks)
- GroupNorm layers (instead of BatchNorm)
- Gradient clipping implementation 