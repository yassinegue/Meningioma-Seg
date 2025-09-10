# Meningioma Segmentation and Uncertainty Quantification

This repository provides a deep learning pipeline for the segmentation of meningiomas from post-contrast T1-weighted brain MRIs. Our approach leverages an ensemble of SegResNet models within the MONAI framework to deliver robust and accurate 3D tumor segmentations.

A key feature of this project is its focus on **uncertainty quantification**. Instead of providing a single deterministic segmentation, our model outputs a probability distribution for each voxel, allowing for a more nuanced and clinically relevant analysis. This is particularly useful for tracking tumor volume evolution over time, where understanding the confidence of the segmentation is as important as the segmentation itself.

The figure below illustrates how our pipeline can be used for a retrospective study of meningioma volume evolution, highlighting areas of high uncertainty in the segmentation.

![Meningioma Volume Evolution](assets/meningioma_volume_evolution.png)

## Core Concepts & Methodology

### SegResNet
A SegResNet (Segmentation Residual Network) is a deep convolutional neural network designed for 3D medical image segmentation. It combines the U-Net architecture's powerful encoder-decoder structure with residual connections.

### Uncertainty Quantification
Our framework uses an ensemble-based **Evidential Deep Learning (EDL)** approach to quantify segmentation uncertainty. This method provides a way to understand and trust the model's predictions, especially in ambiguous cases.

-   **Ensemble Framework**: We combine five SegResNet models, each trained on a different bootstrap sample of the dataset. This ensemble approach captures **between-model uncertainty** (epistemic), which is crucial for identifying ambiguous cases in anatomically complex regions where the models may disagree.

-   **Voxel-Level Evidence**: Each model is trained to produce voxel-level "evidence," which is interpreted as the parameters of a **Dirichlet distribution**. This distribution models the probability of a voxel belonging to the tumor class, capturing **within-model uncertainty** (aleatoric) that often appears at imprecise tumor boundaries.

-   **Volume Estimation with Confidence Intervals**: The predictive distributions from the ensemble are propagated to compute tumor volumes. By performing **Monte Carlo sampling** from the resulting Dirichlet mixture, we can generate volumetric measurements with associated confidence intervals. This allows clinicians to distinguish true longitudinal changes in tumor size from variability in the imaging or segmentation process.

This entire framework is designed to bridge the gap between theoretical uncertainty modeling and real-world clinical application, providing an interpretable and reliable pipeline for longitudinal tumor monitoring.


## Quick Start

This project supports two main use cases: running inference with pre-trained models and training your own models from scratch.

### 1. Inference with Pre-trained Models

This workflow allows you to segment a single NIfTI file or a directory of files using our pre-trained models. Preprocessing is handled automatically during inference.

**Command for a single file:**
```bash
python3 -m inference.inference \
    --input_file /path/to/your_scan.nii.gz \
    --output_dir /path/to/your_outputs \
    --models_dir /path/to/your/models \
    [--save-full-output]
```

**Command for a batch of files:**
```bash
torchrun --nproc_per_node=2 -m inference.multi_inference \
    --input_dir /path/to/input_directory \
    --output_dir /path/to/output_directory \
    --models_dir /path/to/your/models \
    [--save-full-output]
```

When `--save-full-output` is provided, the pipeline also saves an `evidences.npz` file per case containing the raw evidence maps from each ensemble model (this is time- and memory-intensive).

For more details, see the [`inference/`](./inference/) directory.

### 2. Training a New Model

This workflow involves preprocessing your dataset and then training a new segmentation model.

**Step 1: Preprocessing**
```bash
python3 -m preprocessing.main --input_dir /path/to/raw_data --output_dir /path/to/preprocessed_data
```

**Step 2: Training**
```bash
python3 -m training.training --input_dir /path/to/preprocessed_data --output_dir /path/to/model_output
```

For more details on training and fine-tuning, see the [`training/`](./training/) directory.

## Code Structure

-   [`common/`](./common/): Shared utility files for distributed training and image processing.
-   [`preprocessing/`](./preprocessing/): Scripts for standardizing NIfTI files (reorientation, cropping, resampling).
-   [`training/`](./training/): Scripts for model training (`training.py`) and fine-tuning (`finetuning.py`).
-   [`inference/`](./inference/): Scripts for running inference and uncertainty analysis.
-   [`apptainer/`](./apptainer/): Definition file for building a portable Apptainer container.

