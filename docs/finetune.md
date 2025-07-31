# How to Finetune a Pre-trained Segmentation Model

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

