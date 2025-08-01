import os
import glob
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
import scipy.ndimage
from sklearn.model_selection import KFold

import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
import torch.nn as nn
import torch.nn.functional as F

from monai.data import Dataset, DataLoader
from monai.transforms import (
    MapTransform,
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    EnsureTyped,
    Orientationd,
    ScaleIntensityd,
    SpatialPadD,
    RandSpatialCropd,
    RandFlipd,
    RandRotated,
    RandZoomd,
    RandScaleIntensityd,
    RandShiftIntensityd,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandAdjustContrastd,
)


# Utilities
def set_seed(seed=42, rank=0):
    """
    Sets the seed for the random number generators.

    Args:
        seed: int, seed value
        rank: int, rank of the process in the distributed training
    """
    seed_val = seed + rank
    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_val)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class CreateAttentionMaskForKLd(MapTransform):
    """
    Creates an attention mask for the Kullback-Leibler divergence loss. We use this mask because the labels are not always perfect, so we need to expand the mask to the boundary pixels
    Args:
        label_key: str, key of the label in the data dictionary
        mask_key: str, key of the attention mask in the data dictionary
        boundary_pixels: int, number of pixels to expand the mask by
        target_class: int, class to expand the mask for

    Returns:
        dict, data dictionary with the attention mask added
    """

    def __init__(
        self,
        label_key="label",
        mask_key="attention_mask_kl",
        boundary_pixels=5,
        target_class=1,
    ):
        super().__init__([label_key])
        self.label_key, self.mask_key, self.boundary_pixels, self.target_class = (
            label_key,
            mask_key,
            boundary_pixels,
            target_class,
        )

    def __call__(self, data):
        d = dict(data)
        label_np = d[self.label_key][0].cpu().numpy()
        target_mask_np = label_np == self.target_class
        dilated_mask = scipy.ndimage.binary_dilation(
            target_mask_np, iterations=self.boundary_pixels, border_value=0
        ).astype(target_mask_np.dtype)
        d[self.mask_key] = torch.from_numpy(dilated_mask).unsqueeze(0)
        return d


#  Data Handling
def get_transforms(roi_size, aug_policy_id=0):
    """
    Defines the transforms for the training and validation datasets.

    Args:
        roi_size: list, size of the ROI to crop the images to
        aug_policy_id: int, augmentation policy to use

    Returns:
        train_transform: Compose, transform for the training dataset
        val_transform: Compose, transform for the validation dataset
    """
    #  Define Fixed Default Parameters for Augmentations
    default_rotate_range = (-15.0 / 360 * 2.0 * np.pi, 15.0 / 360 * 2.0 * np.pi)
    default_zoom_range = (0.9, 1.1)
    default_scale_intensity_factors = 0.15
    default_shift_intensity_offsets = 0.1
    default_gaussian_noise_std = 0.01
    default_gaussian_smooth_sigma_x = (0.5, 1.0)
    default_gaussian_smooth_sigma_y = (0.5, 1.0)
    default_gaussian_smooth_sigma_z = (0.5, 1.0)
    default_adjust_contrast_gamma = (0.9, 1.1)

    #  Define Probability Sets for each Augmentation Policy
    prob_sets = {
        0: [0.50, 0.30, 0.30, 0.50, 0.50, 0.15, 0.15, 0.15],  # Default/Baseline
        1: [0.60, 0.40, 0.40, 0.20, 0.20, 0.10, 0.10, 0.20],  # More geometric
        2: [0.20, 0.10, 0.10, 0.70, 0.70, 0.30, 0.30, 0.60],  # More intensity
        3: [0.40, 0.50, 0.20, 0.40, 0.30, 0.25, 0.20, 0.40],  # Balanced
        4: [0.30, 0.20, 0.50, 0.30, 0.40, 0.50, 0.40, 0.30],  # Noise-focused
    }

    selected_probs = prob_sets.get(aug_policy_id, prob_sets[0])
    (
        prob_flip,
        prob_rotate,
        prob_zoom,
        prob_scale,
        prob_shift,
        prob_noise,
        prob_smooth,
        prob_contrast,
    ) = selected_probs

    #  Define the boundary pixel value for the attention mask, different values for different augmentation policies
    boundary_pixel_value = min(max(1, aug_policy_id + 1), 5) if aug_policy_id > 0 else 2

    train_transform = Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            EnsureTyped(keys=["image", "label"]),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            ScaleIntensityd(keys="image", channel_wise=True),
            SpatialPadD(
                keys=["image", "label"], spatial_size=roi_size, method="symmetric"
            ),
            RandSpatialCropd(
                keys=["image", "label"], roi_size=roi_size, random_size=False
            ),
            RandFlipd(keys=["image", "label"], prob=prob_flip, spatial_axis=0),
            RandFlipd(keys=["image", "label"], prob=prob_flip, spatial_axis=1),
            RandFlipd(keys=["image", "label"], prob=prob_flip, spatial_axis=2),
            RandRotated(
                keys=["image", "label"],
                range_x=default_rotate_range,
                prob=prob_rotate,
                mode=("bilinear", "nearest"),
            ),
            RandZoomd(
                keys=["image", "label"],
                min_zoom=default_zoom_range[0],
                max_zoom=default_zoom_range[1],
                prob=prob_zoom,
                mode=("bilinear", "nearest"),
            ),
            RandScaleIntensityd(
                keys="image", factors=default_scale_intensity_factors, prob=prob_scale
            ),
            RandShiftIntensityd(
                keys="image", offsets=default_shift_intensity_offsets, prob=prob_shift
            ),
            RandGaussianNoised(
                keys="image", std=default_gaussian_noise_std, prob=prob_noise
            ),
            RandGaussianSmoothd(
                keys="image", sigma_x=default_gaussian_smooth_sigma_x, prob=prob_smooth
            ),
            RandAdjustContrastd(
                keys="image", gamma=default_adjust_contrast_gamma, prob=prob_contrast
            ),
            CreateAttentionMaskForKLd(
                label_key="label",
                mask_key="attention_mask_kl",
                boundary_pixels=boundary_pixel_value,
            ),
        ]
    )

    val_transform = Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            EnsureTyped(keys=["image", "label"]),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            ScaleIntensityd(keys="image", channel_wise=True),
            SpatialPadD(
                keys=["image", "label"], spatial_size=roi_size, method="symmetric"
            ),
        ]
    )
    return train_transform, val_transform


def create_data_dicts(data_path, rank):
    """
    Creates a list of data dictionaries from the image and label files.

    Args:
        data_path: str, path to the data directory, should contain imagesTr and labelsTr subdirectories
        rank: int, rank of the process in the distributed training

    Returns:
        list of data dictionaries, each containing an image, label and accession
    """
    images_dir = os.path.join(data_path, "imagesTr")
    labels_dir = os.path.join(data_path, "labelsTr")
    image_files = sorted(glob.glob(os.path.join(images_dir, "*_T1post.nii.gz")))
    if rank == 0:
        print(f"Found {len(image_files)} images in {images_dir}")

    data_dicts = []
    for image_file in image_files:
        file_name = os.path.basename(image_file)
        accession = file_name.split("_")[0]
        label_file = os.path.join(labels_dir, f"{accession}_GT.nii.gz")
        if os.path.exists(label_file):
            data_dicts.append(
                {"image": image_file, "label": label_file, "accession": accession}
            )
    if rank == 0:
        print(f"Created {len(data_dicts)} image-label pairs.")
    return data_dicts


def create_folds(data_dicts, rank, Config, bootstrap=False, teacher_id=0):
    """
    Creates folds for the training and validation datasets.

    Args:
        data_dicts: list of data dictionaries, each containing an image, label and accession
        rank: int, rank of the process in the distributed training
        Config: Config, configuration object
        bootstrap: bool, whether to use bootstrap sampling
        teacher_id: int, id of the teacher for the bootstrap sampling

    Returns:
        list of folds, each containing a fold number, train and validation data, and train and validation accessions
    """

    kf = KFold(n_splits=Config.NUM_FOLDS, shuffle=True, random_state=Config.SEED)
    accessions = sorted(list(set([d["accession"] for d in data_dicts])))
    if rank == 0:
        print(
            f"Splitting {len(accessions)} unique accessions into {Config.NUM_FOLDS} folds."
        )

    folds = []
    accession_to_data_map = {item["accession"]: item for item in data_dicts}

    for fold_idx, (train_indices, val_indices) in enumerate(kf.split(accessions)):
        train_accessions_orig = [accessions[i] for i in train_indices]
        val_accessions = [accessions[i] for i in val_indices]

        if bootstrap:
            bootstrap_seed = Config.SEED + teacher_id * 10 + fold_idx
            rng_bootstrap = np.random.RandomState(bootstrap_seed)
            current_train_accessions = rng_bootstrap.choice(
                train_accessions_orig, size=len(train_accessions_orig), replace=True
            ).tolist()
            if rank == 0:
                print(
                    f"Fold {fold_idx + 1}, Teacher {teacher_id}: Bootstrapped {len(current_train_accessions)} accessions."
                )
        else:
            current_train_accessions = train_accessions_orig

        train_dicts = [
            dict(accession_to_data_map[pid]) for pid in current_train_accessions
        ]
        val_dicts = [d for d in data_dicts if d["accession"] in val_accessions]

        augmented_train_dicts = [
            dict(d) for d in train_dicts for _ in range(Config.AUGMENTATION_FACTOR)
        ]

        folds.append(
            {
                "fold": fold_idx + 1,
                "train": augmented_train_dicts,
                "val": val_dicts,
                "train_accessions": current_train_accessions,
                "val_accessions": val_accessions,
            }
        )
    return folds


def create_dataloaders(fold_data, transforms, batch_size, rank, world_size, Config):
    """
    Creates the dataloaders for the training and validation datasets.

    Args:
        fold_data: dict, dictionary containing the training and validation data
        transforms: dict, dictionary containing the transforms for the training and validation datasets
        batch_size: int, batch size
        rank: int, rank of the process in the distributed training
        world_size: int, total number of processes in the distributed training
        Config: Config, configuration object

    Returns:
        train_loader: DataLoader, dataloader for the training dataset
        val_loader: DataLoader, dataloader for the validation dataset
    """

    train_ds = Dataset(data=fold_data["train"], transform=transforms["train"])
    val_ds = Dataset(data=fold_data["val"], transform=transforms["val"])
    train_sampler = (
        DistributedSampler(
            train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=Config.SEED
        )
        if world_size > 1
        else None
    )
    val_sampler = (
        DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False)
        if world_size > 1
        else None
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        num_workers=Config.NUM_WORKERS,
        sampler=train_sampler,
        pin_memory=True,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        sampler=val_sampler,
        pin_memory=True,
        persistent_workers=True,
    )
    return train_loader, val_loader


# Plotting & Saving
def plot_training_curves(save_dir, history, epoch, Config):
    """
    Plots the training curves.

    Args:
        save_dir: str, path to the directory to save the plots
        history: dict, dictionary containing the training history
        epoch: int, current epoch
        Config: Config, configuration object
    """

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.title("Training Losses")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.plot(history["train_loss"], "b-", label="Combined Loss")
    plt.plot(history["train_dice_loss"], "c--", label="Dice Component")
    plt.plot(history["train_kl_loss"], "m:", label="KL Component")
    plt.legend()
    plt.yscale("log")

    plt.subplot(1, 2, 2)
    plt.title("Dice Metric Scores")
    plt.xlabel("Epoch")
    plt.ylabel("Dice Metric")
    plt.grid(True)
    val_epochs = range(
        Config.VALIDATION_INTERVAL,
        len(history["val_dice"]) * Config.VALIDATION_INTERVAL + 1,
        Config.VALIDATION_INTERVAL,
    )
    plt.plot(history["train_dice"], "g-", label="Train Dice")
    if history["val_dice"]:
        plt.plot(val_epochs, history["val_dice"], "r-o", label="Validation Dice")
    plt.legend()
    plt.ylim(0, 1)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_curves.png"))
    plt.close()


def save_checkpoint(state, is_best, output_dir, epoch, Config):
    """
    Saves the checkpoint.

    Args:
        state: dict, state of the model
        is_best: bool, whether the current checkpoint is the best
        output_dir: str, path to the directory to save the checkpoint
        epoch: int, current epoch
        Config: Config, configuration object
    """

    latest_path = os.path.join(output_dir, "checkpoint.pth")
    torch.save(state, latest_path)
    if is_best:
        torch.save(state, os.path.join(output_dir, "best_model.pth"))
    if (epoch + 1) % Config.CHECKPOINT_INTERVAL == 0:
        torch.save(state, os.path.join(output_dir, f"checkpoint_epoch_{epoch + 1}.pth"))


class EDL_DiceLoss(nn.Module):
    """Implements the Evidence Deep Learning (EDL) Dice Loss.

    Args:
        smooth: float, a small epsilon value added to the numerator and denominator for numerical stability
        include_background: bool, whether to include the background class (class 0) in the loss calculation
    """

    def __init__(self, smooth=1e-5, include_background=False):
        super(EDL_DiceLoss, self).__init__()
        self.smooth = smooth
        self.include_background = include_background

    def forward(self, evidence, target, class_weights=None):
        """Calculates the EDL Dice Loss.

        Args:
            evidence (torch.Tensor): Evidence tensor (B, C, H, W, [D]).
            target (torch.Tensor): Ground truth tensor (B, 1, H, W, [D]).
            class_weights (torch.Tensor, optional): Weights for each class (C,). Defaults to None.

        Returns:
            torch.Tensor: Scalar loss value.
        """
        # Cast inputs to float32 for internal calculations
        original_dtype = evidence.dtype
        evidence = evidence.float()
        target = target.float()  # Target needs to be float for one_hot conversion later if needed, ensure consistency
        num_classes = evidence.shape[1]
        spatial_dims = len(evidence.shape) - 2  # 2 for B, C

        # Ensure target is long type for one_hot
        # Cast back to long *after* ensuring it was float32 for consistency check if needed
        target = target.long()

        # Convert target to one-hot encoding
        # Shape: (B, C, H, W, [D])
        # Use float32 for one_hot
        target_one_hot = (
            F.one_hot(target.squeeze(1), num_classes=num_classes)
            .permute(0, spatial_dims + 1, *range(1, spatial_dims + 1))
            .float()
        )

        # Calculate alpha and S (Dirichlet parameters)
        alpha = F.relu(evidence) + 1
        S = torch.sum(alpha, dim=1, keepdim=True)

        # Calculate p_hat (expected probability)
        p_hat = alpha / S

        # Calculate Variance term Var = alpha * (S - alpha) / (S^2 * (S + 1))
        variance = alpha * (S - alpha) / (S * S * (S + 1))

        # Determine which dimensions to sum over
        sum_dims = tuple(range(2, 2 + spatial_dims))

        # Calculate Dice components per class
        numerator = torch.sum(target_one_hot * p_hat, dim=sum_dims)
        denominator = (
            torch.sum(target_one_hot, dim=sum_dims)
            + torch.sum(p_hat**2, dim=sum_dims)
            + torch.sum(variance, dim=sum_dims)
        )

        # Dice coefficient per class (for each batch element)
        # Shape: (B, C)
        dice_coeff = (2.0 * numerator) / (denominator + self.smooth)

        # Loss is 1 - Dice
        # Shape: (B, C)
        loss_per_class = 1.0 - dice_coeff

        # Apply class weights if provided
        if class_weights is not None:
            if class_weights.shape[0] != num_classes:
                raise ValueError(
                    f"class_weights shape ({class_weights.shape}) does not match num_classes ({num_classes})"
                )
            class_weights = class_weights.to(
                device=loss_per_class.device, dtype=torch.float32
            )
            # Multiply loss per class (B, C) by weights (C,) -> broadcasting applies weights along class dim
            loss_per_class = loss_per_class * class_weights.unsqueeze(
                0
            )  # Unsqueeze to (1, C) for broadcasting

        # Average over batch and classes (optionally excluding background)
        if not self.include_background:
            if num_classes == 1:
                loss = torch.mean(loss_per_class[:, 0])
            else:
                # Exclude background class (index 0)
                loss = torch.mean(loss_per_class[:, 1:])
        else:
            # Mean over all classes (weights already applied if provided)
            loss = torch.mean(loss_per_class)

        return loss.to(original_dtype)


class EDL_KLDivLoss(nn.Module):
    """Implements the Kullback-Leibler (KL) divergence loss term for EDL.

    This loss acts as a regularizer, encouraging the predicted Dirichlet distribution
    to match a flat Dirichlet distribution (uniform probabilities) when the evidence is low.
    It's computed based on the formula for the KL divergence between two Dirichlet distributions,
    where the target distribution is Dir(alpha=1) for all classes.

    """

    def __init__(self, include_background=False, reduction="mean"):
        """
        Args:
            include_background (bool): Whether to include the background class (class 0)
                                       when calculating the KL divergence.
            reduction (str): Specifies the reduction to apply to the output: 'none' | 'mean' | 'sum'.
                             'mean': the sum of the output will be divided by the number of elements in the output.
                             'sum': the output will be summed.
        """
        super(EDL_KLDivLoss, self).__init__()
        self.include_background = include_background
        self.reduction = reduction

    def forward(self, evidence, target):
        """Calculates the EDL KL Divergence Loss.

        Args:
            evidence (torch.Tensor): Evidence tensor (B, C, H, W, [D]).
            target (torch.Tensor): Ground truth tensor (B, 1, H, W, [D]).

        Returns:
            torch.Tensor: Scalar loss value (if reduction is 'mean' or 'sum').
        """
        # Cast inputs to float32 for internal calculations
        original_dtype = evidence.dtype
        evidence = evidence.float()
        target = target.float()  # Keep target consistent
        num_classes = evidence.shape[1]
        spatial_dims = len(evidence.shape) - 2

        # Ensure target is long type for one_hot and mask creation
        target = target.long()

        # Calculate alpha (original Dirichlet parameters)
        alpha = F.relu(evidence) + 1  # Shape: (B, C, H, W, [D])

        # Convert target to one-hot encoding for alpha_tilde calculation
        target_one_hot = (
            F.one_hot(target.squeeze(1), num_classes=num_classes)
            .permute(0, spatial_dims + 1, *range(1, spatial_dims + 1))
            .float()
        )

        # Calculate alpha_tilde = y + (1-y)*alpha
        alpha_tilde = (
            target_one_hot + (1.0 - target_one_hot) * alpha
        )  # Shape: (B, C, H, W, [D])
        S_tilde = torch.sum(
            alpha_tilde, dim=1, keepdim=True
        )  # Shape: (B, 1, H, W, [D])

        # Clamp alpha_tilde and S_tilde for numerical stability
        alpha_tilde = torch.clamp(alpha_tilde, min=1e-5)
        S_tilde = torch.clamp(S_tilde, min=1e-5)

        # Use alpha_tilde and S_tilde for KL calculation
        # Log-Gamma terms
        log_gamma_S_tilde = torch.lgamma(S_tilde)
        sum_log_gamma_alpha_tilde = torch.lgamma(alpha_tilde).sum(dim=1, keepdim=True)
        # Ensure log_gamma_K uses float32
        log_gamma_K = torch.lgamma(
            torch.tensor(num_classes, dtype=torch.float32, device=evidence.device)
        )

        # Digamma terms
        digamma_alpha_tilde = torch.digamma(alpha_tilde)
        digamma_S_tilde = torch.digamma(S_tilde)

        # KL divergence term per voxel using alpha_tilde and S_tilde
        log_term = log_gamma_S_tilde - log_gamma_K - sum_log_gamma_alpha_tilde
        digamma_term = (
            (alpha_tilde - 1) * (digamma_alpha_tilde - digamma_S_tilde)
        ).sum(dim=1, keepdim=True)

        kl_div_per_voxel = log_term + digamma_term  # Shape: (B, 1, H, W, [D]) - float32

        # Create a mask based on the target labels
        if not self.include_background:
            # Mask where target is not background (class 0)
            mask = (
                target != 0
            ).float()  # Shape: (B, 1, H, W, [D]) - use float32 for mask
        else:
            # Include all voxels (mask is all ones)
            mask = torch.ones_like(target, dtype=torch.float32)  # Use float32 for mask

        # Apply the mask
        masked_kl_div = kl_div_per_voxel * mask

        # Reduce the loss
        if self.reduction == "mean":
            # Average over the number of masked elements to avoid bias
            num_elements = torch.sum(mask)
            if num_elements > 0:
                loss = torch.sum(masked_kl_div) / num_elements
            else:
                # Avoid division by zero if mask is empty
                loss = torch.tensor(0.0, device=evidence.device, dtype=torch.float32)
        elif self.reduction == "sum":
            loss = torch.sum(masked_kl_div)
        elif self.reduction == "none":
            loss = masked_kl_div
        else:
            raise ValueError(f"Invalid reduction type: {self.reduction}")

        # Cast final loss back to original dtype
        return loss.to(original_dtype)
