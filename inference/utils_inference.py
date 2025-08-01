import torch
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from scipy.ndimage import label
from nibabel import processing as nib_processing
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    EnsureTyped,
    Orientationd,
    ScaleIntensityd,
    SpatialPadD,
)


def get_preprocessed_transforms(roi_size):
    """Gets the minimal transforms for inference on preprocessed data.
    Args:
        roi_size: list, size of the ROI to crop the images to
    Returns:
        Compose, transform for the inference dataset
    """
    return Compose(
        [
            LoadImaged(keys="image", reader="NibabelReader"),
            EnsureChannelFirstd(keys="image"),
            EnsureTyped(keys="image"),
            Orientationd(keys="image", axcodes="RAS"),
            ScaleIntensityd(keys="image", channel_wise=True),
            SpatialPadD(keys="image", spatial_size=roi_size, method="symmetric"),
        ]
    )


def get_bayesian_segmentations_from_bma(alphas_list, gamma=0.95, device="cpu"):
    """Computes segmentation maps from a list of alphas using Bayesian Model Averaging, done by Monte Carlo sampling on the mixture of Dirichlet distributions
    Args:
        alphas_list: list of N tensors, each tensor has shape (1, 2, H, W, D)
        gamma: float, confidence level for the confidence interval
        device: str, device to run the computation on
    Returns:
        tuple of tensors, at different confidence levels, each tensor has shape (H, W, D)
    """
    # alphas_list has tensors of shape (1, 2, H, W, D). Squeeze out batch dim.
    stacked_alphas = torch.stack([a.squeeze(0) for a in alphas_list]).to(
        device
    )  # Shape: (N, 2, H, W, D)

    probs = stacked_alphas / torch.sum(stacked_alphas, dim=1, keepdim=True)
    mean_probs = torch.mean(probs, dim=0)  # Shape: (2, H, W, D)
    seg_mean = (mean_probs[1, ...] > 0.5).to(torch.uint8)  # Shape: (H, W, D)

    H, W, D = mean_probs.shape[1:]
    num_voxels = H * W * D
    q_lo = (1 - gamma) / 2
    q_up = 1 - q_lo

    lo_full = torch.zeros(num_voxels, device=device, dtype=torch.float32)
    up_full = torch.zeros(num_voxels, device=device, dtype=torch.float32)

    alphas_1_flat = stacked_alphas[:, 1, ...].reshape(stacked_alphas.shape[0], -1)
    alphas_0_flat = stacked_alphas[:, 0, ...].reshape(stacked_alphas.shape[0], -1)

    model_weights = torch.full(
        (stacked_alphas.shape[0],), 1.0 / stacked_alphas.shape[0], device=device
    )

    # Process voxels in batches to avoid OOM
    batch_size_voxels = 2**16
    for v_start in range(0, num_voxels, batch_size_voxels):
        v_end = min(v_start + batch_size_voxels, num_voxels)
        a0_b = alphas_0_flat[:, v_start:v_end]
        a1_b = alphas_1_flat[:, v_start:v_end]
        num_samples = 1000

        comp_idx = torch.multinomial(
            model_weights, num_samples * (v_end - v_start), replacement=True
        ).view(num_samples, v_end - v_start)
        sampled_a0 = torch.gather(a0_b, 0, comp_idx)
        sampled_a1 = torch.gather(a1_b, 0, comp_idx)

        eps = torch.finfo(sampled_a0.dtype).eps
        beta_dist = torch.distributions.beta.Beta(sampled_a1 + eps, sampled_a0 + eps)
        samples = beta_dist.sample()

        lo_full[v_start:v_end] = torch.quantile(samples, q_lo, dim=0)
        up_full[v_start:v_end] = torch.quantile(samples, q_up, dim=0)

    lo_full = lo_full.view(H, W, D)
    up_full = up_full.view(H, W, D)

    # Core: 95% of samples predict tumor (high certainty)
    seg_core = lo_full > 0.5

    #  Expanded: at least some samples (up to 95%) predict tumor (low certainty)
    seg_expanded = up_full >= 0.5

    return seg_core, seg_mean, seg_expanded


def resample_and_save(seg_array, original_image_path, output_affine, output_path):
    """
    Resamples a segmentation array to the space of a reference image and saves it.

    Args:
        seg_array: np.ndarray, segmentation array to save
        original_image_path: str, path to the original image
        output_affine: np.ndarray, affine matrix of the output image
        output_path: str, path to save the output image
    """
    # Create a NIfTI object for the segmentation in preprocessed space
    seg_preproc_nib = nib.Nifti1Image(seg_array.astype(np.uint8), output_affine)

    # Load the original image to use as a reference for resampling
    ref_nib = nib.load(original_image_path)

    # Resample to the original image's space using nearest neighbor interpolation
    resampled_seg_nib = nib_processing.resample_from_to(
        seg_preproc_nib, ref_nib, order=0
    )

    # The resampled image already has the correct affine and header.
    # We just need to ensure the data type is set correctly in the final saved file.
    final_seg_data = resampled_seg_nib.get_fdata().astype(np.uint8)
    final_seg_nib = nib.Nifti1Image(
        final_seg_data, resampled_seg_nib.affine, header=resampled_seg_nib.header
    )

    nib.save(final_seg_nib, output_path)


def calculate_uncertainty_decomposition(alphas_list, target_class=1):
    """
    Decomposes uncertainty into aleatoric and epistemic components from a list of alphas.
    Expects a list of alpha tensors on the same device.

    Args:
        alphas_list: list of N tensors, each tensor has shape (1, 2, H, W, D)
        target_class: int, class to calculate the uncertainty for
    Returns:
        dict, containing the aleatoric, epistemic and mean prediction uncertainty maps
    """
    # Squeeze batch dim out before stacking. Alphas are expected to be (1, 2, H, W, D)
    stacked_alphas = torch.stack(
        [a.squeeze(0) for a in alphas_list]
    )  # Shape: (N, 2, H, W, D)

    S = torch.sum(stacked_alphas, dim=1, keepdim=True)
    p_hats = stacked_alphas / S

    variances = (stacked_alphas * (S - stacked_alphas)) / (S.pow(2) * (S + 1))
    variances_target_class = variances[:, target_class, ...].unsqueeze(1)
    u_alea = torch.mean(variances_target_class, dim=0)

    p_hats_target_class = p_hats[:, target_class, ...].unsqueeze(1)
    u_epi = torch.var(p_hats_target_class, dim=0, unbiased=False)

    mean_prediction = torch.mean(p_hats_target_class, dim=0)

    return {
        "aleatoric": u_alea.squeeze(0),
        "epistemic": u_epi.squeeze(0),
        "mean_prediction": mean_prediction.squeeze(0),
    }


def plot_uncertainty_decomposition(image_3d_tensor, unc_maps_tensors, output_path):
    """
    Finds the best slice and plots the uncertainty decomposition with enhanced styling.
    Accepts tensors and only moves 2D slices to CPU for plotting.
    Args:
        image_3d_tensor: torch.Tensor, 3D image tensor
        unc_maps_tensors: dict, containing the aleatoric, epistemic and mean prediction uncertainty maps
        output_path: str, path to save the output image
    """

    def find_best_slice(pred_probs_tensor):
        """Finds the slice with the largest prediction area on GPU.
        Args:
            pred_probs_tensor: torch.Tensor, 3D prediction probability tensor
        Returns:
            int, index of the best slice
        """
        binary_pred = pred_probs_tensor > 0.5
        slice_sums = torch.sum(binary_pred, dim=(0, 1))
        best_slice = torch.argmax(slice_sums).item()
        return best_slice

    def normalize_map(data_map):
        """Normalizes a map to 0-1 range.
        Args:
            data_map: torch.Tensor, 3D map tensor
        Returns:
            torch.Tensor, normalized map
        """
        min_val, max_val = torch.min(data_map), torch.max(data_map)
        return (
            (data_map - min_val) / (max_val - min_val)
            if max_val > min_val
            else data_map
        )

    # Find best slice on GPU
    slice_idx = find_best_slice(unc_maps_tensors["mean_prediction"])

    # Normalize maps on GPU
    u_alea_viz = normalize_map(unc_maps_tensors["aleatoric"])
    u_epi_viz = normalize_map(unc_maps_tensors["epistemic"])

    # Move only the required 2D slices to CPU for plotting
    img_slice = image_3d_tensor[:, :, slice_idx].T.cpu().numpy()
    pred_slice = unc_maps_tensors["mean_prediction"][:, :, slice_idx].T.cpu().numpy()
    alea_slice = u_alea_viz[:, :, slice_idx].T.cpu().numpy()
    epi_slice = u_epi_viz[:, :, slice_idx].T.cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(24, 8))
    plt.subplots_adjust(wspace=0.02)

    title_config = {"fontsize": 28, "fontweight": "bold", "pad": 20}

    # Panel 1: Prediction
    axes[0].imshow(img_slice, cmap="gray", origin="lower")
    pred_overlay = np.ma.masked_where(pred_slice < 0.5, np.ones_like(pred_slice))
    axes[0].imshow(
        pred_overlay,
        cmap=plt.cm.colors.ListedColormap(["lime"]),
        alpha=0.6,
        origin="lower",
    )
    axes[0].set_title("Prediction", **title_config)

    # Panel 2: Aleatoric Uncertainty
    axes[1].imshow(img_slice, cmap="gray", origin="lower")
    alea_overlay = np.ma.masked_where(alea_slice < 0.1, alea_slice)
    axes[1].imshow(
        alea_overlay, cmap="hot", alpha=0.7, origin="lower", vmin=0.1, vmax=1
    )
    axes[1].set_title("Aleatoric Uncertainty", **title_config)

    # Panel 3: Epistemic Uncertainty
    axes[2].imshow(img_slice, cmap="gray", origin="lower")
    epi_overlay = np.ma.masked_where(epi_slice < 0.1, epi_slice)
    im_mappable = axes[2].imshow(
        epi_overlay, cmap="hot", alpha=0.7, origin="lower", vmin=0.1, vmax=1
    )
    axes[2].set_title("Epistemic Uncertainty", **title_config)

    for ax in axes:
        ax.set_aspect("equal")
        ax.axis("off")

    # Add a single, shared colorbar for the uncertainty maps
    cbar_ax = fig.add_axes([0.93, 0.25, 0.02, 0.5])
    cbar = fig.colorbar(im_mappable, cax=cbar_ax)
    cbar.set_label("Normalized Uncertainty", size=18, labelpad=15, fontweight="bold")
    cbar.ax.tick_params(labelsize=14)
    cbar.set_ticks([0.1, 0.5, 1.0])
    cbar.set_ticklabels(["0.1", "0.5", "1.0"])

    plt.savefig(output_path, dpi=150, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
