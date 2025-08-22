import os
import sys
import glob
import argparse
import numpy as np
import nibabel as nib
from scipy.ndimage import zoom, find_objects
import warnings
import torch
import torch.nn.functional as F
from nibabel import processing as nib_processing

# MONAI imports
from monai.data import Dataset, DataLoader, MetaTensor
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    EnsureTyped,
    ScaleIntensityd,
    SpatialPadD,
    Orientationd,
)
from monai.networks.nets import SegResNetDS
from monai.inferers import sliding_window_inference

# --- Configuration ---
TARGET_SPACING = np.array([0.5, 0.5, 1.2])
IMAGE_INTERPOLATION_ORDER = 3
ROI_SIZE = [296, 296, 128]


# --- Preprocessing Functions ---
def find_bbox(data):
    objects = find_objects(data > 0)
    return objects[0] if objects else None


def adjust_affine_for_crop(original_affine, bbox_slices):
    start_voxel = np.array([s.start for s in bbox_slices])
    new_origin_world = nib.affines.apply_affine(original_affine, start_voxel)
    new_affine = original_affine.copy()
    new_affine[:3, 3] = new_origin_world
    return new_affine


def get_preprocessed_transforms(roi_size):
    return Compose(
        [
            LoadImaged(keys="image", reader="NibabelReader"),
            EnsureChannelFirstd(keys="image"),
            EnsureTyped(keys="image"),
            ScaleIntensityd(keys="image", channel_wise=True),
            SpatialPadD(keys="image", spatial_size=roi_size, method="symmetric"),
            EnsureTyped(keys="image"),
        ]
    )


def get_preprocessed_path(image_path, output_dir):
    base_name = os.path.basename(image_path)
    if base_name.endswith(".nii.gz"):
        stem = base_name[:-7]
    elif base_name.endswith(".nii"):
        stem = base_name[:-4]
    else:
        stem = os.path.splitext(base_name)[0]
    return os.path.join(output_dir, f"{stem}_preprocessed.nii.gz")


def preprocess_single_image(image_path, output_dir):
    output_path = get_preprocessed_path(image_path, output_dir)

    if os.path.exists(output_path):
        return output_path

    try:
        img_nib = nib.load(image_path)
        img_dtype = img_nib.get_data_dtype()

        # Reorient to RAS using MONAI MetaTensor + Orientationd-like logic
        data_to_reorient = {
            "image": MetaTensor(
                torch.as_tensor(img_nib.get_fdata(dtype=np.float32)[np.newaxis, ...]),
                affine=torch.as_tensor(img_nib.affine),
            )
        }
        reoriented = Orientationd(keys=["image"], axcodes="RAS")(data_to_reorient)
        img_tensor = reoriented["image"]
        reoriented_img_data = img_tensor.squeeze(0).numpy()
        reoriented_affine = img_tensor.affine.numpy()

        # Compute bounding box on reoriented data
        bbox = find_bbox(reoriented_img_data)
        if bbox is None:
            return None

        cropped_img = reoriented_img_data[bbox]

        # Resample to target spacing
        zoom_factor = nib.affines.voxel_sizes(reoriented_affine) / TARGET_SPACING
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            resampled_img = zoom(
                cropped_img.astype(np.float32), zoom_factor, order=IMAGE_INTERPOLATION_ORDER
            ).astype(img_dtype)

        # Adjust affine for crop and resample
        final_affine = adjust_affine_for_crop(reoriented_affine, bbox)
        final_affine[:3, :3] = final_affine[:3, :3] @ np.diag(1 / zoom_factor)

        # Save preprocessed image
        os.makedirs(output_dir, exist_ok=True)
        nib.save(nib.Nifti1Image(resampled_img, final_affine), output_path)
        return output_path
    except Exception:
        import traceback

        print(
            f"--- ERROR during preprocessing of {os.path.basename(image_path)} ---",
            file=sys.stderr,
        )
        traceback.print_exc()
        if os.path.exists(output_path):
            os.remove(output_path)
        return None


def get_t1post_file(input_dir):
    candidates = glob.glob(os.path.join(input_dir, "*T1post*.nii*"))
    if not candidates:
        raise FileNotFoundError(f"No T1post NIfTI file found in {input_dir}")
    return candidates[0]


def main():
    parser = argparse.ArgumentParser(
        description="Simple 3D medical image inference: input_dir (with T1post), output_dir."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Input directory containing T1post NIfTI file.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save output segmentations.",
    )
    parser.add_argument(
        "--models_dir",
        type=str,
        default="/app/models",
        help="Directory with model checkpoints (inside container)",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    t1post_path = get_t1post_file(args.input_dir)
    print(f"Found T1post: {t1post_path}")

    if not torch.cuda.is_available():
        print("ERROR: No GPU detected. This script requires a GPU.", file=sys.stderr)
        sys.exit(1)
    device = torch.device("cuda:0")

    print("Preprocessing...")
    preproc_path = preprocess_single_image(t1post_path, args.output_dir)
    if preproc_path is None:
        print("ERROR: Preprocessing failed.", file=sys.stderr)
        sys.exit(1)

    transforms = get_preprocessed_transforms(ROI_SIZE)
    data_dict = {
        "image": preproc_path,
        "original_image": t1post_path,
        "accession": "single_case",
        "out_dir": args.output_dir,
    }
    dataset = Dataset(data=[data_dict], transform=transforms)
    loader = DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True
    )

    print("Loading models...")
    model_paths = sorted(
        glob.glob(os.path.join(args.models_dir, "**/best_model.pth"), recursive=True)
    )
    if not model_paths:
        raise FileNotFoundError(f"No models found in {args.models_dir}")

    models = []
    for model_path in model_paths:
        model = SegResNetDS(
            spatial_dims=3,
            init_filters=32,
            in_channels=1,
            out_channels=2,
            act="relu",
            norm=("group", {"num_groups": 8}),
            blocks_down=(1, 2, 2, 4),
            dsdepth=1,
            upsample_mode="deconv",
        ).to(device)
        checkpoint = torch.load(model_path, map_location=device)
        state_dict = checkpoint.get(
            "model_state_dict", checkpoint.get("state_dict", checkpoint)
        )
        model.load_state_dict(
            {k.replace("module.", ""): v for k, v in state_dict.items()}, strict=False
        )
        model.eval()
        models.append(model)
    print(f"Loaded {len(models)} models.")

    print("Running inference...")
    with torch.no_grad():
        for batch in loader:
            inputs = batch["image"].to(device)
            output_affine = inputs.meta["affine"][0].cpu().numpy()
            original_file_path = batch["original_image"][0]
            out_dir = batch["out_dir"][0]

            all_outputs = []
            for model in models:
                output = F.relu(
                    sliding_window_inference(
                        inputs, ROI_SIZE, 1, model, overlap=0.5, mode="gaussian"
                    )
                )
                all_outputs.append(output.cpu())

            seg_core, seg_mean, seg_expanded = get_bayesian_segmentations_from_bma(
                [ev + 1.0 for ev in all_outputs], 0.95, device
            )
            seg_map = {
                "high": seg_core.cpu().numpy().astype(np.uint8),
                "mean": seg_mean.cpu().numpy().astype(np.uint8),
                "low": seg_expanded.cpu().numpy().astype(np.uint8),
            }

            orig_ref_nib = nib.load(original_file_path)
            label_to_filename = {
                "mean": "segmentation_th-mean",
                "low": "segmentation_th-low",
                "high": "segmentation_th-high",
            }
            for label, seg_arr in seg_map.items():
                # Create a NIfTI object for the segmentation in preprocessed space
                seg_preproc_nib = nib.Nifti1Image(seg_arr.astype(np.uint8), output_affine)

                # Resample to the original image's space using nearest neighbor interpolation
                resampled_seg_nib = nib_processing.resample_from_to(
                    seg_preproc_nib, orig_ref_nib, order=0
                )

                # The resampled image already has the correct affine and header.
                # We just need to ensure the data type is set correctly in the final saved file.
                final_seg_data = resampled_seg_nib.get_fdata().astype(np.uint8)
                final_seg_nib = nib.Nifti1Image(
                    final_seg_data, resampled_seg_nib.affine, header=resampled_seg_nib.header
                )
                
                filename = label_to_filename[label]
                out_path = os.path.join(out_dir, f"{filename}.nii.gz")
                nib.save(final_seg_nib, out_path)

    # Clean up temporary preprocessed file
    if os.path.exists(preproc_path):
        os.remove(preproc_path)

    print("Done.")


def get_bayesian_segmentations_from_bma(
    all_alphas_list, gamma, device, num_samples=1000, batch_size=2**16
):
    with torch.no_grad():
        num_models = len(all_alphas_list)
        if num_models == 0:
            return None, None, None
        stacked_alphas = torch.stack([a.squeeze(0) for a in all_alphas_list], dim=0)
        _, _, H, W, D = stacked_alphas.shape
        alphas_1 = stacked_alphas[:, 1, ...]
        alphas_0 = stacked_alphas[:, 0, ...]
        eps = torch.finfo(alphas_1.dtype).eps
        alphas_1 = torch.clamp(alphas_1, min=eps)
        alphas_0 = torch.clamp(alphas_0, min=eps)
        mean_probs = (alphas_1 / (alphas_1 + alphas_0)).mean(dim=0)
        seg_mean = mean_probs > 0.5
        num_voxels = H * W * D
        q_lo = (1 - gamma) / 2
        q_up = 1 - q_lo
        lo_full = torch.zeros(num_voxels, device=device, dtype=torch.float32)
        up_full = torch.zeros(num_voxels, device=device, dtype=torch.float32)
        alphas_1_flat = alphas_1.reshape(num_models, -1)
        alphas_0_flat = alphas_0.reshape(num_models, -1)
        model_weights = torch.full((num_models,), 1.0 / num_models, device=device)
        for v_start in range(0, num_voxels, batch_size):
            v_end = min(v_start + batch_size, num_voxels)
            a0_b = alphas_0_flat[:, v_start:v_end].to(device)
            a1_b = alphas_1_flat[:, v_start:v_end].to(device)
            comp_idx = torch.multinomial(
                model_weights, num_samples * (v_end - v_start), replacement=True
            )
            comp_idx = comp_idx.view(num_samples, v_end - v_start)
            sampled_a0 = torch.gather(a0_b, 0, comp_idx)
            sampled_a1 = torch.gather(a1_b, 0, comp_idx)
            beta_dist = torch.distributions.beta.Beta(sampled_a1, sampled_a0)
            samples = beta_dist.sample()
            lo_full[v_start:v_end] = torch.quantile(samples, q_lo, dim=0)
            up_full[v_start:v_end] = torch.quantile(samples, q_up, dim=0)
        lo_full = lo_full.view(H, W, D)
        up_full = up_full.view(H, W, D)
        seg_core = lo_full > 0.5
        seg_expanded = up_full >= 0.5
        return seg_core, seg_mean, seg_expanded


if __name__ == "__main__":
    main()
