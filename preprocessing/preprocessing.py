import os
import glob
import numpy as np
import nibabel as nib
from scipy.ndimage import zoom, find_objects
from tqdm import tqdm
import argparse
import torch
from monai.transforms import Orientationd
from monai.data import MetaTensor
import sys

# --- Configuration ---
DEFAULT_IMAGE_BASE_DIR = "/working/rauschecker1/yguennoun/git_folder/mock_data"
DEFAULT_OUTPUT_DIR_BASE = "/working/rauschecker1/yguennoun/git_folder/mock_preprocessed"

# Spacing on which the model was trained, this is the media spacing of the images in the training dataset
TARGET_SPACING = np.array([0.5, 0.5, 1.2])
# Interpolation orders
IMAGE_INTERPOLATION_ORDER = 3  # 3rd order spline (cubic) for images
LABEL_INTERPOLATION_ORDER = 0  # Nearest neighbor for labels


# --- Helper: Find Bounding Box --- #
def find_bbox(data):
    """
    Finds the bounding box of non-zero data using scipy.ndimage.find_objects.

    Args:
        data: np.ndarray

    Returns:
        tuple of slice, bounding box of non-zero data
    """
    objects = find_objects(data > 0)
    if not objects:
        return None
    return objects[0]


# --- Helper: Adjust Affine for Cropping --- #
def adjust_affine_for_crop(original_affine, bbox_slices):
    """
    Calculates the new affine matrix after cropping.
    Args:
        original_affine: np.ndarray
        bbox_slices: tuple of slice

    Returns:
        np.ndarray, new affine matrix
    """
    start_voxel = np.array([s.start for s in bbox_slices])
    new_origin_world = nib.affines.apply_affine(original_affine, start_voxel)
    new_affine = original_affine.copy()
    new_affine[:3, 3] = new_origin_world
    return new_affine


# --- Step 1: Get File Paths from Directory ---
def get_file_pairs_from_dirs(images_dir, labels_dir=None):
    """
    Finds image/label pairs (or just images) from a directory.
    Args:
        images_dir: str
        labels_dir: str, optional

    Returns:
        list of dicts, each containing an image, mask and accession number
    """
    image_files = sorted(glob.glob(os.path.join(images_dir, "*_T1post.nii.gz")))
    file_pairs = []
    skipped = 0
    for img_path in image_files:
        accession_number = os.path.basename(img_path).replace("_T1post.nii.gz", "")
        if not labels_dir:
            file_pairs.append(
                {"image": img_path, "mask": None, "accession_number": accession_number}
            )
        else:
            label_path = os.path.join(labels_dir, f"{accession_number}_GT.nii.gz")
            if os.path.exists(label_path):
                file_pairs.append(
                    {
                        "image": img_path,
                        "mask": label_path,
                        "accession_number": accession_number,
                    }
                )
            else:
                skipped += 1
    if skipped > 0:
        print(f"[SKIP] {skipped} images without label.")
    return file_pairs


# --- Step 2: Worker Function (Load, Reorient, Crop, Resample, Save) ---
def process_file(
    image_path,
    output_path,
    target_spacing,
    label_path=None,
    label_output_path=None,
    img_order=3,
    lbl_order=0,
):
    """
    Processes a single image (and optionally its mask) by reorienting, cropping,
    resampling, and saving. Can be called directly from other scripts.
    Returns the path to the processed file on success, otherwise None.

    Args:
        image_path: str
        output_path: str
        target_spacing: np.ndarray
        label_path: str, optional
        label_output_path: str, optional
        img_order: int
        lbl_order: int

    Returns:
        str, path to the processed file on success, otherwise None
    """
    if os.path.exists(output_path) and (
        not label_path or (label_output_path and os.path.exists(label_output_path))
    ):
        return output_path

    img_nib = nib.load(image_path)
    data_to_reorient = {
        "image": MetaTensor(
            torch.as_tensor(img_nib.get_fdata(dtype=np.float32)[np.newaxis, ...]),
            affine=torch.as_tensor(img_nib.affine),
        )
    }
    keys_to_reorient = ["image"]
    if label_path:
        lbl_nib = nib.load(label_path)
        data_to_reorient["label"] = MetaTensor(
            torch.as_tensor(lbl_nib.get_fdata(dtype=np.float32)[np.newaxis, ...]),
            affine=torch.as_tensor(lbl_nib.affine),
        )
        keys_to_reorient.append("label")

    reoriented = Orientationd(keys=keys_to_reorient, axcodes="RAS")(data_to_reorient)
    img_tensor = reoriented["image"]
    reoriented_img_data, reoriented_affine = (
        img_tensor.squeeze(0).numpy(),
        img_tensor.affine.numpy(),
    )

    bbox = find_bbox(reoriented_img_data)
    if bbox is None:
        tqdm.write(f"  [WARN] Skipping {os.path.basename(image_path)}: Empty image.")
        return None

    cropped_img = reoriented_img_data[bbox]

    zoom_factor = nib.affines.voxel_sizes(reoriented_affine) / target_spacing
    resampled_img = zoom(
        cropped_img.astype(np.float32), zoom_factor, order=img_order
    ).astype(img_nib.get_data_dtype())

    final_affine = adjust_affine_for_crop(reoriented_affine, bbox)
    final_affine[:3, :3] @= np.diag(1 / zoom_factor)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    nib.save(nib.Nifti1Image(resampled_img, final_affine), output_path)

    if label_path and label_output_path:
        lbl_tensor = reoriented["label"]
        cropped_lbl = lbl_tensor.squeeze(0).numpy()[bbox]
        resampled_lbl = zoom(
            cropped_lbl.astype(np.float32), zoom_factor, order=lbl_order, mode="nearest"
        )
        resampled_lbl = np.round(resampled_lbl).astype(
            lbl_nib.get_data_dtype() or np.uint8
        )
        os.makedirs(os.path.dirname(label_output_path), exist_ok=True)
        nib.save(nib.Nifti1Image(resampled_lbl, final_affine), label_output_path)

        return output_path


# --- Main Execution ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess NIfTI images, with optional labels."
    )
    parser.add_argument(
        "--images_dir",
        type=str,
        default=DEFAULT_IMAGE_BASE_DIR,
        help="Directory containing *_T1post.nii.gz files.",
    )
    parser.add_argument(
        "--labels_dir",
        type=str,
        help="Optional directory containing *_GT.nii.gz files.",
    )
    parser.add_argument(
        "--output_base",
        type=str,
        default=DEFAULT_OUTPUT_DIR_BASE,
        help="Base output directory.",
    )
    args = parser.parse_args()

    output_images_dir = os.path.join(args.output_base, "images")
    output_labels_dir = os.path.join(args.output_base, "labels")
    os.makedirs(output_images_dir, exist_ok=True)
    if args.labels_dir:
        os.makedirs(output_labels_dir, exist_ok=True)

    file_pairs = get_file_pairs_from_dirs(args.images_dir, args.labels_dir)
    if not file_pairs:
        print("No image files found. Exiting.")
        exit()

    print(f"Found {len(file_pairs)} images to process.")

    success_count = 0
    with tqdm(total=len(file_pairs), desc="Preprocessing") as pbar:
        for p in file_pairs:
            accession = p["accession_number"]
            img_path = p["image"]
            lbl_path = p["mask"]

            output_img_fpath = os.path.join(
                output_images_dir, f"{accession}_T1post.nii.gz"
            )
            output_lbl_fpath = (
                os.path.join(output_labels_dir, f"{accession}_GT.nii.gz")
                if lbl_path
                else None
            )

            result_path = process_file(
                image_path=img_path,
                output_path=output_img_fpath,
                target_spacing=TARGET_SPACING,
                label_path=lbl_path,
                label_output_path=output_lbl_fpath,
                img_order=IMAGE_INTERPOLATION_ORDER,
                lbl_order=LABEL_INTERPOLATION_ORDER,
            )
            if result_path:
                success_count += 1
            pbar.update(1)

    print(f"\n--- Summary ---")
    print(f"  Processed: {success_count}/{len(file_pairs)}")
    print(f"  Errors:    {len(file_pairs) - success_count}/{len(file_pairs)}")
    print(f"--- Finished. ---")
