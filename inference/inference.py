import os
import sys
import glob
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import shutil

# MONAI imports
from monai.data import Dataset, DataLoader
from monai.networks.nets import SegResNetDS
from monai.inferers import sliding_window_inference

# Import the refactored processing function
from preprocessing.preprocessing import process_file
# Import common and inference-specific utils
from inference.utils_inference import (
    get_preprocessed_transforms,
    get_bayesian_segmentations_from_bma,
    resample_and_save,
    calculate_uncertainty_decomposition,
    plot_uncertainty_decomposition
)

#Configuration 
# Target spacing for the input image, the models were trained on 0.5,0.5,1.2 spacing
TARGET_SPACING = np.array([0.5, 0.5, 1.2])
# Image interpolation order for the input image, 3 is cubic spline
IMAGE_INTERPOLATION_ORDER = 3
# ROI size for the input image, the models were trained on 296,296,128
ROI_SIZE = [296, 296, 128]

def main():
    parser = argparse.ArgumentParser(
        description="Run inference on a single T1-post NIfTI file."
    )
    parser.add_argument(
        "--input_file",
        type=str,
        required=True,
        help="Path to the input T1post NIfTI file.",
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
        default="/models",
        help="Directory with model checkpoints (inside container)",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of CPU workers for the dataloader.",
    )
    parser.add_argument(
        "--decomp",
        action="store_true",
        help="If specified, save a PNG of the uncertainty decomposition.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.95,
        help="Credible interval width for Bayesian segmentation.",
    )
    parser.add_argument(
        "--save-full-output",
        action="store_true",
        help="If specified, saves the raw evidence maps from each model to a compressed .npz file.",
    )

    args = parser.parse_args()

    t1post_path = args.input_file
    if not os.path.exists(t1post_path):
        print(f"ERROR: Input file not found at {t1post_path}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Processing T1post: {t1post_path}")

    if not torch.cuda.is_available():
        print("ERROR: No GPU detected. This script requires a GPU.", file=sys.stderr)
        sys.exit(1)
    device = torch.device("cuda:0")

    print("Preprocessing...")
    # Define a temporary path for the preprocessed file in a sub-directory
    temp_preproc_dir = os.path.join(args.output_dir, "temp_preproc")
    preproc_file_path = os.path.join(temp_preproc_dir, os.path.basename(t1post_path))

    # Call the centralized preprocessing function from preprocessing.py
    processed_path = process_file(
        image_path=t1post_path,
        output_path=preproc_file_path,
        target_spacing=TARGET_SPACING,
        img_order=IMAGE_INTERPOLATION_ORDER,
    )

    if not processed_path:
        print("ERROR: Preprocessing failed.", file=sys.stderr)
        if os.path.exists(temp_preproc_dir):
            shutil.rmtree(temp_preproc_dir)
        sys.exit(1)

    transforms = get_preprocessed_transforms(ROI_SIZE)
    data_dict = {
        "image": processed_path,
        "original_image": t1post_path,
        "accession": "single_case",
        "out_dir": args.output_dir,
    }
    dataset = Dataset(data=[data_dict], transform=transforms)
    loader = DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=args.num_workers, pin_memory=True
    )

    print("Loading models...")
    model_paths = sorted(
        glob.glob(os.path.join(args.models_dir, "**/*.pth"), recursive=True)
    )
    if not model_paths:
        raise FileNotFoundError(f"No models found in {args.models_dir}")

    # Load the models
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
                all_outputs.append(output) 

            all_alphas = [ev + 1.0 for ev in all_outputs]

            seg_core, seg_mean, seg_expanded = get_bayesian_segmentations_from_bma(
                all_alphas, args.gamma, device
            )
            seg_map = {
                "high": seg_core.cpu().numpy().astype(np.uint8),
                "mean": seg_mean.cpu().numpy().astype(np.uint8),
                "low": seg_expanded.cpu().numpy().astype(np.uint8),
            }
            
            label_to_filename = {
                "mean": "segmentation_th-mean",
                "low": "segmentation_th-low",
                "high": "segmentation_th-high",
            }
            #Save and resample the segmentation maps to the original image space
            for label, seg_arr in seg_map.items():
                filename = label_to_filename[label]
                out_path = os.path.join(out_dir, f"{filename}.nii.gz")
                resample_and_save(seg_arr, original_file_path, output_affine, out_path)

            # Optional plotting of the uncertainty decomposition
            if args.decomp:
                unc_maps = calculate_uncertainty_decomposition(all_alphas)
                plot_output_path = os.path.join(out_dir, "uncertainty_decomposition.png")
                plot_uncertainty_decomposition(
                    inputs.squeeze(0).squeeze(0), unc_maps, plot_output_path
                )
            if args.save_full_output:
                evidences_to_save = {f'model_{i}': ev.cpu().squeeze(0).numpy() for i, ev in enumerate(all_outputs)}
                np.savez_compressed(os.path.join(out_dir, "evidences.npz"), **evidences_to_save)


    # Clean up temporary preprocessed file
    if os.path.exists(processed_path):
        shutil.rmtree(temp_preproc_dir)

    print("Done.")


if __name__ == "__main__":
    main()
