import os
import sys
import glob
import argparse
import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
from tqdm import tqdm
from multiprocessing import Pool
import shutil
from nibabel import processing as nib_processing

# Distributed Training Imports
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler

# MONAI imports
from monai.data import Dataset, DataLoader
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    EnsureTyped,
    Orientationd,
    ScaleIntensityd,
    SpatialPadD,
)
from monai.networks.nets import SegResNetDS
from monai.inferers import sliding_window_inference

# Import the common preprocessing function
from preprocessing.preprocessing import process_file

# Import common and inference-specific utils
from common.utils import setup_distributed, cleanup_distributed, is_main_process
from inference.utils_inference import (
    get_preprocessed_transforms,
    get_bayesian_segmentations_from_bma,
    resample_and_save,
    calculate_uncertainty_decomposition,
    plot_uncertainty_decomposition,
)

# Configuration
# Target spacing for the input image, the models were trained on 0.5,0.5,1.2 spacing
TARGET_SPACING = np.array([0.5, 0.5, 1.2])
# Image interpolation order for the input image, 3 is cubic spline
IMAGE_INTERPOLATION_ORDER = 3
# ROI size for the input image, the models were trained on 296,296,128
ROI_SIZE = [296, 296, 128]


def run_distributed_pipeline(
    data_rows,
    models_dir,
    rank,
    world_size,
    local_rank,
    gamma,
    save_full_output,
    num_workers,
    decomp,
):
    """Main function to run the distributed preprocessing and inference pipeline.
    Args:
        data_rows: list of dicts, each containing an image, accession, out_dir and original_image
        models_dir: str, path to the models directory
        rank: int, rank of the process
        world_size: int, total number of processes
        local_rank: int, rank of the process on the current node, helps for an error message
        gamma: float, confidence level for the confidence interval
        save_full_output: bool, if specified, save intermediate .npz output files
        num_workers: int, number of CPU workers for preprocessing
        decomp: bool, if specified, save a PNG of the uncertainty decomposition for each case
    """
    if is_main_process(rank):
        print(" Distributed Ensemble Inference Pipeline")

    device = torch.device(f"cuda:{local_rank}")

    # Preprocess all files to disk (only on main process)
    if is_main_process(rank):
        print("\n1. Preprocessing images to disk (multiprocessed).")
        tasks = []
        for row in data_rows:
            preproc_path = os.path.join(row["out_dir"], "T1post_preprocessed.nii.gz")
            if not os.path.exists(preproc_path):
                tasks.append(
                    (
                        row["image"],
                        preproc_path,
                        TARGET_SPACING,
                        None,  # label_path
                        None,  # label_output_path
                        IMAGE_INTERPOLATION_ORDER,
                    )
                )

        if tasks:
            print(f"{len(tasks)} images need preprocessing.")
            with Pool(processes=num_workers) as pool:
                results = list(
                    tqdm(
                        pool.starmap(process_file, tasks),
                        total=len(tasks),
                        desc="Preprocessing Images",
                    )
                )
            failed_count = sum(1 for r in results if r is None)
            if failed_count > 0:
                print(
                    f"\n-{failed_count} images failed preprocessing. Aborting.",
                    file=sys.stderr,
                )
                sys.exit(1)
        else:
            print("All images are already preprocessed.")

    # Synchronize all processes to ensure preprocessing is done before proceeding
    if world_size > 1:
        dist.barrier(device_ids=[local_rank])

    # Step 2: Create data dicts for the dataloader. All processes do this.
    data_dicts = []
    for row in data_rows:
        preproc_path = os.path.join(row["out_dir"], "T1post_preprocessed.nii.gz")
        if not os.path.exists(preproc_path):
            raise FileNotFoundError(
                f"[Rank {rank}] Preprocessed file missing after sync: {preproc_path}. This indicates a failure on the main process."
            )

        data_dicts.append(
            {
                "image": preproc_path,
                "original_image": row["image"],  # Keep for resampling back
                "accession": row["accession"],
                "out_dir": row["out_dir"],
            }
        )

    if not data_dicts:
        if is_main_process(rank):
            print("No files to process. Exiting.")
        return

    # Step 3: Create Dataset and DataLoader for this rank
    if is_main_process(rank):
        print("\n2. Loading data...")
    transforms = get_preprocessed_transforms(ROI_SIZE)
    dataset = Dataset(data=data_dicts, transform=transforms)
    sampler = (
        DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False)
        if world_size > 1
        else None
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=4,
        sampler=sampler,
        pin_memory=True,
    )

    # Step 4: Load Ensemble Models
    if is_main_process(rank):
        print("\n3. Loading ensemble models...")
    model_paths = sorted(
        glob.glob(os.path.join(models_dir, "**/*.pth"), recursive=True)
    )
    if not model_paths:
        if is_main_process(rank):
            raise FileNotFoundError(f"Error: No models found in {models_dir}")
        sys.exit(1)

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
    if is_main_process(rank):
        print(f"Loaded {len(models)} models.")

    # Step 5: Run Inference
    if is_main_process(rank):
        print("\n4. Running inference...")
    with torch.no_grad():
        for batch in tqdm(
            loader,
            desc=f"Rank {rank} Inference",
            position=rank,
            disable=not is_main_process(rank),
        ):
            inputs = batch["image"].to(device)
            output_affine = inputs.meta["affine"][0].cpu().numpy()
            original_file_path = batch["original_image"][0]
            accession = batch["accession"][0]
            out_dir = batch["out_dir"][0]
            os.makedirs(out_dir, exist_ok=True)

            all_outputs = [
                F.relu(
                    sliding_window_inference(
                        inputs, ROI_SIZE, 1, model, overlap=0.5, mode="gaussian"
                    )
                )
                for model in models
            ]

            all_alphas = [ev + 1.0 for ev in all_outputs]

            seg_core, seg_mean, seg_expanded = get_bayesian_segmentations_from_bma(
                all_alphas, gamma, device
            )

            seg_map = {
                "high": seg_core.cpu().numpy().astype(np.uint8),
                "mean": seg_mean.cpu().numpy().astype(np.uint8),
                "low": seg_expanded.cpu().numpy().astype(np.uint8),
            }

            # Save and resample the segmentation maps to the original image space
            for label, seg_arr in seg_map.items():
                out_path = os.path.join(out_dir, f"segmentation_th-{label}.nii.gz")
                resample_and_save(seg_arr, original_file_path, output_affine, out_path)

                # Optional uncertainty Decomposition Plotting
                if decomp:
                    unc_maps = calculate_uncertainty_decomposition(all_alphas)
                    plot_output_path = os.path.join(
                        out_dir, f"{accession}_uncertainty.png"
                    )
                    plot_uncertainty_decomposition(
                        inputs.squeeze(0).squeeze(0), unc_maps, plot_output_path
                    )
                # Optional saving of the full output, with the evidences for each model (time and memory intensive)
                if save_full_output:
                    evidences_to_save = {
                        f"model_{i}": ev.squeeze(0).cpu().numpy()
                        for i, ev in enumerate(all_outputs)
                    }
                    np.savez_compressed(
                        os.path.join(out_dir, f"{accession}_evidences.npz"),
                        **evidences_to_save,
                    )

    if world_size > 1:
        dist.barrier(device_ids=[local_rank])
    if is_main_process(rank):
        print(f"\n Pipeline complete.")


def main():
    parser = argparse.ArgumentParser(
        description="Distributed ensemble inference for 3D medical images."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Directory containing T1-post NIfTI files to process.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Main directory to save all outputs. Subdirectories will be created for each case.",
    )
    parser.add_argument(
        "--models_dir",
        type=str,
        default="/app/models",
        help="Directory with model checkpoints (e.g., 'best_model.pth' in subfolders).",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=os.cpu_count(),
        help="Number of CPU workers for preprocessing.",
    )
    parser.add_argument(
        "--save-full-output",
        action="store_true",
        help="If specified, save intermediate .npz output files.",
    )
    parser.add_argument(
        "--decomp",
        action="store_true",
        help="If specified, save a PNG of the uncertainty decomposition for each case.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.95,
        help="Credible interval width for Bayesian segmentation.",
    )
    args = parser.parse_args()

    # Find all T1-post files and create data rows
    image_paths = sorted(glob.glob(os.path.join(args.input_dir, "*T1post*.nii.gz")))
    if not image_paths:
        print(
            f"Error: No '*T1post*.nii.gz' files found in {args.input_dir}",
            file=sys.stderr,
        )
        sys.exit(1)

    rows = []
    for img_path in image_paths:
        base_name = os.path.basename(img_path)
        accession = base_name.replace("_T1post.nii.gz", "")
        case_output_dir = os.path.join(args.output_dir, accession)
        rows.append(
            {
                "image": img_path,
                "accession": accession,
                "out_dir": case_output_dir,
                "original_image": img_path,
            }
        )

    rank, world_size, local_rank = setup_distributed()

    run_distributed_pipeline(
        rows,
        args.models_dir,
        rank,
        world_size,
        local_rank,
        args.gamma,
        args.save_full_output,
        args.num_workers,
        args.decomp,
    )

    cleanup_distributed()


if __name__ == "__main__":
    main()
