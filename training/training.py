import os
import sys
import time
import argparse
import torch
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

# MONAI imports
from monai.data import Dataset, DataLoader, decollate_batch
from monai.transforms import (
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
    MapTransform,
)
from monai.networks.nets import SegResNetDS
from monai.metrics import DiceMetric
from monai.inferers import sliding_window_inference

from training.utils_training import (
    set_seed,
    get_transforms,
    create_data_dicts,
    create_folds,
    create_dataloaders,
    plot_training_curves,
    save_checkpoint,
    CreateAttentionMaskForKLd,
    EDL_DiceLoss,
    EDL_KLDivLoss,
)
from common.utils import setup_distributed, cleanup_distributed, is_main_process


#  Configuration
class Config:
    # Shared Parameters
    DATA_DIR = "/working/rauschecker1/yguennoun/git_folder/mock_preprocessed"
    SAVE_DIR = "/working/rauschecker1/yguennoun/git_folder/mock_output"
    NUM_FOLDS = 5
    NUM_WORKERS = 8

    # Training
    MAX_EPOCHS = 300
    BATCH_SIZE_PER_GPU = 1
    ACCUMULATION_STEPS = 4
    VALIDATION_INTERVAL = 1
    CHECKPOINT_INTERVAL = 2
    PLOT_INTERVAL = 5
    EARLY_STOPPING_PATIENCE = 50
    SEED = 42

    # Scheduler
    WARMUP_EPOCHS = 10

    # Loss Functions
    KL_ANNEAL_EPOCHS = 100.0
    KL_LAMBDA = 1.0 / 500.0
    EPSILON = 1e-8

    # Model
    ROI_SIZE = [296, 296, 128]

    # Single Model Specific
    TARGET_FOLD = 1
    AUGMENTATION_FACTOR = 4
    LEARNING_RATE = 2e-5
    WEIGHT_DECAY = 5e-4
    AUG_POLICY_ID = 0

    # Ensemble Specific (can be overridden by args)
    BOOTSTRAP_SAMPLE = False


# Argument Parser
def parse_args():
    parser = argparse.ArgumentParser(description="Train meningioma segmentation model")
    parser.add_argument(
        "--mode",
        type=str,
        default="single",
        choices=["single", "ensemble"],
        help="Training mode.",
    )
    # Args for both modes
    parser.add_argument(
        "--fold",
        type=int,
        default=Config.TARGET_FOLD,
        help="Fold to train for both single and ensemble modes.",
    )
    parser.add_argument(
        "--epochs", type=int, default=Config.MAX_EPOCHS, help="Number of epochs."
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=Config.DATA_DIR,
        help="Path to preprocessed data.",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=Config.SAVE_DIR,
        help="Path to save models and logs.",
    )
    parser.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="Path to checkpoint to resume from.",
    )
    # Args mainly for ensemble mode
    parser.add_argument(
        "--bootstrap",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable bootstrap sampling. Default is ON for ensemble, OFF for single.",
    )
    parser.add_argument(
        "--aug_policy",
        type=int,
        default=Config.AUG_POLICY_ID,
        help="Select augmentation policy.",
    )

    return parser.parse_args()


# === Training ===
def train_fold(
    model, device, rank, world_size, local_rank, loaders, resume_path, Config, args
):
    """
    Main function for training a model for a given fold.

    Args:
        model: torch.nn.Module
        device: torch.device
        rank: int, rank of the process in the distributed training
        world_size: int, total number of processes in the distributed training
        local_rank: int, rank of the process on the current node, helps for an error message
        loaders: tuple of DataLoader, train and validation loaders
        resume_path: str, path to the checkpoint to resume from
        Config: Config, configuration object
        args: argparse.Namespace, command line arguments
    """
    # Determine save directory based on mode
    if args.mode == "ensemble":
        save_dir = os.path.join(args.save_dir, f"ensemble_fold_{args.fold}")
        run_name = f"Ensemble Fold {args.fold}"
    else:
        save_dir = os.path.join(args.save_dir, f"fold_{args.fold}")
        run_name = f"Fold {args.fold}"

    if is_main_process(rank):
        os.makedirs(save_dir, exist_ok=True)
        print(f"Models and plots for {run_name} will be saved in: {save_dir}")

    train_loader, val_loader = loaders
    if world_size > 1:
        train_loader.sampler.set_epoch(0)

    # Loss, Optimizer, Scheduler
    dice_loss_fn = EDL_DiceLoss(include_background=False).to(device)
    kl_loss_fn = EDL_KLDivLoss(include_background=False, reduction="mean").to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY
    )

    # Warmup epochs, then main scheduler
    warmup_scheduler = LinearLR(
        optimizer, start_factor=0.01, total_iters=Config.WARMUP_EPOCHS
    )
    main_scheduler = CosineAnnealingLR(
        optimizer, T_max=args.epochs - Config.WARMUP_EPOCHS
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, main_scheduler],
        milestones=[Config.WARMUP_EPOCHS],
    )
    # Gradient scaler for mixed precision training
    scaler = torch.amp.GradScaler(device="cuda")

    # Initialize best metric, best metric epoch, start epoch, patience counter and the dice metrics
    best_metric, best_metric_epoch, start_epoch, patience_counter = -1, -1, 0, 0
    history = {
        k: []
        for k in [
            "train_loss",
            "train_dice_loss",
            "train_kl_loss",
            "train_dice",
            "val_dice",
        ]
    }
    dice_metric_train = DiceMetric(include_background=False, reduction="mean_batch")
    dice_metric_val = DiceMetric(include_background=False, reduction="mean_batch")

    # Resume training from checkpoint

    if resume_path and os.path.isfile(resume_path):
        if is_main_process(rank):
            print(f"Resuming from checkpoint: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device)
        model.module.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint["epoch"]
        best_metric = checkpoint["best_metric"]
        best_metric_epoch = checkpoint.get(
            "best_metric_epoch", start_epoch
        )  # Load best epoch
        history = checkpoint["history"]
        patience_counter = 0  # Reset patience on resume
        if is_main_process(rank):
            print(
                f"Resumed from epoch {start_epoch}. Best metric was {best_metric:.4f} at epoch {best_metric_epoch}."
            )
            if history["train_loss"]:
                plot_training_curves(save_dir, history, start_epoch - 1, Config)
        del checkpoint
        if world_size > 1:
            dist.barrier(device_ids=[local_rank])

    # Training Loop
    if is_main_process(rank):
        print(f"Starting training for {run_name} from epoch {start_epoch + 1}...")
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(start_epoch, args.epochs):
        if world_size > 1:
            train_loader.sampler.set_epoch(epoch)
        model.train()
        epoch_losses = {"loss": 0.0, "dice": 0.0, "kl": 0.0}

        progress_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{args.epochs}",
            disable=not is_main_process(rank),
        )
        for step, batch_data in enumerate(progress_bar):
            optimizer.zero_grad(set_to_none=True)
            inputs, labels = (
                batch_data["image"].to(device),
                batch_data["label"].to(device),
            )
            attention_mask = batch_data["attention_mask_kl"].to(device)

            # Forward pass with mixed precision training
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
                outputs_raw = model(inputs)
                evidence = F.relu(outputs_raw)

                kl_annealing_factor = min(1.0, epoch / Config.KL_ANNEAL_EPOCHS) ** 2
                lambda_kl = Config.KL_LAMBDA * kl_annealing_factor

                loss_dice = dice_loss_fn(evidence, labels)
                loss_kl = kl_loss_fn(evidence, attention_mask.long())
                loss_combined = loss_dice + lambda_kl * loss_kl

            # Backward pass with accumulation of gradients for stability
            scaler.scale(loss_combined / Config.ACCUMULATION_STEPS).backward()

            if (step + 1) % Config.ACCUMULATION_STEPS == 0 or (step + 1) == len(
                train_loader
            ):
                # Unscale gradients before clipping
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            # Update metrics
            with torch.no_grad():
                alpha = evidence + 1
                p_hat = alpha / torch.clamp(
                    torch.sum(alpha, dim=1, keepdim=True), min=Config.EPSILON
                )
                predicted_indices = torch.max(p_hat, dim=1, keepdim=True)[1]
                dice_metric_train(
                    y_pred=decollate_batch(predicted_indices), y=decollate_batch(labels)
                )
                epoch_losses["loss"] += loss_combined.item()
                epoch_losses["dice"] += loss_dice.item()
                epoch_losses["kl"] += loss_kl.item()

        scheduler.step()

        # Aggregation and Logging (Training)
        for k in epoch_losses:
            epoch_losses[k] /= len(train_loader)
        if world_size > 1:
            loss_tensor = torch.tensor(list(epoch_losses.values()), device=device)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG)
            epoch_losses = dict(zip(epoch_losses.keys(), loss_tensor.tolist()))

        history["train_loss"].append(epoch_losses["loss"])
        history["train_dice_loss"].append(epoch_losses["dice"])
        history["train_kl_loss"].append(epoch_losses["kl"])
        history["train_dice"].append(dice_metric_train.aggregate().item())
        dice_metric_train.reset()

        if is_main_process(rank):
            print(
                f"Epoch {epoch + 1} Train -> Loss: {history['train_loss'][-1]:.4f}, Dice: {history['train_dice'][-1]:.4f}"
            )

        # Validation
        if (epoch + 1) % Config.VALIDATION_INTERVAL == 0:
            model.eval()
            with torch.no_grad():
                for val_data in tqdm(
                    val_loader,
                    desc=f"Validation {epoch + 1}",
                    disable=not is_main_process(rank),
                ):
                    val_inputs, val_labels = (
                        val_data["image"].to(device),
                        val_data["label"].to(device),
                    )
                    # Reconstruction of the whole scan with sliding window inference
                    with torch.autocast(device_type="cuda"):
                        val_outputs_raw = sliding_window_inference(
                            val_inputs,
                            Config.ROI_SIZE,
                            Config.BATCH_SIZE_PER_GPU,
                            model.module if isinstance(model, DDP) else model,
                            overlap=0.5,
                            mode="gaussian",
                        )
                        val_evidence = F.relu(val_outputs_raw)
                        val_alpha = val_evidence + 1
                        val_p_hat = val_alpha / torch.clamp(
                            torch.sum(val_alpha, dim=1, keepdim=True),
                            min=Config.EPSILON,
                        )

                    dice_metric_val(
                        decollate_batch(torch.argmax(val_p_hat, dim=1, keepdim=True)),
                        decollate_batch(val_labels),
                    )
                    del val_inputs, val_labels, val_outputs_raw

            val_dice = dice_metric_val.aggregate().item()
            dice_metric_val.reset()
            history["val_dice"].append(val_dice)

            # Logging and Saving based on the dice metric
            if is_main_process(rank):
                print(f"Epoch {epoch + 1} Val -> Dice: {val_dice:.4f}")
                is_best = val_dice > best_metric
                if is_best:
                    best_metric, best_metric_epoch = val_dice, epoch + 1
                    patience_counter = 0
                    print(
                        f"** New Best Model ({run_name}, Dice: {best_metric:.4f}) at Epoch {best_metric_epoch} **"
                    )
                else:
                    patience_counter += 1

                save_checkpoint(
                    {
                        "epoch": epoch + 1,
                        "state_dict": model.module.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "best_metric": best_metric,
                        "history": history,
                        "patience_counter": patience_counter,
                        "best_metric_epoch": best_metric_epoch,
                    },
                    is_best,
                    save_dir,
                    epoch,
                    Config,
                )

                if (epoch + 1) % Config.PLOT_INTERVAL == 0:
                    plot_training_curves(save_dir, history, epoch, Config)

            # Early stopping if we see no improvement
            patience_tensor = torch.tensor(patience_counter, device=device)
            if world_size > 1:
                dist.broadcast(patience_tensor, src=0)
            if patience_tensor.item() >= Config.EARLY_STOPPING_PATIENCE:
                if is_main_process(rank):
                    print("Early stopping triggered.")
                break

    if is_main_process(rank):
        print(
            f"Training finished for {run_name}. Best Val Dice: {best_metric:.4f} at epoch {best_metric_epoch}."
        )
    if world_size > 1:
        dist.barrier(device_ids=[local_rank])


# === Main Execution ===
def main():
    args = parse_args()

    # Update Config from args
    Config.MAX_EPOCHS = args.epochs
    Config.DATA_DIR = args.data_dir
    Config.SAVE_DIR = args.save_dir
    Config.AUG_POLICY_ID = args.aug_policy
    Config.TARGET_FOLD = args.fold  # Simplified: fold is the target fold

    if args.mode == "ensemble":
        # For ensemble, default bootstrap to True unless user specifies --no-bootstrap
        Config.BOOTSTRAP_SAMPLE = args.bootstrap if args.bootstrap is not None else True
    else:
        # For single mode, default bootstrap to False unless user specifies --bootstrap
        Config.BOOTSTRAP_SAMPLE = (
            args.bootstrap if args.bootstrap is not None else False
        )

    rank, world_size, local_rank = setup_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    # Use args.fold for seed diversification in ensemble mode
    seed = Config.SEED + args.fold if args.mode == "ensemble" else Config.SEED
    set_seed(seed, rank)

    if is_main_process(rank):
        print(
            "=" * 40
            + f"\n  Meningioma Segmentation Training (Mode: {args.mode})\n"
            + "=" * 40
        )
        print(f"Arguments: {vars(args)}")

    data_dicts = create_data_dicts(args.data_dir, rank)
    # Use args.fold as the teacher_id for fold creation
    folds = create_folds(
        data_dicts,
        rank,
        Config,
        bootstrap=Config.BOOTSTRAP_SAMPLE,
        teacher_id=args.fold,
    )

    selected_fold_data = next(
        (f for f in folds if f["fold"] == Config.TARGET_FOLD), None
    )
    if not selected_fold_data:
        if is_main_process(rank):
            print(f"ERROR: Fold {Config.TARGET_FOLD} not found!")
        return

    train_transform, val_transform = get_transforms(
        Config.ROI_SIZE, aug_policy_id=Config.AUG_POLICY_ID
    )
    transforms = {"train": train_transform, "val": val_transform}
    train_loader, val_loader = create_dataloaders(
        selected_fold_data,
        transforms,
        Config.BATCH_SIZE_PER_GPU,
        rank,
        world_size,
        Config,
    )

    # Model and parameters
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

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    train_fold(
        model,
        device,
        rank,
        world_size,
        local_rank,
        (train_loader, val_loader),
        args.resume_from,
        Config,
        args,
    )

    cleanup_distributed()


if __name__ == "__main__":
    main()
