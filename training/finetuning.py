#!/usr/bin/env python3
# Finetuning Script for SegResNetDS
# Author: Gemini AI Assistant
# Description: Loads a pre-trained model and fine-tunes it on a new dataset.

import os
import argparse
import torch
import torch.nn.functional as F
from tqdm import tqdm
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import CosineAnnealingLR

from monai.data import DataLoader, decollate_batch
from monai.networks.nets import SegResNetDS
from monai.metrics import DiceMetric
from monai.inferers import sliding_window_inference

from training.utils_training import (
    setup_distributed, cleanup_distributed, is_main_process, set_seed,
    get_transforms, create_data_dicts, create_dataloaders, EDL_DiceLoss, EDL_KLDivLoss, create_folds
)

# --- Configuration ---
class FinetuneConfig:
    # --- Paths & Data ---
    NEW_DATA_DIR = "/path/to/new/preprocessed_data" # IMPORTANT: User must specify this
    OUTPUT_DIR = "/working/rauschecker1/yguennoun/git_folder/finetuned_models"
    PRETRAINED_MODEL_PATH = "/path/to/best_model.pth" # IMPORTANT: User must specify this

    # --- Training ---
    EPOCHS = 50
    BATCH_SIZE_PER_GPU = 1
    VALIDATION_INTERVAL = 1
    SEED = 1337

    # --- Model & Optimizer ---
    STRATEGY = 'decoder-only' # 'full', 'decoder-only', 'last-layer'
    LEARNING_RATE = 1e-5 # Use a lower LR for finetuning
    WEIGHT_DECAY = 1e-5
    
    # --- Shared from original training ---
    ROI_SIZE = [296, 296, 128]
    KL_ANNEAL_EPOCHS = 100.0
    KL_LAMBDA = 1.0 / 500.0
    EPSILON = 1e-8
    NUM_FOLDS = 5 # Used for creating a validation set from new data
    AUGMENTATION_FACTOR = 1 # Lower augmentation for finetuning
    NUM_WORKERS = 8
    
# --- Argument Parser ---
def parse_args():
    parser = argparse.ArgumentParser(description="Finetune a pre-trained SegResNetDS model.")
    parser.add_argument("--model_in", type=str, required=True, help="Path to the pre-trained 'best_model.pth' file.")
    parser.add_argument("--data_in", type=str, required=True, help="Path to the root directory of the new, preprocessed data.")
    parser.add_argument("--output_dir", type=str, default=FinetuneConfig.OUTPUT_DIR, help="Directory to save the finetuned model.")
    parser.add_argument("--strategy", type=str, default=FinetuneConfig.STRATEGY, choices=['full', 'decoder-only', 'last-layer'], help="Finetuning strategy.")
    parser.add_argument("--epochs", type=int, default=FinetuneConfig.EPOCHS, help="Number of epochs for finetuning.")
    parser.add_argument("--lr", type=float, default=FinetuneConfig.LEARNING_RATE, help="Learning rate for the optimizer.")
    return parser.parse_args()

def setup_model_for_finetuning(model, strategy):
    """Freezes parts of the model based on the chosen strategy."""
    for param in model.parameters():
        param.requires_grad = False

    if strategy == 'full':
        for param in model.parameters():
            param.requires_grad = True
    elif strategy == 'decoder-only':
        # Unfreeze the decoder blocks (upsampling path)
        for name, param in model.named_parameters():
            if name.startswith('up_layers'):
                param.requires_grad = True
    elif strategy == 'last-layer':
        # Unfreeze only the final output convolution
        for name, param in model.named_parameters():
            if name.startswith('up_layers.2.head'):
                param.requires_grad = True
    
    return model

# === Main Finetuning Function ===
def finetune(rank, world_size, args):
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    set_seed(FinetuneConfig.SEED, rank)

    # --- Model Loading and Setup ---
    model = SegResNetDS(
        spatial_dims=3, init_filters=32, in_channels=1, out_channels=2, act='relu',
        norm=("group", {"num_groups": 8}), blocks_down=(1, 2, 2, 4), dsdepth=1, upsample_mode='deconv'
    )

    if not os.path.isfile(args.model_in):
        if is_main_process(rank): print(f"ERROR: Pretrained model not found at {args.model_in}")
        return

    checkpoint = torch.load(args.model_in, map_location=device)
    # Handle checkpoints saved directly or nested under 'state_dict' or 'model_state_dict'
    state_dict_key = 'state_dict' if 'state_dict' in checkpoint else 'model_state_dict'
    if state_dict_key in checkpoint:
        model.load_state_dict(checkpoint[state_dict_key])
    else:
        model.load_state_dict(checkpoint)

    model = setup_model_for_finetuning(model, args.strategy)
    model.to(device)

    if world_size > 1:
        model = DDP(model, device_ids=[rank], find_unused_parameters=True) # Find unused may be needed if parts are frozen

    if is_main_process(rank):
        print("="*40 + "\n  Finetuning SegResNetDS\n" + "="*40)
        print(f"Pretrained Model: {args.model_in}")
        print(f"New Data Dir: {args.data_in}")
        print(f"Output Dir: {args.output_dir}")
        print(f"Strategy: {args.strategy}")
        print(f"Epochs: {args.epochs}, LR: {args.lr}")
        num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Trainable Parameters: {num_trainable / 1e6:.2f}M")
        os.makedirs(args.output_dir, exist_ok=True)


    # --- Data Loading ---
    # We reuse the k-fold logic to create a simple train/val split on the new data
    # We will just use the first fold (e.g., 80/20 split)
    data_dicts = create_data_dicts(args.data_in, rank, FinetuneConfig)
    folds = create_folds(data_dicts, rank, FinetuneConfig, bootstrap=False, teacher_id=0)
    
    finetune_fold_data = folds[0] # Use fold 0 for an 80/20 train/val split
    train_transform, val_transform = get_transforms(FinetuneConfig.ROI_SIZE, aug_policy_id=0)
    transforms = {'train': train_transform, 'val': val_transform}
    train_loader, val_loader = create_dataloaders(
        finetune_fold_data, transforms, FinetuneConfig.BATCH_SIZE_PER_GPU, 
        rank, world_size, FinetuneConfig
    )

    # --- Optimizer and Loss ---
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=FinetuneConfig.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(device='cuda')
    dice_loss_fn = EDL_DiceLoss(include_background=False).to(device)
    kl_loss_fn = EDL_KLDivLoss(include_background=False, reduction='mean').to(device)
    dice_metric_val = DiceMetric(include_background=False, reduction="mean_batch")
    
    best_metric = -1
    best_metric_epoch = -1

    # --- Finetuning Loop ---
    for epoch in range(args.epochs):
        if world_size > 1: train_loader.sampler.set_epoch(epoch)
        model.train()
        
        progress_bar = tqdm(train_loader, desc=f"Finetune Epoch {epoch+1}/{args.epochs}", disable=not is_main_process(rank))
        for batch_data in progress_bar:
            inputs, labels = batch_data["image"].to(device), batch_data["label"].to(device)
            attention_mask = batch_data["attention_mask_kl"].to(device)
            
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda"):
                outputs_raw = model(inputs)
                evidence = F.relu(outputs_raw)
                kl_annealing_factor = min(1.0, epoch / FinetuneConfig.KL_ANNEAL_EPOCHS)**2
                lambda_kl = FinetuneConfig.KL_LAMBDA * kl_annealing_factor
                loss_dice = dice_loss_fn(evidence, labels) 
                loss_kl = kl_loss_fn(evidence, attention_mask.long()) 
                loss_combined = loss_dice + lambda_kl * loss_kl

            scaler.scale(loss_combined).backward()
            scaler.step(optimizer)
            scaler.update()

        scheduler.step()

        # --- Validation ---
        if (epoch + 1) % FinetuneConfig.VALIDATION_INTERVAL == 0:
            model.eval()
            with torch.no_grad():
                for val_data in val_loader:
                    val_inputs, val_labels = val_data["image"].to(device), val_data["label"].to(device)
                    with torch.autocast(device_type="cuda"):
                        val_outputs = sliding_window_inference(
                            val_inputs, FinetuneConfig.ROI_SIZE, FinetuneConfig.BATCH_SIZE_PER_GPU, 
                            model.module if isinstance(model, DDP) else model, 
                            overlap=0.5, mode="gaussian"
                        )
                        val_evidence = F.relu(val_outputs)
                        val_alpha = val_evidence + 1
                        val_p_hat = val_alpha / torch.clamp(torch.sum(val_alpha, dim=1, keepdim=True), min=FinetuneConfig.EPSILON)

                    dice_metric_val(decollate_batch(torch.argmax(val_p_hat, dim=1, keepdim=True)), decollate_batch(val_labels))
            
            val_dice = dice_metric_val.aggregate().item()
            dice_metric_val.reset()

            if is_main_process(rank):
                print(f"Epoch {epoch+1} Val Dice: {val_dice:.4f}")
                if val_dice > best_metric:
                    best_metric = val_dice
                    best_metric_epoch = epoch + 1
                    save_path = os.path.join(args.output_dir, f"finetuned_model_best.pth")
                    torch.save(model.module.state_dict(), save_path)
                    print(f"** New Best Model Saved to {save_path} (Dice: {best_metric:.4f}) **")

    if is_main_process(rank):
        print(f"Finetuning finished. Best validation Dice: {best_metric:.4f} at epoch {best_metric_epoch}.")
        final_save_path = os.path.join(args.output_dir, "finetuned_model_final.pth")
        torch.save(model.module.state_dict(), final_save_path)
        print(f"Final model saved to {final_save_path}")

    if world_size > 1:
        dist.barrier()


def main():
    args = parse_args()
    rank, world_size, _ = setup_distributed()
    finetune(rank, world_size, args)
    cleanup_distributed()

if __name__ == "__main__":
    main() 