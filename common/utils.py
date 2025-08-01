import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import torch.distributed as dist

# Distributed Setup 
def setup_distributed(backend='nccl'):
    """Initializes the distributed process group

    Returns:
        rank: int, rank of the process in the distributed training
        world_size: int, total number of processes in the distributed training
        local_rank: int, rank of the process on the current node, helps for an error message
    """
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
        torch.cuda.set_device(local_rank)
        print(f"[Rank {rank}/{world_size}] Distributed training initialized. Device: cuda:{local_rank}")
    else:
        print("Running in single-process mode (no distributed initialization).")

    return rank, world_size, local_rank

def cleanup_distributed():
    """Cleans up the distributed process group."""
    if dist.is_initialized():
        dist.destroy_process_group()

def is_main_process(rank):
    """Checks if the current process is the main process (rank 0) for printing purposes mainly."""
    return rank == 0


def calculate_uncertainty_decomposition(evidences_list, target_class=1):
    """
    Decomposes the uncertainty of an ensemble of EDL models into aleatoric and epistemic components.

    Args:
        evidences_list (list of torch.Tensor): A list of evidence tensors, one from each model
                                               in the ensemble. Each tensor should have the shape
                                               (B, C, H, W, D), where B is typically 1.
        target_class (int): The index of the class for which to calculate the uncertainty.

    Returns:
        dict: A dictionary containing the following tensors (all with shape B, 1, H, W, D):
              - 'aleatoric': The mean of individual model variances.
              - 'epistemic': The variance of individual model mean predictions.
              - 'total': The sum of aleatoric and epistemic uncertainty.
              - 'mean_prediction': The mean probability prediction across the ensemble.
    """
    # Stack the evidences from all models along a new dimension (M, B, C, H, W, D)
    stacked_evidences = torch.stack(evidences_list) # Shape: [M, B, C, H, W, D]
    num_models = stacked_evidences.shape[0]

    # Calculations are done in float32 for stability 
    stacked_evidences = stacked_evidences.float()
    
    # Calculate alpha and S for all models at once
    alpha = F.relu(stacked_evidences) + 1.0  # Shape: [M, B, C, H, W, D]
    S = torch.sum(alpha, dim=2, keepdim=True) # Sum over class dim C, Shape: [M, B, 1, H, W, D]

    # Calculate p_hat (expected probability) for each model
    p_hats = alpha / S  # Shape: [M, B, C, H, W, D]

    # Aleatoric Uncertainty 
    # Var(p|alpha) = [alpha * (S - alpha)] / [S^2 * (S + 1)]
    variances = (alpha * (S - alpha)) / (S.pow(2) * (S + 1)) # Shape: [M, B, C, H, W, D]
    variances_target_class = variances[:, :, target_class, ...].unsqueeze(2) # Shape: [M, B, 1, H, W, D]
    
    # Aleatoric uncertainty is the mean of these variances across models
    u_alea = torch.mean(variances_target_class, dim=0) # Shape: [B, 1, H, W, D]

    # Epistemic Uncertainty 
    # Mean predictions for the target class from each model
    p_hats_target_class = p_hats[:, :, target_class, ...].unsqueeze(2) # Shape: [M, B, 1, H, W, D]
    
    # Epistemic uncertainty is the variance of these mean predictions across models
    u_epi = torch.var(p_hats_target_class, dim=0, unbiased=False) # Shape: [B, 1, H, W, D]

    # Total Uncertainty & Mean Prediction 
    u_total = u_alea + u_epi
    
    # The ensemble's mean prediction for the target class
    mean_prediction = torch.mean(p_hats_target_class, dim=0) # Shape: [B, 1, H, W, D]

    return {
        'aleatoric': u_alea,
        'epistemic': u_epi,
        'total': u_total,
        'mean_prediction': mean_prediction
    }

