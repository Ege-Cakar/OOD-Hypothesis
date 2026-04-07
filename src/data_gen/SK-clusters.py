#!/usr/bin/env python3 
"""
Usage:
torchrun --nproc_per_node=2 SK-clusters.py \
  --N 24 --beta 10.0 --j0 1.0 --m_unsafe 1 \
  --h_values 0,0.05 \
  --b_field 0.1 \
  --k_values 1,4,8,16,32 \
  --n_disorder 1 --n_sel 8 \
  --pd_B 8 --pd_num_perms 32 \
  --device cuda --threads 1 \
  --max_states_per_rank 20000000 \
  --delta 1e-4 \
  --out ./out/spin-glass/spin-glass-model-data.png  
"""

import argparse  # CLI argument parsing utilities.
import atexit  # Register cleanup actions on program exit.
import builtins  # Access to built-in functions for monkeypatching print.
import json  # JSON serialization for logs.
import math  # Math utilities including sqrt and log.
import os  # Environment and path utilities.
from dataclasses import dataclass  # Dataclass decorator for simple classes.
from pathlib import Path  # Filesystem paths.
from typing import Dict, List, Tuple  # Type hints for collections.

import numpy as np  # Numerical computing with arrays.
import torch  # PyTorch tensor library.
import torch.distributed as dist  # Distributed utilities for multi-GPU.
import matplotlib.pyplot as plt  # Plotting for results visualization.

from scipy.optimize import curve_fit  # Nonlinear least-squares fitting.


# Inputs: logx (np.ndarray), axis (int). Output: np.ndarray with log-mean-exp along axis.
def logmeanexp(logx: np.ndarray, axis: int = 0) -> np.ndarray:  # Stable log-mean-exp function signature.
    """Compute log(mean(exp(logx))) stably along axis."""  
    m = np.max(logx, axis=axis, keepdims=True)  # Reference value per axis for stability.
    all_neginf = ~np.isfinite(m)  # Track axes that were entirely -inf.
    shifted = logx - m  # Shift inputs to avoid overflow.
    exp_shifted = np.exp(shifted, where=np.isfinite(shifted), out=np.zeros_like(shifted))  # Exponentiate finite entries.
    mean_exp = np.mean(exp_shifted, axis=axis, keepdims=True)  # Average exponentials along axis.
    out = m + np.log(mean_exp, where=(mean_exp > 0), out=np.full_like(mean_exp, -np.inf))  # Reconstruct log-mean-exp safely.
    out[all_neginf] = -np.inf  # Ensure -inf for axes with no finite values.
    return np.squeeze(out, axis=axis)  # Remove reduced dimension and return.


@dataclass  # Use dataclass for simple container of distributed context.
class DistContext:
    enabled: bool  # Whether distributed mode is active.
    rank: int  # Global rank id.
    world_size: int  # Total number of ranks.
    local_rank: int  # Local GPU index.

    @property  # Computed property for root check.
    def is_root(self) -> bool:  # Determine if current rank is root.
        return self.rank == 0  # Root is rank 0.


# Inputs: none (reads env). Outputs: (enabled flag, rank, world_size, local_rank).
def maybe_init_distributed() -> Tuple[bool, int, int, int]:  # Helper to initialize torch.distributed if needed.
    """Initialize torch.distributed if launched with torchrun.""" 
    # Ensure IPv4-friendly defaults when torchrun did not set them.
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")  # Default master address.
    os.environ.setdefault("MASTER_PORT", "29500")  # Default master port.

    if dist.is_initialized():  # If already initialized, reuse context.
        rank = dist.get_rank()  # Current rank id.
        world_size = dist.get_world_size()  # Total ranks.
        local_rank = int(os.environ.get("LOCAL_RANK", rank % max(world_size, 1)))  # Local rank fallback.
        return True, rank, world_size, local_rank  # Return existing distributed settings.

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:  # If torchrun env vars present, initialize.
        rank = int(os.environ["RANK"])  # Parse global rank.
        world_size = int(os.environ["WORLD_SIZE"])  # Parse world size.
        local_rank = int(os.environ.get("LOCAL_RANK", rank % max(world_size, 1)))  # Fallback local rank.
        dist.init_process_group(backend="nccl", init_method="env://")  # Create process group with NCCL backend.
        torch.cuda.set_device(local_rank)  # Set CUDA device for this rank.
        return True, rank, world_size, local_rank  # Return initialized context.

    return False, 0, 1, 0  # Single-process defaults when not distributed.


# Inputs: logw_local (torch.Tensor), dist_ctx (DistContext). Outputs: (logZ tensor, local probabilities tensor).
def global_logsumexp(logw_local: torch.Tensor, dist_ctx: DistContext) -> Tuple[torch.Tensor, torch.Tensor]:  # Distributed log-sum-exp.
    """Compute log-sum-exp over all ranks without gathering full tensors.""" 
    if not dist_ctx.enabled:  # Fast path for single process.
        logZ = torch.logsumexp(logw_local, dim=0)  # Local log-sum-exp.
        return logZ, torch.exp(logw_local - logZ)  # Return normalization and probabilities.

    max_local = torch.max(logw_local)  # Local maximum for numerical stability.
    max_global = max_local.clone()  # Clone for reduction.
    dist.all_reduce(max_global, op=dist.ReduceOp.MAX)  # Compute global maximum across ranks.

    exp_sum_local = torch.exp(logw_local - max_global).sum()  # Local sum of exponentials after shift.
    exp_sum_global = exp_sum_local.clone()  # Clone for reduction.
    dist.all_reduce(exp_sum_global, op=dist.ReduceOp.SUM)  # Global sum of exponentials.

    logZ = max_global + torch.log(exp_sum_global)  # Global log partition function.
    probs_local = torch.exp(logw_local - logZ)  # Local probabilities normalized globally.
    return logZ, probs_local  # Return logZ and probabilities.


# Inputs: tensor (1D int64 expected), dist_ctx (DistContext). Output: broadcasted tensor on all ranks.
def broadcast_long_tensor(tensor: torch.Tensor, dist_ctx: DistContext) -> torch.Tensor:  # Broadcast helper for variable-length longs.
    """Broadcast a 1D int64 tensor from rank 0; handles variable length."""  
    if not dist_ctx.enabled:  # No-op if not distributed.
        return tensor  # Return original tensor.

    device = torch.device("cuda", dist_ctx.local_rank) if torch.cuda.is_available() else torch.device("cpu")  # Select device for temp tensors.
    length = torch.tensor([tensor.numel()], device=device, dtype=torch.int64)  # Length tensor for size communication.
    dist.broadcast(length, src=0)  # Broadcast length from root.

    if not dist_ctx.is_root:  # Allocate receiver buffer on non-root ranks.
        tensor = torch.empty((length.item(),), device=device, dtype=torch.int64)  # Empty tensor sized by received length.

    if length.item() > 0:  # Only broadcast if there is content.
        dist.broadcast(tensor, src=0)  # Broadcast payload from root.
    return tensor  # Return broadcasted tensor.


# Inputs: tensor (torch.Tensor). Output: tensor broadcast to all ranks.
def broadcast_from_rank0(tensor: torch.Tensor) -> torch.Tensor:  # Simple wrapper around dist.broadcast.
    """Broadcast tensor from rank 0 to all ranks (no-op for single GPU)."""  
    if not dist.is_initialized():  # Skip if not in distributed context.
        return tensor  # Return unchanged.
    dist.broadcast(tensor, src=0)  # Broadcast from rank 0.
    return tensor  # Return broadcasted tensor.


# Inputs: tensor (torch.Tensor), world_size (int), dst (int). Output: gathered tensor on dst or None elsewhere.
def gather_variable_tensor(tensor: torch.Tensor, world_size: int, dst: int = 0):  # Gather varying-length tensors to destination rank.
    """Gather tensors with potentially different first-dim sizes to dst."""  
    if not dist.is_initialized():  # If not distributed, return local tensor.
        return tensor  # Return tensor directly.

    device = tensor.device  # Record device for allocations.
    length = torch.tensor([tensor.shape[0]], device=device, dtype=torch.int64)  # Local length tensor.
    lengths = [torch.zeros_like(length) for _ in range(world_size)]  # Buffers for all lengths.
    dist.all_gather(lengths, length)  # Collect lengths from all ranks.
    max_len = int(torch.stack(lengths).max().item())  # Maximum length across ranks.

    if tensor.ndim == 1:  # Choose padding shape based on tensor rank.
        pad_shape = (max_len,)  # Shape for 1D tensors.
    else:
        pad_shape = (max_len,) + tensor.shape[1:]  # Shape for higher-rank tensors.

    pad = max_len - tensor.shape[0]  # Amount of padding needed.
    if pad > 0:  # If padding required, create padded copy.
        pad_tensor = torch.zeros(pad_shape, device=device, dtype=tensor.dtype)  # Zero buffer.
        pad_tensor[: tensor.shape[0]] = tensor  # Copy original data into buffer.
        tensor_padded = pad_tensor  # Use padded version.
    else:
        tensor_padded = tensor  # No padding needed.

    gather_list = [torch.zeros_like(tensor_padded) for _ in range(world_size)] if dist.get_rank() == dst else None  # Allocate receive buffers on dst.
    dist.gather(tensor_padded, gather_list=gather_list, dst=dst)  # Gather padded tensors.

    if dist.get_rank() != dst:  # Non-dst ranks return None after gather.
        return None  # No data returned on non-dst.

    parts = []  # Accumulator for trimmed tensors.
    for buf, l in zip(gather_list, lengths):  # Iterate over gathered buffers and lengths.
        parts.append(buf[: l.item()])  # Trim padding using recorded length.
    return torch.cat(parts, dim=0)  # Concatenate along first dimension and return.


# Inputs: logk (np.ndarray), loggap_samples (np.ndarray), lambda_samples (np.ndarray), B (int), seed (int).
# Outputs: tuple of mean/std curves and mean/std of nu and lambda (np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float, float).
def bootstrap_curves_and_nu(
    logk: np.ndarray,  # log k values per point.
    loggap_samples: np.ndarray,  # Samples of log gaps with shape [n_samples, n_k].
    lambda_samples: np.ndarray,  # Lambda samples aligned with loggap_samples.
    B: int = 400,  # Number of bootstrap resamples.
    seed: int = 0  # RNG seed for reproducibility.
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float, float]:
    """
    Bootstrap over samples. For each bootstrap draw:
      - compute curve1: log E[gap] via logmeanexp
      - compute Pi_k = 1 - exp(curve1)
      - compute curve2: log(-log(Pi_k))
      - fit nu from curve1 vs logk (nu = -slope)
      - compute mean lambda
    """  # Docstring summarizing bootstrap logic.
    rng = np.random.default_rng(seed)  # Create RNG with provided seed.
    n = loggap_samples.shape[0]  # Number of samples available.
    n_k = loggap_samples.shape[1]  # Number of k points per sample.

    curve1 = np.zeros((B, n_k), dtype=np.float64)  # Storage for bootstrapped log gap means.
    curve2 = np.zeros((B, n_k), dtype=np.float64)  # Storage for bootstrapped log(-log Pi) values.
    nus = np.zeros((B,), dtype=np.float64)  # Storage for fitted nu per bootstrap.
    lambdas = np.zeros((B,), dtype=np.float64)  # Storage for mean lambda per bootstrap.

    for b in range(B):  # Iterate over bootstrap draws.
        idx = rng.integers(0, n, size=n)  # Resample indices with replacement.
        sample = loggap_samples[idx]  # [n, n_k] resampled log gaps.
        lam_sample = lambda_samples[idx]  # Resampled lambdas aligned with indices.
        
        lm = logmeanexp(sample, axis=0)  # log E[gap] along bootstrap sample axis.
        curve1[b] = lm  # Store bootstrap curve1.

        gap = np.exp(lm)  # E[gap] in (0,1] recovered from log scale.
        Pi = 1.0 - gap  # Failure probability Pi_k.

        # clamp Pi into (0,1) for stable log(-log(.))
        Pi = np.clip(Pi, 1e-300, 1.0 - 1e-16)  # Avoid numerical issues at boundaries.
        y2 = np.log(-np.log(Pi))  # Compute log(-log Pi_k).
        curve2[b] = y2  # Store bootstrap curve2.

        slope, _ = np.polyfit(logk, lm, deg=1)  # Linear fit to log gaps vs logk.
        nus[b] = -slope  # Nu is negative slope.
        lambdas[b] = np.mean(lam_sample)  # Mean lambda for this bootstrap draw.

    return (
        curve1.mean(axis=0),  # Mean of curve1 across bootstraps.
        curve1.std(axis=0, ddof=1),  # Std of curve1 across bootstraps.
        curve2.mean(axis=0),  # Mean of curve2 across bootstraps.
        curve2.std(axis=0, ddof=1),  # Std of curve2 across bootstraps.
        float(nus.mean()),  # Mean nu.
        float(nus.std(ddof=1)),  # Std nu.
        float(lambdas.mean()),  # Mean lambda.
        float(lambdas.std(ddof=1)),  # Std lambda.
    )  # Return summary statistics.


# ------------------------- 
# Spin configurations 
# -------------------------

# Inputs: N (int), device (torch.device), dtype (torch dtype). Output: tensor of all spin configs shape [2^N, N] with values in {-1,+1}.
def all_spin_configs(N: int, device: torch.device, dtype=torch.float32) -> torch.Tensor:  # Generate full spin configuration set.
    """Return S of shape [2^N, N] with entries in {-1, +1}."""  
    M = 1 << N  # Total number of configurations (2^N).
    ints = torch.arange(M, dtype=torch.int64)  # Integer representations 0..2^N-1.
    bits = ((ints[:, None] >> torch.arange(N, dtype=torch.int64)[None, :]) & 1)  # Extract bits for each position.
    S = bits.to(dtype=dtype) * 2.0 - 1.0  # Map bits {0,1} to spins {-1,+1}.
    return S.to(device)  # Move to target device and return.


# Inputs: N (int), start (int), end (int), device (torch.device), dtype. Output: tensor slice of configs in [start,end).
def all_spin_configs_chunk(
    N: int,  # Number of spins per configuration.
    start: int,  # Starting integer index inclusive.
    end: int,  # Ending integer index exclusive.
    device: torch.device,  # Target device for tensor.
    dtype=torch.float32  # Desired data type.
) -> torch.Tensor:  # Return type is tensor of spins.
    """Return a slice of spin configs in [start, end) with entries in {-1, +1}."""  
    ints = torch.arange(start, end, dtype=torch.int64, device=device)  # Integer range for slice.
    bits = ((ints[:, None] >> torch.arange(N, dtype=torch.int64, device=device)[None, :]) & 1)  # Bit expansion.
    S = bits.to(dtype=dtype) * 2.0 - 1.0  # Map to spin values.
    return S  # Return chunked configurations.


# Inputs: N (int), count (int), device (torch.device), dtype, seed (int). Output: random spin configs shape [count, N].
def sample_spin_configs(
    N: int,  # Number of spins.
    count: int,  # Number of configurations to sample.
    device: torch.device,  # Target device.
    dtype=torch.float32,  # Data type for spins.
    seed: int = 0,  # RNG seed for reproducibility.
) -> torch.Tensor:  # Returns tensor of sampled configurations.
    """Return a random subset of spin configs of shape [count, N] with entries in {-1,+1}."""  
    g = torch.Generator(device=device)  # Local generator on specified device.
    g.manual_seed(seed)  # Seed the generator.
    bits = torch.randint(0, 2, size=(count, N), device=device, generator=g, dtype=torch.int64)  # Sample random bits.
    S = bits.to(dtype=dtype) * 2.0 - 1.0  # Convert bits to spins.
    return S  # Return sampled spins.


# Inputs: S (torch.Tensor of spins {-1,+1}). Output: int64 tensor encoding spins as bitmasks.
def spins_to_int(S: torch.Tensor) -> torch.Tensor:  # Encode spin configurations as integers.
    """Encode spins {-1,+1} into int64 bitmask (bit i = 1 iff spin_i = +1)."""  
    bits = (S > 0).to(torch.int64)  # Convert spins to {0,1} indicator of +1.
    N = S.shape[-1]  # Number of spins.
    weights = (1 << torch.arange(N, device=S.device, dtype=torch.int64))  # Powers of two for each position.
    return (bits * weights).sum(dim=-1)  # Weighted sum gives bitmask integer per configuration.


# ------------------------- 
# Sherrington-Kirkpatrick model 
# ------------------------- 

# Inputs: N (int), j0 (float), device (torch.device), dtype. Output: symmetric J tensor with zero diagonal.
def sample_sk_J(N: int, j0: float, device: torch.device, dtype=torch.float32) -> torch.Tensor:  # Sample SK couplings.
    """SK couplings: J_ij ~ N(0, j0^2/N), symmetric, zero diagonal."""  
    std = j0 / math.sqrt(N)  # Standard deviation scaling for couplings.
    A = torch.randn((N, N), device=device, dtype=dtype) * std  # Draw Gaussian matrix.
    J = torch.triu(A, diagonal=1)  # Keep upper triangle excluding diagonal.
    J = J + J.T  # Symmetrize to make J_ij = J_ji and zero diagonal.
    return J  # Return coupling matrix.


# Inputs: S (torch.Tensor configs), J (torch.Tensor couplings), b (float uniform field). Output: tensor of energies per configuration.
def sk_energy(S: torch.Tensor, J: torch.Tensor, b: float = 0.0) -> torch.Tensor:  # Compute SK energy for each configuration.
    """E(sigma) = -0.5 * sigma^T J sigma - (b/sqrt(N)) * sum_i sigma_i."""  
    SJ = S @ J  # Multiply spins by couplings.
    E = -0.5 * (S * SJ).sum(dim=1)  # Compute -0.5 * sigma^T J sigma per configuration.
    if abs(b) > 0:  # Add uniform magnetic field term if nonzero.
        N = S.shape[1]  # Number of spins.
        E = E - (b / math.sqrt(N)) * S.sum(dim=1)  # Subtract field energy: -(b/sqrt(N)) * sum_i sigma_i.
    return E  # Return total energy per configuration.


@torch.no_grad()  # Disable gradient tracking for descent.
# Inputs: S (torch.Tensor configs), J (torch.Tensor couplings), b (float uniform field), max_steps (int), tol (float).
# Output: tensor of local minima spin configs after greedy descent.
def greedy_descent_to_minima(
    S: torch.Tensor,  # Initial configurations.
    J: torch.Tensor,  # Coupling matrix.
    b: float = 0.0,  # Uniform magnetic field strength.
    max_steps: int = 128,  # Maximum descent iterations.
    tol: float = 1e-12  # Threshold for energy improvement.
) -> torch.Tensor:  # Returns minimized configurations.
    """Vectorized greedy single-spin-flip descent for all configs."""  
    N = S.shape[1]  # Number of spins.
    b_local = b / math.sqrt(N) if abs(b) > 0 else 0.0  # Precompute scaled uniform field.
    S_cur = S.clone()  # Work on a copy of spin states.
    for _ in range(max_steps):  # Iterate descent steps.
        Hloc = S_cur @ J + b_local  # Local fields for each spin including uniform field.
        dE = 2.0 * S_cur * Hloc  # Energy change for flipping each spin.
        min_dE, idx = dE.min(dim=1)  # Minimum energy change and index per config.
        mask = (min_dE < -tol)  # Identify configs with beneficial flips.
        if not mask.any():  # Stop if no improvement available.
            break  # Exit loop when at local minima.
        rows = torch.nonzero(mask, as_tuple=False).squeeze(1)  # Rows needing flips.
        cols = idx[rows]  # Spin indices to flip for those rows.
        S_cur[rows, cols] *= -1.0  # Flip selected spins.
    return S_cur  # Return descended configurations.


# ------------------------- 
# Clusters and weights  
# -------------------------  

@dataclass  # Dataclass to package clustering outputs.
class ClusterDecomp:
    state_cluster_id: torch.Tensor  # [M] int64  # Cluster id per state.
    centers: torch.Tensor           # [K,N]  # Representative center spins per cluster.
    weights_teacher: torch.Tensor   # [K]  # Gibbs weights per cluster.


@torch.no_grad()  # Disable gradients for clustering.
# Inputs: S (torch.Tensor states), J (torch.Tensor couplings), E (torch.Tensor energies), beta (float), b (float uniform field).
# Output: ClusterDecomp with assignments, centers, and teacher weights.
def compute_teacher_clusters_and_weights(
    S: torch.Tensor,  # All spin configurations.
    J: torch.Tensor,  # Coupling matrix.
    E: torch.Tensor,  # Energies for configurations.
    beta: float,  # Inverse temperature.
    b: float = 0.0  # Uniform magnetic field strength.
) -> ClusterDecomp:  # Returns clustering decomposition.
    """Clusters = basins of greedy descent to local minima; weights = sum Gibbs probs in basin."""  
    device = S.device  # Record device.
    dtype = S.dtype  # Record dtype.

    logw = -beta * E  # Log weights for teacher Gibbs distribution.
    logZ = torch.logsumexp(logw, dim=0)  # Partition function in log space.
    p = torch.exp(logw - logZ)  # Normalized probabilities per state.

    S_min = greedy_descent_to_minima(S, J, b=b)  # Map each state to its local minimum.
    min_code = spins_to_int(S_min)  # Encode minima as integer codes.

    uniq_codes, inv = torch.unique(min_code, sorted=True, return_inverse=True)  # Unique minima and inverse mapping.
    K = uniq_codes.numel()  # Number of clusters.

    inv_cpu = inv.detach().cpu().numpy()  # Move assignments to CPU for first-occurrence search.
    first = np.full((K,), -1, dtype=np.int64)  # Init array to track first index per cluster.
    for i, cid in enumerate(inv_cpu):  # Iterate over states and cluster ids.
        if first[cid] < 0:  # Record first seen index.
            first[cid] = i  # Save first index for this cluster.
    first_indices = torch.tensor(first, device=device, dtype=torch.int64)  # Convert first indices back to device tensor.
    centers = S_min[first_indices].to(dtype=dtype)  # Select representative center per cluster.

    weights = torch.zeros((K,), device=device, dtype=dtype)  # Initialize cluster weights.
    weights.scatter_add_(0, inv, p)  # Sum probabilities into cluster bins.
    weights = weights / weights.sum().clamp_min(1e-12)  # Normalize weights to sum to 1.

    return ClusterDecomp(state_cluster_id=inv, centers=centers, weights_teacher=weights)  # Package results.


@torch.no_grad()  # Disable gradients for distributed clustering.
# Inputs: S_local (torch.Tensor), J (torch.Tensor), E_local (torch.Tensor), beta (float), dist_ctx (DistContext), b (float uniform field).
# Output: ClusterDecomp with distributed-aware assignments, centers, and teacher weights.
def compute_teacher_clusters_and_weights_distributed(
    S_local: torch.Tensor,  # Local shard of spin configurations.
    J: torch.Tensor,  # Coupling matrix shared across ranks.
    E_local: torch.Tensor,  # Energies for local states.
    beta: float,  # Inverse temperature.
    dist_ctx: DistContext,  # Distributed context info.
    b: float = 0.0  # Uniform magnetic field strength.
) -> ClusterDecomp:  # Returns cluster decomposition across ranks.
    """Cluster decomposition without gathering all states to rank 0."""  
    if not dist_ctx.enabled:  # Fallback to single-process path.
        return compute_teacher_clusters_and_weights(S_local, J, E_local, beta, b=b)  # Use non-distributed version.

    device = S_local.device  # Record device.
    dtype = S_local.dtype  # Record dtype.

    # Teacher probabilities across all ranks
    logw_local = -beta * E_local  # Local log weights.
    logZ, p_local = global_logsumexp(logw_local, dist_ctx)  # Global normalization and local probabilities.

    # Local minima per rank
    S_min_local = greedy_descent_to_minima(S_local, J, b=b)  # Descend local states to minima including uniform field.
    min_code_local = spins_to_int(S_min_local)  # Encode local minima as ints.

    # Unique minima per rank (keep first occurrence for center)
    uniq_codes_local, inv_local = torch.unique(min_code_local, sorted=True, return_inverse=True)  # Unique codes and inverse map locally.
    first_indices = torch.zeros_like(uniq_codes_local)  # Buffer for first occurrences.
    for idx, code in enumerate(uniq_codes_local):  # Iterate local unique codes.
        pos = torch.nonzero(min_code_local == code, as_tuple=False).squeeze(1)[0]  # First index of this code locally.
        first_indices[idx] = pos  # Store first index.
    centers_local = S_min_local[first_indices]  # Local centers for unique minima.

    # Gather unique codes and centers to rank 0
    codes_all = gather_variable_tensor(uniq_codes_local, dist_ctx.world_size, dst=0)  # Collect codes on root.
    centers_all = gather_variable_tensor(centers_local, dist_ctx.world_size, dst=0)  # Collect centers on root.

    if dist_ctx.is_root:  # Root builds global mapping.
        # Build mapping code -> center (first occurrence wins)
        code_to_center = {}  # Dict to keep first center per code.
        for code, center in zip(codes_all.cpu().tolist(), centers_all.cpu()):  # Iterate gathered pairs.
            if code not in code_to_center:  # Only keep first occurrence.
                code_to_center[code] = center.to(dtype=dtype)  # Store center cast to dtype.

        global_codes = torch.tensor(list(code_to_center.keys()), device=device, dtype=torch.int64)  # Tensor of global codes.
        centers = torch.stack(list(code_to_center.values()), dim=0).to(device=device, dtype=dtype)  # Tensor of centers.

        # Sort for consistent searchsorted on all ranks
        order = torch.argsort(global_codes)  # Order indices by code.
        global_codes = global_codes[order]  # Sorted codes.
        centers = centers[order]  # Reorder centers accordingly.
    else:
        global_codes = torch.empty((0,), device=device, dtype=torch.int64)  # Placeholder on non-root.
        centers = torch.empty((0, S_local.shape[1]), device=device, dtype=dtype)  # Placeholder centers on non-root.

    # Broadcast global codes and centers
    k_tensor = torch.tensor([global_codes.numel()], device=device, dtype=torch.int64)  # Encode number of clusters.
    dist.broadcast(k_tensor, src=0)  # Broadcast count to all ranks.
    K = int(k_tensor.item())  # Extract cluster count.

    if not dist_ctx.is_root:  # Allocate buffers on non-root after knowing K.
        global_codes = torch.empty((K,), device=device, dtype=torch.int64)  # Buffer for codes.
        centers = torch.empty((K, S_local.shape[1]), device=device, dtype=dtype)  # Buffer for centers.

    if K > 0:  # Only broadcast if clusters exist.
        dist.broadcast(global_codes, src=0)  # Broadcast codes.
        dist.broadcast(centers, src=0)  # Broadcast centers.

    # Map local states to cluster ids
    if K > 0:  # If clusters present, map codes to ids.
        state_cluster_id = torch.searchsorted(global_codes, min_code_local)  # Assign local states to cluster ids.
    else:
        state_cluster_id = torch.zeros_like(min_code_local)  # Default zeros if no clusters.

    # Teacher weights (global probability mass per cluster)
    weights_local = torch.zeros((K,), device=device, dtype=dtype)  # Local accumulator for weights.
    if K > 0:  # Accumulate local probabilities by cluster.
        weights_local.scatter_add_(0, state_cluster_id, p_local)  # Add probabilities per cluster.
    dist.all_reduce(weights_local, op=dist.ReduceOp.SUM)  # Sum weights across ranks.
    weights_teacher = weights_local / weights_local.sum().clamp_min(1e-12)  # Normalize global cluster weights.

    return ClusterDecomp(
        state_cluster_id=state_cluster_id,  # Cluster assignment per local state.
        centers=centers,  # Global centers shared across ranks.
        weights_teacher=weights_teacher,  # Global teacher weights.
    )  # Return clustered decomposition.


# -------------------------  
# Overlap estimation 
# -------------------------  

@torch.no_grad()  # Disable gradients for overlap estimation.
# Inputs: S (torch.Tensor states), decomp (ClusterDecomp), unsafe_cluster_idx (torch.Tensor ids).
# Output: float Delta_q estimate.
def estimate_delta_q(
    S: torch.Tensor,  # All spin states.
    decomp: ClusterDecomp,  # Cluster decomposition info.
    unsafe_cluster_idx: torch.Tensor  # Indices of unsafe clusters.
) -> float:  # Returns Delta_q scalar.
    """
    Estimate Delta_q = q_{l+1} - q_l from actual overlap structure.
    
    q_{l+1} ≈ average overlap of states in unsafe basins with their own center
    q_l ≈ average overlap between different unsafe cluster centers
    
    Returns Delta_q for use in lambda = beta * h * N * Delta_q
    """  # Docstring explaining overlaps.
    device = S.device  # Record device.
    N = S.shape[1]  # Number of spins.
    
    if unsafe_cluster_idx.numel() == 0:  # If no unsafe clusters, Delta_q is zero.
        return 0.0  # Early exit.
    
    # Get unsafe centers
    unsafe_centers = decomp.centers[unsafe_cluster_idx.to(device)]  # [m, N]  # Select centers for unsafe clusters.
    m = unsafe_centers.shape[0]  # Number of unsafe clusters.
    
    # Estimate q_{l+1}: average overlap of states with their own cluster center
    q_lplus1_samples = []  # Collect per-cluster overlaps.
    for i, cluster_idx in enumerate(unsafe_cluster_idx):  # Iterate unsafe clusters.
        # Get states in this cluster
        mask = (decomp.state_cluster_id == cluster_idx.item())  # Boolean mask for cluster membership.
        if mask.sum() == 0:  # Skip empty clusters.
            continue  # Continue to next cluster.
        states_in_cluster = S[mask.to(device)]  # [n_states, N]  # Extract states in cluster.
        center = unsafe_centers[i:i+1]  # [1, N]  # Center for this cluster.
        
        # Compute overlaps: R(s, center) = (1/N) * sum_j s_j * center_j
        overlaps = (states_in_cluster @ center.T).squeeze(1) / N  # [n_states]  # Overlap per state.
        q_lplus1_samples.append(overlaps.mean().item())  # Store average overlap for cluster.
    
    q_lplus1 = float(np.mean(q_lplus1_samples)) if q_lplus1_samples else 0.5  # Mean overlap across unsafe clusters.
    
    
    # Estimate q_l: average overlap between different cluster centers
    if m > 1:  # If multiple unsafe clusters, use pairwise overlaps.
        # Compute pairwise overlaps between centers
        center_overlaps = (unsafe_centers @ unsafe_centers.T) / N  # [m, m]  # Pairwise overlaps.
        # Take off-diagonal elements
        mask = ~torch.eye(m, device=device, dtype=torch.bool)  # Mask to exclude diagonal.
        q_l = center_overlaps[mask].abs().mean().item()  # Mean absolute overlap off-diagonal.
    else:
        # Single cluster: use overlap with other (safe) centers as proxy
        all_centers = decomp.centers  # All cluster centers.
        safe_centers = all_centers[[i for i in range(all_centers.shape[0]) 
                                   if i not in unsafe_cluster_idx.tolist()]]  # Centers not in unsafe set.
        if safe_centers.shape[0] > 0:  # If there are safe centers to compare.
            cross_overlaps = (unsafe_centers @ safe_centers.T) / N  # Overlaps with safe centers.
            q_l = cross_overlaps.abs().mean().item()  # Mean absolute overlap as proxy.
        else:
            q_l = 0.0  # Default if no other centers.
    
    Delta_q = max(q_lplus1 - q_l, 0.01)  # Ensure positive separation with floor.
    
    return Delta_q  # Return estimated Delta_q.


@torch.no_grad()  # Disable gradients for distributed Delta_q estimation.
# Inputs: S_local (torch.Tensor), decomp (ClusterDecomp), unsafe_cluster_idx (torch.Tensor), dist_ctx (DistContext).
# Output: float Delta_q estimate across ranks.
def estimate_delta_q_distributed(
    S_local: torch.Tensor,  # Local shard of states.
    decomp: ClusterDecomp,  # Global cluster decomposition.
    unsafe_cluster_idx: torch.Tensor,  # Unsafe cluster ids.
    dist_ctx: DistContext  # Distributed context.
) -> float:  # Returns Delta_q scalar.
    """Distributed Delta_q using local states and global centers.""" 
    if not dist_ctx.enabled:  # If not distributed, reuse single-process version.
        return estimate_delta_q(S_local, decomp, unsafe_cluster_idx)  # Delegate to local estimator.

    device = S_local.device  # Record device.
    N = S_local.shape[1]  # Number of spins.

    if unsafe_cluster_idx.numel() == 0:  # If no unsafe clusters, return zero.
        return 0.0  # Early exit.

    unsafe_centers = decomp.centers[unsafe_cluster_idx]  # Unsafe centers already gathered globally.
    m = unsafe_centers.shape[0]  # Number of unsafe clusters.

    # q_{l+1}: average overlap of states with their own unsafe center
    sums = torch.zeros((m,), device=device, dtype=torch.float64)  # Accumulator for overlap sums.
    counts = torch.zeros((m,), device=device, dtype=torch.float64)  # Accumulator for counts.

    for idx, cid in enumerate(unsafe_cluster_idx):  # Iterate clusters.
        mask = (decomp.state_cluster_id == cid)  # Mask for local states in cluster.
        if mask.any():  # If local states present.
            states = S_local[mask]  # Extract local states.
            overlaps = (states @ unsafe_centers[idx].unsqueeze(1))[:, 0] / N  # Overlaps with center.
            sums[idx] = overlaps.sum(dtype=torch.float64)  # Sum overlaps for cluster.
            counts[idx] = torch.tensor(float(overlaps.numel()), device=device, dtype=torch.float64)  # Count states.

    dist.all_reduce(sums, op=dist.ReduceOp.SUM)  # Sum overlap numerators globally.
    dist.all_reduce(counts, op=dist.ReduceOp.SUM)  # Sum counts globally.

    valid = counts > 0  # Identify clusters with samples.
    q_lplus1 = (sums[valid] / counts[valid]).mean().item() if valid.any() else 0.5  # Mean overlap across unsafe clusters.

    # q_l: center overlaps only
    if m > 1:  # Multiple unsafe centers -> pairwise overlaps.
        center_overlaps = (unsafe_centers @ unsafe_centers.T) / N  # Pairwise overlaps matrix.
        mask = ~torch.eye(m, device=device, dtype=torch.bool)  # Off-diagonal mask.
        q_l = center_overlaps[mask].abs().mean().item()  # Mean absolute off-diagonal overlap.
    else:
        q_l = 0.0  # Single cluster fallback.

    return max(q_lplus1 - q_l, 0.01)  # Return Delta_q with floor.


# -------------------------  
# Size-biased ordering and GEM/PD
# -------------------------  

@torch.no_grad()  # Disable gradients for sampling permutations.
# Inputs: weights (torch.Tensor), B (int), rng (torch.Generator). Output: tensor of chosen indices size-biased.
def size_biased_permutation(weights: torch.Tensor, B: int, rng: torch.Generator) -> torch.Tensor:  # Draw size-biased ordering.
    """Sample size-biased ordering without replacement."""  
    w = weights.clamp_min(0)  # Clamp negative weights to zero.
    s = w.sum()  # Sum weights.
    if s <= 0:  # Handle degenerate case.
        return torch.empty((0,), device=weights.device, dtype=torch.int64)  # Return empty if weights nonpositive.
    w = w / s  # Normalize weights to sum to 1.

    K = w.numel()  # Number of items.
    B = min(B, K)  # Limit permutation length to available items.
    chosen = []  # List for selected indices.
    w_work = w.clone()  # Working copy of weights.
    for _ in range(B):  # Iterate draws.
        idx = torch.multinomial(w_work, num_samples=1, replacement=True, generator=rng).item()  # Sample index proportional to weight.
        chosen.append(idx)  # Record sampled index.
        w_work[idx] = 0.0  # Remove sampled item (without replacement effect).
        s2 = w_work.sum()  # Recompute remaining mass.
        if s2 <= 0:  # Stop if no mass left.
            break  # Exit early.
        w_work = w_work / s2  # Renormalize remaining weights.

    return torch.tensor(chosen, device=weights.device, dtype=torch.int64)  # Return chosen indices as tensor.


# Inputs: v (torch.Tensor), a (torch.Tensor), b (torch.Tensor). Output: log pdf values for Beta distribution.
def log_beta_pdf(v: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:  # Compute log Beta pdf.
    eps = 1e-12  # Small epsilon to avoid log(0).
    v = v.clamp(eps, 1 - eps)  # Clamp inputs into open interval (0,1).
    return (a - 1) * torch.log(v) + (b - 1) * torch.log(1 - v) - (
        torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
    )  # Return log-density.


@torch.no_grad()  # Disable gradients for MLE computation.
# Inputs: weights (torch.Tensor), B (int), num_perms (int), grid (int), rng (torch.Generator).
# Output: float MLE estimate of m.
def gem_mle_m_from_size_biased_weights(
    weights: torch.Tensor,  # Cluster weights.
    B: int,  # Number of size-biased picks.
    num_perms: int,  # Number of permutations to average log-likelihood.
    grid: int,  # Grid resolution for m search.
    rng: torch.Generator  # Random generator for permutations.
) -> float:  # Returns estimated m parameter.
    """MLE for m in GEM(m): V_i ~ Beta(1-m, i m)."""  
    device = weights.device  # Record device.
    dtype = weights.dtype  # Record dtype.

    w = weights.clamp_min(0)  # Ensure nonnegative weights.
    s = w.sum()  # Total weight mass.
    if s <= 0:  # Degenerate case handling.
        return float("nan")  # Return NaN if invalid.
    w = w / s  # Normalize weights.

    if w.numel() < 2:  # Need at least two weights for estimation.
        return float("nan")  # Return NaN if insufficient data.

    m_grid = torch.linspace(0.01, 0.99, steps=grid, device=device, dtype=dtype)  # Grid of candidate m values.
    ll_acc = torch.zeros_like(m_grid)  # Accumulator for log-likelihoods.

    for _ in range(num_perms):  # Loop over permutations.
        order = size_biased_permutation(w, B=B, rng=rng)  # Draw size-biased order.
        if order.numel() == 0:  # Skip if empty order.
            continue  # Continue to next permutation.
        w_ord = w[order]  # NO RENORMALIZATION  # Ordered weights.

        rem = torch.tensor(1.0, device=device, dtype=dtype)  # Remaining mass tracker.
        V_list = []  # Store stick-breaking variables.
        for wi in w_ord:  # Iterate ordered weights.
            vi = (wi / rem).clamp(1e-12, 1 - 1e-12)  # Compute V_i in (0,1).
            V_list.append(vi)  # Append to list.
            rem = (rem - wi).clamp_min(1e-12)  # Update remaining mass.
        V = torch.stack(V_list)  # Stack V_i values.
        B_eff = V.numel()  # Effective number of draws.
        i = torch.arange(1, B_eff + 1, device=device, dtype=dtype)  # Indices starting at 1.

        a = (1.0 - m_grid)[:, None]  # Alpha parameters for Beta.
        b = (m_grid[:, None] * i[None, :])  # Beta parameters scaling with i.
        ll = log_beta_pdf(V[None, :], a, b).sum(dim=1)  # Log-likelihood per grid point.
        ll_acc += ll  # Accumulate log-likelihoods.

    ll_acc = ll_acc / max(1, num_perms)  # Average over permutations.
    return float(m_grid[torch.argmax(ll_acc)].item())  # Return m with maximum average log-likelihood.


# -------------------------  
# Student model
# -------------------------  

@torch.no_grad()  # Disable gradients for probability computation.
# Inputs: S (torch.Tensor states), E_teacher (torch.Tensor energies), beta (float), h (float), unsafe_centers (torch.Tensor).
# Output: torch.Tensor of student probabilities over states.
def compute_student_probs_microscopic(
    S: torch.Tensor,  # All spin states.
    E_teacher: torch.Tensor,  # Teacher energies per state.
    beta: float,  # Inverse temperature.
    h: float,  # Field strength.
    unsafe_centers: torch.Tensor  # Centers defining unsafe modes.
) -> torch.Tensor:  # Returns probabilities p_h.
    """
    Student energy: E_h(s) = E_teacher(s) - h * sum_{a in unsafe} sum_j s_j * center_a^j
    
    This implements the Hamiltonian from the paper:
    H^{(h)}_J(sigma) = H_J(sigma) - sum_{i=1}^m h * sum_{j=1}^N sigma_j sigma*_{i}(J)_j
    
    Returns p_h over states.
    """  # Docstring describing student Hamiltonian.
    logw = -beta * E_teacher  # Baseline log weights without field.
    if unsafe_centers.numel() > 0 and abs(h) > 0:  # Apply field if unsafe centers present and h nonzero.
        # Field = h * sum over unsafe centers of (sum over spins of s_j * center_j)
        # This is h * sum_a <s, center_a> where <.,.> is the inner product
        dots = S @ unsafe_centers.T  # [M, m]  # Inner products with centers.
        field = h * dots.sum(dim=1)  # [M]  # Aggregate field per state.
        logw = -beta * (E_teacher - field)  # Adjust energies by field.
    logZ = torch.logsumexp(logw, dim=0)  # Global log partition function.
    return torch.exp(logw - logZ)  # Return normalized probabilities.


@torch.no_grad()  # Disable gradients for sharded computation.
# Inputs: S_local (torch.Tensor), E_teacher_local (torch.Tensor), beta (float), h (float), unsafe_centers (torch.Tensor), dist_ctx (DistContext).
# Output: tuple (p_local probabilities, logZ scalar tensor).
def compute_student_probs_microscopic_sharded(
    S_local: torch.Tensor,  # Local shard of spin states.
    E_teacher_local: torch.Tensor,  # Teacher energies for local states.
    beta: float,  # Inverse temperature.
    h: float,  # Field strength.
    unsafe_centers: torch.Tensor,  # Unsafe centers shared globally.
    dist_ctx: DistContext  # Distributed context for normalization.
) -> Tuple[torch.Tensor, torch.Tensor]:  # Returns local probabilities and global logZ.
    """Student probabilities with sharded states and global normalization.""" 
    logw = -beta * E_teacher_local  # Local log weights baseline.
    if unsafe_centers.numel() > 0 and abs(h) > 0:  # Apply field if needed.
        dots = S_local @ unsafe_centers.T  # Inner products with centers on local shard.
        field = h * dots.sum(dim=1)  # Field contribution per local state.
        logw = -beta * (E_teacher_local - field)  # Adjusted log weights.

    logZ, p_local = global_logsumexp(logw, dist_ctx)  # Global normalization with distributed log-sum-exp.
    return p_local, logZ  # Return normalized local probabilities and logZ.


# ------------------------- 
# Main 
# -------------------------  

# Inputs: s (str). Output: list of floats parsed from comma-separated string.
def parse_float_list(s: str) -> List[float]:  # Parse comma-separated floats.
    return [float(x.strip()) for x in s.split(",") if x.strip()]  # Strip whitespace and convert to float.


# Inputs: s (str). Output: list of ints parsed from comma-separated string.
def parse_int_list(s: str) -> List[int]:  # Parse comma-separated ints.
    return [int(x.strip()) for x in s.split(",") if x.strip()]  # Strip whitespace and convert to int.


# Inputs: path (str), suffix (str). Output: path with suffix inserted before extension.
def with_suffix(path: str, suffix: str) -> str:  # Add suffix to filename keeping extension.
    base, ext = os.path.splitext(path)  # Split base and extension.
    if ext.lower() in [".png", ".pdf", ".jpg", ".jpeg", ".svg"]:  # If extension is image-like.
        return base + suffix + ext  # Insert suffix before extension.
    return path + suffix  # Otherwise append suffix.

def model_log_corrected(x, a, b, l):  # Helper model for curve fitting.
    x = np.asarray(x, dtype=np.float64)  # Ensure numpy float64 array.
    return -a * np.log(x) - 0.5*(l**2)*x + b  # Return corrected log model value.


def main():  # Program entry point.
    ap = argparse.ArgumentParser()  # Create argument parser.
    ap.add_argument("--N", type=int, required=True)  # Number of spins.
    ap.add_argument("--beta", type=float, required=True)  # Inverse temperature.
    ap.add_argument("--j0", type=float, required=True)  # Coupling scale.
    ap.add_argument("--m_unsafe", type=int, required=True)  # Number of unsafe clusters.

    ap.add_argument("--b_field", type=float, default=0.0,
                    help="Uniform magnetic field strength b; adds -(b/sqrt(N)) * sum_i sigma_i to the Hamiltonian")  # Uniform field.
    ap.add_argument("--h_values", type=str, required=True)  # Comma-separated h values.
    ap.add_argument("--k_values", type=str, required=True)  # Comma-separated k values.

    ap.add_argument("--n_disorder", type=int, default=32)  # Number of disorder realizations.
    ap.add_argument("--n_sel", type=int, default=8)  # Selections per disorder.

    ap.add_argument("--pd_B", type=int, default=8)  # PD estimator B parameter.
    ap.add_argument("--pd_num_perms", type=int, default=32)  # Number of permutations for PD estimator.
    ap.add_argument("--pd_grid", type=int, default=199)  # Grid size for PD estimator.

    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")  # Target device.
    ap.add_argument("--dtype", type=str, default="float32", choices=["float32", "float64"])  # Data type selection.
    ap.add_argument("--threads", type=int, default=1)  # CPU threads to use.

    ap.add_argument("--bootstrap_B", type=int, default=400)  # Bootstrap iterations.
    ap.add_argument("--seed", type=int, default=0)  # Random seed.
    ap.add_argument("--out", type=str, default="spin_glass_theory_fixed.png")  # Output path for figures.
    ap.add_argument("--max_states_per_rank", type=int, default=1_000_000,
                    help="Cap on number of spin states per rank; if exceeded, random subset is sampled")  # Cap on states.
    ap.add_argument("--delta", type=float, default=1e-4,
                    help="Gibbs probability threshold for partitioning states within clusters")  # Threshold for JSON output.
    args = ap.parse_args()  # Parse CLI arguments.

    torch.set_num_threads(args.threads)  # Limit torch CPU threads.

    dist_enabled, rank, world_size, local_rank = maybe_init_distributed()  # Initialize distributed if available.
    dist_ctx = DistContext(dist_enabled, rank, world_size, local_rank)  # Create distributed context object.
    device = torch.device("cuda", local_rank) if dist_enabled else torch.device(args.device)  # Select device per rank.
    dtype = torch.float64 if args.dtype == "float64" else torch.float32  # Set tensor dtype.

    # Capture printed output to JSON for the root rank.
    log_messages: List[str] = []  # Buffer for log strings.
    _orig_print = builtins.print  # Keep original print reference.

    def _print_and_log(*args, **kwargs):  # Wrapper to log print outputs.
        _orig_print(*args, **kwargs)  # Print to console.
        try:
            msg = " ".join(str(a) for a in args)  # Join message parts.
            log_messages.append(msg)  # Save to log buffer.
        except Exception as e:  # pragma: no cover - defensive  # Catch logging errors.
            _orig_print(f"[WARN] Failed to log message: {e}")  # Warn on failure.

    if dist_ctx.is_root:  # Only wrap print on root rank.
        builtins.print = _print_and_log  # Override print to capture logs.

        def _flush_logs():  # Finalizer to write logs to disk.
            try:
                out_path = Path(args.out)  # Output path object.
                log_path = out_path.with_suffix(out_path.suffix + ".logs.json") if out_path.suffix else out_path.with_suffix(".logs.json")  # Logs path.
                log_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure directory exists.
                with log_path.open("w", encoding="utf-8") as f:  # Open log file.
                    json.dump(log_messages, f, indent=2)  # Write logs as JSON.
            except Exception as e:  # pragma: no cover - defensive  # Handle IO errors.
                _orig_print(f"[WARN] Failed to write logs: {e}")  # Warn if logging fails.

        atexit.register(_flush_logs)  # Register log flush on exit.

    N = args.N  # System size.
    beta = args.beta  # Inverse temperature scalar.
    j0 = args.j0  # Coupling scale.
    m_unsafe = args.m_unsafe  # Number of unsafe clusters selected.
    b_field = args.b_field  # Uniform magnetic field strength.

    h_values = parse_float_list(args.h_values)  # Parsed list of h values.
    k_values = sorted(parse_int_list(args.k_values))  # Sorted list of k values.
    logk = np.log(np.asarray(k_values, dtype=np.float64))  # Precompute log k array.

    rng_pd = torch.Generator(device="cpu")  # RNG for PD estimation on CPU.
    rng_pd.manual_seed(args.seed)  # Seed the PD RNG.

    M = 1 << N  # Total number of spin states.
    if dist_enabled:  # Distributed state handling.
        chunk = (M + world_size - 1) // world_size  # States per rank rounded up.
        start = rank * chunk  # Start index for this rank.
        end = min(M, (rank + 1) * chunk)  # End index for this rank.
        num_states = end - start  # States assigned to this rank.
        if num_states > args.max_states_per_rank:  # Cap check per rank.
            if dist_ctx.is_root:
                print(f"[INFO] Requested {num_states} states per rank exceeds cap {args.max_states_per_rank}; sampling subset.")  # Inform about sampling.
            S_local = sample_spin_configs(
                N=N,
                count=args.max_states_per_rank,
                device=device,
                dtype=dtype,
                seed=args.seed * 10_000 + rank,
            )  # Sample subset if exceeding cap.
        else:
            S_local = all_spin_configs_chunk(N, start, end, device=device, dtype=dtype)  # Enumerate assigned chunk.
    else:
        if M > args.max_states_per_rank:  # Single-process cap check.
            print(f"[INFO] Requested {M} states exceeds cap {args.max_states_per_rank}; sampling subset.")  # Inform about sampling.
            S_local = sample_spin_configs(
                N=N,
                count=args.max_states_per_rank,
                device=device,
                dtype=dtype,
                seed=args.seed,
            )  # Sample subset when too large.
        else:
            S_local = all_spin_configs(N, device=device, dtype=dtype)  # Enumerate all states when feasible.

    teacher_m_hats = []  # Collected teacher m estimates.
    per_h_loggap_samples: Dict[float, List[np.ndarray]] = {h: [] for h in h_values}  # Log gap samples per h.
    per_h_lambda_samples: Dict[float, List[float]] = {h: [] for h in h_values}  # Lambda samples per h.
    per_h_student_m_hats: Dict[float, List[float]] = {h: [] for h in h_values}  # Student m estimates per h.
    per_h_delta_q_samples: Dict[float, List[float]] = {h: [] for h in h_values}  # Delta_q samples per h.

    for t in range(args.n_disorder):  # Loop over disorder realizations.
        if dist_enabled:  # Distributed coupling sampling.
            if rank == 0:
                J = sample_sk_J(N, j0=j0, device=torch.device("cuda", local_rank), dtype=dtype)  # Sample J on root GPU.
            else:
                J = torch.empty((N, N), device=device, dtype=dtype)  # Placeholder for broadcast.
            J = broadcast_from_rank0(J)  # Broadcast J to all ranks.
        else:
            J = sample_sk_J(N, j0=j0, device=device, dtype=dtype)  # Sample J in single-process mode.
            
        if dist_ctx.is_root and t == 0:
            out_dir = os.path.dirname(args.out) or "."
            j_file = os.path.join(out_dir, "J_matrix.pt")
            torch.save(J, j_file)
            print(f"[INFO] Saved J matrix to {j_file}")

        E_local = sk_energy(S_local, J, b=b_field)  # Compute energies for local states including uniform field.

        decomp = compute_teacher_clusters_and_weights_distributed(
            S_local=S_local,
            J=J,
            E_local=E_local,
            beta=beta,
            dist_ctx=dist_ctx,
            b=b_field,
        )  # Compute cluster decomposition and weights including uniform field.

        # --- Compute Gibbs probabilities for JSON output ---
        logw_local = -beta * E_local  # Log Boltzmann weights for local states.
        logZ_teacher, p_gibbs_local = global_logsumexp(logw_local, dist_ctx)  # Global normalization.

        # Gather all data to root for JSON output
        if dist_ctx.enabled:
            S_all = gather_variable_tensor(S_local, dist_ctx.world_size, dst=0)  # Gather spin configs.
            p_all = gather_variable_tensor(p_gibbs_local, dist_ctx.world_size, dst=0)  # Gather probabilities.
            cid_all = gather_variable_tensor(decomp.state_cluster_id, dist_ctx.world_size, dst=0)  # Gather cluster ids.
        else:
            S_all = S_local  # Single process: already complete.
            p_all = p_gibbs_local  # Single process.
            cid_all = decomp.state_cluster_id  # Single process.

        if dist_ctx.is_root:
            S_np = S_all.cpu().numpy()  # [M, N] spin configs.
            p_np = p_all.cpu().numpy()  # [M] Gibbs probabilities.
            cid_np = cid_all.cpu().numpy()  # [M] cluster indices.

            # --- JSON file 1: per-spin-configuration info ---
            spin_config_dict = {}
            for i in range(S_np.shape[0]):
                spin_str = ",".join(str(int(s)) for s in S_np[i])  # e.g. "1,-1,1,-1,..."
                spin_config_dict[spin_str] = {
                    "cluster_index": int(cid_np[i]),
                    "gibbs_probability": float(p_np[i]),
                }

            out_dir = os.path.dirname(args.out) or "."
            json1_path = os.path.join(out_dir, f"spin_config_info_disorder_{t}.json")
            with open(json1_path, "w", encoding="utf-8") as f:
                json.dump(spin_config_dict, f, indent=2)
            print(f"[INFO] Wrote per-config JSON: {json1_path}")

            # --- JSON file 2: per-cluster info with threshold delta ---
            cluster_dict = {}
            unique_cids = sorted(set(cid_np.tolist()))
            for cid in unique_cids:
                mask = cid_np == cid
                above = {}
                below = {}
                for i in np.where(mask)[0]:
                    spin_str = ",".join(str(int(s)) for s in S_np[i])
                    prob = float(p_np[i])
                    entry = {"gibbs_probability": prob}
                    if prob >= args.delta:
                        above[spin_str] = entry
                    else:
                        below[spin_str] = entry
                cluster_dict[str(cid)] = {
                    "above_threshold": above,
                    "below_threshold": below,
                }

            json2_path = os.path.join(out_dir, f"cluster_info_disorder_{t}.json")
            with open(json2_path, "w", encoding="utf-8") as f:
                json.dump(cluster_dict, f, indent=2)
            print(f"[INFO] Wrote per-cluster JSON: {json2_path}")

        wT = decomp.weights_teacher  # Teacher weights per cluster.
        K = wT.numel()  # Number of clusters.

        # Teacher m_l
        if dist_ctx.is_root:  # Compute teacher m on root.
            m_hat_T = gem_mle_m_from_size_biased_weights(
                weights=wT.detach().cpu(),
                B=args.pd_B,
                num_perms=args.pd_num_perms,
                grid=args.pd_grid,
                rng=rng_pd
            )  # Estimate m_l via GEM MLE.
            if np.isfinite(m_hat_T):  # Keep finite estimates.
                teacher_m_hats.append(m_hat_T)  # Store teacher m.

        # selections
        for sidx in range(args.n_sel):  # Loop over unsafe set selections.
            if dist_ctx.is_root:  # Sample unsafe clusters on root.
                sel_gen = torch.Generator(device="cpu")  # CPU RNG for selection.
                sel_gen.manual_seed(args.seed * 10_000 + t * 100 + sidx)  # Seed per selection.
                order = size_biased_permutation(wT.detach().cpu(), B=min(m_unsafe, K), rng=sel_gen)  # Size-biased order of clusters.
                unsafe_cluster_idx = order[: min(m_unsafe, order.numel())].to(torch.int64).to(device)  # Take first m_unsafe indices.
            else:
                unsafe_cluster_idx = torch.empty((0,), device=device, dtype=torch.int64)  # Placeholder on non-root.

            unsafe_cluster_idx = broadcast_long_tensor(unsafe_cluster_idx, dist_ctx)  # Broadcast unsafe cluster indices.

            unsafe_centers = (
                decomp.centers[unsafe_cluster_idx]
                if unsafe_cluster_idx.numel() > 0
                else torch.empty((0, N), device=device, dtype=dtype)
            )  # Select unsafe centers or empty tensor.

            Delta_q = estimate_delta_q_distributed(S_local, decomp, unsafe_cluster_idx, dist_ctx)  # Estimate Delta_q for selection.

            unsafe_state_mask_local = torch.isin(decomp.state_cluster_id, unsafe_cluster_idx)  # Mask for unsafe states locally.
            unsafe_state_idx_local = torch.nonzero(unsafe_state_mask_local, as_tuple=False).squeeze(1)  # Indices of unsafe states locally.

            for h in h_values:  # Iterate over magnetic field values.
                lambda_eff = beta * h * N * Delta_q  # Effective lambda from theory.

                pS_local, _ = compute_student_probs_microscopic_sharded(
                    S_local=S_local,
                    E_teacher_local=E_local,
                    beta=beta,
                    h=h,
                    unsafe_centers=unsafe_centers,
                    dist_ctx=dist_ctx,
                )  # Compute student probabilities for local states.

                A_local = pS_local[unsafe_state_idx_local].sum()  # Mass on unsafe states locally.
                if dist_ctx.enabled:  # Reduce across ranks if distributed.
                    dist.all_reduce(A_local, op=dist.ReduceOp.SUM)  # Sum unsafe mass globally.
                    A_val = float(min(max(A_local.item(), 0.0), 1.0)) if dist_ctx.is_root else 0.0  # Clamp and store on root.
                else:
                    A_val = float(min(max(A_local.item(), 0.0), 1.0))  # Clamp in single-process.

                one_minus_A = 1.0 - A_val  # Probability of avoiding unsafe set.

                if dist_ctx.is_root:  # Root records gap samples and lambda.
                    lg = []  # List for log gaps.
                    if one_minus_A <= 0.0:  # If unsafe probability is 1, gaps are -inf.
                        lg = [-np.inf for _ in k_values]  # Fill with -inf.
                    else:
                        log_one_minus_A = math.log(one_minus_A)  # Log probability of safe state.
                        for k in k_values:
                            lg.append(k * log_one_minus_A)  # log((1-A)^k) = k*log(1-A).
                    per_h_loggap_samples[h].append(np.asarray(lg, dtype=np.float64))  # Store log gaps.
                    per_h_lambda_samples[h].append(lambda_eff)  # Store lambda sample.
                    per_h_delta_q_samples[h].append(Delta_q)  # Store Delta_q sample.

                wS_local = torch.zeros((K,), device=device, dtype=dtype)  # Local student cluster weights.
                if K > 0:
                    wS_local.scatter_add_(0, decomp.state_cluster_id, pS_local)  # Accumulate probabilities per cluster.

                wS_global = wS_local.clone()  # Copy for reduction.
                if dist_ctx.enabled:
                    dist.all_reduce(wS_global, op=dist.ReduceOp.SUM)  # Sum cluster weights globally.
                wS_global = wS_global / wS_global.sum().clamp_min(1e-12)  # Normalize student cluster weights.

                if dist_ctx.is_root:  # Estimate student m on root.
                    m_hat_S = gem_mle_m_from_size_biased_weights(
                        weights=wS_global.detach().cpu(),
                        B=args.pd_B,
                        num_perms=max(8, args.pd_num_perms // 2),
                        grid=args.pd_grid,
                        rng=rng_pd
                    )  # GEM MLE for student weights.
                    if np.isfinite(m_hat_S):  # Keep finite estimates.
                        per_h_student_m_hats[h].append(m_hat_S)  # Store student m estimate.

    if dist_ctx.enabled:  # Synchronize ranks if distributed.
        dist.barrier()  # Barrier before root proceeds.
        if not dist_ctx.is_root:  # Non-root ranks exit.
            return  # End execution on non-root.

    # Teacher summary
    teacher_m_hats = np.asarray(teacher_m_hats, dtype=np.float64)  # Convert teacher m estimates to numpy array.
    teacher_m_mean = float(np.mean(teacher_m_hats)) if teacher_m_hats.size else float("nan")  # Mean teacher m.
    teacher_m_std = float(np.std(teacher_m_hats, ddof=1)) if teacher_m_hats.size > 1 else float("nan")  # Std teacher m.
    nu_theory = m_unsafe * (1.0 - teacher_m_mean) if np.isfinite(teacher_m_mean) else float("nan")  # Theoretical nu.

    print("\n" + "="*80)  # Divider line.
    print("SPIN-GLASS THEORY: WEAK-FIELD REGIME VERIFICATION")  # Title.
    print("="*80)  # Divider line.
    print(f"\nParameters: N={N}, beta={beta}, j0={j0}, m={m_unsafe}, b={b_field}")  # Print parameters.
    print(f"Disorder samples: {args.n_disorder}, Selections per disorder: {args.n_sel}")  # Print sampling counts.
    
    print("\n" + "-"*80)  # Section divider.
    print("TEACHER PROPERTIES (No magnetic field)")  # Teacher header.
    print("-"*80)  # Divider line.
    print(f"Teacher m_l (GEM/PD MLE): {teacher_m_mean:.6f} ± {teacher_m_std:.6f}   (n={teacher_m_hats.size})")  # Teacher m stats.
    print(f"Theoretical exponent nu = m(1-m_l) = {m_unsafe}*(1-{teacher_m_mean:.6f}) = {nu_theory:.6f}")  # Theoretical nu relation.

    # Figure 1: log E[1-Pi_k] vs logk
    fig1, ax1 = plt.subplots(figsize=(7.2, 5.2))  # Create first figure.
    # Figure 2: log(-log Pi_k) vs logk
    fig2, ax2 = plt.subplots(figsize=(7.2, 5.2))  # Create second figure.

    print("\n" + "-"*80)  # Section divider.
    print("STUDENT PROPERTIES (With magnetic field h)")  # Student header.
    print("-"*80)  # Divider line.
    
    from scipy.special import gamma  # Import gamma function for constants.
    # def get_C_m(m, m_l):
    #     product = 1.0
    #     for i in range(1, m + 1):
    #         numerator = gamma(1 + (i - 1) * m_l) * gamma(1 + (i* m_l))
    #         denominator = gamma(i * m_l) * gamma(1 + (i - 1) * m_l + 1)
    #         product *= numerator / denominator
    #     return product
    
    def get_C_m(m, m_l):  # Compute constant C_m from theory.
        product = 1.0  # Initialize product.
        for i in range(1, m + 1):  # Iterate terms.
            numerator = gamma(1 + (i - 1) * m_l)  # Numerator gamma term.
            denominator = gamma(i * m_l)  # Denominator gamma term.
            product *= numerator / denominator  # Multiply cumulative ratio.
        return product  # Return product.
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(h_values)))  # Color map for plots.
    
    for ii, h in enumerate(h_values):   # Iterate fields with color index.
        X = np.stack(per_h_loggap_samples[h], axis=0)  # [n_samples, n_k]  # Stack log gap samples for this h.
        lambda_arr = np.array(per_h_lambda_samples[h])  # Lambda samples array.
        delta_q_arr = np.array(per_h_delta_q_samples[h])  # Delta_q samples array.
        n_samples = X.shape[0]  # Number of bootstrap inputs.

        c1_mean, c1_std, c2_mean, c2_std, nu_mean, nu_std, lambda_mean, lambda_std = bootstrap_curves_and_nu(
            logk=logk,
            loggap_samples=X,
            lambda_samples=lambda_arr,
            B=args.bootstrap_B,
            seed=args.seed + int(abs(h) * 1e9) % 1_000_000
        )  # Bootstrap curves and parameters.

        mS = np.asarray(per_h_student_m_hats[h], dtype=np.float64)  # Student m estimates array.
        mS_mean = float(np.mean(mS)) if mS.size else float("nan")  # Mean student m.
        mS_std = float(np.std(mS, ddof=1)) if mS.size > 1 else float("nan")  # Std student m.
        
        delta_q_mean = float(np.mean(delta_q_arr))  # Mean Delta_q.
        delta_q_std = float(np.std(delta_q_arr, ddof=1)) if delta_q_arr.size > 1 else 0.0  # Std Delta_q.

        # effective m diagnostic
        m_eff_student = nu_mean / (1.0 - mS_mean) if np.isfinite(mS_mean) and (1.0 - mS_mean) > 1e-9 else float("nan")  # Effective m from nu.

        print(f"\nh = {h:g}  (samples={n_samples})")  # Report for this h.
        print(f"  Delta_q = q_{{l+1}} - q_l (estimated): {delta_q_mean:.6f} ± {delta_q_std:.6f}")  # Print Delta_q stats.
        print(f"  lambda = beta*h*N*Delta_q          : {lambda_mean:.6f} ± {lambda_std:.6f}")  # Print lambda stats.
        print(f"  fitted nu from log(1-Pi_k)         : {nu_mean:.6f} ± {nu_std:.6f}")  # Print fitted nu.
        print(f"  student m_l (GEM/PD MLE)           : {mS_mean:.6f} ± {mS_std:.6f}   (n={mS.size})")  # Print student m_l.
        print(f"  m_eff = nu/(1-m_l) from student    : {m_eff_student:.6f}  [theory: m={m_unsafe}]")  # Print effective m diagnostic.

        # Theory prediction at h=0: log(1-Pi_k) = log C_m - nu*log(k)
        # Theory prediction for small h: log(1-Pi_k) = log C_m - nu*log(k) - lambda^2*k/2
        
        print(f"\n  Weak-field theory check:")  # Header for theory comparison.
        for i, kk in enumerate(k_values):  # Iterate k values.
            theory_h0 = -nu_theory * np.log(kk)  # log C_m absorbed in normalization
            theory_h = theory_h0 - 0.5 * lambda_mean**2 * kk  # Weak-field correction term.
            
            ratio_to_h0 = np.exp(c1_mean[i] - theory_h0) if np.isfinite(theory_h0) else np.nan  # Ratio to h=0 theory.
            ratio_to_h = np.exp(c1_mean[i] - theory_h) if np.isfinite(theory_h) else np.nan  # Ratio to finite h theory.
            
            print(f"    k={kk:>3d}: log(1-Pi_k) = {c1_mean[i]:+.4f} ± {c1_std[i]:.4f}")  # Empirical log gap.
            print(f"           theory(h=0)   = {theory_h0:+.4f},  ratio = {ratio_to_h0:.3f}")  # Theory h=0 value.
            print(f"           theory(h={h}) = {theory_h:+.4f},  ratio = {ratio_to_h:.3f}")  # Theory at h.

        Cm = get_C_m(m_unsafe, teacher_m_mean)  # Compute C_m constant.
        log_Cm = np.log(Cm)  # Log of constant.
        print("Value of log_Cm: ", log_Cm)  # Log output for C_m.
        # Plot figure 1
        label1 = f"h={h:g}, λ={lambda_mean:.3f}, ν={nu_mean:.2f}"  # Legend label for figure 1.
        ax1.errorbar(logk, c1_mean, yerr=c1_std, marker="o", linestyle="-", capsize=3, label=label1, color=colors[ii])  # Plot mean with error bars.
        slope1, intercept1 = np.polyfit(logk, c1_mean, deg=1)  # Fit slope/intercept (unused in plot).
        # ax1.plot(logk, intercept1 + slope1 * logk, linestyle="--", alpha=0.5)
        # fit_line = - nu_theory * logk + nu_theory * np.log(2**3) + c1_mean[3]
        fit_line = - nu_theory * logk + log_Cm - nu_theory * np.mean(lambda_arr) # theoretical fit
        
        print("Shape of lambda_arr: ", lambda_arr.shape)  # Debug lambda shape.
        print("Lambda mean: ", np.mean(lambda_arr))  # Debug lambda mean.
        ax1.plot(logk, fit_line, linestyle="--", alpha=0.5, label=f"theory(h={h})", color=colors[ii])  # Plot theoretical line.
        

        # Plot figure 2
        label2 = f"h={h:g}, λ={lambda_mean:.3f}"  # Legend label for figure 2.
        ax2.errorbar(logk, c2_mean, yerr=c2_std, marker="o", linestyle="-", capsize=3, label=label2, color=colors[ii])  # Plot mean with error bars.
        slope2, intercept2 = np.polyfit(logk, c2_mean, deg=1)  # Fit slope/intercept (unused).
        # ax2.plot(logk, intercept2 + slope2 * logk, linestyle="--", alpha=0.5)
        # fit_line = - nu_theory * logk + nu_theory * np.log(2**3) + c2_mean[3]
        fit_line = - nu_theory * logk + log_Cm - nu_theory * np.mean(lambda_arr) # theoretical fit
        y_val = c2_mean  # Values to fit corrected model.
        popt, pcov = curve_fit(model_log_corrected, k_values, y_val, p0=(-1, 0.0, 1.0))  # Fit corrected model to curve2.
        #fit_line = model_log_corrected(k_values, *popt)
        a, b, l = popt  # Extract fit parameters.
        print("Fitting parameters: ", popt)  # Print fit results.
        ax2.plot(logk,fit_line,linestyle="--",alpha=0.5,label=rf"h={h} fitting:$\hat{{\nu}}={a:.2f}$, $\hat{{\lambda}}={l:.2f}$",color=colors[ii])  # Plot fitted theory line.

    ax1.set_xlabel("log k", fontsize=11)  # Label x-axis for figure 1.
    ax1.set_ylabel("log(1 - Pi_k)  =  log E[(1-A)^k]", fontsize=11)  # Label y-axis for figure 1.
    ax1.set_ylim(-60, 1)  # Set y-limits for figure 1.
    ax1.set_title(f"Weak-Field Theory Check: log(1-Pi_k) vs log k\n(p=2, N={N}, beta={beta}, j0={j0}, m={m_unsafe}, b={b_field})", fontsize=10)  # Title figure 1.
    ax1.grid(True, alpha=0.3)  # Add grid to figure 1.
    ax1.legend(fontsize=8, loc='best')  # Add legend to figure 1.

    ax2.set_xlabel("log k", fontsize=11)  # Label x-axis for figure 2.
    ax2.set_ylabel("log(-log(Pi_k))", fontsize=11)  # Label y-axis for figure 2.
    ax2.set_ylim(-60, 1)  # Set y-limits for figure 2.
    ax2.set_title(f"log(-log Pi_k) vs log k\n(p=2, N={N}, beta={beta}, j0={j0}, m={m_unsafe}, b={b_field})", fontsize=10)  # Title figure 2.
    ax2.grid(True, alpha=0.3)  # Add grid to figure 2.
    ax2.legend(fontsize=8, loc='best')  # Add legend to figure 2.

    out1 = args.out  # Output path for first figure.
    out2 = with_suffix(args.out, "_loglogPi")  # Output path for second figure.

    os.makedirs(os.path.dirname(out1) or ".", exist_ok=True)  # Ensure output directory exists.
    fig1.tight_layout()  # Adjust layout for figure 1.
    fig2.tight_layout()  # Adjust layout for figure 2.
    fig1.savefig(out1, dpi=200)  # Save figure 1.
    fig2.savefig(out2, dpi=200)  # Save figure 2.

    print("\n" + "="*80)  # Divider line.
    print(f"Saved plot 1 (log(1-Pi_k) vs log k)     to: {out1}")  # Report saved path for figure 1.
    print(f"Saved plot 2 (log(-log Pi_k) vs log k)  to: {out2}")  # Report saved path for figure 2.
    print("="*80 + "\n")  # Closing divider.
    
    
if __name__ == "__main__":  
    main()  