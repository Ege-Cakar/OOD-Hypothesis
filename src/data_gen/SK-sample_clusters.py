#!/usr/bin/env python3
"""
Sample spin configurations from top-m clusters of a sorted cluster JSON.
Supports multi-GPU distributed sampling via torchrun with DistributedSampler.

All sampling is done on GPU with torch.multinomial (no Python-loop per sample).

Usage (single GPU):
  python SK-sample_clusters.py \
    --input out/spin-glass/sorted_clusters.json \
    --prob 0.5,0.3,0.2 \
    --method gibbs \
    --num_samples 16 \
    --batch_size 4 \
    --seed 42

Usage (multi-GPU):
  torchrun --nproc_per_node=2 SK-sample_clusters.py \
    --input out/spin-glass/sorted_clusters.json \
    --prob 0.5,0.3,0.2 \
    --method gibbs \
    --num_samples 100000 \
    --batch_size 256 \
    --seed 42
"""

import argparse
import json
import os
from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler


@dataclass
class DistContext:
    enabled: bool
    rank: int
    world_size: int
    local_rank: int

    @property
    def is_root(self) -> bool:
        return self.rank == 0


def maybe_init_distributed() -> Tuple[bool, int, int, int]:
    """Initialize torch.distributed if launched with torchrun."""
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")

    if dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank % max(world_size, 1)))
        return True, rank, world_size, local_rank

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank % max(world_size, 1)))
        dist.init_process_group(backend="nccl", init_method="env://")
        torch.cuda.set_device(local_rank)
        return True, rank, world_size, local_rank

    return False, 0, 1, 0


def gather_variable_tensor(tensor: torch.Tensor, world_size: int, dst: int = 0):
    """Gather tensors with potentially different first-dim sizes to dst."""
    if not dist.is_initialized():
        return tensor

    device = tensor.device
    length = torch.tensor([tensor.shape[0]], device=device, dtype=torch.int64)
    lengths = [torch.zeros_like(length) for _ in range(world_size)]
    dist.all_gather(lengths, length)
    max_len = int(torch.stack(lengths).max().item())

    if tensor.ndim == 1:
        pad_shape = (max_len,)
    else:
        pad_shape = (max_len,) + tensor.shape[1:]

    pad = max_len - tensor.shape[0]
    if pad > 0:
        pad_tensor = torch.zeros(pad_shape, device=device, dtype=tensor.dtype)
        pad_tensor[: tensor.shape[0]] = tensor
        tensor_padded = pad_tensor
    else:
        tensor_padded = tensor

    gather_list = [torch.zeros_like(tensor_padded) for _ in range(world_size)] if dist.get_rank() == dst else None
    dist.gather(tensor_padded, gather_list=gather_list, dst=dst)

    if dist.get_rank() != dst:
        return None

    parts = []
    for buf, l in zip(gather_list, lengths):
        parts.append(buf[: l.item()])
    return torch.cat(parts, dim=0)


def parse_sorted_json(path: str, m: int, device: torch.device):
    """Parse first m clusters from sorted JSON into GPU tensors.

    Returns:
        cluster_spins: list of m tensors, each [n_i, N] on device
        cluster_weights: list of m tensors, each [n_i] on device (renormalized Gibbs)
        N: number of spins
    """
    with open(path, "r", encoding="utf-8") as f:
        sorted_data = json.load(f)

    cluster_spins = []
    cluster_weights = []
    N = None

    for i in range(m):
        key = str(i)
        if key not in sorted_data:
            raise ValueError(f"Cluster {i} not found in JSON (only {len(sorted_data)} clusters)")
        above = sorted_data[key]["above_threshold"]
        if len(above) == 0:
            raise ValueError(f"Cluster {i} has no above_threshold spin configurations")

        spins_list = []
        probs_list = []
        for spin_str, entry in above.items():
            spins_list.append([int(s) for s in spin_str.split(",")])
            probs_list.append(entry["gibbs_probability"])

        spins_t = torch.tensor(spins_list, dtype=torch.float32, device=device)
        w = torch.tensor(probs_list, dtype=torch.float64, device=device)
        w = w / w.sum()  # renormalize

        cluster_spins.append(spins_t)
        cluster_weights.append(w)
        if N is None:
            N = spins_t.shape[1]

    return cluster_spins, cluster_weights, N


class ClusterSpinDataset(Dataset):
    """
    Pre-generates all samples on GPU in __init__ for fast batched access.

    Sampling:
      1. Pick cluster from first m clusters with probability `prob`.
      2. Pick spin config from that cluster's above_threshold spins,
         uniform or renormalized Gibbs depending on `method`.
    """

    def __init__(
        self,
        sorted_json_path: str,
        prob: List[float],
        method: str,
        num_samples: int,
        device: torch.device,
        seed: int = 0,
    ):
        m = len(prob)
        prob_t = torch.tensor(prob, dtype=torch.float64, device=device)
        assert torch.abs(prob_t.sum() - 1.0) < 1e-6, f"prob must sum to 1, got {prob_t.sum().item()}"

        cluster_spins, cluster_weights, N = parse_sorted_json(sorted_json_path, m, device)

        # Pre-generate all samples on GPU
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)

        # Step 1: sample cluster indices for all samples at once
        cluster_choices = torch.multinomial(
            prob_t.float(), num_samples, replacement=True, generator=gen
        )  # [num_samples] int64

        # Step 2: for each cluster, batch-sample spin indices
        self.samples = torch.empty((num_samples, N), dtype=torch.float32, device=device)

        for c in range(m):
            mask = cluster_choices == c
            count = mask.sum().item()
            if count == 0:
                continue

            n_configs = cluster_spins[c].shape[0]
            if method == "uniform":
                spin_idx = torch.randint(
                    0, n_configs, (count,), device=device, generator=gen
                )
            else:  # gibbs
                spin_idx = torch.multinomial(
                    cluster_weights[c].float(), count, replacement=True, generator=gen
                )

            self.samples[mask] = cluster_spins[c][spin_idx]

    def __len__(self) -> int:
        return self.samples.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.samples[idx]


def parse_float_list(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, required=True, help="Path to sorted cluster JSON")
    ap.add_argument("--prob", type=str, required=True,
                    help="Comma-separated cluster selection probabilities (must sum to 1, length = m)")
    ap.add_argument("--method", type=str, required=True, choices=["uniform", "gibbs"],
                    help="Sampling method within a cluster's above_threshold spins")
    ap.add_argument("--num_samples", type=int, default=1000, help="Total samples in dataset")
    ap.add_argument("--batch_size", type=int, default=4, help="DataLoader batch size")
    ap.add_argument("--num_workers", type=int, default=0, help="DataLoader workers")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    dist_enabled, rank, world_size, local_rank = maybe_init_distributed()
    dist_ctx = DistContext(dist_enabled, rank, world_size, local_rank)
    device = torch.device("cuda", local_rank) if dist_enabled else torch.device(args.device)

    prob = parse_float_list(args.prob)

    # Each rank generates its own shard with a rank-offset seed for independent samples
    dataset = ClusterSpinDataset(
        sorted_json_path=args.input,
        prob=prob,
        method=args.method,
        num_samples=args.num_samples,
        device=device,
        seed=args.seed + rank,
    )

    if dist_ctx.enabled:
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False)
        dataloader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler,
                                num_workers=args.num_workers, pin_memory=False)
    else:
        dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers, pin_memory=False)

    # Print a sample from root
    batch = next(iter(dataloader))
    if dist_ctx.is_root:
        print(f"Dataset: {len(dataset)} samples/rank, {world_size} rank(s), "
              f"top {len(prob)} clusters, method={args.method}")
        print(f"Batch shape: {batch.shape}  device: {batch.device}")
        print(f"Sample batch:\n{batch}")

    # Demonstrate gathering all samples to root
    if dist_ctx.enabled:
        all_samples = gather_variable_tensor(dataset.samples, world_size, dst=0)
        if dist_ctx.is_root:
            print(f"\nGathered total samples on root: {all_samples.shape}")
        dist.barrier()
    else:
        print(f"Total samples: {dataset.samples.shape}")


if __name__ == "__main__":
    main()
