#!/usr/bin/env python3
"""
Sort clusters from a cluster_info_disorder JSON file by total Gibbs probability.
Supports multi-GPU distributed computation via torchrun.

Usage (single GPU):
  python SK-sort_clusters.py \
    --input out/spin-glass/cluster_info_disorder_0.json \
    --flag above_threshold \
    --output out/spin-glass/sorted_clusters.json

Usage (multi-GPU):
  torchrun --nproc_per_node=2 SK-sort_clusters.py \
    --input out/spin-glass/cluster_info_disorder_0.json \
    --flag both \
    --output out/spin-glass/sorted_clusters.json
"""

import argparse
import json
import os
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.distributed as dist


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


def sum_gibbs_for_cluster(cluster_val: dict, flag: str) -> float:
    """Sum Gibbs probabilities for a cluster according to the flag."""
    total = 0.0
    if flag in ("above_threshold", "both"):
        for entry in cluster_val["above_threshold"].values():
            total += entry["gibbs_probability"]
    if flag in ("below_threshold", "both"):
        for entry in cluster_val["below_threshold"].values():
            total += entry["gibbs_probability"]
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, required=True, help="Path to cluster_info_disorder_*.json")
    ap.add_argument("--flag", type=str, required=True, choices=["above_threshold", "below_threshold", "both"],
                    help="Which spin configurations to sum for sorting")
    ap.add_argument("--output", type=str, required=True, help="Output JSON path")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    dist_enabled, rank, world_size, local_rank = maybe_init_distributed()
    dist_ctx = DistContext(dist_enabled, rank, world_size, local_rank)
    device = torch.device("cuda", local_rank) if dist_enabled else torch.device(args.device)

    # All ranks load the JSON (each rank needs access to cluster data for assembly)
    with open(args.input, "r", encoding="utf-8") as f:
        cluster_data = json.load(f)

    cluster_ids = sorted(cluster_data.keys(), key=int)  # Sorted original cluster ids.
    n_clusters = len(cluster_ids)

    # Partition clusters across ranks
    chunk = (n_clusters + world_size - 1) // world_size
    start = rank * chunk
    end = min(n_clusters, (rank + 1) * chunk)
    local_cids = cluster_ids[start:end]

    # Each rank computes Gibbs totals for its assigned clusters
    local_totals = torch.zeros(len(local_cids), device=device, dtype=torch.float64)
    for i, cid in enumerate(local_cids):
        local_totals[i] = sum_gibbs_for_cluster(cluster_data[cid], args.flag)

    if dist_ctx.enabled:
        # Gather all totals to rank 0 using padded gather
        length = torch.tensor([local_totals.shape[0]], device=device, dtype=torch.int64)
        lengths = [torch.zeros_like(length) for _ in range(world_size)]
        dist.all_gather(lengths, length)
        max_len = int(torch.stack(lengths).max().item())

        padded = torch.zeros(max_len, device=device, dtype=torch.float64)
        padded[:local_totals.shape[0]] = local_totals

        gather_list = [torch.zeros_like(padded) for _ in range(world_size)] if dist_ctx.is_root else None
        dist.gather(padded, gather_list=gather_list, dst=0)

        if dist_ctx.is_root:
            all_totals = []
            for buf, l in zip(gather_list, lengths):
                all_totals.append(buf[:l.item()])
            all_totals = torch.cat(all_totals, dim=0)  # [n_clusters]
        else:
            all_totals = None
    else:
        all_totals = local_totals  # Single process: already complete.

    if dist_ctx.is_root:
        # Sort clusters by total Gibbs probability descending
        sorted_indices = torch.argsort(all_totals, descending=True).cpu().tolist()

        sorted_output = {}
        for new_idx, old_pos in enumerate(sorted_indices):
            old_cid = cluster_ids[old_pos]
            entry = dict(cluster_data[old_cid])
            entry["old_cluster_index"] = int(old_cid)
            sorted_output[str(new_idx)] = entry

        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(sorted_output, f, indent=2)

        print(f"Sorted {len(sorted_output)} clusters by '{args.flag}' Gibbs probability -> {args.output}")

    if dist_ctx.enabled:
        dist.barrier()


if __name__ == "__main__":
    main()
