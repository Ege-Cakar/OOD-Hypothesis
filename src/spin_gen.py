import argparse
import json
import math
import os
import random
import torch
from tokenizer import Tokenizer
from tqdm import tqdm

def sample_sk_J(N: int, j0: float, device: torch.device) -> torch.Tensor:
    """SK couplings: J_ij ~ N(0, j0^2/N), symmetric, zero diagonal."""
    std = j0 / math.sqrt(N)
    A = torch.randn((N, N), device=device) * std
    J = torch.triu(A, diagonal=1)
    J = J + J.T
    return J

def run_mcmc_vectorized(J, betas, bs, num_samples, N, burn_in_sweeps=100, device=None):
    """
    Runs Vectorized Metropolis-Hastings MCMC perfectly parallelizing over num_samples.
    betas: [num_samples, 1]
    bs: [num_samples, 1]
    """
    S = (torch.randint(0, 2, (num_samples, N), device=device) * 2.0 - 1.0)
    b_scaled = bs / math.sqrt(N)
    
    rows = torch.arange(num_samples, device=device)
    
    # Total steps = N * burn_in_sweeps
    for step in tqdm(range(burn_in_sweeps), desc="MCMC Sweeps"):
        # Simulated Annealing: Cool down over the first 50% of sweeps, thermalize the rest
        progress = step / max(1, burn_in_sweeps // 2)
        anneal_factor = min(1.0, progress)
        current_betas = betas.squeeze(1) * anneal_factor
        
        for _ in range(N):
            # Select random spin to flip per chain
            cols = torch.randint(0, N, (num_samples,), device=device)
            
            # Local field components: H_i = sum_j J_{ij} S_j + b/sqrt(N)
            # Since cols is shape [num_samples], J[cols, :] gives the relevant row of J for each sample
            J_cols = J[cols, :] # [num_samples, N]
            
            # Calculate the local field interacting with each chain's selected spin
            field = (S * J_cols).sum(dim=1) + b_scaled.squeeze(1)
            
            # Energy change if we flip: dE = 2 * S_i * field
            dE = 2.0 * S[rows, cols] * field
            
            # Metropolis acceptance probability
            log_accept = -current_betas * dE
            accept = torch.log(torch.rand(num_samples, device=device)) < log_accept
            
            # Perform flip for accepted proposals
            S[rows[accept], cols[accept]] *= -1.0
            
    return S

def generate_datasets(args):
    device = torch.device(args.device)
    os.makedirs(os.path.dirname(args.output_train), exist_ok=True)
    
    # 1. Establish single J global matrix
    j_file = os.path.join(os.path.dirname(args.output_train), "J_matrix.pt")
    if os.path.exists(j_file):
        J = torch.load(j_file, map_location=device)
        print("Loaded fixed global J.")
    else:
        J = sample_sk_J(args.N, args.j0, device)
        torch.save(J, j_file)
        print("Generated and saved new fixed global J.")

    total_samples = args.num_train + args.num_test
    print(f"Sampling {total_samples} configurations in parallel on {device}...")

    # 2. Sample continuous variables
    # beta in [5, 15) -- making the full domain In-Distribution!
    betas = torch.rand((total_samples, 1), device=device, dtype=torch.float32) * 10.0 + 5.0
    # b in [0, 1)
    bs = torch.rand((total_samples, 1), device=device, dtype=torch.float32)
    
    # 3. Run MCMC to sample states S ~ exp(-beta * E(S))
    S_samples = run_mcmc_vectorized(J, betas, bs, total_samples, args.N, args.burn_in_sweeps, device)
    
    # Convert back to cpu for formatting
    betas_cpu = betas.cpu().squeeze(1).tolist()
    bs_cpu = bs.cpu().squeeze(1).tolist()
    S_cpu = S_samples.cpu().tolist()
    
    tokenizer = Tokenizer()
    all_data = []
    
    for i in range(total_samples):
        beta_val = float(betas_cpu[i])
        b_val = float(bs_cpu[i])
        
        beta_token = tokenizer.encode_beta(beta_val)
        b_token = tokenizer.encode_b(b_val)
        
        # Mapping S_i from {-1, +1} -> {0, 1}
        raw_seq = [int(x) for x in S_cpu[i]]
        encoded_seq = [tokenizer.encode_token(x) for x in raw_seq]
        
        sentence = [beta_token, b_token, tokenizer.bos_id] + encoded_seq + [tokenizer.eos_id]
        
        all_data.append({
            "beta": beta_val,
            "b": b_val,
            "raw_seq": raw_seq,
            "tokens": sentence
        })
        
    # 4. Save Train/Test Iterations
    train_data = all_data[:args.num_train]
    test_data = all_data[args.num_train:]
    
    with open(args.output_train, 'w') as f:
        for d in train_data:
            f.write(json.dumps(d) + "\n")
            
    with open(args.output_test, 'w') as f:
        for d in test_data:
            f.write(json.dumps(d) + "\n")
            
    print(f"Saved {args.num_train} to {args.output_train}")
    print(f"Saved {args.num_test} to {args.output_test}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, default=24)
    parser.add_argument("--j0", type=float, default=1.0)
    parser.add_argument("--num_train", type=int, default=10000)
    parser.add_argument("--num_test", type=int, default=1000)
    parser.add_argument("--burn_in_sweeps", type=int, default=150)
    parser.add_argument("--output_train", type=str, default="../data/spin_train.jsonl")
    parser.add_argument("--output_test", type=str, default="../data/spin_test.jsonl")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    
    args = parser.parse_args()
    generate_datasets(args)
