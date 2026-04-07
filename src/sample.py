import torch
import torch.nn.functional as F
import os
import argparse
import math
from model import TransformerLM
from tokenizer import Tokenizer

@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None):
    """
    Autoregressively sample sequences from the model.
    """
    for _ in range(max_new_tokens):
        # Forward pass
        logits, _ = model(idx)
        # Pluck the logits at the final step and scale by desired temperature
        logits = logits[:, -1, :] / temperature
        # Apply top-k if requested
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('Inf')
        # Apply softmax to convert logits to (normalized) probabilities
        probs = F.softmax(logits, dim=-1)
        # Sample from the distribution
        idx_next = torch.multinomial(probs, num_samples=1)
        # Append sampled index to the running sequence
        idx = torch.cat((idx, idx_next), dim=1)
        
    return idx

@torch.no_grad()
def greedy_descent_to_minima(
    S: torch.Tensor,
    J: torch.Tensor,
    b: float = 0.0,
    max_steps: int = 128,
    tol: float = 1e-12
) -> torch.Tensor:
    N = S.shape[1]
    b_local = b / math.sqrt(N) if abs(b) > 0 else 0.0
    S_cur = S.clone()
    for _ in range(max_steps):
        Hloc = S_cur @ J + b_local
        dE = 2.0 * S_cur * Hloc
        min_dE, idx = dE.min(dim=1)
        mask = (min_dE < -tol)
        if not mask.any():
            break
        rows = torch.nonzero(mask, as_tuple=False).squeeze(1)
        cols = idx[rows]
        S_cur[rows, cols] *= -1.0
    return S_cur

def main(args):
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")
    
    tokenizer = Tokenizer()
    
    model = TransformerLM(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        num_heads=args.num_heads,
        max_seq_len=args.max_seq_len
    )
    
    if not os.path.exists(args.checkpoint):
        print(f"Checkpoint not found at {args.checkpoint}")
        return
        
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device)
    model.eval()
    
    # Load global J to evaluate physical accuracy (energy)
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    J_path = os.path.join(root_dir, "data/J_matrix.pt")
    if os.path.exists(J_path):
        J = torch.load(J_path, map_location=device)
    else:
        print("Warning: Fixed J not found, cannot calculate energy differences reliably.")
        J = None
        
    # Check for Teacher Logs to do PD Evaluation
    teacher_ml = None
    if getattr(args, 'cluster_logs', None) and os.path.exists(args.cluster_logs):
        import json, re
        with open(args.cluster_logs, 'r') as f:
            logs = json.load(f)
        for line in logs:
            m = re.search(r'Teacher m_l \(GEM/PD MLE\):\s+([0-9.]+)', line)
            if m:
                teacher_ml = float(m.group(1))
                break
    betas = [5.5, 10.0, 14.5] # ~ Low vs High Beta (Hot vs Cold)
    bs = [0.05, 0.5, 0.95]    # ~ Low vs High Uniform Magnetic Field
    
    print(f"\nSampling {args.num_samples} sequences for each combinatorial configuration...")
    print("-" * 60)
    
    for beta in betas:
        for b in bs:
            beta_token = tokenizer.encode_beta(beta)
            b_token = tokenizer.encode_b(b)
            
            prompt = torch.tensor([[beta_token, b_token, tokenizer.bos_id]] * args.num_samples, dtype=torch.long, device=device)
            # We want to generate args.N tokens
            generated = generate(model, prompt, max_new_tokens=args.N, temperature=args.temperature)
            
            valid_spins_list = []
            for i in range(args.num_samples):
                gen_tokens = generated[i].tolist()
                spin_tokens = gen_tokens[3:3+args.N]
                
                try:
                    spins = [tokenizer.decode_token(t) for t in spin_tokens]
                    valid_spins_list.append(spins)
                except Exception:
                    pass
            
            print(f"Beta: {beta:4.1f} | b: {b:4.2f} | Syntax Validity: {len(valid_spins_list)}/{args.num_samples} (Valid {-1,+1} spin chains)")
            print(f"   => Raw Input Tokens   : {prompt[0].tolist()}")
            if len(generated) > 0:
                print(f"   => Raw Output Tokens  : {generated[0].tolist()}")
                
            if valid_spins_list and J is not None:
                S_tensor = torch.tensor(valid_spins_list, dtype=torch.float32, device=device)
                SJ = S_tensor @ J
                # E = -0.5 * S^T * J * S - (b/sqrt(N)) * sum(S)
                E = -0.5 * (S_tensor * SJ).sum(dim=1) - (b / math.sqrt(args.N)) * S_tensor.sum(dim=1)
                
                avg_E = E.mean().item()
                avg_mag = S_tensor.sum(dim=1).mean().item() / args.N
                
                print(f"   => Model Average Energy : {avg_E:7.4f}")
                print(f"   => Model Net Magnetization : {avg_mag:7.4f}")
                print(f"   => Example Sample 1   : {valid_spins_list[0]}")
            print("-" * 60)
            
    # Evaluation of Poisson-Dirichlet on Teacher coordinates
    if teacher_ml is not None:
        print(f"\n=== Evaluating Poisson-Dirichlet Cluster Math (Teacher m_l = {teacher_ml:.4f}) ===")
        print("Sampling 1000 configurations at Reference Teacher params (beta=10.0, b=0.1)...")
        b_tok = tokenizer.encode_b(0.1)
        beta_tok = tokenizer.encode_beta(10.0)
        prompt = torch.tensor([[beta_tok, b_tok, tokenizer.bos_id]] * 1000, dtype=torch.long, device=device)
        generated = generate(model, prompt, max_new_tokens=args.N, temperature=args.temperature)
        
        # Zero-temperature quench to group thermal noise into pure macroscopic clusters
        S_raw_list = []
        for i in range(1000):
            seq = generated[i, 3:3+args.N].tolist()
            try:
                spins = [tokenizer.decode_token(t) for t in seq]
                S_raw_list.append(spins)
            except Exception:
                pass
                
        cluster_counts = {}
        if len(S_raw_list) > 0 and J is not None:
            S_tensor = torch.tensor(S_raw_list, dtype=torch.float32, device=device)
            # Quench the sequences directly into their mathematical basins
            S_min = greedy_descent_to_minima(S_tensor, J, b=0.1)
            
            for i in range(len(S_min)):
                seq = tuple(S_min[i].tolist())
                cluster_counts[seq] = cluster_counts.get(seq, 0) + 1
        else:
            for i in range(1000):
                seq = tuple(generated[i, 3:3+args.N].tolist())
                cluster_counts[seq] = cluster_counts.get(seq, 0) + 1
            
        # Get probabilities of each cluster sorted descending
        counts = sorted(list(cluster_counts.values()), reverse=True)
        total = sum(counts)
        probs = [c / total for c in counts]
        
        # Calculate Stick-Breaking V_i array
        V_i = []
        rem = 1.0
        for p in probs[:-1]:
            if rem > 1e-6:
                V_i.append(p / rem)
                rem -= p
                
        if len(V_i) > 0:
            empirical_mean = sum(V_i) / len(V_i)
            theoretical_mean = 1.0 - teacher_ml
            print(f"Discovered {len(counts)} unique spin configurations (clusters) out of 1000 samples.")
            print(f"Empirical E[V_i]: {empirical_mean:.4f} | Theoretical expected E[V_i]: {theoretical_mean:.4f}")
            if abs(empirical_mean - theoretical_mean) < 0.2:
                print("-> SUCCESS: Generated output effectively models the Poisson-Dirichlet target geometry!")
            else:
                print("-> FAILED: Model failed to converge onto the correct Phase-space hierarchy geometry.")
        else:
            print("-> FAILED: Model only memorized one configuration. PD math cannot be verified.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Execute normally from the src/ directory 
    parser.add_argument("--checkpoint", type=str, default="../checkpoints/model_epoch_5.pt")
    parser.add_argument("--N", type=int, default=24)
    parser.add_argument("--num_samples", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--cluster_logs", type=str, default=None)
    
    # Model architecture bounds
    parser.add_argument("--vocab_size", type=int, default=25)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--max_seq_len", type=int, default=64)
    
    args = parser.parse_args()
    main(args)
