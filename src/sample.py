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
    J_path = "../data/J_matrix.pt"
    if os.path.exists(J_path):
        J = torch.load(J_path, map_location=device)
    else:
        print("Warning: Fixed J not found, cannot calculate energy differences reliably.")
        J = None
    
    # We will sample these extremes of Temperature and Field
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

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Execute normally from the src/ directory 
    parser.add_argument("--checkpoint", type=str, default="../checkpoints/model_epoch_5.pt")
    parser.add_argument("--N", type=int, default=24)
    parser.add_argument("--num_samples", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=1.0)
    
    # Model architecture bounds
    parser.add_argument("--vocab_size", type=int, default=25)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--max_seq_len", type=int, default=64)
    
    args = parser.parse_args()
    main(args)
