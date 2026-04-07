import os
import torch
from torch.utils.data import DataLoader
from dataset import ProxyDataset, AutoregressiveSKDataset, collate_fn
from model import TransformerLM
import argparse
import json
import math
import subprocess
import wandb
import re

def extract_m_l(logs_file):
    with open(logs_file, 'r') as f:
        logs = json.load(f)
    for line in logs:
        m = re.search(r'Teacher m_l \(GEM/PD MLE\):\s+([0-9.]+)', line)
        if m:
            return float(m.group(1))
    return 0.5

def sample_pd_probabilities(m_l, num_clusters):
    if num_clusters <= 1:
        return [1.0]
    probs = []
    rem = 1.0
    for i in range(1, num_clusters):
        a = 1.0 - m_l
        b = i * m_l
        beta_dist = torch.distributions.Beta(torch.tensor(a), torch.tensor(b))
        v = beta_dist.sample().item()
        p = rem * v
        probs.append(p)
        rem -= p
    probs.append(rem)
    return probs

def calculate_flops_per_step(batch_size, seq_len, total_params, d_model, n_layers):
    ff_flops = 6 * total_params * batch_size * seq_len
    attn_flops = 12 * n_layers * d_model * (seq_len ** 2) * batch_size
    return ff_flops + attn_flops

def train(args):
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")
    
    wandb_key_path = os.path.join(os.path.dirname(__file__), "key/.wandb.txt")
    if os.path.exists(wandb_key_path):
        with open(wandb_key_path, 'r') as f:
            os.environ["WANDB_API_KEY"] = f.read().strip()
    wandb.init(project="spin-glass-transformer", config=vars(args))
    
    # Load datasets
    if args.sorted_clusters_file:
        prob_list = [float(x) for x in args.sk_prob.split(',')]
        if getattr(args, 'use_pd', False) and getattr(args, 'cluster_logs', None):
            m_l = extract_m_l(args.cluster_logs)
            with open(args.sorted_clusters_file, 'r') as f:
                sorted_data = json.load(f)
                num_clusters = sum(1 for k, v in sorted_data.items() if len(v.get("above_threshold", {})) > 0)
            prob_list = sample_pd_probabilities(m_l, num_clusters)
            print(f"Sampled PD probabilities with m_l={m_l} for {num_clusters} valid clusters: {prob_list}")
            # log to wandb the m_l value
            wandb.config.update({"m_l": m_l, "pd_probs": prob_list})
        dataset_train = AutoregressiveSKDataset(args.sorted_clusters_file, prob_list, args.sk_method, args.train_samples, args.sk_beta, args.sk_b)
        # Train / Test splitting explicitly on generations
        dataset_test = AutoregressiveSKDataset(args.sorted_clusters_file, prob_list, args.sk_method, args.test_samples, args.sk_beta, args.sk_b)
        
        dataloader_train = DataLoader(dataset_train, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
        dataloader_test = DataLoader(dataset_test, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    else:
        dataset_train = ProxyDataset(args.data_file)
        dataloader_train = DataLoader(dataset_train, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
        dataloader_test = None
        if args.test_file:
            dataset_test = ProxyDataset(args.test_file)
            dataloader_test = DataLoader(dataset_test, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    
    # Initialize model
    model = TransformerLM(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        num_heads=args.num_heads,
        max_seq_len=args.max_seq_len
    )
    model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total Model Parameters: {total_params:,}")
    wandb.config.update({"total_params": total_params})
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    J_path = os.path.join(root_dir, "data/J_matrix.pt")
    if os.path.exists(J_path):
        J = torch.load(J_path, map_location=device)
        print("Successfully anchored J_matrix for validation energy evaluations.")
    else:
        J = None
        print("Warning: J_matrix not found, skipping energy evaluations.")
        
    total_flops = 0
    global_step = 0
    
    # Basic training loop
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        for i, (x, y) in enumerate(dataloader_train):
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            logits, loss = model(x, targets=y)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
            
            with torch.no_grad():
                preds = logits.argmax(dim=-1)
                valid_mask = (y != 2) # pad id
                correct = (preds == y)[valid_mask & (y < 2)]
                spin_acc = correct.float().mean().item() if (valid_mask & (y < 2)).any() else 0.0
                
                perplexity = math.exp(loss.item()) if loss.item() < 50 else float('inf')
                
                seq_len = x.size(1)
                step_flops = calculate_flops_per_step(x.size(0), seq_len, total_params, args.d_model, args.n_layers)
                total_flops += step_flops
                
            wandb.log({
                "train/loss": loss.item(),
                "train/perplexity": perplexity,
                "train/spin_acc": spin_acc,
                "train/flops_spent": total_flops,
                "epoch": epoch
            }, step=global_step)
            global_step += 1
            
            if i % args.log_interval == 0:
                print(f"Epoch {epoch+1}/{args.epochs} | Step {i} | Loss: {loss.item():.4f} | Acc: {spin_acc:.4f} | FLOPs: {total_flops:.2e}")
                
        avg_loss = total_loss / len(dataloader_train)
        print(f"Epoch {epoch+1} completed | Train Loss: {avg_loss:.4f}")
        
        # Test validation loop
        if dataloader_test is not None:
            model.eval()
            test_loss = 0
            test_spin_acc = 0
            
            test_pred_energy = 0.0
            test_target_energy = 0.0
            energy_batches = 0
            
            num_test_steps = len(dataloader_test)
            with torch.no_grad():
                for x_test, y_test in dataloader_test:
                    x_test, y_test = x_test.to(device), y_test.to(device)
                    logits, loss = model(x_test, targets=y_test)
                    test_loss += loss.item()
                    
                    preds = logits.argmax(dim=-1)
                    valid_mask = (y_test != 2)
                    test_spin_acc += (preds == y_test)[valid_mask & (y_test < 2)].float().mean().item() if (valid_mask & (y_test < 2)).any() else 0.0
                    
                    if J is not None:
                        # y_test format: [b_token, BOS, S_0, ..., S_23, EOS, ...]
                        b_val = (y_test[:, 0].float() - 15.0) / 10.0 + 0.05
                        b_val = b_val.unsqueeze(1)
                        
                        target_spins = y_test[:, 2:26]
                        pred_spins = preds[:, 2:26]
                        
                        mask = (target_spins < 2)
                        
                        target_S = target_spins.float() * 2.0 - 1.0
                        pred_S = pred_spins.float() * 2.0 - 1.0
                        target_S[~mask] = 0.0
                        pred_S[~mask] = 0.0
                        
                        SJ_t = target_S @ J
                        E_t = -0.5 * (target_S * SJ_t).sum(dim=1) - (b_val / math.sqrt(24)) * target_S.sum(dim=1)
                        
                        SJ_p = pred_S @ J
                        E_p = -0.5 * (pred_S * SJ_p).sum(dim=1) - (b_val / math.sqrt(24)) * pred_S.sum(dim=1)
                        
                        test_target_energy += E_t.mean().item()
                        test_pred_energy += E_p.mean().item()
                        energy_batches += 1
                        
            avg_test_loss = test_loss / num_test_steps
            avg_test_spin_acc = test_spin_acc / num_test_steps
            avg_test_ppl = math.exp(avg_test_loss) if avg_test_loss < 50 else float('inf')
            
            wandb_dict = {
                "val/loss": avg_test_loss,
                "val/perplexity": avg_test_ppl,
                "val/spin_acc": avg_test_spin_acc,
                "epoch": epoch
            }
            
            if J is not None and energy_batches > 0:
                avg_t_e = test_target_energy / energy_batches
                avg_p_e = test_pred_energy / energy_batches
                wandb_dict["val/target_energy"] = avg_t_e
                wandb_dict["val/pred_energy"] = avg_p_e
                wandb_dict["val/energy_diff"] = abs(avg_t_e - avg_p_e)
                print(f"Epoch {epoch+1} test split | Validation Loss: {avg_test_loss:.4f} | Acc: {avg_test_spin_acc:.4f} | E_diff: {abs(avg_t_e - avg_p_e):.4f}")
            else:
                print(f"Epoch {epoch+1} test split | Validation Loss: {avg_test_loss:.4f} | Acc: {avg_test_spin_acc:.4f}")
                
            wandb.log(wandb_dict, step=global_step)
        
        # Save checkpoint
        os.makedirs(args.save_dir, exist_ok=True)
        checkpoint_path = os.path.join(args.save_dir, f"model_epoch_{epoch+1}.pt")
        torch.save(model.state_dict(), checkpoint_path)
        print(f"Saved checkpoint to {checkpoint_path}")
        
    print("\n=== Training Complete. Running Sample Generation ===")
    sample_script = os.path.join(os.path.dirname(__file__), "sample.py")
    best_checkpoint = os.path.join(args.save_dir, f"model_epoch_{args.epochs}.pt")
    
    cmd = ["python3", sample_script, "--checkpoint", best_checkpoint]
    if getattr(args, 'cluster_logs', None):
        cmd.extend(["--cluster_logs", args.cluster_logs])
        
    subprocess.run(cmd)
    print("=== Pipeline Complete ===")
    wandb.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Path routing
    parser.add_argument("--data_file", type=str, default="../data/proxy_train.jsonl")
    parser.add_argument("--test_file", type=str, default=None)
    
    # New SK logic
    parser.add_argument("--sorted_clusters_file", type=str, default=None)
    parser.add_argument("--cluster_logs", type=str, default=None)
    parser.add_argument("--use_pd", action="store_true", help="Sample probabilities using Poisson Dirichlet")
    parser.add_argument("--sk_prob", type=str, default="1.0")
    parser.add_argument("--sk_method", type=str, default="gibbs")
    parser.add_argument("--train_samples", type=int, default=10000)
    parser.add_argument("--test_samples", type=int, default=1000)
    parser.add_argument("--sk_beta", type=float, default=10.0)
    parser.add_argument("--sk_b", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    
    # Model architecture args
    parser.add_argument("--vocab_size", type=int, default=25)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--max_seq_len", type=int, default=256)
    
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--save_dir", type=str, default="../checkpoints")
    
    args = parser.parse_args()
    train(args)
