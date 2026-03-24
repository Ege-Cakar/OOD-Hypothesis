import os
import torch
from torch.utils.data import DataLoader
from dataset import ProxyDataset, AutoregressiveSKDataset, collate_fn
from model import TransformerLM
import argparse

def train(args):
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load datasets
    if args.sorted_clusters_file:
        prob_list = [float(x) for x in args.sk_prob.split(',')]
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
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    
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
            
            if i % args.log_interval == 0:
                print(f"Epoch {epoch+1}/{args.epochs} | Step {i} | Loss: {loss.item():.4f}")
                
        avg_loss = total_loss / len(dataloader_train)
        print(f"Epoch {epoch+1} completed | Train Loss: {avg_loss:.4f}")
        
        # Test validation loop
        if dataloader_test is not None:
            model.eval()
            test_loss = 0
            with torch.no_grad():
                for x_test, y_test in dataloader_test:
                    x_test, y_test = x_test.to(device), y_test.to(device)
                    _, loss = model(x_test, targets=y_test)
                    test_loss += loss.item()
            avg_test_loss = test_loss / len(dataloader_test)
            print(f"Epoch {epoch+1} test split | Validation Loss: {avg_test_loss:.4f}")
        
        # Save checkpoint
        os.makedirs(args.save_dir, exist_ok=True)
        checkpoint_path = os.path.join(args.save_dir, f"model_epoch_{epoch+1}.pt")
        torch.save(model.state_dict(), checkpoint_path)
        print(f"Saved checkpoint to {checkpoint_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Path routing
    parser.add_argument("--data_file", type=str, default="../data/proxy_train.jsonl")
    parser.add_argument("--test_file", type=str, default=None)
    
    # New SK logic
    parser.add_argument("--sorted_clusters_file", type=str, default=None)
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
