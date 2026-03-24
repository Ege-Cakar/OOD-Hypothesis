import json
import torch
from torch.utils.data import Dataset
import importlib.util
import sys
import os

# Dynamically import SK-sample_clusters since it has a hyphen in the name
spec = importlib.util.spec_from_file_location("sk_sample", os.path.join(os.path.dirname(__file__), "data_gen/SK-sample_clusters.py"))
sk_sample = importlib.util.module_from_spec(spec)
sys.modules["sk_sample"] = sk_sample
spec.loader.exec_module(sk_sample)
from sk_sample import ClusterSpinDataset

from tokenizer import Tokenizer

class ProxyDataset(Dataset):
    def __init__(self, data_file: str, max_length: int = 128):
        self.samples = []
        self.max_length = max_length
        
        with open(data_file, 'r') as f:
            for line in f:
                self.samples.append(json.loads(line.strip()))
                
        # Typically want to know pad id for collate, assume 2 from tokenizer
        self.pad_id = 2
                
    def __len__(self):
        return len(self.samples)
        
    def __getitem__(self, idx):
        # We will train an autoregressive model, so input is tokens[:-1] and target is tokens[1:]
        tokens = self.samples[idx]["tokens"]
        
        # Truncate if exceeds max_length
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length]
            
        x = torch.tensor(tokens[:-1], dtype=torch.long)
        y = torch.tensor(tokens[1:], dtype=torch.long)
        
        return x, y

def collate_fn(batch, pad_id=2):
    # Pad sequences to max length in the batch
    xs, ys = zip(*batch)
    
    x_padded = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True, padding_value=pad_id)
    y_padded = torch.nn.utils.rnn.pad_sequence(ys, batch_first=True, padding_value=pad_id)
    
    return x_padded, y_padded

class AutoregressiveSKDataset(Dataset):
    def __init__(self, sorted_json_path: str, prob: list, method: str, num_samples: int, beta: float, b: float):
        # SK-sample dataset generates the states dynamically
        self.sk_dataset = ClusterSpinDataset(
            sorted_json_path=sorted_json_path, 
            prob=prob, 
            method=method, 
            num_samples=num_samples, 
            device=torch.device('cpu')
        )
        self.tokenizer = Tokenizer()
        self.beta_token = self.tokenizer.encode_beta(beta)
        self.b_token = self.tokenizer.encode_b(b)
        self.bos_id = self.tokenizer.bos_id
        self.eos_id = self.tokenizer.eos_id
        
    def __len__(self):
        return len(self.sk_dataset)
        
    def __getitem__(self, idx):
        spin_tensor = self.sk_dataset[idx]  # shape: [N], values: -1 or 1
        
        # Convert -1/1 spins to 0/1 tokens
        spin_tokens = [(1 if val.item() > 0 else 0) for val in spin_tensor]
        
        # Prepend [beta, b, BOS] and append EOS
        tokens = [self.beta_token, self.b_token, self.bos_id] + spin_tokens + [self.eos_id]
        
        # Autoregressive shift
        x = torch.tensor(tokens[:-1], dtype=torch.long)
        y = torch.tensor(tokens[1:], dtype=torch.long)
        return x, y
