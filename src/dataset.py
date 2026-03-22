import json
import torch
from torch.utils.data import Dataset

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
