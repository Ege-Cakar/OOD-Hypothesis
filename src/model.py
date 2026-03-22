import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.c_attn = nn.Linear(d_model, 3 * d_model, bias=False)
        self.c_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.size()
        
        # calculate query, key, values
        q, k, v  = self.c_attn(x).split(self.d_model, dim=2)
        q = q.view(B, T, self.num_heads, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.d_k).transpose(1, 2)

        # causal mask
        # use flash attention or standard scaled dot product attention
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.attn_dropout.p if self.training else 0.0, is_causal=True)
        
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        
        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y

class MLP(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.c_fc    = nn.Linear(d_model, 4 * d_model, bias=False)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(4 * d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

class Block(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, num_heads, dropout)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

class TransformerLM(nn.Module):
    def __init__(self, vocab_size: int = 25, d_model: int = 128, n_layers: int = 4, num_heads: int = 4, max_seq_len: int = 256, dropout: float = 0.1):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.vocab_size = vocab_size

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(vocab_size, d_model),
            wpe = nn.Embedding(max_seq_len, d_model),
            drop = nn.Dropout(dropout),
            h = nn.ModuleList([Block(d_model, num_heads, dropout) for _ in range(n_layers)]),
            ln_f = nn.LayerNorm(d_model),
        ))
        
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # weight tying
        self.transformer.wte.weight = self.lm_head.weight
        
        # init params
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        assert t <= self.max_seq_len, f"Cannot forward sequence of length {t}, block size is only {self.max_seq_len}"
        
        pos = torch.arange(0, t, dtype=torch.long, device=device) # shape (t)
        
        tok_emb = self.transformer.wte(idx) # (b, t, d_model)
        pos_emb = self.transformer.wpe(pos) # (t, d_model)
        
        x = self.transformer.drop(tok_emb + pos_emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        
        logits = self.lm_head(x) # (b, t, vocab_size)
        loss = None
        
        if targets is not None:
            # Shifted targets are passed in from the dataset: x = tokens[:-1], y = tokens[1:]
            # Therefore targets matches the dimensions of logits
            # Calculate cross entropy loss
            logits_reshaped = logits.view(-1, logits.size(-1))
            targets_reshaped = targets.view(-1)
            # Ignore padding index (assume 2)
            loss = F.cross_entropy(logits_reshaped, targets_reshaped, ignore_index=2)
            
        return logits, loss
