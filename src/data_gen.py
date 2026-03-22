import json
import random
import argparse
import os

from tokenizer import Tokenizer

def generate_sentence(seq_len):
    """
    Generates a sentence representing proxy data.
    Format: [beta_val, b_val, BOS, bin_token, bin_token, ..., EOS]
    where bin_token is randomly -1 or 1, and mapped to 0 or 1.
    """
    tokenizer = Tokenizer()
    
    # 1. Generate random continuous variables
    beta_val = random.uniform(5, 15)
    b_val = random.uniform(0, 1)
    
    # 2. Encode to tokens
    beta_token = tokenizer.encode_beta(beta_val)
    b_token = tokenizer.encode_b(b_val)
    
    # 3. Create discrete sequence (-1 and +1)
    raw_seq = [random.choice([-1, 1]) for _ in range(seq_len)]
    encoded_seq = [tokenizer.encode_token(x) for x in raw_seq]
    
    # Typical sentence : [\beta_bin, \b_bin, BOS, 0,1 ,1,0,0,..,EOS]
    sentence = [beta_token, b_token, tokenizer.bos_id] + encoded_seq + [tokenizer.eos_id]
    
    return {
        "beta": beta_val,
        "b": b_val,
        "raw_seq": raw_seq, # For reference
        "tokens": sentence
    }

def generate_dataset(num_samples: int, seq_len: int, output_file: str):
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w') as f:
        for _ in range(num_samples):
            sample = generate_sentence(seq_len)
            f.write(json.dumps(sample) + "\n")
    print(f"Generated {num_samples} samples and saved to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--seq_len", type=int, default=32)
    parser.add_argument("--output", type=str, default="../data/proxy_train.jsonl")
    args = parser.parse_args()
    
    generate_dataset(args.num_samples, args.seq_len, args.output)
