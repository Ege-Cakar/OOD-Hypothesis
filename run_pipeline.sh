#!/bin/bash
set -e

# Create directories
mkdir -p data checkpoints

echo "=== Generating Proxy Data ==="
python3 src/data_gen.py --num_samples 1000 --seq_len 32 --output data/proxy_train.jsonl

echo "=== Training Model ==="
python3 src/train.py \
    --data_file data/proxy_train.jsonl \
    --batch_size 32 \
    --epochs 2 \
    --vocab_size 25 \
    --d_model 64 \
    --n_layers 2 \
    --num_heads 2 \
    --max_seq_len 64 \
    --log_interval 10 \
    --save_dir checkpoints

echo "=== Done! ==="
