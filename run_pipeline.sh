#!/bin/bash
set -e

# Create directories
mkdir -p data checkpoints

# Create virtual environment if it doesn't exist
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
    source .venv/bin/activate
    pip install torch tqdm
else
    source .venv/bin/activate
    # Make sure tqdm is installed
    pip install tqdm torch
fi

echo "=== Generating Spin-Glass Data ==="
python3 src/spin_gen.py --N 24 --num_train 10000 --num_test 1000 --output_train data/spin_train.jsonl --output_test data/spin_test.jsonl

echo "=== Training Model ==="
python3 src/train.py \
    --data_file data/spin_train.jsonl \
    --test_file data/spin_test.jsonl \
    --batch_size 64 \
    --epochs 5 \
    --vocab_size 25 \
    --d_model 128 \
    --n_layers 4 \
    --num_heads 4 \
    --max_seq_len 64 \
    --log_interval 50 \
    --save_dir checkpoints

echo "=== Done! ==="
