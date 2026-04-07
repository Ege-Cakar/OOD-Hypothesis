#!/bin/bash
set -e

# Create directories
mkdir -p data checkpoints

# Create virtual environment if it doesn't exist
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
    source .venv/bin/activate
    pip install torch tqdm matplotlib scipy wandb
else
    source .venv/bin/activate
    # Make sure packages are installed
    pip install tqdm torch matplotlib scipy wandb
fi

echo "=== Generating Global J Matrix and Teacher Constraints ==="
rm -f data/J_matrix.pt
python3 src/data_gen/SK-clusters.py \
    --N 24 --beta 10.0 --j0 1.0 --m_unsafe 1 \
    --h_values 0.0 \
    --b_field 0.1 \
    --k_values 1,4,8,16,32 \
    --n_disorder 1 --n_sel 1 \
    --max_states_per_rank 2000000 \
    --delta 1e-4 \
    --device cpu \
    --out data/spin-glass-model-data.png

echo "=== Generating Continuous Phase Space Data (MCMC) ==="
python3 src/spin_gen.py \
    --N 24 --j0 1.0 \
    --num_train 10000 --num_test 1000 \
    --burn_in_sweeps 10000 \
    --output_train data/spin_train.jsonl \
    --output_test data/spin_test.jsonl \
    --device cpu

echo "=== Training Model ==="
python3 src/train.py \
    --data_file data/spin_train.jsonl \
    --test_file data/spin_test.jsonl \
    --cluster_logs data/spin-glass-model-data.png.logs.json \
    --batch_size 64 \
    --epochs 50 \
    --vocab_size 25 \
    --d_model 128 \
    --n_layers 4 \
    --num_heads 4 \
    --max_seq_len 64 \
    --log_interval 50 \
    --save_dir checkpoints

echo "=== Done! ==="
