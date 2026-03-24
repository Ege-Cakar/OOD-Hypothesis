#!/bin/bash
set -e

# Create directories
mkdir -p data checkpoints

# Create virtual environment if it doesn't exist
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
    source .venv/bin/activate
    pip install torch tqdm matplotlib scipy
else
    source .venv/bin/activate
    # Make sure packages are installed
    pip install tqdm torch matplotlib scipy
fi

echo "=== Generating Spin-Glass Data ==="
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

python3 src/data_gen/SK-sort_clusters.py \
    --input data/cluster_info_disorder_0.json \
    --flag above_threshold \
    --output data/sorted_clusters.json

echo "=== Training Model ==="
python3 src/train.py \
    --sorted_clusters_file data/sorted_clusters.json \
    --sk_prob 1.0 \
    --sk_method gibbs \
    --sk_beta 10.0 \
    --sk_b 0.1 \
    --train_samples 10000 \
    --test_samples 1000 \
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
