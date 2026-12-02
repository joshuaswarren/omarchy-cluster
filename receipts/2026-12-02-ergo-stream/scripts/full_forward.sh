#!/bin/bash
# Run the five stages of ergo_full_forward.py in order (rank 4 embeds, rank 0 predicts).
set -e
cd ~/scratch/opus-cluster
W=$(mktemp -d ~/scratch/opus-cluster/fwd.XXXX)
for s in 4 3 2 1 0; do
  ./venv/bin/python ergo_full_forward.py /mnt/offload/models/Amazon-FMR-Ergo "$s" 14,15,15,15,5 15 "$W" "The capital of France is"
done
rm -f "$W"/h*.npy
rmdir "$W"
