#!/bin/bash
# One arm on the Spark: drop the page cache of the rank's shard files (layers 56-63 = files 58-65, plus 1), then run.
cd ~/scratch/opus-cluster
python3 drop_cache.py /mnt/offload/models/Amazon-FMR-Ergo/model-000{01,58,59,60,61,62,63,64,65}-of-00065.safetensors
./venv/bin/python ergo_real_stream.py /mnt/offload/models/Amazon-FMR-Ergo 8 12 2>&1
