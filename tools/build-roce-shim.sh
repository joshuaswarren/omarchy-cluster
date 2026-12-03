#!/bin/sh
# Build the RoCE activation-hop shim against <infiniband/verbs.h>.
# Output: libroce_shim.so next to this script (or $ROCE_SHIM_OUT).
# The Python side loads it from OMARCHY_ROCE_SHIM or this default path.
set -e
dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
out=${ROCE_SHIM_OUT:-$dir/omarchy_cluster/libroce_shim.so}
cc -O2 -shared -fPIC -o "$out" "$dir/omarchy_cluster/roce_shim.c" -libverbs
echo "built $out"
