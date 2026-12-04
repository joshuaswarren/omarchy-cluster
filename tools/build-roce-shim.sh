#!/bin/sh
# Build the RoCE activation-hop & tensor-channel shim against <infiniband/verbs.h>.
# Output: omarchy_cluster/libroce_shim.so (or $ROCE_SHIM_OUT).
# On Linux: links system libibverbs (-libverbs).
# On macOS (Darwin): links MelonDMA libibverbs_compat ($MELONDMA_DIR or default).
set -e
dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
out=${ROCE_SHIM_OUT:-$dir/omarchy_cluster/libroce_shim.so}
if [ "$(uname -s)" = "Darwin" ]; then
    md=${MELONDMA_DIR:-}
    if [ -z "$md" ]; then
        for cand in \
            "$HOME/src/MelonDMA/src/dext" \
            "$HOME/scratch/w7k-cx5-driverkit-20261125/MelonDMA/src/dext"; do
            if [ -f "$cand/build/libibverbs.dylib" ]; then
                md="$cand"
                break
            fi
        done
    fi
    if [ -n "$md" ] && [ ! -f "$md/build/libibverbs.dylib" ] && [ -f "$md/src/dext/build/libibverbs.dylib" ]; then
        md="$md/src/dext"
    fi
    if [ -z "$md" ] || [ ! -f "$md/build/libibverbs.dylib" ]; then
        echo "MELONDMA_DIR not set or build/libibverbs.dylib not found" >&2
        exit 1
    fi
    cc -O2 -shared -fPIC \
        -I"$md/usermode/libibverbs_compat/include" \
        -L"$md/build" -Wl,-rpath,"$md/build" \
        -o "$out" "$dir/omarchy_cluster/roce_shim.c" -libverbs
else
    cc -O2 -shared -fPIC -o "$out" "$dir/omarchy_cluster/roce_shim.c" -libverbs
fi
echo "built $out"
