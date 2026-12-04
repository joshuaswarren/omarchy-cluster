#!/usr/bin/env bash
# Build omarchy_cluster/_roce_mlx<EXT_SUFFIX>: native GPU-stream MLX all_sum
# primitive (CUDA cuGraphAddHostNode on Linux, Metal MTLSharedEvent on macOS).
#
# Usage:
#   PYTHON=/path/to/python [NANOBIND_DIR=/path/to/nanobind] bash tools/build-roce-mlx-ext.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python3}"
OS="$(uname -s)"

PY_INC="$("$PY" -c 'import sysconfig; print(sysconfig.get_path("include"))')"
EXT_SFX="$("$PY" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
MLX_DIR="$("$PY" -c 'import mlx; print(list(mlx.__path__)[0])')"

if [[ -n "${NANOBIND_DIR:-}" ]]; then
    NB_INC="$NANOBIND_DIR/include"
    NB_SRC="$NANOBIND_DIR/src"
    NB_ROBIN="$NANOBIND_DIR/ext/robin_map/include"
else
    NB_INC="$("$PY" -c 'import nanobind; print(nanobind.include_dir())')"
    NB_BASE="$(dirname "$NB_INC")"
    NB_SRC="$NB_BASE/src"
    NB_ROBIN="$NB_BASE/ext/robin_map/include"
fi

OUT="$ROOT/omarchy_cluster/_roce_mlx${EXT_SFX}"

if [[ "$OS" == "Darwin" ]]; then
    clang++ -O2 -std=c++20 -fobjc-arc -shared -fPIC -fvisibility=hidden \
        -DNB_DOMAIN=mlx -undefined dynamic_lookup \
        -Wall -Wextra -Wno-unused-parameter \
        -I"$PY_INC" -I"$NB_INC" -I"$NB_ROBIN" -I"$MLX_DIR/include" \
        -I"$ROOT/omarchy_cluster" \
        "$ROOT/omarchy_cluster/roce_mlx_ext.mm" "$NB_SRC/nb_combined.cpp" \
        -L"$MLX_DIR/lib" -Wl,-rpath,"$MLX_DIR/lib" -lmlx \
        -framework Metal -framework Foundation \
        -o "$OUT"
else
    CUDA_ROOT="${CUDA_HOME:-/usr/local/cuda}"
    STUB_DIR="$(mktemp -d)"
    trap 'rm -rf "$STUB_DIR"' EXIT
    mkdir -p "$STUB_DIR/fmt"
    cat > "$STUB_DIR/fmt/format.h" <<'EOF'
#pragma once
#include <string>
namespace fmt {
template <typename... Args>
inline std::string format(Args&&...) { return {}; }
}
EOF
    g++ -O2 -std=c++20 -shared -fPIC -fvisibility=hidden \
        -DNB_DOMAIN=mlx \
        -Wall -Wextra -Wno-unused-parameter \
        -I"$PY_INC" -I"$NB_INC" -I"$NB_ROBIN" -I"$MLX_DIR/include" \
        -I"$CUDA_ROOT/include" -I"$STUB_DIR" -I"$ROOT/omarchy_cluster" \
        "$ROOT/omarchy_cluster/roce_mlx_ext.cpp" "$NB_SRC/nb_combined.cpp" \
        -L"$MLX_DIR/lib" -Wl,-rpath,"$MLX_DIR/lib" -lmlx -lcuda \
        -o "$OUT"
fi

echo "built $OUT"
