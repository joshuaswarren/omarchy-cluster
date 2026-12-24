#!/bin/bash
# Spark side of the 2-node joint run (Joshua #17148): prefill llama-server (CPU, as in the
# 2026-12-03 receipt) + a node agent from the patched tree. Lane worker-j1:w13.
#   inf-spark-up.sh up | down | status
set -u
D=$HOME/scratch/w13-rdma/inf
GG=$HOME/scratch/w13-rdma/inf/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
KV=$HOME/.local/state/omarchy-cluster/kv
LS=$HOME/llama.cpp/build-rpc-cuda/bin/llama-server
mkdir -p "$D"
case "${1:-status}" in
  up)
    [ -f "$GG" ] || { echo "no model"; exit 3; }
    if ! ss -ltn | grep -q ":8052 "; then
      setsid nohup "$LS" -m "$GG" -ngl 0 --host 0.0.0.0 --port 8052 -c 4096 --no-kv-unified -np 1 \
        --slot-save-path "$KV" > "$D/prefill-llama.log" 2>&1 < /dev/null &
      echo $! > "$D/prefill.pid"
    fi
    if ! ss -ltn | grep -q ":8041 "; then
      cd "$HOME/scratch/w13-rdma/oc-devpick" || exit 4
      setsid nohup python3 -m omarchy_cluster.agent --port 8041 > "$D/agent-8041.log" 2>&1 < /dev/null &
      echo $! > "$D/agent.pid"
    fi
    for i in $(seq 1 60); do curl -sf -m 2 http://127.0.0.1:8052/health > /dev/null && break; sleep 1; done
    curl -s -m 3 http://127.0.0.1:8052/health; echo
    "$LS" --version 2>&1 | head -1
    ss -ltnp | grep -E ":(8041|8052) " | cut -c1-120 ;;
  down)
    for f in prefill agent; do
      [ -f "$D/$f.pid" ] && kill "$(cat "$D/$f.pid")" 2>/dev/null && echo "stopped $f $(cat "$D/$f.pid")"
    done ;;
  status)
    ss -ltnp | grep -E ":(8041|8052) " | cut -c1-120; tail -n 3 "$D/agent-8041.log" 2>/dev/null | cut -c1-200 ;;
esac
