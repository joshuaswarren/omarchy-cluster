#!/bin/bash
# Studio side of the 2-node joint run (Joshua #17148). Run under studio-gpu-lease.sh.
#   inf-studio.sh <tag> roce|http
# decode llama-server (Metal) + omarchy_cluster.joint_engine; prefill is the Spark's llama-server,
# the slot KV crosses to here through the Spark's agent: over RoCEv2 (roce) or the agent's HTTP path (http).
# Lane worker-j1:w13.
set -u
[ "$(hostname)" = "MacStudio.local" ] || { echo "wrong host"; exit 9; }
tag=$1; arm=$2
W=$HOME/scratch/w13-rdma
D=$W/inf; mkdir -p "$D/kv" "$D/$tag"
GG=$HOME/models/qwen3-4b-gguf/snapshots/4edb920b6f14e3b9284d4502a6485103d72cde05/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
LS=$HOME/llama.cpp/build-c7fc509/bin/llama-server
PY=$HOME/scratch/w9s-pyent313/Python-roce
DEXT=$HOME/scratch/w7k-cx5-driverkit-20261125/MelonDMA/src/dext/build
ROUTE='{"a_node": "MacStudio.local", "a_ip": "169.254.162.115", "b_node": "gn100-7f30", "b_ip": "169.254.162.106", "path_mtu": 1024, "rdma_capable": true, "latency_us": 7, "local_ip": "169.254.162.115"}'
cleanup() { kill "${epid:-}" "${spid:-}" 2>/dev/null; wait 2>/dev/null; }
trap cleanup EXIT

"$LS" -m "$GG" --host 127.0.0.1 --port 8046 -c 4096 --no-kv-unified -np 1 --slot-save-path "$D/kv" \
  > "$D/$tag/decode-llama.log" 2>&1 &
spid=$!
for i in $(seq 1 120); do curl -sf -m 2 http://127.0.0.1:8046/health > /dev/null && break; sleep 1; done
curl -sf -m 2 http://127.0.0.1:8046/health > /dev/null || { echo "decode server not healthy"; tail -n 5 "$D/$tag/decode-llama.log"; exit 3; }

cd "$W/oc-devpick" || exit 4
set -- --prefill-url http://192.168.10.105:8052 --decode-url http://127.0.0.1:8046 \
  --prefill-kv 192.168.10.105:8041 --decode-kv "local=$D/kv" --kv-dir "$D/kv" --slot 0 \
  --kv-name joint-kv.bin --port 8045 --model "$(basename "$GG")"
[ "$arm" = roce ] && set -- "$@" --rdma-route "$ROUTE"
env MELONDMA_LOCAL_IP=169.254.162.115 MELONDMA_LOCAL_MAC=b8:59:9f:01:22:15 MELONDMA_REMOTE_MAC=48:21:0b:a5:7f:31 \
  DYLD_LIBRARY_PATH="$DEXT" "$PY" -m omarchy_cluster.joint_engine "$@" > "$D/$tag/joint-engine.log" 2>&1 &
epid=$!
for i in $(seq 1 60); do curl -sf -m 2 http://127.0.0.1:8045/health > /dev/null && break; sleep 1; done
curl -sf -m 2 http://127.0.0.1:8045/health > /dev/null || { echo "engine not healthy"; tail -n 8 "$D/$tag/joint-engine.log"; exit 5; }

{ echo "start $(date -u +%FT%TZ) tag=$tag arm=$arm"; sysctl -n kern.bootsessionuuid; uptime
  systemextensionsctl list | grep -i melon | cut -c1-110; "$LS" --version 2>&1 | head -1; } > "$D/$tag/env.txt" 2>&1

ask() {  # ask <name> <max_tokens> <content>
  body=$("$PY" -c 'import json,sys; print(json.dumps({"messages":[{"role":"user","content":sys.argv[2]}],"max_tokens":int(sys.argv[1]),"temperature":0,"seed":1}))' "$2" "$3")
  t0=$(date +%s.%N)
  curl -s -m 600 http://127.0.0.1:8045/generate -H 'Content-Type: application/json' -d "$body" > "$D/$tag/$1.json"
  t1=$(date +%s.%N)
  echo "$1 wall_s=$(echo "$t1 - $t0" | bc)" | tee -a "$D/$tag/walls.txt"
}
ask warm 16 "What is the capital of France? Answer in one word."
P="Summarize the causes of the French Revolution in detail, covering the financial crisis of the monarchy, the social structure of the Ancien Regime, the influence of Enlightenment ideas, the harvest failures of 1788 and 1789, and the political events from the calling of the Estates-General to the fall of the Bastille."
ask m1 512 "$P"; ask m2 512 "$P"; ask m3 512 "$P"
echo "end $(date -u +%FT%TZ) load=$(sysctl -n vm.loadavg)" >> "$D/$tag/env.txt"
