#!/usr/bin/env bash
# Same-machine before/after: the Python hub and the Laravel Go hub on loopback, same HOME (one links.json).
# Usage: bench.sh <python-port> <go-port> <out-dir>   (needs `hey` on PATH)
set -euo pipefail
py=$1 go=$2 out=$3
mkdir -p "$out"
beat='{"name": "m1", "seq": 3, "facts": {"chip": "Apple M1 Ultra", "os": "macOS 26.6", "gpu_backend": "metal", "memory_total_bytes": 137438953472, "cpus": 20, "memory_free_bytes": 1234567890, "load1": 2.25}}'
rss() { grep -E 'VmRSS|VmHWM' "/proc/$(ss -ltnp | grep -E "[:.]$1 " | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)/status" | tr -s ' \t\n' ' '; }
for side in "py:$py" "go:$go"; do
  name=${side%%:*} port=${side##*:}
  echo "$name idle: $(rss "$port")"
  hey -n 20000 -c 32 -disable-keepalive -m POST -T application/json -d "$beat" "http://127.0.0.1:$port/v1/heartbeat" > "$out/$name-beat-c32.txt"
  hey -n 20000 -c 32 -disable-keepalive "http://127.0.0.1:$port/v1/topology" > "$out/$name-topology-c32.txt"
  hey -n 5000 -c 1 -disable-keepalive "http://127.0.0.1:$port/v1/topology" > "$out/$name-topology-c1.txt"
  echo "$name after load: $(rss "$port")"
done
for f in "$out"/*.txt; do
  echo "$(basename "$f"): $(grep 'Requests/sec' "$f" | tr -s ' \t' ' ') |$(grep -E '^ +(50|99)% in' "$f" | tr -s ' ' | tr '\n' ' ')| $(grep -A3 'Status code' "$f" | grep -o '\[[0-9]*\] *[0-9]* responses' | tr -s ' ' | tr '\n' ' ')"
done
