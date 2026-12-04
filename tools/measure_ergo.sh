#!/bin/bash
# Decode throughput + coherence measurement for the Ergo ring run.
# Usage: measure_ergo.sh <gateway-host> <gateway-port> <outdir>
# Three 512-token completions (wall-clock tok/s), one streaming TTFT probe,
# then four coherence prompts whose answers are saved verbatim for review.
set -uo pipefail
GW="$1"; PORT="${2:-8090}"; OUT="${3:-ergo-measures}"
mkdir -p "$OUT"

PROMPT='Give a detailed technical comparison of TCP and RDMA for ML cluster networking: five paragraphs plus a table of five key properties.'

for i in 1 2 3; do
  START=$(python3 -c "import time; print(time.time())")
  curl -s --max-time 900 "http://$GW:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"Amazon-FMR-Ergo\",\"messages\":[{\"role\":\"user\",\"content\":\"$PROMPT\"}],\"max_tokens\":512}" \
    > "$OUT/throughput-$i.json"
  END=$(python3 -c "import time; print(time.time())")
  python3 - "$i" "$START" "$END" "$OUT" <<'PY'
import json, sys
i, start, end, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
try:
    r = json.load(open("%s/throughput-%s.json" % (out, i)))
except Exception as e:
    print("run%s parse-fail: %s" % (i, e)); raise SystemExit
if "usage" in r:
    u = r["usage"]; sec = end - start; ct = u.get("completion_tokens", 0)
    print("run%s ct=%d wall=%.1fs tokps=%.2f prompt=%d" % (i, ct, sec, ct / sec if sec else 0, u.get("prompt_tokens", 0)))
else:
    print("run%s err: %s" % (i, str(r)[:200]))
PY
done

echo "--- TTFT (stream) ---"
START=$(python3 -c "import time; print(time.time())")
curl -sN --max-time 300 "http://$GW:$PORT/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"Amazon-FMR-Ergo","stream":true,"messages":[{"role":"user","content":"Write a haiku about networks."}],"max_tokens":32}' \
  2>/dev/null | while IFS= read -r line; do
    case "$line" in *content*) python3 -c "import time; print('first-chunk-at', round(time.time() - $START, 2), 's')"; break;; esac
  done

echo "--- coherence ---"
coherence() {
  local tag="$1"; shift
  local q="$1"; shift
  curl -s --max-time 600 "http://$GW:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "$(python3 -c "import json,sys; print(json.dumps({'model':'Amazon-FMR-Ergo','messages':[{'role':'user','content':sys.argv[1]}],'max_tokens':400}))" "$q")" \
    > "$OUT/coherence-$tag.json"
  python3 - "$tag" "$OUT" <<'PY'
import json, sys
tag, out = sys.argv[1], sys.argv[2]
try:
    r = json.load(open("%s/coherence-%s.json" % (out, tag)))
    text = r["choices"][0]["message"]["content"]
    u = r.get("usage", {})
    print("== %s (completion_tokens=%s)\n%s\n" % (tag, u.get("completion_tokens"), text[:900]))
except Exception as e:
    print("== %s FAILED: %s" % (tag, e))
PY
}

coherence reasoning "A farmer must cross a river with a wolf, a goat and a cabbage. The boat carries the farmer plus one item. The wolf eats the goat and the goat eats the cabbage if left together. State the shortest correct sequence of crossings."
coherence coding "Write a Python function is_prime(n) with a docstring and one doctest, handling n < 2 correctly."
coherence prose "Explain in three sentences what RDMA is and why it lowers latency compared with TCP sockets."
coherence factual "What is the capital of France, and what year did the Berlin Wall fall?"

echo "measures written to $OUT/"
