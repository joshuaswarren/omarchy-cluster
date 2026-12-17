"""Time the ring's prefill through the gateway: a live chunked-versus-one-pass run is two commands and a compare.

    python3 -m omarchy_cluster.prefill_probe measure --gateway URL --words 1021 --chunk off --out off.json
    (restart the ring with MLX_OMARCHY_PREFILL_CHUNK=32)
    python3 -m omarchy_cluster.prefill_probe measure --gateway URL --words 1021 --chunk 32 --out on.json
    python3 -m omarchy_cluster.prefill_probe compare off.json on.json

`measure` sends one-token requests, so a request's time is its prefill, and reads the prefill wall the engine reports
(`timings.prefill_ms`) and the prompt length it counted (`usage.prompt_tokens`). The chunk is set when the ring
starts, so the label you give is a claim about how it was started; the probe cannot see it. A chunked run's receipt
carries the `CHUNK=SECONDS` pair `bench --combine --observe` takes. The receipt never names the gateway.

Offline the probe runs against the real gateway handler fronting a stub engine (tests/test_prefill_probe.py)."""

import argparse
import json
import statistics
import sys
import urllib.error
import urllib.request

from . import prefill_schedule
from . import token as cluster_token

TIMEOUT_S = 1800  # a long prompt's prefill on a pipeline takes minutes


class ProbeError(RuntimeError):
    """The ring or gateway did not give a usable measurement."""


def parse_chunk(text):
    """`off`, `on` or a token count -> None (one pass) or the chunk, read the way every rank reads the env."""
    try:
        return prefill_schedule.prefill_chunk({prefill_schedule.CHUNK_ENV: str(text)})
    except ValueError:
        raise ValueError(f"chunk {text!r} is not on, off or a positive token count") from None


def _ask(gateway, prompt, token, timeout):
    """One request for a single token; (prompt_tokens, prefill seconds) as the engine reports them."""
    body = json.dumps({"messages": [{"role": "user", "content": prompt}], "max_tokens": 1}).encode()
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    req = urllib.request.Request(gateway.rstrip("/") + "/v1/chat/completions", data=body, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            res = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise ProbeError(f"the gateway answered {e.code}: {e.read().decode(errors='replace')[:200]}") from None
    except (OSError, ValueError) as e:
        raise ProbeError(f"cannot get a reply from the gateway: {e}") from None
    try:
        tokens = res["usage"]["prompt_tokens"]
        prefill_ms = res["timings"]["prefill_ms"]
    except (KeyError, TypeError):
        raise ProbeError("the reply has no usage.prompt_tokens or timings.prefill_ms") from None
    if not isinstance(prefill_ms, (int, float)) or prefill_ms <= 0 or not isinstance(tokens, int) or tokens < 1:
        raise ProbeError(f"the engine reported no prefill wall (prefill_ms={prefill_ms!r}, prompt_tokens={tokens!r})")
    return tokens, prefill_ms / 1000.0


def measure(gateway, words, runs=5, warmup=1, chunk="off", token=None, timeout=TIMEOUT_S):
    """Median prefill wall of `runs` requests of a `words`-word prompt, after `warmup` that are thrown away (the first
    call pays kernel compilation and cache fills). The receipt holds the prompt length the engine counted, which has
    to be the stage reports' prompt for `--observe`."""
    if words < 1 or runs < 1 or warmup < 0:
        raise ValueError("need at least one word and one run, and no negative warm-up")
    size = parse_chunk(chunk)
    if token is None:
        token = cluster_token.read()
    prompt = " ".join(["word"] * words)
    results = [_ask(gateway, prompt, token, timeout) for _ in range(warmup + runs)]
    lengths = {t for t, _ in results}
    if len(lengths) != 1:
        raise ProbeError(f"the prompt length changed between runs: {sorted(lengths)}")
    prompt_tokens = lengths.pop()
    walls = [s for _, s in results[warmup:]]
    prefill_s = statistics.median(walls)
    return {"chunk": "off" if size is None else size, "prompt_tokens": prompt_tokens,
            "runs_s": [round(w, 6) for w in walls], "prefill_s": round(prefill_s, 6),
            "spread_s": round(max(walls) - min(walls), 6),
            # a one-pass wall is the stage sum whatever the overhead is, so the fit refuses it
            "observe": f"{size}={prefill_s:.6f}" if size is not None and size < prompt_tokens else None}


def compare(off, chunked):
    """The measured speedup of a chunked run over a one-pass run of the same prompt. A model of the schedule lives in
    `bench --combine --chunk`; this is what the ring did."""
    if off["chunk"] != "off":
        raise ValueError(f"the first receipt must be a one-pass run (chunk off), got chunk {off['chunk']!r}")
    size = chunked["chunk"]
    if type(size) is not int or size >= chunked["prompt_tokens"]:
        raise ValueError(f"the second receipt must be a chunked run below the prompt, got chunk {size!r}")
    if off["prompt_tokens"] != chunked["prompt_tokens"]:
        raise ValueError(f"the runs timed different prompts ({off['prompt_tokens']} and {chunked['prompt_tokens']} "
                         "tokens): measure both with the same --words")
    if not (off["prefill_s"] > 0 and chunked["prefill_s"] > 0):
        raise ValueError("a prefill wall must be positive")
    return {"prompt_tokens": off["prompt_tokens"], "chunk": size, "off_s": off["prefill_s"],
            "chunked_s": chunked["prefill_s"], "saved_s": off["prefill_s"] - chunked["prefill_s"],
            "speedup": off["prefill_s"] / chunked["prefill_s"]}


def _chunk_arg(text):
    try:
        parse_chunk(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    return text


def _emit(obj, out):
    text = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    if out:
        with open(out, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="omarchy-cluster prefill-probe")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure", help="time the ring's prefill through a gateway")
    m.add_argument("--gateway", required=True, help="gateway base URL, e.g. http://127.0.0.1:8090")
    m.add_argument("--words", type=int, required=True,
                   help="prompt length in words; the receipt reports the tokens the engine counted")
    m.add_argument("--chunk", type=_chunk_arg, default="off", metavar="off|on|N",
                   help="how the ring was started (MLX_OMARCHY_PREFILL_CHUNK); the probe cannot see it")
    m.add_argument("--runs", type=int, default=5)
    m.add_argument("--warmup", type=int, default=1, help="requests to discard first (default 1)")
    m.add_argument("--token", help="cluster token (default: ~/.config/omarchy-cluster/token)")
    m.add_argument("--out", help="write the receipt here instead of stdout")
    c = sub.add_parser("compare", help="the measured speedup of a chunked receipt over a one-pass one")
    c.add_argument("off")
    c.add_argument("chunked")
    c.add_argument("--out")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "measure":
            _emit(measure(args.gateway, args.words, args.runs, args.warmup, args.chunk, args.token), args.out)
        else:
            receipts = []
            for path in (args.off, args.chunked):
                with open(path) as f:
                    receipts.append(json.load(f))
            _emit(compare(*receipts), args.out)
    except (ProbeError, ValueError, OSError, KeyError, TypeError) as e:
        print(f"prefill-probe: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
