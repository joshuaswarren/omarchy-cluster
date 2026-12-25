"""Time the ring's prefill through the gateway: a live chunked-versus-one-pass run is two commands and a compare.

    python3 -m omarchy_cluster.prefill_probe measure --gateway URL --words 1021 --chunk off --out off.json
    (restart the ring with MLX_OMARCHY_PREFILL_CHUNK=32)
    python3 -m omarchy_cluster.prefill_probe measure --gateway URL --words 1021 --chunk 32 --out on.json
    python3 -m omarchy_cluster.prefill_probe compare off.json on.json

`measure` sends one-token requests, so a request's time is its prefill, and reads the prefill wall the engine reports
(`timings.prefill_ms`) and the prompt length it counted (`usage.prompt_tokens`). The chunk is set when the ring
starts, so the label you give is a claim about how it was started. `--verify` checks it on the machine that ran
`serve`: the gateway must be that serve's own (loopback at serve.json's `gateway_port`), and each stage node's
agent reports what the pid `serve` recorded launched with (`GET /v1/rank/status`), so a stale record or another
ring's ranks cannot arm the claim. A chunked run's receipt
carries the `CHUNK=SECONDS` pair `bench --combine --observe` takes. The receipt never names the gateway.

Offline the probe runs against the real gateway handler fronting a stub engine (tests/test_prefill_probe.py)."""

import argparse
import json
import math
import os
import statistics
import sys
import urllib.error
import urllib.parse
import urllib.request

from . import client, prefill_schedule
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
    # nan <= 0 is False, so a NaN timing used to pass this guard and flow
    # into the receipt as a bare NaN literal (json.dumps writes NaN, and
    # json.loads reads it straight back); a bool is an int too, so a
    # `true` prefill_ms became 0.001 s. A wall is a finite positive number
    # or the engine reported no wall (the unit_score rule).
    if not isinstance(prefill_ms, (int, float)) or isinstance(prefill_ms, bool) \
            or not math.isfinite(prefill_ms) or prefill_ms <= 0 \
            or not isinstance(tokens, int) or isinstance(tokens, bool) or tokens < 1:
        raise ProbeError(f"the engine reported no prefill wall (prefill_ms={prefill_ms!r}, prompt_tokens={tokens!r})")
    return tokens, prefill_ms / 1000.0


_LOCAL_GATEWAY_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _ring_chunks(gateway, token, timeout):
    """The prefill chunk every stage's rank was launched with, per each node's own
    launch record (agent GET /v1/rank/status, fed from rank<N>.launch.json).
    Reads serve.json for the stage -> node map, so it runs where `serve` ran.
    The check is bound to that one ring: the gateway URL must be this host at the
    recorded gateway_port, and each stage's record is the launch whose pid the
    serve wrote — a DEAD record or another ring's ranks are not it."""
    try:
        with open(os.path.expanduser("~/.local/state/omarchy-cluster/serve.json")) as f:
            state = json.load(f)
    except OSError as e:
        raise ProbeError(f"--verify needs the serve state file: {e}") from None
    stages = state.get("stages", [])
    if not stages:
        raise ProbeError("--verify found no stages in the serve state file; is the ring up?")
    try:
        url = urllib.parse.urlsplit(gateway)
        host, port = url.hostname, url.port
    except ValueError:
        raise ProbeError(f"--verify cannot parse the gateway URL {gateway!r}") from None
    if host not in _LOCAL_GATEWAY_HOSTS or port != state.get("gateway_port"):
        raise ProbeError(
            "--verify checks the ring serve.json describes (its gateway is port %s on this "
            "host); %r is not that gateway — measure it there, or drop --verify"
            % (state.get("gateway_port"), gateway))
    seen = []
    for s in stages:
        ip = s["node"]
        req = urllib.request.Request(client.agent_url(ip, int(s.get("agent_port", 8025)),
                                                      "/v1/rank/status"),
                                     headers={"X-Cluster-Token": token})
        try:
            with client.urlopen(req, timeout) as r:
                launches = json.loads(r.read()).get("launches", [])
        except Exception as e:  # noqa: BLE001 - an unreadable agent fails the check, not silently
            raise ProbeError(f"cannot read rank status from the agent on {ip}: {e}") from None
        try:
            want_pid = int(s["pid"])
        except (KeyError, TypeError, ValueError):
            raise ProbeError(
                f"the stage on {ip} has no recorded pid; the state file predates launch records") from None
        rec = next((l for l in launches if l.get("pid") == want_pid), None)
        if rec is None:
            raise ProbeError(
                f"the agent on {ip} has no launch record for this ring's pid {want_pid}; "
                "a stale record or another ring's ranks are not this ring")
        if not rec.get("alive"):
            raise ProbeError(f"this ring's rank on {ip} (pid {want_pid}) is dead; the ring is not up")
        seen.append(prefill_schedule.prefill_chunk(rec.get("env") or {}))
    return seen


def measure(gateway, words, runs=5, warmup=1, chunk="off", token=None, timeout=TIMEOUT_S, verify=False):
    """Median prefill wall of `runs` requests of a `words`-word prompt, after `warmup` that are thrown away (the first
    call pays kernel compilation and cache fills). The receipt holds the prompt length the engine counted, which has
    to be the stage reports' prompt for `--observe`."""
    if words < 1 or runs < 1 or warmup < 0:
        raise ValueError("need at least one word and one run, and no negative warm-up")
    size = parse_chunk(chunk)
    if token is None:
        token = cluster_token.read()
    verified = None
    if verify:
        seen = _ring_chunks(gateway, token, timeout)
        if set(seen) != {size}:
            raise ProbeError(
                "the --chunk %r label does not match the ranks' launch env (%s reads chunk %s)"
                % (chunk, prefill_schedule.CHUNK_ENV,
                   " / ".join(sorted({repr(s) for s in seen}))))
        verified = {"launches": len(seen), "chunk": size}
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
            "observe": f"{size}={prefill_s:.6f}" if size is not None and size < prompt_tokens else None,
            **({"verified": verified} if verified else {})}


def compare(off, chunked):
    """The measured speedup of a chunked run over a one-pass run of the same prompt. A model of the schedule lives in
    `bench --combine --chunk`; this is what the ring did."""
    if off["chunk"] != "off":
        raise ValueError(f"the first receipt must be a one-pass run (chunk off), got chunk {off['chunk']!r}")
    size = chunked["chunk"]
    if type(size) is not int or size < 1 or size >= chunked["prompt_tokens"]:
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
                   help="how the ring was started (MLX_OMARCHY_PREFILL_CHUNK); a claim unless --verify")
    m.add_argument("--verify", action="store_true",
                   help="check the claim against each stage node's launch records (run where serve ran)")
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
            _emit(measure(args.gateway, args.words, args.runs, args.warmup, args.chunk,
                          args.token, verify=args.verify), args.out)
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
