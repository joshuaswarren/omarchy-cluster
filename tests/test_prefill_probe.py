"""The live prefill measurement, offline: the probe runs against the real gateway handler fronting a stub engine that
plays a ring started with a given chunk (its prefill wall comes from the schedule model). The same module takes a
gateway URL, so a fleet run reuses it unchanged: measure once with chunking off and once with a chunk, compare, and
feed the chunked wall to `bench --combine --observe`."""
import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from omarchy_cluster import bench, prefill_probe
from omarchy_cluster import prefill_schedule as ps
from omarchy_cluster.gateway import Gateway, Slots

STAGES = (5.2, 6.1, 5.8, 6.4)  # one forward of the prompt on each stage, ring order
OVERHEAD = 0.05
WORDS = 1021  # the stub counts 3 template tokens on top, so the prompt is 1024 tokens
TEMPLATE_TOKENS = 3
SPLIT = (10, 10, 10, 10)


def ring_wall(prompt_tokens, chunk):
    """The prefill wall (s) of a ring started with `chunk` (None = off): each forward pays OVERHEAD, and a stage
    report holds it once, so the one-pass wall is the stage sum."""
    c = prompt_tokens if chunk is None else chunk
    return ps.simulate([s - OVERHEAD for s in STAGES], prompt_tokens, c, chunk_overhead_s=OVERHEAD)["makespan_s"]


class Ring:
    """What a stub engine knows: the chunk its ring was started with and how it answers."""

    def __init__(self, chunk=None):
        self.chunk, self.calls, self.mode, self.extra_first_s, self.max_tokens = chunk, 0, "ok", 0.0, []

    def answer(self, content):
        self.calls += 1
        if self.mode == "500":
            return 500, {"error": "ring down"}
        tokens = len(content.split()) + TEMPLATE_TOKENS
        wall = ring_wall(tokens, self.chunk) + (self.extra_first_s if self.calls == 1 else 0.0)
        reply = {"text": "x", "prompt_tokens": tokens + (self.calls if self.mode == "drift" else 0),
                 "completion_tokens": 1, "prefill_ms": wall * 1000.0, "decode_ms": 1.0, "tokps": 50.0,
                 "finish_reason": "length"}
        if self.mode == "no-prefill":
            reply["prefill_ms"] = 0.0  # what an engine with no timing reports (llama.cpp's missing prompt_ms)
        if self.mode == "nan-prefill":
            # a corrupted engine timing: json.dumps writes the bare NaN literal,
            # and the probe's json.loads reads it straight back as a float nan
            reply["prefill_ms"] = float("nan")
        if self.mode == "bool-prefill":
            reply["prefill_ms"] = True  # a bool is an int: the old guard took it as 0.001 s
        return 200, reply


def serve_ring(ring):
    """A real gateway on loopback in front of a stub engine for `ring`; returns (url, close)."""
    class Engine(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _json(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._json(200, {"engine": "stub", "model": "stub-model"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n) or b"{}")
            ring.max_tokens.append(req.get("max_tokens"))
            code, body = ring.answer((req.get("messages") or [{}])[0].get("content", ""))
            self._json(code, body)

    engine = ThreadingHTTPServer(("127.0.0.1", 0), Engine)
    threading.Thread(target=engine.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    handler = type("G", (Gateway,), {"engine": f"http://127.0.0.1:{engine.server_address[1]}", "slots": Slots(4)})
    gateway = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=gateway.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def close():
        gateway.shutdown()
        gateway.server_close()
        engine.shutdown()
        engine.server_close()
    return f"http://127.0.0.1:{gateway.server_address[1]}", close


@pytest.fixture
def ring_at():
    closers = []

    def start(chunk=None):
        ring = Ring(chunk)
        url, close = serve_ring(ring)
        closers.append(close)
        return ring, url
    yield start
    for close in closers:
        close()


def measure(url, chunk="off", **kw):
    return prefill_probe.measure(url, WORDS, chunk=chunk, token="t", **{"runs": 3, "warmup": 1, **kw})


# ---- measure ----

def test_measure_reports_the_engine_s_own_prefill_wall_and_the_true_prompt_length(ring_at):
    _, url = ring_at(None)
    got = measure(url)
    assert got["prompt_tokens"] == 1024
    assert got["prefill_s"] == pytest.approx(ring_wall(1024, None))  # one pass: the stage sum
    assert got["prefill_s"] == pytest.approx(sum(STAGES))
    assert got["runs_s"] == [pytest.approx(sum(STAGES))] * 3 and got["spread_s"] == pytest.approx(0.0)
    assert got["chunk"] == "off"


def test_measure_discards_the_warm_up_runs_but_not_the_rest(ring_at):
    ring, url = ring_at(None)
    ring.extra_first_s = 30.0  # the first call pays compilation and cache fills
    warmed = measure(url, warmup=1)
    assert warmed["spread_s"] == pytest.approx(0.0) and warmed["prefill_s"] == pytest.approx(sum(STAGES))
    ring.calls = 0
    cold = measure(url, warmup=0, runs=3)
    assert cold["spread_s"] == pytest.approx(30.0) and len(cold["runs_s"]) == 3
    assert ring.calls == 3


def test_measure_takes_the_median_of_the_runs(ring_at):
    ring, url = ring_at(None)
    walls = iter([5.0, 9.0, 10.0])  # median 9, mean 8: the two cannot be confused
    base = ring.answer

    def answer(content):
        code, body = base(content)
        body["prefill_ms"] = next(walls) * 1000.0
        return code, body
    ring.answer = answer
    assert measure(url, warmup=0, runs=3)["prefill_s"] == pytest.approx(9.0)


def test_measure_sends_one_token_requests_so_the_wall_is_the_prefill(ring_at):
    ring, url = ring_at(None)
    sent = []
    base = ring.answer
    ring.answer = lambda content: sent.append(content) or base(content)
    measure(url, warmup=0, runs=2)
    assert len(sent[0].split()) == WORDS
    assert ring.max_tokens == [1, 1]  # one token out: the request's time is its prefill


def test_the_receipt_does_not_name_the_gateway(ring_at):
    _, url = ring_at(None)
    text = json.dumps(measure(url))
    assert url not in text and "127.0.0.1" not in text


# ---- the observe string ----

def test_a_chunked_run_yields_the_observe_pair_bench_takes(ring_at):
    _, url = ring_at(32)
    got = measure(url, chunk="32")
    assert got["chunk"] == 32
    chunk, wall = ps.parse_observation(got["observe"])
    assert chunk == 32 and wall == pytest.approx(ring_wall(1024, 32), abs=1e-5)


@pytest.mark.parametrize("chunk,want", [("off", None), ("0", None), ("2048", None), ("1024", None)])
def test_a_one_pass_run_yields_no_observe_pair(ring_at, chunk, want):
    _, url = ring_at(None)
    assert measure(url, chunk=chunk)["observe"] is want  # the fit refuses a one-pass wall: it is the stage sum


def test_on_means_the_default_chunk(ring_at):
    _, url = ring_at(ps.DEFAULT_CHUNK)
    assert measure(url, chunk="on")["chunk"] == ps.DEFAULT_CHUNK


def test_a_chunk_the_ring_cannot_read_is_refused(ring_at):
    _, url = ring_at(None)
    with pytest.raises(ValueError, match="chunk"):
        measure(url, chunk="fast")


# ---- failures are errors, not numbers ----

@pytest.mark.parametrize("mode,match", [("500", "answered 502"), ("no-prefill", "no prefill wall"),
                                        ("drift", "prompt length changed")])
def test_a_failing_or_inconsistent_ring_is_an_error(ring_at, mode, match):
    ring, url = ring_at(None)
    ring.mode = mode
    with pytest.raises(prefill_probe.ProbeError, match=match):
        measure(url)


def test_an_unreachable_gateway_is_an_error():
    with pytest.raises(prefill_probe.ProbeError):
        prefill_probe.measure("http://127.0.0.1:9", WORDS, runs=1, warmup=0, token="t")


@pytest.mark.parametrize("kw", [{"runs": 0}, {"warmup": -1}])
def test_runs_and_warmup_are_checked(ring_at, kw):
    ring, url = ring_at(None)
    with pytest.raises(ValueError):
        measure(url, **kw)
    assert ring.calls == 0  # refused before a request goes out


def test_words_must_be_positive():
    with pytest.raises(ValueError):
        prefill_probe.measure("http://127.0.0.1:9", 0, token="t")


# ---- compare ----

def receipt(chunk, wall, tokens=1024):
    return {"chunk": chunk, "prompt_tokens": tokens, "prefill_s": wall, "runs_s": [wall], "spread_s": 0.0}


def test_compare_reports_the_measured_speedup_over_one_pass():
    got = prefill_probe.compare(receipt("off", 23.5), receipt(32, 8.0))
    assert got == {"prompt_tokens": 1024, "chunk": 32, "off_s": 23.5, "chunked_s": 8.0,
                   "saved_s": pytest.approx(15.5), "speedup": pytest.approx(23.5 / 8.0)}


@pytest.mark.parametrize("off,on", [
    (receipt("off", 23.5), receipt(32, 8.0, tokens=2048)),  # different prompts are not comparable
    (receipt(32, 23.5), receipt(32, 8.0)),                  # the first arm must be one pass
    (receipt("off", 23.5), receipt("off", 8.0)),            # the second arm must be chunked
    (receipt("off", 23.5), receipt(1024, 8.0)),             # a chunk as long as the prompt is one pass
    (receipt("off", 23.5), receipt(0, 8.0)),                # a non-positive chunk cannot have been measured
    (receipt("off", 23.5), receipt(-4, 8.0)),
    (receipt("off", 0.0), receipt(32, 8.0)),
    (receipt("off", 23.5), receipt(32, -1.0)),
])
def test_compare_refuses_arms_that_do_not_measure_the_same_thing(off, on):
    with pytest.raises(ValueError):
        prefill_probe.compare(off, on)


# ---- the whole path ----

def test_live_chunked_against_one_pass_matches_what_the_schedule_model_says(ring_at):
    _, off_url = ring_at(None)
    _, on_url = ring_at(32)
    off, on = measure(off_url), measure(on_url, chunk="32")
    got = prefill_probe.compare(off, on)
    want = ps.compare([s - OVERHEAD for s in STAGES], 1024, 32, chunk_overhead_s=OVERHEAD)
    assert got["speedup"] == pytest.approx(sum(STAGES) / ring_wall(1024, 32))
    assert got["speedup"] > 2.0 and got["saved_s"] > 10.0
    # a model that prices the overhead on top of stage times that already hold it once is slightly slower
    assert want["speedup"] == pytest.approx(got["speedup"], rel=0.02)


def test_the_chunked_wall_recovers_the_overhead_through_bench_observe(ring_at):
    _, on_url = ring_at(32)
    on = measure(on_url, chunk="32")
    reports = [{"rank": r, "prompt": 1024, "decode": 8, "split": list(SPLIT), "layers": 10, "prefill_s": s,
                "decode_s_per_token": 0.01, "decode_read_s_per_token": 0.0}
               for r, s in zip((3, 2, 1, 0), STAGES)]
    fit = bench.combine(reports, observed=[ps.parse_observation(on["observe"])])["autotune"]["fit"]
    assert fit["chunk_overhead_s"] == pytest.approx(OVERHEAD, rel=1e-4) and fit["clamped"] is False


# ---- the command line ----

def test_measure_command_writes_the_receipt_and_compare_reads_two(ring_at, tmp_path, capsys):
    _, off_url = ring_at(None)
    _, on_url = ring_at(32)
    off_f, on_f = tmp_path / "off.json", tmp_path / "on.json"
    base = ["measure", "--words", str(WORDS), "--runs", "2", "--warmup", "1", "--token", "t"]
    assert prefill_probe.main([*base, "--gateway", off_url, "--chunk", "off", "--out", str(off_f)]) == 0
    assert prefill_probe.main([*base, "--gateway", on_url, "--chunk", "32", "--out", str(on_f)]) == 0
    assert json.loads(on_f.read_text())["observe"].startswith("32=")
    capsys.readouterr()
    assert prefill_probe.main(["compare", str(off_f), str(on_f)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["chunk"] == 32 and out["speedup"] > 2.0


def test_measure_command_exits_nonzero_on_a_failing_ring(ring_at, capsys):
    ring, url = ring_at(None)
    ring.mode = "500"
    assert prefill_probe.main(["measure", "--gateway", url, "--words", "10", "--runs", "1", "--warmup", "0",
                               "--token", "t"]) == 1
    assert "answered 502" in capsys.readouterr().err


def test_compare_command_exits_nonzero_on_mismatched_receipts(tmp_path, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(receipt("off", 23.5)))
    b.write_text(json.dumps(receipt(32, 8.0, tokens=2048)))
    assert prefill_probe.main(["compare", str(a), str(b)]) == 1
    assert "prompt" in capsys.readouterr().err


def test_a_bad_chunk_on_the_command_line_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as e:
        prefill_probe.main(["measure", "--gateway", "http://127.0.0.1:9", "--words", "10", "--chunk", "fast"])
    assert e.value.code == 2


# ---- measure --verify: the claimed chunk against the ring's launch records ----

class _Resp:
    def __init__(self, obj):
        self._obj = obj

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return json.dumps(self._obj).encode()


def _launches_env(monkeypatch, tmp_path, gateway, specs):
    """specs = [{"ip", "pid", "env", "record"=True, "alive"=True, "agent_port"=None,
    "extra"=[]}]; serve.json carries each spec's stage (node ip, rank pid, the
    agent port when set) plus the gateway's own port. Each node's agent answers
    /v1/rank/status with that stage's launch record plus any `extra` records
    (stale or foreign launches the check must not count)."""
    monkeypatch.setenv("HOME", str(tmp_path))
    d = tmp_path / ".local" / "state" / "omarchy-cluster"
    d.mkdir(parents=True)
    (d / "serve.json").write_text(json.dumps({
        "gateway_port": urllib.parse.urlsplit(gateway).port,
        "stages": [{"node": s["ip"], "pid": str(s["pid"]),
                    **({"agent_port": s["agent_port"]} if s.get("agent_port") else {})}
                   for s in specs]}))
    by_ip = {}
    for i, s in enumerate(specs):
        if s.get("record", True):
            by_ip.setdefault(s["ip"], []).append(
                {"rank": i, "pid": s["pid"], "env": s["env"], "alive": s.get("alive", True)})
        by_ip.setdefault(s["ip"], []).extend(s.get("extra", []))
    seen = {"calls": []}

    def fake_urlopen(req, timeout, pin=None):
        seen["calls"].append(req.full_url)
        ip = urllib.parse.urlsplit(req.full_url).hostname
        return _Resp({"launches": by_ip.get(ip, [])})

    monkeypatch.setattr(prefill_probe.client, "urlopen", fake_urlopen)
    monkeypatch.setattr(prefill_probe.client, "agent_url",
                        lambda ip, port, path: "http://%s:%d%s" % (ip, port, path))
    return seen


def test_verify_arms_the_label_from_the_ring_s_own_launch_records(ring_at, monkeypatch, tmp_path):
    ring, url = ring_at(32)
    seen = _launches_env(monkeypatch, tmp_path, url, [
        {"ip": "10.0.0.1", "pid": 11, "env": {ps.CHUNK_ENV: "32"}},
        {"ip": "10.0.0.2", "pid": 12, "env": {ps.CHUNK_ENV: "32"}}])
    got = measure(url, chunk="32", verify=True)
    assert got["verified"]["launches"] == 2  # this ring's two stage records
    assert len(seen["calls"]) == 2           # both stage nodes asked


def test_verify_refuses_a_chunk_claim_the_ring_does_not_carry(ring_at, monkeypatch, tmp_path):
    ring, url = ring_at(None)  # ring started without chunking
    _launches_env(monkeypatch, tmp_path, url,
                  [{"ip": "10.0.0.1", "pid": 1, "env": {ps.CHUNK_ENV: "32"}}])
    with pytest.raises(prefill_probe.ProbeError, match="launch env"):
        measure(url, chunk="off", verify=True)


def test_verify_refuses_a_ring_with_no_launch_records(ring_at, monkeypatch, tmp_path):
    _, url = ring_at(None)
    _launches_env(monkeypatch, tmp_path, url,
                  [{"ip": "10.0.0.1", "pid": 1, "env": {}, "record": False}])
    with pytest.raises(prefill_probe.ProbeError, match="no launch record"):
        measure(url, chunk="off", verify=True)


def test_verify_refuses_a_ring_whose_ranks_disagree(ring_at, monkeypatch, tmp_path):
    _, url = ring_at(32)
    _launches_env(monkeypatch, tmp_path, url, [
        {"ip": "10.0.0.1", "pid": 1, "env": {ps.CHUNK_ENV: "32"}},
        {"ip": "10.0.0.1", "pid": 2, "env": {ps.CHUNK_ENV: "16"}}])  # two stages share the node
    with pytest.raises(prefill_probe.ProbeError, match="launch env"):
        measure(url, chunk="32", verify=True)


def test_verify_refuses_a_gateway_that_is_not_the_serve_json_ring(ring_at, monkeypatch, tmp_path):
    _, url = ring_at(32)
    seen = _launches_env(monkeypatch, tmp_path, url,
                         [{"ip": "10.0.0.1", "pid": 1, "env": {ps.CHUNK_ENV: "32"}}])
    with pytest.raises(prefill_probe.ProbeError, match="not that gateway"):
        measure("http://10.0.0.9:8090", chunk="32", verify=True)   # a remote gateway
    with pytest.raises(prefill_probe.ProbeError, match="not that gateway"):
        measure("http://127.0.0.1:9", chunk="32", verify=True)     # local, wrong port
    assert seen["calls"] == []  # refused before a single agent query went out


def test_verify_ignores_stale_and_foreign_launch_records(ring_at, monkeypatch, tmp_path):
    _, url = ring_at(32)
    _launches_env(monkeypatch, tmp_path, url, [{
        "ip": "10.0.0.1", "pid": 1, "env": {ps.CHUNK_ENV: "32"},
        "extra": [{"rank": 0, "pid": 9, "env": {ps.CHUNK_ENV: "16"}, "alive": False},  # last ring's dead rank
                  {"rank": 0, "pid": 8, "env": {}, "alive": True}]},                  # another ring's rank
        {"ip": "10.0.0.2", "pid": 2, "env": {ps.CHUNK_ENV: "32"}}])
    got = measure(url, chunk="32", verify=True)
    assert got["verified"]["launches"] == 2  # only this ring's pids count


def test_verify_refuses_a_stage_whose_own_rank_is_dead(ring_at, monkeypatch, tmp_path):
    _, url = ring_at(32)
    _launches_env(monkeypatch, tmp_path, url,
                  [{"ip": "10.0.0.1", "pid": 1, "env": {ps.CHUNK_ENV: "32"}, "alive": False}])
    with pytest.raises(prefill_probe.ProbeError, match="dead"):
        measure(url, chunk="32", verify=True)


def test_verify_asks_the_agent_port_the_serve_recorded(ring_at, monkeypatch, tmp_path):
    _, url = ring_at(32)
    seen = _launches_env(monkeypatch, tmp_path, url,
                         [{"ip": "10.0.0.1", "pid": 1, "env": {ps.CHUNK_ENV: "32"},
                           "agent_port": 9100}])
    got = measure(url, chunk="32", verify=True)
    assert got["verified"]["launches"] == 1
    assert seen["calls"] == ["http://10.0.0.1:9100/v1/rank/status"]


def test_without_verify_the_receipt_keeps_the_label_only(ring_at, tmp_path, monkeypatch):
    _, url = ring_at(None)
    got = measure(url)
    assert "verified" not in got
