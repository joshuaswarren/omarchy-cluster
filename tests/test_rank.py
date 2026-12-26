import errno
import json
import os
import sys
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import rank


class ChatTokenizer:
    def apply_chat_template(self, messages, add_generation_prompt):
        assert add_generation_prompt
        return [100000] + [ord(c) for c in messages[-1]["content"]]


def test_rank1_long_poll_gets_rank0_prompt_tokens_once(monkeypatch):
    """rank 1 must enter stream_generate with rank 0's exact tokens, or rank 0
    blocks forever in the pipeline recv (ClusterRun3 deadlock), and must get
    them when rank 0 publishes, not on a later poll (ClusterRun5: rank 1's
    0.5 s poll sleep added 0-500 ms to every request)."""
    monkeypatch.setattr(rank.Engine, "_boot", lambda self: None)
    monkeypatch.setattr(rank.Engine, "POLL_WAIT_S", 5.0)
    engine = rank.Engine("model", 2)
    engine.tok, engine.model = ChatTokenizer(), object()
    rank.EngineHandler.engine = engine
    server = ThreadingHTTPServer(("127.0.0.1", 0), rank.EngineHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = "http://127.0.0.1:%d" % server.server_port
    seen = {}
    rank1 = threading.Thread(target=lambda: seen.update(rank1=rank._poll_job(url, None)))

    def rank0_stream(model, tok, prompt, max_tokens, marks=None, **kw):
        seen["rank0"] = (prompt, max_tokens)
        rank1.join(1.0)  # well inside POLL_WAIT_S: the publish must wake the poll
        engine.POLL_WAIT_S = 0.2
        seen["rank1_again"] = rank._poll_job(url, seen["rank1"]["id"])
        yield SimpleNamespace(text="ok", prompt_tokens=len(prompt), prompt_tps=1.0,
                              generation_tokens=1, generation_tps=1.0, peak_memory=0.0)

    monkeypatch.setattr(rank, "_stream", rank0_stream)
    try:
        rank1.start()
        time.sleep(0.2)  # rank 1 is parked in its poll before the request arrives
        res = engine._generate([{"role": "user", "content": "hi"}], 7)
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
    job = seen["rank1"]
    assert (job["prompt"], job["max_tokens"]) == seen["rank0"] == ([100000, 104, 105], 7)
    assert seen["rank1_again"] is None
    assert res["poll_ms"] < 1000


def test_raw_prompt_skips_the_chat_template_and_keeps_special_token_text(monkeypatch):
    """A raw request must reach both ranks as the tokenizer's ids of the exact text:
    the chat template would add its own system block and generation prompt, and
    the demo needs to end the prompt on '<|start|>assistant to=user<|message|>'.
    The engine adds no BOS: the fake tokenizer adds id 1 only when asked to add special tokens."""
    monkeypatch.setattr(rank.Engine, "_boot", lambda self: None)
    engine = rank.Engine("model", 2)
    calls = {}

    class Tok:
        def encode(self, text, add_special_tokens=True):
            calls["encode"] = (text, add_special_tokens)
            return ([1] if add_special_tokens else []) + [7, 8, 9]

        def apply_chat_template(self, messages, add_generation_prompt):
            raise AssertionError("raw prompt must not use the chat template")

    engine.tok, engine.model = Tok(), object()

    def stream(model, tok, prompt, max_tokens, marks=None, **kw):
        calls["prompt"] = prompt
        yield SimpleNamespace(text="ok", prompt_tokens=len(prompt), prompt_tps=1.0,
                              generation_tokens=1, generation_tps=1.0, peak_memory=0.0)

    monkeypatch.setattr(rank, "_stream", stream)
    text = "<|start|>assistant to=user<|message|>"
    engine._generate(text, 3)
    assert calls["encode"] == (text, False)
    assert calls["prompt"] == [7, 8, 9]


def test_step_ms_splits_decode_steps_and_skips_prefill():
    """rank0 marks: 2 prefill forwards, first token, then 2 decode steps of
    recv wait 30 ms, compute 5 ms, gather 1 ms, head 4 ms (40 ms/token)."""
    marks, t = [("start", 0.0)], 0.0

    def step(recv, compute, gather, head):
        nonlocal t
        for name, dt in (("recv_like<", 0), ("recv_like>", recv), ("all_gather<", compute),
                         ("all_gather>", gather)):
            t += dt
            marks.append((name, t))
        t += head

    step(0.5, 0.1, 0.001, 0.001)  # prefill: rank1 polls, then both prefill
    step(0.03, 0.005, 0.001, 0.004)
    marks.append(("token", t))
    step(0.03, 0.005, 0.001, 0.004)
    marks.append(("token", t))
    step(0.03, 0.005, 0.001, 0.004)
    marks.append(("token", t))
    ms = rank._step_ms(marks)
    assert ms["prefill"] == 642.0
    assert ms["token"] == 40.0
    assert (ms["recv_like<recv_like>"], ms["recv_like>all_gather<"],
            ms["all_gather<all_gather>"], ms["all_gather>recv_like<"]) == (30.0, 5.0, 1.0, 4.0)


def _split(n_layers, size, counts):
    ran = []
    for r in range(size):
        model = SimpleNamespace(layers=list(range(n_layers)))
        rank._pipeline_split(model, SimpleNamespace(rank=lambda r=r: r, size=lambda: size), counts)
        ran.append(model.layers[model.start_idx:model.end_idx])
    return ran


def test_pipeline_split_runs_every_layer_exactly_once():
    """mlx-lm 0.31.3 dropped layer 13 of 27 on 2 ranks; ranks run layers in reverse rank order."""
    for n_layers, counts in [(27, [14, 13]), (27, [24, 3]), (27, [1, 26]), (27, [20, 5, 2]),
                             (5, [2, 1, 1, 1])]:
        ran = _split(n_layers, len(counts), counts)
        assert sum(reversed(ran), []) == list(range(n_layers)), (n_layers, counts, ran)
        assert [len(r) for r in ran] == counts


def test_pipeline_split_rejects_counts_that_drop_layers():
    for counts in ([24, 2], [27, 0], [27]):
        try:
            _split(27, 2, counts)
        except ValueError:
            continue
        raise AssertionError("accepted %s" % counts)


def test_fastest_layer_ms_keeps_a_contention_burst_from_flipping_the_split(tmp_path):
    """One node measured 9.7 ms/layer during other GPU work, above its
    peer's 8.0, and the split flipped to 1,26."""
    path = str(tmp_path / "layer-ms.json")
    assert rank._fastest_layer_ms("mac m", 0.6, path) == 0.6
    assert rank._fastest_layer_ms("mac m", 9.7, path) == 0.6  # burst: keep the capability
    assert rank._fastest_layer_ms("mac m", 0.5, path) == 0.5
    assert rank._fastest_layer_ms("m2 m", 8.0, path) == 8.0  # keys are independent
    assert rank._fastest_layer_ms("mac m", 0.0, path) == 0.5  # a clamped 0 is noise, not a record
    assert rank._fastest_layer_ms("new m", 0.0, path) == 0.0


def _forward(t0, wait_ms, own_ms):
    """rank 0 marks of one sampled decode forward."""
    t1 = t0 + wait_ms / 1000
    t2 = t1 + own_ms / 1000
    return [("token", t0), ("recv_like<", t0), ("recv_like>", t1), ("all_gather<", t2),
            ("all_gather>", t2 + 0.0002)]


def test_watch_flags_the_contended_rank_after_n_slow_sampled_steps(monkeypatch):
    """Two nodes at 26,1 (calibrated 0.5 and 8.0 ms/layer): a desktop app's
    GPU burst took rank 0 from ~17 to ~220 ms per step while rank 1 stayed
    at ~4 ms."""
    monkeypatch.setattr(rank.Engine, "_boot", lambda self: None)
    engine = rank.Engine("model", 2)
    engine._start_watch([26, 1], [0.5, 8.0])
    t = 0.0
    for _ in range(5):
        engine._sample(_forward(t, 4.0, 17.0))
        t += 1
    assert engine.status()["parts"]["rank0"]["contended"] is False
    assert engine.status()["parts"]["rank0"]["ref_ms"] == 13.0  # calibration 26 x 0.5 beats 17
    for _ in range(4):
        assert engine.status()["events"] == []
        engine._sample(_forward(t, 4.0, 220.0))
        t += 1
    st = engine.status()
    assert st["parts"]["rank0"]["contended"] is True
    assert st["parts"]["rank1+"]["contended"] is False
    assert [(e["part"], e["ratio"]) for e in st["events"]] == [("rank0", 16.92)]
    engine._sample(_forward(t, 4.0, 17.0))  # burst over
    st = engine.status()
    assert st["parts"]["rank0"]["contended"] is False and len(st["events"]) == 1


def test_status_names_the_loaded_model(monkeypatch):
    monkeypatch.setattr(rank.Engine, "_boot", lambda self: None)
    engine = rank.Engine("mlx-community/mini", 2)
    assert engine.status()["model"] == "mlx-community/mini"


def test_stream_generate_emits_sse_chunks_then_final(monkeypatch):
    """stream=true on /generate: each decoded piece goes out as a data: event before the
    final event, and the final event carries the same dict the non-stream call returns."""
    monkeypatch.setattr(rank.Engine, "_boot", lambda self: (self.ready.set(), self._serve_jobs()))
    engine = rank.Engine("model", 2)

    class Tok:
        def apply_chat_template(self, messages, add_generation_prompt):
            return [1, 2]

        def decode(self, ids):
            return ""

    engine.tok, engine.model = Tok(), object()

    def stream(model, tok, prompt, max_tokens, marks=None, **kw):
        for piece, count in (("Toke", 1), ("nize", 2)):
            yield SimpleNamespace(text=piece, prompt_tokens=2, prompt_tps=1.0,
                                  generation_tokens=count, generation_tps=1.0, peak_memory=0.0)

    monkeypatch.setattr(rank, "_stream", stream)

    handler_ok = []

    class Handler(rank.EngineHandler):
        def log_message(self, format, *args):
            pass

    Handler.engine = engine
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = "http://127.0.0.1:%d/generate" % server.server_port
    try:
        request = urllib.request.Request(url, data=json.dumps({
            "messages": [{"role": "user", "content": "hi"}], "stream": True}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=5) as r:
            assert r.headers["Content-Type"].startswith("text/event-stream")
            events = [json.loads(raw.decode().strip()[6:])
                      for raw in r if raw.strip()]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    chunks = [e["chunk"] for e in events if "chunk" in e]
    assert chunks == ["Toke", "nize"]
    final = [e for e in events if "chunk" not in e][-1]
    assert final["text"] == "Tokenize" and final["completion_tokens"] == 2
    handler_ok.append(True)


def test_watch_with_explicit_split_flags_a_burst_present_from_the_start(monkeypatch, tmp_path):
    """--split 26,1 started inside contention (two-rank loopback, synthetic
    GPU contender): the fastest step seen was itself slow, so nothing tripped.
    Rank 0's own reference now comes from its node's fastest-seen ms/layer."""
    monkeypatch.setattr(rank.Engine, "_boot", lambda self: None)
    real = rank._fastest_layer_ms
    monkeypatch.setattr(rank, "_fastest_layer_ms",
                        lambda key, ms, path=None: real(key, ms, str(tmp_path / "layer-ms.json")))
    import sys
    rank._fastest_layer_ms("cfg %s model" % sys.executable, 0.39)
    engine = rank.Engine("model", 2)
    engine._start_watch([26, 1], None)
    for t in range(4):
        engine._sample(_forward(float(t), 0.1, 168.0))
    assert engine.status()["parts"]["rank0"]["contended"] is True
    assert engine.status()["parts"]["rank0"]["ref_ms"] == 10.14


def test_watch_without_calibration_uses_the_fastest_step_seen():
    w = rank._Watch(None, factor=3.0, n=2)
    assert [w.add(ms) for ms in (40.0, 20.0, 70.0, 70.0, 70.0, 10.0, 70.0)] == [
        False, False, False, True, False, False, False]  # trips once per slow run
    assert w.ref == 10.0


def test_watch_ignores_sub_ms_ratios():
    """loopback recv wait went 0.07 -> 0.33 ms (4.9x): noise, not contention."""
    w = rank._Watch(None, factor=3.0, n=2)
    assert not any(w.add(ms) for ms in (0.07, 0.33, 0.33, 0.33, 4.0, 4.0))
    assert [w.add(ms) for ms in (6.0, 6.0)] == [False, True]


def test_stream_completes_every_recv_on_the_host_before_gpu_work(monkeypatch):
    """A GPU queue must never wait on the network: rank 0's Metal command
    buffer waited on recv_like while the Linux rank ran a 15-layer prefill and
    macOS killed it (kIOGPUCommandBufferCallbackErrorTimeout); the Vulkan
    watchdog fires the same way. So _stream evaluates every recv_like result
    on the host, also without timing marks. Prefill all_gathers stay lazy."""
    evald = []
    dist = SimpleNamespace(recv_like=lambda x, *a, **k: ("recv", x),
                           send=lambda x, *a, **k: ("send", x),
                           all_gather=lambda x, *a, **k: ("gather", x))
    mx = SimpleNamespace(distributed=dist, eval=lambda *a: evald.extend(a))

    def stream_generate(model, tokenizer, prompt, **kw):
        h = mx.distributed.recv_like("h0", 1)  # prefill forward on rank 0
        mx.distributed.all_gather(h)
        yield SimpleNamespace(text="a")

    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(stream_generate=stream_generate))
    assert [r.text for r in rank._stream(None, None, [1], 4)] == ["a"]
    assert ("recv", "h0") in evald
    assert not [a for a in evald if isinstance(a, tuple) and a[0] == "gather"]
    assert dist.recv_like("x") == ("recv", "x")  # original ops restored


def test_stream_without_marks_forces_only_the_recv_in_decode_steps(monkeypatch):
    """Without a marks list (rank 1 on a request without timing) a decode forward evaluates
    its recv_like on the host and nothing else: forcing send and all_gather every step
    serialises the forward, which only a timing or watch sample is meant to pay for."""
    evald = []
    dist = SimpleNamespace(recv_like=lambda x, *a, **k: ("recv", x),
                           send=lambda x, *a, **k: ("send", x),
                           all_gather=lambda x, *a, **k: ("gather", x))
    mx = SimpleNamespace(distributed=dist, eval=lambda *a: evald.extend(a))

    def stream_generate(model, tokenizer, prompt, **kw):
        for step in range(3):  # prefill, then two decode forwards
            h = mx.distributed.recv_like("h%d" % step, 1)
            mx.distributed.send("o%d" % step, 0)
            mx.distributed.all_gather(h)
            yield SimpleNamespace(text=str(step))

    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(stream_generate=stream_generate))
    assert [r.text for r in rank._stream(None, None, [1], 4)] == ["0", "1", "2"]
    assert evald == [("recv", "h0"), ("recv", "h1"), ("recv", "h2")]


@pytest.mark.parametrize("method", ["generate", "score"])
@pytest.mark.parametrize("first_fails", [False, True])
def test_completed_request_does_not_wait_for_later_inference(monkeypatch, method, first_fails):
    mx = SimpleNamespace(eval=lambda *a: None)
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    model = SimpleNamespace(model=None, parameters=dict)
    monkeypatch.setitem(sys.modules, "mlx_lm.utils", SimpleNamespace(load=lambda ref, lazy: (model, object())))
    first_started, finish_first = threading.Event(), threading.Event()
    second_started, finish_second = threading.Event(), threading.Event()

    def inference(self, value, *args):
        if value == [1]:
            first_started.set()
            assert finish_first.wait(5)
            if first_fails:
                raise ValueError("first inference failed")
        else:
            second_started.set()
            assert finish_second.wait(5)
        return {"tokens": value}

    monkeypatch.setattr(rank.Engine, "_generate", inference)
    monkeypatch.setattr(rank.Engine, "_score", inference)
    engine = rank.Engine("test-model", 1)
    results = {}
    call = getattr(engine, method)
    first = threading.Thread(target=lambda: results.update(first=call([1])))
    second = threading.Thread(target=lambda: results.update(second=call([2])))
    try:
        first.start()
        assert first_started.wait(2)
        second.start()
        deadline = time.monotonic() + 2
        while engine._jobs.empty() and time.monotonic() < deadline:
            time.sleep(0.001)
        assert not engine._jobs.empty()
        finish_first.set()
        assert second_started.wait(2)
        first.join(1)
        assert not first.is_alive(), "completed request waited for later inference"
        assert second.is_alive()
        expected = {"error": "ValueError: first inference failed"} if first_fails else {"tokens": [1]}
        assert results["first"] == expected
    finally:
        finish_first.set()
        finish_second.set()
        first.join(5)
        if second.ident is not None:
            second.join(5)
    assert results["second"] == {"tokens": [2]}


def test_init_ring_retries_until_the_peer_is_listening():
    """Each rank queues for its own GPU turn, so rank 1 can get its turn
    before rank 0 is listening (found live: [ring] Couldn't connect, 111,
    rank 1 died while rank 0 still waited). It must keep trying."""
    calls = []

    class FakeDistributed:
        def init(self, backend):
            calls.append(backend)
            if len(calls) < 3:
                raise RuntimeError("[ring] Couldn't connect (error: %d)" % errno.ECONNREFUSED)
            return "group"

    assert rank._init_ring(SimpleNamespace(distributed=FakeDistributed()), wait_s=5, pause_s=0) == "group"
    assert calls == ["ring"] * 3


def test_init_ring_gives_up_after_the_wait_and_ignores_other_errors(monkeypatch):
    class Refusing:
        def init(self, backend):
            raise RuntimeError("[ring] Couldn't connect (error: %d)" % errno.ECONNREFUSED)

    ticks = iter(range(100))
    monkeypatch.setattr(rank.time, "monotonic", lambda: next(ticks))
    with pytest.raises(RuntimeError, match="Couldn't connect"):
        rank._init_ring(SimpleNamespace(distributed=Refusing()), wait_s=3, pause_s=0)

    class Broken:
        def init(self, backend):
            raise RuntimeError("bad hostfile")

    with pytest.raises(RuntimeError, match="bad hostfile"):
        rank._init_ring(SimpleNamespace(distributed=Broken()), wait_s=5, pause_s=0)


@pytest.mark.parametrize("eno", [errno.EHOSTUNREACH, errno.ETIMEDOUT])
def test_init_ring_retries_transient_connect_errnos(eno):
    """A wlan/Tailscale neighbour whose route or ARP resolves late produces
    EHOSTUNREACH (113)/ETIMEDOUT (60, 110), not ECONNREFUSED - and a
    sleeping peer answers them the same way until it wakes. Every
    'Couldn't connect' retries inside the wait window."""
    calls = []

    class Waking:
        def init(self, backend):
            calls.append(backend)
            if len(calls) < 3:
                raise RuntimeError("[ring] Couldn't connect (error: %d)" % eno)
            return "group"

    assert rank._init_ring(SimpleNamespace(distributed=Waking()), wait_s=5, pause_s=0) == "group"
    assert calls == ["ring"] * 3


def test_init_ring_gives_up_on_a_persistent_connect_errno(monkeypatch):
    """The retry is bounded: a connect errno that outlasts the wait window
    still raises."""
    class NoRoute:
        def init(self, backend):
            raise RuntimeError("[ring] Couldn't connect (error: %d)" % errno.EHOSTUNREACH)

    ticks = iter(range(100))
    monkeypatch.setattr(rank.time, "monotonic", lambda: next(ticks))
    with pytest.raises(RuntimeError, match=str(errno.EHOSTUNREACH)):
        rank._init_ring(SimpleNamespace(distributed=NoRoute()), wait_s=3, pause_s=0)

def test_init_ring_retries_on_this_platforms_econnrefused(monkeypatch):
    """ECONNREFUSED is 111 on Linux and 61 on macOS; the retry must follow the platform's value."""
    monkeypatch.setattr(rank.errno, "ECONNREFUSED", 61)
    calls = []

    class Mac:
        def init(self, backend):
            calls.append(backend)
            if len(calls) < 2:
                raise RuntimeError("[ring] Couldn't connect (error: 61)")
            return "group"

    assert rank._init_ring(SimpleNamespace(distributed=Mac()), wait_s=5, pause_s=0) == "group"


def test_an_explicit_split_watchdog_reads_the_same_key_the_calibration_wrote(tmp_path, monkeypatch):
    """_measured_split stores its reference under 'cfg <python> <model>' (config-only timing); the explicit-split
    watchdog fallback must read that same key, or a fresh calibrate-then---split serve flags nothing (review)."""
    import json
    import sys
    import threading
    from omarchy_cluster import rank
    monkeypatch.setenv("HOME", str(tmp_path))
    store = tmp_path / ".local/state/omarchy-cluster"
    store.mkdir(parents=True)
    (store / "layer-ms.json").write_text(json.dumps({"cfg %s m" % sys.executable: 1.5}))
    eng = object.__new__(rank.Engine)
    eng.model_ref = "m"
    eng._status = {"split": None, "layer_ms": None, "parts": {}, "events": []}
    eng._status_lock = threading.Lock()
    eng._start_watch([24, 24], None)
    assert eng._watch["rank0"].ref == 24 * 1.5


def test_share_token_broadcast_path_sends_instead_of_gathering(monkeypatch):
    """Negotiated broadcast (eager 2-rank): rank 0 sends its token and the
    follower recv_likes it - no all_gather exchange, so the sender's
    next-step compute overlaps the wire flight."""
    import sys
    from omarchy_cluster import rank

    calls = []

    class _Arr:
        def reshape(self, s):
            return self

        def astype(self, dt):
            calls.append(("astype", dt))
            return self

        def __getitem__(self, sl):
            return self

    dist = SimpleNamespace(
        send=lambda x, dst: calls.append(("send", dst)) or x,
        recv_like=lambda x, src: calls.append(("recv_like", src)) or x,
        all_gather=lambda x: calls.append("all_gather") or x)
    mx = SimpleNamespace(
        distributed=dist,
        depends=lambda a, _b: a,
        eval=lambda *a: None,
        zeros=lambda shape, dtype=None: _Arr(),
        float32="f32", int32="i32")
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)

    class _LM:
        def __init__(self, inner):
            self.model = inner
            self.lm_head = object()

        def __contains__(self, k):
            return hasattr(self, k)

    inner = SimpleNamespace(pipeline_rank=0, pipeline_size=2)
    model = _LM(inner)

    rank._share_token(model, eager=True, bcast=True)
    assert hasattr(model, "omarchy_share")
    model.omarchy_share(_Arr())
    assert ("send", 1) in calls and "all_gather" not in calls

    calls.clear()
    inner.pipeline_rank = 1
    rank._share_token(model, eager=True, bcast=True, rank=1)
    assert model.omarchy_follow is True
    model.omarchy_follow_sampler(None)
    assert ("recv_like", 0) in calls and "all_gather" not in calls

    calls.clear()
    rank._share_token(model, eager=True, bcast=False, rank=1)
    model.omarchy_follow_sampler(None)
    assert "all_gather" in calls  # unnegotiated peer keeps the exchange


def test_share_token_broadcast_relays_on_nrank(monkeypatch):
    """A >2-rank ring relays the token hop-to-hop: rank 1 in a size-4 ring
    recv_likes from rank 0 and forwards to rank 2."""
    import sys
    from omarchy_cluster import rank

    calls = []

    class _Arr:
        def reshape(self, s):
            return self

        def astype(self, dt):
            return self

        def __getitem__(self, sl):
            return self

    dist = SimpleNamespace(
        send=lambda x, dst: calls.append(("send", dst)) or x,
        recv_like=lambda x, src: calls.append(("recv_like", src)) or x,
        all_gather=lambda x: calls.append("all_gather") or x)
    mx = SimpleNamespace(
        distributed=dist,
        depends=lambda a, _b: a,
        eval=lambda *a: None,
        zeros=lambda shape, dtype=None: _Arr(),
        float32="f32", int32="i32")
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)

    class _LM:
        def __init__(self, inner):
            self.model = inner
            self.lm_head = object()

        def __contains__(self, k):
            return hasattr(self, k)

    inner = SimpleNamespace(pipeline_rank=1, pipeline_size=4)
    model = _LM(inner)
    rank._share_token(model, eager=True, bcast=True, rank=1, size=4)
    model.omarchy_follow_sampler(None)
    assert ("recv_like", 0) in calls and ("send", 2) in calls
    assert "all_gather" not in calls

    calls.clear()
    rank._share_token(model, eager=True, bcast=True, rank=3, size=4)
    model.omarchy_follow_sampler(None)
    assert calls == [("recv_like", 2)]  # last rank terminates the relay


def test_share_token_lazy_ring_bcast_installs_relay_head(monkeypatch):
    """Lazy ring (eager=False): with negotiated bcast the follower's
    one-hot head recv_likes the token from the previous rank and relays
    it onward - the collective lives inside head(h) via depends ordering,
    and the attr is recorded for _stream's step marks."""
    import sys
    from omarchy_cluster import rank

    calls = []

    class _Arr:
        def __init__(self, shape=(1,), val=0):
            self.shape = shape

        def __getitem__(self, sl):
            return self

        def astype(self, dt):
            return self

        def __eq__(self, other):
            return _Arr(self.shape)

        __hash__ = None

    dist = SimpleNamespace(
        _omarchy_bcast=True,
        send=lambda x, dst: calls.append(("send", dst)) or x,
        recv_like=lambda x, src: calls.append(("recv_like", src)) or x,
        all_gather=lambda x: calls.append("all_gather") or x)
    mx = SimpleNamespace(
        distributed=dist,
        depends=lambda a, _b: a,
        eval=lambda *a: None,
        zeros=lambda shape, dtype=None: _Arr(shape),
        arange=lambda n: _Arr((n,)),
        broadcast_to=lambda x, shape: _Arr(shape),
        float32="f32", int32="i32")
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)

    class _LM:
        def __init__(self, inner):
            self.model = inner
            self.lm_head = SimpleNamespace(weight=_Arr((50, 8)))

        def __contains__(self, k):
            return hasattr(self, k)

    inner = SimpleNamespace(pipeline_rank=2, pipeline_size=4)
    model = _LM(inner)
    rank._share_token(model, eager=False, rank=2, size=4)
    assert callable(model._omarchy_bcast_head)
    head = model.lm_head  # swapped
    head(_Arr((1, 3)))
    assert ("recv_like", 1) in calls and ("send", 3) in calls
    assert "all_gather" not in calls

    calls.clear()
    inner3 = SimpleNamespace(pipeline_rank=3, pipeline_size=4)
    model3 = _LM(inner3)
    rank._share_token(model3, eager=False, rank=3, size=4)
    model3.lm_head(_Arr((1, 3)))
    assert calls == [("recv_like", 2)]  # last rank terminates the relay


def test_bcast_capability_barrier_decodes_flag_count(monkeypatch):
    """The load-time all_sum doubles as negotiation: payload 1.0 + flag per
    capable rank. All capable -> _omarchy_bcast set; any old peer (no
    lift) -> unset, and both sides still ran the identical collective."""
    import sys
    from omarchy_cluster import rank

    class _Val:
        def __init__(self, v):
            self.v = v

        def item(self):
            return self.v

    for total, size, want in (
            (4.0 + 4 * rank._BCAST_FLAG, 4, True),   # all new
            (4.0 + 3 * rank._BCAST_FLAG, 4, False),  # one old peer
            (2.0 + 2 * rank._BCAST_FLAG, 2, True)):
        seen = {}
        dist = SimpleNamespace(
            all_sum=lambda a, stream=None: _Val(total))
        mx = SimpleNamespace(
            distributed=dist,
            array=lambda v, dtype=None: v,
            float32="f32", cpu="cpu",
            eval=lambda *a: seen.setdefault("eval", True))
        monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=mx))
        monkeypatch.setitem(sys.modules, "mlx.core", mx)
        group = SimpleNamespace(size=lambda: size)  # no peer_bcast -> env pref
        monkeypatch.delenv("OMARCHY_BCAST", raising=False)
        monkeypatch.delenv("OMARCHY_TCP_BCAST", raising=False)
        rank._bcast_capability_barrier(mx, group)
        assert dist._omarchy_bcast is want, (total, size)
        assert dist._omarchy_wire_bf16 is False
        assert seen["eval"]


def test_share_token_lazy_bcast_head_dispatches_through_attr(monkeypatch):
    """_stream step-marks by wrapping model._omarchy_bcast_head AFTER the
    head is already installed in lm_head - so the installed head must
    resolve the attr at call time, or the wrap is dead code."""
    import sys
    from omarchy_cluster import rank

    calls = []

    class _Arr:
        def __init__(self, shape=(1,)):
            self.shape = shape

        def __getitem__(self, sl):
            return self

        def astype(self, dt):
            return self

        def __eq__(self, other):
            return _Arr(self.shape)

        __hash__ = None

    dist = SimpleNamespace(
        _omarchy_bcast=True,
        send=lambda x, dst: x,
        recv_like=lambda x, src: x,
        all_gather=lambda x: x)
    mx = SimpleNamespace(
        distributed=dist,
        depends=lambda a, _b: a,
        zeros=lambda shape, dtype=None: _Arr(shape),
        arange=lambda n: _Arr((n,)),
        broadcast_to=lambda x, shape: _Arr(shape),
        float32="f32", int32="i32")
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)

    class _LM:
        def __init__(self, inner):
            self.model = inner
            self.lm_head = SimpleNamespace(weight=_Arr((50, 8)))

        def __contains__(self, k):
            return hasattr(self, k)

    model = _LM(SimpleNamespace(pipeline_rank=1, pipeline_size=4))
    rank._share_token(model, eager=False, rank=1, size=4)

    # what _stream's timed_steps wrap does: swap the attr for a wrapper
    real = model._omarchy_bcast_head
    model._omarchy_bcast_head = lambda h: calls.append("marked") or real(h)
    model.lm_head(_Arr((1, 3)))
    assert calls == ["marked"]  # wrap is live, not dead code


def test_share_token_bcast_sends_int32_not_float32(monkeypatch):
    """Token ids are int32 on the broadcast wire: under OMARCHY_WIRE_BF16
    an f32 send gets downcast to bf16 and ids >256 corrupt (1001 -> 1000)."""
    import sys
    from omarchy_cluster import rank

    sent = []

    class _Arr:
        def __init__(self, dtype="i64"):
            self.dtype = dtype

        def reshape(self, shape):
            return self

        def astype(self, dt):
            a = _Arr(); a.dtype = dt
            return a

        def __getitem__(self, sl):
            return self

        __hash__ = None

    dist = SimpleNamespace(
        send=lambda x, dst: sent.append(x.dtype) or x,
        recv_like=lambda x, src: x,
        all_gather=lambda x: x)
    mx = SimpleNamespace(
        distributed=dist,
        depends=lambda a, _b: a,
        zeros=lambda shape, dtype=None: _Arr(dtype),
        float32="f32", int32="i32")
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)

    class _LM:
        def __init__(self, inner):
            self.model = inner
            self.lm_head = SimpleNamespace(weight=_Arr((50, 8)))

        def __contains__(self, k):
            return hasattr(self, k)

    model = _LM(SimpleNamespace(pipeline_rank=0, pipeline_size=4))
    rank._share_token(model, eager=True, rank=0, size=4, bcast=True)
    model.omarchy_share(_Arr())
    assert sent == ["i32"]


def test_capability_fraction_never_moves_the_streamed_count():
    """The flags live below round(): an old peer decoding
    int(round(total)) sees exactly the streamed-layer sum for every
    negotiated size <= 31."""
    from omarchy_cluster import rank

    for size in (2, 4, 8, 15, 31):
        for streamed in (0, 7, 128):
            total = streamed + size * rank._BCAST_FLAG
            assert int(round(total)) == streamed
            assert rank._capable_counts(total) == (size, 0)
    # mixed version: n_capable < size reads through identically
    assert rank._capable_counts(4 + 2 * rank._BCAST_FLAG) == (2, 0)
    # bf16 flag occupies the low bits without disturbing the bcast count
    total = 4 + 4 * rank._BCAST_FLAG + 3 * rank._WIRE_BF16_FLAG
    assert int(round(total)) == 4
    assert rank._capable_counts(total) == (4, 3)


def _forward_bcast(t0, wait_ms, own_ms):
    """rank 0 marks under negotiated broadcast: boundary h is send, not
    all_gather."""
    t1 = t0 + wait_ms / 1000
    t2 = t1 + own_ms / 1000
    return [("token", t0), ("recv_like<", t0), ("recv_like>", t1),
            ("send<", t2), ("send>", t2 + 0.0002)]


def test_sample_accepts_the_broadcast_send_boundary(monkeypatch):
    """Broadcast replaces the forward-ending all_gather with send; the
    contention watchdog must still read the step."""
    monkeypatch.setattr(rank.Engine, "_boot", lambda self: None)
    engine = rank.Engine("model", 2)
    engine._start_watch([26, 1], [0.5, 8.0])
    engine._sample(_forward_bcast(0.0, 4.0, 17.0))
    parts = engine.status()["parts"]
    assert parts["rank0"]["last_ms"] == 17.0
    assert parts["rank1+"]["last_ms"] == 4.0


def test_bcast_capability_barrier_decodes_wire_bf16_flag(monkeypatch):
    """The bf16 preference rides the low bits of the same all_sum: only
    when every rank lifts it does the wire go bf16."""
    import sys
    from omarchy_cluster import rank

    class _Val:
        def __init__(self, v):
            self.v = v

        def item(self):
            return self.v

    F_B, F_W = rank._BCAST_FLAG, rank._WIRE_BF16_FLAG
    for total, want_bcast, want_bf16 in (
            (4 + 4 * F_B + 4 * F_W, True, True),
            (4 + 4 * F_B + 3 * F_W, True, False),
            (4 + 3 * F_B + 3 * F_W, False, False)):
        dist = SimpleNamespace(all_sum=lambda a, stream=None: _Val(total))
        mx = SimpleNamespace(
            distributed=dist,
            array=lambda v, dtype=None: v,
            float32="f32", cpu="cpu",
            eval=lambda *a: None)
        monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=mx))
        monkeypatch.setitem(sys.modules, "mlx.core", mx)
        monkeypatch.delenv("OMARCHY_BCAST", raising=False)
        monkeypatch.delenv("OMARCHY_TCP_BCAST", raising=False)
        rank._bcast_capability_barrier(mx, SimpleNamespace(size=lambda: 4))
        assert dist._omarchy_bcast is want_bcast
        assert dist._omarchy_wire_bf16 is want_bf16

def test_stream_mtp_swaps_lazy_head_for_dummy_and_restores(monkeypatch):
    """4-rank lazy ring, follower under MTP: the swapped lm_head's token
    recv has no rank-0 partner once the share sampler is off - _stream
    must hold a no-collective dummy for the job and restore after."""
    import sys
    from omarchy_cluster import rank

    calls = []

    class _Arr:
        def __init__(self, shape=(1,)):
            self.shape = shape

        def __getitem__(self, sl):
            return self

        def astype(self, dt):
            return self

        def __eq__(self, other):
            return _Arr(self.shape)

        __hash__ = None

    dist = SimpleNamespace(
        _omarchy_bcast=True,
        send=lambda x, dst: calls.append(("send", dst)) or x,
        recv_like=lambda x, src: calls.append(("recv_like", src)) or x,
        all_gather=lambda x: calls.append("all_gather") or x)
    mx = SimpleNamespace(
        distributed=dist,
        depends=lambda a, _b: a,
        eval=lambda *a: None,
        zeros=lambda shape, dtype=None: _Arr(shape),
        arange=lambda n: _Arr((n,)),
        broadcast_to=lambda x, shape: _Arr(shape),
        float32="f32", int32="i32")

    class _LM(dict):
        # nn.Module inherits dict and is unhashable: the restoration record
        # must not key on it.
        def __init__(self, inner):
            self.model = inner
            self.lm_head = SimpleNamespace(weight=_Arr((50, 8)))

        def __contains__(self, k):
            return hasattr(self, k)

    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)

    model = _LM(SimpleNamespace(pipeline_rank=1, pipeline_size=4))
    rank._share_token(model, eager=False, rank=1, size=4)
    real_head = model.lm_head  # the collective bcast head thunk
    assert callable(model._omarchy_head_slot[0].lm_head)

    class _Draft:
        supports_pipeline = True

    model.mtp_draft = _Draft()

    def stream_generate(model, tokenizer, prompt, **kw):
        assert kw["draft_model"] is model.mtp_draft
        assert kw["num_draft_tokens"] == 4
        assert kw["sampler"] is None  # follower: no sampling under MTP
        calls.append("forward")
        model.lm_head(_Arr((4, 8)))   # the verify forward's head call
        yield SimpleNamespace(text="t")

    monkeypatch.setitem(sys.modules, "mlx_lm",
                        SimpleNamespace(stream_generate=stream_generate))
    assert [r.text for r in
            rank._stream(model, None, [1], 4, num_draft_tokens=4)] == ["t"]
    assert calls == ["forward"]  # no send/recv_like/all_gather in the head
    assert model.lm_head is real_head  # restored for non-MTP jobs


def test_stream_mtp_leaves_rank0_head_alone(monkeypatch):
    """Rank 0 keeps its real lm_head under MTP - it argmaxes the verify
    batch locally; only followers get the dummy."""
    import sys
    from omarchy_cluster import rank

    class _Arr:
        def __init__(self, shape=(1,)):
            self.shape = shape

    mx = SimpleNamespace(
        distributed=SimpleNamespace(
            recv_like=lambda x, *a, **k: x,
            send=lambda x, *a, **k: x,
            all_gather=lambda x, *a, **k: x),
        eval=lambda *a: None)

    inner = SimpleNamespace(pipeline_rank=0, pipeline_size=4)
    real_head = object()
    model = SimpleNamespace(model=inner, lm_head=real_head)
    # a stray slot record (e.g. from a previous non-MTP install) must not
    # cause rank 0's real head to be swapped out
    model._omarchy_head_slot = (model, "lm_head")

    class _Draft:
        supports_pipeline = True

    model.mtp_draft = _Draft()

    def stream_generate(model, tokenizer, prompt, **kw):
        yield SimpleNamespace(text="t")

    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setitem(sys.modules, "mlx_lm",
                        SimpleNamespace(stream_generate=stream_generate))
    assert [r.text for r in
            rank._stream(model, None, [1], 4, num_draft_tokens=4)] == ["t"]
    assert model.lm_head is real_head


def test_stream_mtp_does_not_force_eval_ring_ops(monkeypatch):
    """With a draft model there is no per-forward all_gather boundary, so
    the marks sampler must not force-eval every ring op every step."""
    import sys
    from omarchy_cluster import rank

    evald = []
    mx = SimpleNamespace(
        distributed=SimpleNamespace(
            recv_like=lambda x, *a, **k: ("recv", x),
            send=lambda x, *a, **k: ("send", x),
            all_gather=lambda x, *a, **k: ("gather", x)),
        eval=lambda *a: evald.extend(a))

    inner = SimpleNamespace(pipeline_rank=0, pipeline_size=4)
    model = SimpleNamespace(model=inner)

    class _Draft:
        supports_pipeline = True

    model.mtp_draft = _Draft()

    def stream_generate(model, tokenizer, prompt, **kw):
        for step in range(2):  # two verify forwards, K+1 rows each
            h = mx.distributed.recv_like("h%d" % step, 1)
            mx.distributed.send("o%d" % step, 0)
            yield SimpleNamespace(text=str(step))

    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setitem(sys.modules, "mlx_lm",
                        SimpleNamespace(stream_generate=stream_generate))
    marks = []
    assert [r.text for r in rank._stream(
        model, None, [1], 4, marks=marks, num_draft_tokens=4)] == ["0", "1"]
    # recv_like's host eval still runs; no sampled-step force-evals and no
    # ring-op marks (only _stream's own start/token stamps)
    assert evald == [("recv", "h0"), ("recv", "h1")]
    assert [n for n, _ in marks] == ["start", "token", "token"]


def test_boot_error_keeps_full_traceback(monkeypatch):
    """str(e) alone loses the failing file/frame - a nested boot failure
    must leave the innermost frame readable in engine._error."""
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=SimpleNamespace()))
    monkeypatch.setitem(sys.modules, "mlx.core", SimpleNamespace())

    def _boom_inner():
        raise RuntimeError("Unable to read from file.")

    def _init_group(*a, **k):
        return _boom_inner()

    monkeypatch.setattr(rank, "_init_group", _init_group)

    eng = rank.Engine.__new__(rank.Engine)
    eng._dist_cleanup = lambda: None
    eng.ready = threading.Event()
    eng.world = 2
    eng.dist_cfg = None
    eng.model_ref = "m"
    eng.counts = None
    eng._boot()
    assert eng.ready.is_set()
    assert "RuntimeError: Unable to read from file." in eng._error
    assert "_boom_inner" in eng._error
    assert "test_rank.py" in eng._error


def test_raise_nofile_lifts_soft_capped_by_hard(monkeypatch):
    calls = []

    def fake_resource(soft, hard):
        return SimpleNamespace(
            RLIMIT_NOFILE=7,
            getrlimit=lambda r: (soft, hard),
            setrlimit=lambda r, lim: calls.append(lim))

    # below the target: raise to it
    monkeypatch.setitem(sys.modules, "resource", fake_resource(256, 100000))
    assert rank._raise_nofile() == 8192
    assert calls == [(8192, 100000)]
    calls.clear()
    # hard limit below the target: capped by it
    monkeypatch.setitem(sys.modules, "resource", fake_resource(256, 4096))
    assert rank._raise_nofile() == 4096
    assert calls == [(4096, 4096)]
    calls.clear()
    # an already-high soft limit is never lowered
    monkeypatch.setitem(sys.modules, "resource", fake_resource(9000, 100000))
    assert rank._raise_nofile() == 8192
    assert calls == []


def test_raise_nofile_leaves_recursion_limit_alone(monkeypatch):
    monkeypatch.setattr(rank.sys, "getrecursionlimit", lambda: 1000)
    monkeypatch.setattr(rank.sys, "setrecursionlimit",
                        lambda n: (_ for _ in ()).throw(AssertionError(
                            "_raise_nofile must not touch the recursion limit")))
    assert rank._raise_nofile() is not None


def test_deep_tree_frames_raises_and_restores():
    original = sys.getrecursionlimit()
    sys.setrecursionlimit(1500)
    try:
        with rank._deep_tree_frames(8000):
            assert sys.getrecursionlimit() == 8000
        assert sys.getrecursionlimit() == 1500
    finally:
        sys.setrecursionlimit(original)


def test_deep_tree_frames_restores_on_exception():
    original = sys.getrecursionlimit()
    sys.setrecursionlimit(1500)
    try:
        with rank._deep_tree_frames(8000):
            raise ValueError("boom")
    except ValueError:
        pass
    finally:
        assert sys.getrecursionlimit() == 1500
        sys.setrecursionlimit(original)


def test_raise_nofile_survives_missing_or_failing_resource(monkeypatch):
    # resource is a Unix module - a platform without it must not kill startup
    monkeypatch.delitem(sys.modules, "resource", raising=False)
    monkeypatch.setitem(sys.modules, "resource", None)
    assert rank._raise_nofile() is None

    def _fail(r):
        raise OSError("nope")

    monkeypatch.setitem(sys.modules, "resource", SimpleNamespace(
        RLIMIT_NOFILE=7, getrlimit=_fail))
    assert rank._raise_nofile() is None


def test_raise_nofile_handles_negative_rlim_infinity(monkeypatch):
    """RLIM_INFINITY is -1 on some platforms/stubs: a -1 hard limit means
    uncapped, not 'cap at -1', and an infinite soft limit is left alone."""
    calls = []

    def fake_resource(soft, hard):
        return SimpleNamespace(
            RLIMIT_NOFILE=7, RLIM_INFINITY=-1,
            getrlimit=lambda r: (soft, hard),
            setrlimit=lambda r, lim: calls.append(lim))

    # hard == RLIM_INFINITY (-1): raise to the target, hard untouched
    monkeypatch.setitem(sys.modules, "resource", fake_resource(256, -1))
    assert rank._raise_nofile() == 8192
    assert calls == [(8192, -1)]
    calls.clear()
    # soft == RLIM_INFINITY (-1): already unlimited, never re-set
    monkeypatch.setitem(sys.modules, "resource", fake_resource(-1, -1))
    assert rank._raise_nofile() == 8192
    assert calls == []


def _index(tmp_path, weight_map):
    (tmp_path / "config.json").write_text('{"model_type": "ergo"}')
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))


def test_rank_shard_files_selects_this_ranks_layers_and_tables():
    wm = {"tok_embeddings.weight": "s1", "output.weight": "s1", "layers.0.w": "s2", "layers.1.w": "s3",
          "layers.2.w": "s4", "layers.3.w": "s4", "layers.4.w": "s5"}
    # rank order: rank 0 runs the last layers; counts (2, 2, 1) -> rank 1 holds layers 1-2
    assert rank._rank_shard_files(wm, (2, 2, 1), 1, pruned=True) == {"s3", "s4"}
    assert rank._rank_shard_files(wm, (2, 2, 1), 1, pruned=False) == {"s1", "s3", "s4"}
    assert rank._rank_shard_files(wm, (2, 2, 1), 0, pruned=True) == {"s1", "s4", "s5"}  # head rank keeps the tables
    assert rank._rank_shard_files(wm, (2, 2, 1), 2, pruned=True) == {"s1", "s2"}  # embed rank too


def test_rank_files_dir_links_only_this_ranks_shards(tmp_path):
    """The M5 Max, 2026-12-07: a rank with layers 27-36 staged locally and the other 42 shards as symlinks into an
    unmounted NFS tree died in load_model opening shard 8 (the lazy load reads every file's header). The rank
    loads from a directory that holds its json files and only the shards it needs."""
    wm = {"tok_embeddings.weight": "s1", "layers.0.w": "s2", "layers.1.w": "s3", "layers.2.w": "s4"}
    _index(tmp_path, wm)
    for n in ("s1", "s3", "s4"):
        (tmp_path / n).write_bytes(b"x")
    (tmp_path / "s2").symlink_to(tmp_path / "gone" / "s2")  # dangling, like /mnt/qnap unmounted
    out = rank._rank_files_dir(str(tmp_path), {"s3", "s4"})
    try:
        names = sorted(os.listdir(out))
        assert names == ["config.json", "model.safetensors.index.json", "s3", "s4"]
        assert os.path.isfile(os.path.join(out, "s3")) and os.path.islink(os.path.join(out, "s3"))
    finally:
        import shutil
        shutil.rmtree(out)
    assert (tmp_path / "s3").exists()  # the real shard is untouched


def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode())
    try:
        with urllib.request.urlopen(req, timeout=2) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _serve(engine):
    rank.EngineHandler.engine = engine
    server = ThreadingHTTPServer(("127.0.0.1", 0), rank.EngineHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.mark.parametrize("max_tokens", [0, -3, "abc", None, float("inf")])
def test_generate_refuses_bad_max_tokens_before_calling_the_engine(max_tokens):
    """max_tokens <= 0 used to reach _stream, which yields nothing, leaving
    response=None -> AttributeError: a dropped connection, not an answer. A
    non-numeric or null value died in int() the same way."""
    asked = []
    engine = SimpleNamespace(
        generate=lambda *a, **kw: asked.append(kw.get("max_tokens")) or {"text": "ok"})
    server = _serve(engine)
    try:
        url = "http://127.0.0.1:%d/generate" % server.server_port
        code, body = _post(url, {"prompt": "hi", "max_tokens": max_tokens})
        assert code == 400
        assert asked == []
    finally:
        server.shutdown()
        server.server_close()


def test_score_refuses_a_limit_past_the_float_range():
    """w71: int(1e999) raises OverflowError, which the (TypeError, ValueError)
    catch missed - the request died without an answer."""
    engine = SimpleNamespace(wait_ready=lambda: None, score=lambda tokens: {"n": len(tokens)})
    server = _serve(engine)
    try:
        url = "http://127.0.0.1:%d/score" % server.server_port
        code, _ = _post(url, {"tokens": [1, 2, 3], "limit": float("inf")})
        assert code == 400
    finally:
        server.shutdown()
        server.server_close()


def test_generate_refuses_bad_num_draft_tokens():
    asked = []
    engine = SimpleNamespace(
        generate=lambda *a, **kw: asked.append(kw) or {"text": "ok"})
    server = _serve(engine)
    try:
        url = "http://127.0.0.1:%d/generate" % server.server_port
        for bad in ("soon", float("inf")):
            code, _ = _post(url, {"prompt": "hi", "num_draft_tokens": bad})
            assert code == 400
            assert asked == []
        code, _ = _post(url, {"prompt": "hi", "num_draft_tokens": 3})
        assert code == 200
        assert asked and asked[-1].get("num_draft_tokens") == 3
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("body", [
    {"tokens": 5},                 # not a list: len() died on an int
    {"tokens": {"a": 1, "b": 2}},  # not a list
    {"tokens": [1, 2, 3], "limit": "x"},   # int("x") died
    {"tokens": [1, 2, 3], "limit": -1},    # sliced the tail off silently
])
def test_score_refuses_malformed_token_fields(body):
    scored = []

    class Tok:
        def encode(self, text, add_special_tokens):
            return [1, 2, 3]

    engine = SimpleNamespace(wait_ready=lambda: None, tok=Tok(),
                             model=SimpleNamespace(args=SimpleNamespace(vocab_size=100)),
                             score=lambda tokens: scored.append(tokens) or {"scored": len(tokens)})
    server = _serve(engine)
    try:
        url = "http://127.0.0.1:%d/score" % server.server_port
        code, _ = _post(url, body)
        assert code == 400
        assert scored == []
    finally:
        server.shutdown()
        server.server_close()


def test_prompt_wait_refuses_non_numeric_after():
    engine = SimpleNamespace(pending_prompt=lambda after: {"id": after or 0})
    server = _serve(engine)
    try:
        url = "http://127.0.0.1:%d/prompt/wait?after=abc" % server.server_port
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                assert False, r.status
        except urllib.error.HTTPError as e:
            assert e.code == 400
    finally:
        server.shutdown()
        server.server_close()
