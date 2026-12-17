"""Multi-rank smoke for opt-in chunked prefill: four real processes, one per rank, joined by real blocking pipes in
the ring's direction (the highest rank runs the first layers, rank 0 the last). Each process installs its own fake
mlx and drives the real rank._stream, so MLX_OMARCHY_PREFILL_CHUNK travels the same path it does on a fleet: env ->
prefill_step_size -> forwards of that many tokens, each one recv, compute, send. A fake forward costs its stage time
scaled by the chunk's share of the prompt on a virtual clock that rides inside the pipe messages (a send is stamped
with the sender's finish time, a recv moves the receiver to max(own clock, stamp)), so the result is exact on any
runner and the schedule model can be held against it with equality instead of jitter bounds. The pipes, the blocking
order and the chunk size are real: a rank that sent before computing, or forwarded the wrong chunk, changes the
number. No GPU, no network, no sleeping."""
import multiprocessing as mp
import os
import queue
import sys
from types import SimpleNamespace

import pytest

from omarchy_cluster import prefill_schedule as ps

STAGES = 4
STAGE_S = 0.2  # seconds a stage takes for the whole prompt
PROMPT = 128
WAIT_S = 60


def _rank_main(rank, barrier, rx, tx, results):
    """One rank: both arms back to back (env unset, then 32), each on a virtual clock that starts at zero."""
    seen = {}
    overhead_s = float(os.environ.get("RING_TEST_OVERHEAD_S", "0"))  # what every forward pays, whatever its size
    clock = [0.0]  # virtual seconds this rank has spent, or waited for its upstream neighbour

    def recv_like(x, *a, **k):
        got, stamp = rx.recv()
        clock[0] = max(clock[0], stamp)
        return got

    def send(x, *a, **k):
        tx.send((x, clock[0]))
        return x

    dist = SimpleNamespace(recv_like=recv_like, send=send, all_gather=lambda x, *a, **k: x)
    mx = SimpleNamespace(distributed=dist, eval=lambda *a: None)

    def stream_generate(model, tokenizer, prompt, **kw):
        step = kw.get("prefill_step_size")
        seen["step"] = step
        for o in range(0, len(prompt), step or 2048):
            n = min(step or 2048, len(prompt) - o)
            # through mx.distributed, the attribute _stream rewraps for the request
            h = mx.distributed.recv_like(n, rank + 1) if rx is not None else n
            clock[0] += overhead_s + STAGE_S * n / len(prompt)
            if tx is not None:
                mx.distributed.send(h, rank - 1)
        yield SimpleNamespace(text="done")

    sys.modules["mlx"] = SimpleNamespace(core=mx)
    sys.modules["mlx.core"] = mx
    sys.modules["mlx_lm"] = SimpleNamespace(stream_generate=stream_generate)
    try:
        from omarchy_cluster import rank as rank_mod
        out = {}
        for arm, env in (("off", None), ("chunked", os.environ.get("RING_TEST_CHUNK", "32"))):
            if env is None:
                os.environ.pop(ps.CHUNK_ENV, None)
            else:
                os.environ[ps.CHUNK_ENV] = env
            barrier.wait(WAIT_S)
            clock[0] = 0.0
            texts = [r.text for r in rank_mod._stream(None, None, list(range(PROMPT)), 1)]
            out[arm] = {"virtual_s": clock[0], "step": seen["step"], "texts": texts}
        results.put((rank, out))
    except BaseException as e:  # a rank that dies must not leave its neighbours blocked until the test times out
        results.put((rank, repr(e)))
        barrier.abort()


def _run_ring():
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(STAGES)
    results = ctx.Queue()
    # link[r] carries rank r+1's output to rank r
    links = [ctx.Pipe(duplex=False) for _ in range(STAGES - 1)]
    procs = []
    for r in range(STAGES):
        rx = links[r][0] if r < STAGES - 1 else None
        tx = links[r - 1][1] if r > 0 else None
        procs.append(ctx.Process(target=_rank_main, args=(r, barrier, rx, tx, results)))
    for p in procs:
        p.start()
    got = {}
    try:
        for _ in range(STAGES):
            r, out = results.get(timeout=WAIT_S)
            got[r] = out
    except queue.Empty:
        pytest.fail("ring did not finish in %d s: %s" % (WAIT_S, sorted(got)))
    finally:
        for p in procs:
            p.join(5)
            if p.is_alive():
                p.terminate()
    return got


@pytest.fixture(scope="module")
def ring():
    got = _run_ring()
    errors = {r: o for r, o in got.items() if isinstance(o, str)}
    assert not errors, errors
    return got


def test_every_rank_runs_the_same_chunk_size(ring):
    """The ring's collectives only line up when every rank forwards the same number of tokens at a time."""
    assert {r: o["off"]["step"] for r, o in ring.items()} == dict.fromkeys(range(STAGES))  # mlx-lm's default
    assert {r: o["chunked"]["step"] for r, o in ring.items()} == dict.fromkeys(range(STAGES), 32)
    assert all(o[arm]["texts"] == ["done"] for o in ring.values() for arm in ("off", "chunked"))


def test_chunking_removes_the_pipeline_bubble_on_a_real_ring(ring):
    """Rank 0 sees the first token last: its clock is the ring's prefill. One pass crosses the four stages in turn
    (4 x 0.2 s); 32-token chunks overlap them, (4 + 4 - 1) / 4 of a stage time."""
    off, chunked = ring[0]["off"]["virtual_s"], ring[0]["chunked"]["virtual_s"]
    assert chunked < 0.7 * off


def test_the_ring_clock_equals_the_schedule_model(ring):
    """The model is only useful if the real ring agrees with it. The virtual clock has no jitter, so it is equal."""
    stages = [STAGE_S] * STAGES
    want_off = ps.simulate(stages, PROMPT, PROMPT)["makespan_s"]
    want_chunked = ps.simulate(stages, PROMPT, 32)["makespan_s"]
    assert want_off == pytest.approx(0.8) and want_chunked == pytest.approx(0.35)
    assert ring[0]["off"]["virtual_s"] == pytest.approx(want_off)
    assert ring[0]["chunked"]["virtual_s"] == pytest.approx(want_chunked)
