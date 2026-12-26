import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from faultnet import Cable, Net, tcp_pair
from test_wire_q6 import MX

from omarchy_cluster import q6_score, rank, roce_distributed, wire


class ScoreMX(MX):
    array = staticmethod(np.array)
    eval = staticmethod(lambda *args: None)
    logsumexp = staticmethod(np.logaddexp.reduce)
    take_along_axis = staticmethod(np.take_along_axis)


@pytest.mark.parametrize("roce", [False, True])
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_panel_projection_matches_batched_q6_on_two_ranks(roce, dtype):
    rng = np.random.default_rng(10)
    xs = [rng.normal(size=(1, 9, 33)).astype(dtype) for _ in range(2)]
    weight = rng.normal(size=(33, 11)).astype(np.float32)
    expected = wire.unpack(wire.pack(xs[0], "q6", ScoreMX), xs[0], "q6", ScoreMX) @ weight
    net = Net(2, cables={(0, 1): Cable()} if roce else {}, max_bytes=[128, 128])
    chain = net.chain(range(2), timeout_s=4)

    def work(i):
        return q6_score.gather_project(
            xs[i], ScoreMX, chain.hop(0, i)._gather_raw_into,
            (lambda h, _: h @ weight) if i == 0 else None, rows=4)

    try:
        if not roce:
            for i in range(2):
                chain.wire(0, i).settimeout(4)
        with ThreadPoolExecutor(max_workers=2) as pool:
            root, follower = list(pool.map(work, range(2)))
        assert follower == []
        assert [p.shape[1] for p in root] == [4, 4, 1]
        np.testing.assert_allclose(np.concatenate(root, axis=1), expected, atol=2e-5, rtol=2e-5)
        for i in range(2):
            counts = chain.hop(0, i).stats
            assert counts.all_gathers == 3
            assert counts.bytes_sent == counts.bytes_recv == wire.wire_nbytes(xs[i].shape, "q6")
    finally:
        chain.close()


def test_score_imports_only_rank_zero_rows_even_on_the_short_panel(monkeypatch):
    x = np.zeros((1, 5, 33), dtype=np.float32)
    root = (np.arange(x.size, dtype=np.float32) - 23).reshape(x.shape)
    root[0, -1, -1] = np.inf
    root_frame = wire.pack(root, "q6", ScoreMX)
    peer_frame = wire.pack(-root, "q6", ScoreMX)
    expected = wire.unpack(root_frame, root, "q6", ScoreMX)
    calls = []
    finishes = []
    decode = wire._q6_unpack

    def seen(frame, shape, dtype, mx):
        finishes.append((frame.shape, shape))
        return decode(frame, shape, dtype, mx)

    def exchange(src, dst):
        stride = root_frame.shape[1]
        n = len(src) // stride
        start = sum(calls)
        calls.append(n)
        assert len(dst) == 2 * len(src)
        dst[:len(src)] = root_frame[start:start + n].tobytes()
        dst[len(src):] = peer_frame[start:start + n].tobytes()

    monkeypatch.setattr(wire, "_q6_unpack", seen)
    panels = q6_score.gather_project(x, ScoreMX, exchange, lambda h, _: h, rows=2)
    assert calls == [2, 2, 1]
    assert finishes == [((n, root_frame.shape[1]), (1, n, 33)) for n in calls]
    assert np.concatenate(panels, axis=1).tobytes() == expected.tobytes()


@pytest.mark.parametrize("wants", [(True, True), (True, False), (False, True)])
def test_panel_schedule_requires_both_hello_capabilities(wants, monkeypatch):
    local = threading.local()
    monkeypatch.setattr(q6_score, "requested", lambda: local.opted_in)
    socks = tcp_pair()

    def connect(i):
        local.opted_in = wants[i]
        return roce_distributed._negotiate_hop(
            socks[i], i, transport="tcp", parallel="pipeline",
            max_bytes=256, path_mtu=1024, gid_index=None, local_ip=None,
            timeout_s=4, shim_loader=None, pipelined=True, wire_bf16=False, bcast=False)

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            groups = list(pool.map(connect, range(2)))
        try:
            for group in groups:
                mx = SimpleNamespace(distributed=SimpleNamespace())
                patch = roce_distributed.install_mx_distributed(group, mx_mod=mx)
                try:
                    assert hasattr(mx.distributed, "_omarchy_q6_score_exchange") == all(wants)
                finally:
                    patch.restore()
                assert not hasattr(mx.distributed, "_omarchy_q6_score_exchange")
        finally:
            for group in groups:
                group.close()
    finally:
        for sock in socks:
            sock.close()


def test_transport_starts_next_panel_during_compute_and_reuses_two_slots():
    x = np.ones((1, 7, 33), dtype=np.float32)
    caller = threading.get_ident()
    next_started = threading.Event()
    slots = []

    def exchange(src, dst):
        assert threading.get_ident() != caller
        slots.append(dst.obj)
        if len(slots) == 2:
            next_started.set()
        dst[:len(src)] = src
        dst[len(src):] = src

    def compute(panel, start):
        assert threading.get_ident() == caller
        if start == 0:
            assert next_started.wait(4), "next exchange must start before this projection completes"
        return panel

    pieces = q6_score.gather_project(x, ScoreMX, exchange, compute, rows=2)
    assert len(pieces) == len(slots) == 4
    assert slots[0] is slots[2] and slots[1] is slots[3] and slots[0] is not slots[1]


def test_head_error_drains_remaining_panels_in_order():
    x = np.ones((1, 7, 33), dtype=np.float32)
    sizes = []

    def exchange(src, dst):
        sizes.append(len(src))
        dst[:len(src)] = src
        dst[len(src):] = src

    def compute(*args):
        raise RuntimeError("head failed")

    with pytest.raises(RuntimeError, match="head failed"):
        q6_score.gather_project(x, ScoreMX, exchange, compute, rows=2)
    assert sizes == [104, 104, 104, 52]


@pytest.mark.parametrize("tied", [True, False])
def test_qwen3_score_preserves_next_token_alignment_and_skips_final_row(tied):
    rng = np.random.default_rng(42)
    tokens = [i % 11 for i in range(q6_score.PANEL_ROWS + 1)]
    x = rng.normal(size=(1, len(tokens), 33)).astype(np.float32)
    weights = rng.normal(size=(33, 11)).astype(np.float32)
    calls = []

    def head(h):
        calls.append(h.shape[1])
        return h @ weights

    class Inner:
        norm = staticmethod(lambda h: h * 0.5)
        embed_tokens = SimpleNamespace(as_linear=head if tied else None)

        def __call__(self, inputs, *, cache, score_finish):
            return score_finish(x)

    def exchange(src, dst):
        dst[:len(src)] = src
        dst[len(src):] = src

    model = SimpleNamespace(model=Inner(), args=SimpleNamespace(tie_word_embeddings=tied),
                            lm_head=None if tied else head)
    pieces = rank._score_q6_panels(model, None, tokens, None, True, exchange, ScoreMX)
    assert calls == [q6_score.PANEL_ROWS]
    hidden = wire.unpack(wire.pack(x, "q6", ScoreMX), x, "q6", ScoreMX)
    lp = (hidden[0, :-1] * 0.5) @ weights
    expected = np.logaddexp.reduce(lp, axis=-1) - lp[np.arange(len(tokens) - 1), tokens[1:]]
    np.testing.assert_allclose(np.concatenate(pieces), expected, atol=2e-5, rtol=2e-5)
