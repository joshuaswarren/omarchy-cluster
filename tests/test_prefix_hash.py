"""Workbook #144 host-path strip: out-of-process chained SHA-256 prompt-prefix hashing,
chunked prefix lookup and run-length null blocks (INTELLECT-4 Appendix C.4)."""
import hashlib
import os
import sys
import threading
import time
import struct

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import prefix_hash as ph


def test_empty_prompt_digest_is_the_seed():
    d = ph.prefix_digest(b"")
    assert d.blocks == 0
    assert d.digest == hashlib.sha256(ph.SEED).hexdigest()


def test_chain_digests_matches_hand_chained_sha256():
    data = b"a" * 10
    got = ph.chain_digests(data, block=4)
    assert len(got) == 3  # 4 + 4 + 2
    prev = hashlib.sha256(ph.SEED).digest()
    want = []
    for chunk in (data[:4], data[4:8], data[8:]):
        h = hashlib.sha256(prev)
        h.update(struct.pack("<I", len(chunk)))
        h.update(chunk)
        prev = h.digest()
        want.append(prev)
    assert got == want


def test_equal_prefixes_hash_equal_and_a_short_block_does_not_alias_a_long_one():
    a = ph.chain_digests(b"x" * 128)
    b = ph.chain_digests(b"x" * 128 + b"tail")
    assert a == b[:len(a)]  # the shared prefix has the same chained digests
    short = ph.chain_digests(b"x" * 4)
    assert short[-1] != a[0]  # a 4-byte block is not the 64-byte block (length is hashed)


def test_changed_byte_changes_every_later_digest():
    a = ph.chain_digests(b"p" * 64 + b"A" * 64)
    b = ph.chain_digests(b"p" * 64 + b"B" * 64)
    assert a[0] == b[0]
    assert a[1] != b[1]


def test_elem_size_views_packed_token_ids():
    ids = list(range(100))
    raw = struct.pack("<%dI" % len(ids), *ids)
    d = ph.prefix_digest(raw, elem_size=4, block=32)
    assert d.blocks == 4  # 32+32+32+4 ids
    assert len(d.digest) == 64


def test_chain_digests_rejects_bad_sizes():
    import pytest
    with pytest.raises(ValueError):
        ph.chain_digests(b"abc", elem_size=3)
    with pytest.raises(ValueError):
        ph.chain_digests(b"abc", block=0)
    with pytest.raises(ValueError):
        ph.chain_digests(b"abc", elem_size=4)  # 3 bytes is not a whole uint32


def test_chunked_prefix_lookup_finds_the_longest_present_prefix():
    present = set(range(37))  # blocks 0..36 cached
    blocks = list(range(100))
    calls = []

    def contains(b):
        calls.append(b)
        return b in present

    assert ph.chunked_prefix_lookup(blocks, contains, chunk=8) == 37
    assert len(calls) < 20  # far fewer than 100: binary search over boundaries + one chunk scan
    assert ph.chunked_prefix_lookup([], contains) == 0
    assert ph.chunked_prefix_lookup(list(range(10)), lambda b: True) == 10
    assert ph.chunked_prefix_lookup(list(range(10)), lambda b: False) == 0


def test_chunked_prefix_lookup_matches_a_linear_scan_for_any_prefix():
    for n in (1, 7, 16, 17, 64):
        for cached in (0, 1, n // 2, n - 1, n):
            present = set(range(cached))
            got = ph.chunked_prefix_lookup(list(range(n)), present.__contains__, chunk=4)
            assert got == cached


def test_rle_null_blocks_round_trips():
    ids = [0, 0, 0, 4, 5, 0, 0, 9, 0]
    enc = ph.rle_null_blocks(ids)
    assert enc == [(0, 3), 4, 5, (0, 2), 9, (0, 1)]
    assert ph.expand_null_blocks(enc) == ids
    assert ph.expand_null_blocks(ph.rle_null_blocks([0] * 34_000)) == [0] * 34_000
    assert ph.rle_null_blocks([]) == []
    try:
        ph.expand_null_blocks([(1, 2)])
    except ValueError:
        pass
    else:
        raise AssertionError("a run of a non-null id must be refused")


def test_prefix_index_reports_reuse_and_evicts():
    idx = ph.PrefixIndex(max_blocks=1000)
    d = ph.chain_digests(b"q" * 256)  # 4 blocks
    assert idx.observe(d) == 0
    assert idx.observe(d) == 4
    grown = d + ph.chain_digests(b"r" * 64, block=64)
    # the longer prompt shares the first 4 blocks (chained, so the first four digests are equal)
    assert idx.observe(list(d) + list(ph.chain_digests(b"r" * 64))) == 4
    assert idx.requests == 3
    snap = idx.snapshot()
    assert snap["reused_blocks"] == 8 and snap["seen_blocks"] == 5


def test_prefix_index_eviction_never_reports_more_than_the_true_prefix():
    # wB1 CHANGES repro: FIFO eviction must not split a digest chain, or the
    # chunked lookup's monotonicity assumption over-reports reuse.
    idx = ph.PrefixIndex(max_blocks=30, chunk=4)
    prompt = ph.chain_digests(b"a" * (30 * 64))  # 30 chained digests
    assert idx.observe(prompt) == 0
    # One new digest pushes past max_blocks; eviction drops the chain's head
    # and must drop the orphaned tail with it.
    idx.observe(ph.chain_digests(b"f" * 64))
    # The prompt's head was evicted, so true contiguous reuse is 0 — not 30.
    assert idx.observe(prompt) == 0


def test_prefix_hasher_queue_is_byte_bounded():
    # Parked prompts are capped at MAX_QUEUED_BYTES; past it submit() hashes
    # inline like the oversize path instead of growing the queue unboundedly.
    h = ph.PrefixHasher()
    old_cap = ph.MAX_QUEUED_BYTES
    ph.MAX_QUEUED_BYTES = 10
    try:
        f = h.submit(b"a" * 40)  # 40 > 10 queued cap -> inline, worker never starts
        assert f.done()
        assert h.inline_fallbacks == 1
        assert f.result().digest == ph.prefix_digest(b"a" * 40).digest
        assert h.stats()["worker_pid"] is None
    finally:
        ph.MAX_QUEUED_BYTES = old_cap
        h.close()


def test_prefix_hasher_submits_out_of_process_and_matches_inline():
    inline = ph.prefix_digest(b"hello " * 5000)
    h = ph.PrefixHasher()
    try:
        fut = h.submit(b"hello " * 5000)
        got = fut.result(timeout=30)
        assert got.digest == inline.digest and got.blocks == inline.blocks
        pid = h.stats()["worker_pid"]
        assert pid and pid != os.getpid()  # the hash ran in a separate process
        assert h.stats()["inline_fallbacks"] == 0
    finally:
        h.close()


def test_prefix_hasher_keeps_order_across_many_prompts():
    prompts = [b"p%d " % i * (i + 1) for i in range(20)]
    h = ph.PrefixHasher()
    try:
        futs = [h.submit(p) for p in prompts]
        for p, f in zip(prompts, futs):
            assert f.result(timeout=30).digest == ph.prefix_digest(p).digest
    finally:
        h.close()


def test_prefix_hasher_falls_back_inline_when_the_worker_dies():
    h = ph.PrefixHasher()
    try:
        h.submit(b"seed").result(timeout=30)
        proc = h._proc
        assert proc is not None
        proc.kill()
        proc.wait(timeout=5)
        got = h.submit(b"after-kill").result(timeout=30)
        assert got.digest == ph.prefix_digest(b"after-kill").digest
        stats = h.stats()
        assert stats["inline_fallbacks"] == 1 and stats["restarts"] == 1
        # the restarted worker serves the next request without another fallback
        assert h.submit(b"next").result(timeout=30).digest == ph.prefix_digest(b"next").digest
        assert h.stats()["inline_fallbacks"] == 1
    finally:
        h.close()


def test_prefix_hasher_close_settles_a_backlog_behind_the_in_flight_request():
    # wB repro on #278: submit A, submit B, start close(), release A. The worker
    # loop used to break on _closed before draining _queue, so B stayed pending
    # forever. Every accepted submit must have a result once close() returns.
    h = ph.PrefixHasher()
    gate = threading.Event()
    entered = threading.Event()
    real_round_trip = h._round_trip

    def hold_first(data, elem_size, block):
        if not entered.is_set():
            entered.set()
            gate.wait(10)
        return real_round_trip(data, elem_size, block)

    h._round_trip = hold_first
    try:
        first = h.submit(b"first prompt")
        assert entered.wait(10), "the worker never entered the first round trip"
        second = h.submit(b"second prompt")
        third = h.submit(b"third prompt")
        assert len(h._queue) == 2  # parked behind the in-flight request

        closer = threading.Thread(target=h.close)
        closer.start()
        # close() takes the parked backlog and then waits on the in-flight item.
        deadline = time.monotonic() + 10
        while len(h._queue) == 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert len(h._queue) == 0, "close() did not take the parked backlog"
        gate.set()
        closer.join(timeout=15)
        assert not closer.is_alive()

        for data, fut in ((b"first prompt", first), (b"second prompt", second),
                          (b"third prompt", third)):
            assert fut.done(), "close() left an accepted future pending"
            assert fut.result(timeout=1).digest == ph.prefix_digest(data).digest
        assert h._queued_bytes == 0
        assert h.inline_fallbacks == 2  # the two backlogged requests settled inline
    finally:
        gate.set()
        h.close()


def test_prefix_hasher_close_cancellation_during_drain_still_settles_later_items():
    # wB repro on #278: A is in flight, B and C are parked. close() drains B
    # inline; if B is still PENDING during prefix_digest it can be cancelled,
    # and set_result then raises InvalidStateError and strands C. Claiming B
    # before hashing must make cancel() lose, let close() return normally,
    # and still settle C.
    h = ph.PrefixHasher()
    gate = threading.Event()
    entered = threading.Event()
    digest_entered = threading.Event()
    digest_release = threading.Event()
    real_round_trip = h._round_trip
    real_prefix_digest = ph.prefix_digest
    close_errors = []

    def hold_first(data, elem_size, block):
        if not entered.is_set():
            entered.set()
            gate.wait(10)
        return real_round_trip(data, elem_size, block)

    def pause_second_digest(data, elem_size=1, block=ph.BLOCK_ELEMS):
        if data == b"second prompt":
            digest_entered.set()
            digest_release.wait(15)
        return real_prefix_digest(data, elem_size, block)

    def run_close():
        try:
            h.close()
        except BaseException as exc:  # noqa: BLE001 - asserted empty below
            close_errors.append(exc)

    h._round_trip = hold_first
    ph.prefix_digest = pause_second_digest
    closer = None
    try:
        first = h.submit(b"first prompt")
        assert entered.wait(10), "the worker never entered the first round trip"
        second = h.submit(b"second prompt")
        third = h.submit(b"third prompt")
        assert len(h._queue) == 2

        closer = threading.Thread(target=run_close)
        closer.start()
        deadline = time.monotonic() + 10
        while len(h._queue) == 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert len(h._queue) == 0, "close() did not take the parked backlog"

        gate.set()
        assert digest_entered.wait(10), "close() never reached the inline backlog drain"
        # B was claimed for the inline drain before hashing, so this cancel
        # must be refused rather than winning and raising InvalidStateError.
        assert second.cancel() is False
        digest_release.set()
        closer.join(timeout=15)
        assert not closer.is_alive()
        assert close_errors == []
        assert first.done() and second.done() and third.done()
        assert first.result(timeout=1).digest == real_prefix_digest(b"first prompt").digest
        assert second.result(timeout=1).digest == real_prefix_digest(b"second prompt").digest
        assert third.result(timeout=1).digest == real_prefix_digest(b"third prompt").digest
        assert h._queued_bytes == 0
        assert h.inline_fallbacks == 2
    finally:
        gate.set()
        digest_release.set()
        ph.prefix_digest = real_prefix_digest
        if closer is not None and closer.is_alive():
            closer.join(timeout=15)
        h.close()


def test_prefix_hasher_close_notifies_waiters_for_futures_cancelled_while_parked():
    # wB repro on #278: A in flight, B and C parked. B is cancelled BEFORE
    # close() starts. B.done() is True yet B stays in CANCELLED, and
    # concurrent.futures.wait() counts only FINISHED/CANCELLED_AND_NOTIFIED —
    # close() must claim B so wait() settles, while A and C still complete.
    import concurrent.futures

    h = ph.PrefixHasher()
    gate = threading.Event()
    entered = threading.Event()
    real_round_trip = h._round_trip
    real_prefix_digest = ph.prefix_digest

    def hold_first(data, elem_size, block):
        if not entered.is_set():
            entered.set()
            gate.wait(10)
        return real_round_trip(data, elem_size, block)

    h._round_trip = hold_first
    try:
        first = h.submit(b"first prompt")
        assert entered.wait(10), "the worker never entered the first round trip"
        second = h.submit(b"second prompt")
        third = h.submit(b"third prompt")
        assert len(h._queue) == 2
        assert second.cancel() is True  # parked: cancel wins over the claim

        closer = threading.Thread(target=h.close)
        closer.start()
        deadline = time.monotonic() + 10
        while len(h._queue) == 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert len(h._queue) == 0, "close() did not take the parked backlog"
        gate.set()
        closer.join(timeout=15)
        assert not closer.is_alive()

        done, not_done = concurrent.futures.wait([first, second, third], timeout=10)
        assert not not_done, "a cancelled parked future stranded concurrent.futures.wait()"
        assert second.cancelled()
        assert first.result(timeout=1).digest == real_prefix_digest(b"first prompt").digest
        assert third.result(timeout=1).digest == real_prefix_digest(b"third prompt").digest
        assert h._queued_bytes == 0
        assert h.inline_fallbacks == 1  # only the still-live parked item hashed inline
    finally:
        gate.set()
        h.close()


def test_prefix_hasher_close_one_failed_backlog_item_does_not_strand_the_rest():
    h = ph.PrefixHasher()
    gate = threading.Event()
    entered = threading.Event()
    real_round_trip = h._round_trip
    real_prefix_digest = ph.prefix_digest
    close_errors = []

    def hold_first(data, elem_size, block):
        if not entered.is_set():
            entered.set()
            gate.wait(10)
        return real_round_trip(data, elem_size, block)

    def fail_second_digest(data, elem_size=1, block=ph.BLOCK_ELEMS):
        if data == b"second prompt":
            raise ValueError("bad parked prompt")
        return real_prefix_digest(data, elem_size, block)

    def run_close():
        try:
            h.close()
        except BaseException as exc:  # noqa: BLE001 - asserted empty below
            close_errors.append(exc)

    h._round_trip = hold_first
    ph.prefix_digest = fail_second_digest
    closer = None
    try:
        first = h.submit(b"first prompt")
        assert entered.wait(10), "the worker never entered the first round trip"
        second = h.submit(b"second prompt")
        third = h.submit(b"third prompt")
        closer = threading.Thread(target=run_close)
        closer.start()
        deadline = time.monotonic() + 10
        while len(h._queue) == 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert len(h._queue) == 0, "close() did not take the parked backlog"
        gate.set()
        closer.join(timeout=15)
        assert not closer.is_alive()
        assert close_errors == []
        assert first.done() and second.done() and third.done()
        with pytest.raises(ValueError, match="bad parked prompt"):
            second.result(timeout=1)
        assert third.result(timeout=1).digest == real_prefix_digest(b"third prompt").digest
    finally:
        gate.set()
        ph.prefix_digest = real_prefix_digest
        if closer is not None and closer.is_alive():
            closer.join(timeout=15)
        h.close()


def test_oversized_prompt_hashes_inline_without_touching_the_worker():
    h = ph.PrefixHasher()
    try:
        data = b"z" * (ph.MAX_BYTES + 8)
        got = h.submit(data).result(timeout=30)
        assert got.digest == ph.prefix_digest(data).digest
        assert h.stats()["inline_fallbacks"] == 1 and h.stats()["worker_pid"] is None
    finally:
        h.close()


def test_prefix_tracker_collect_is_non_blocking_until_the_digest_is_ready():
    class SlowHasher:
        mode = "slow"

        def __init__(self):
            self.fut = None
            self.gate = threading.Event()

        def submit(self, data, *, elem_size=1, block=ph.BLOCK_ELEMS):
            from concurrent.futures import Future
            f = Future()
            self.fut = f

            def finish():
                self.gate.wait(5)
                f.set_result(ph.prefix_digest(data))
            threading.Thread(target=finish, daemon=True).start()
            return f

        def stats(self):
            return {"mode": "slow", "submitted": 0, "completed": 0, "inline_fallbacks": 0,
                    "restarts": 0, "worker_pid": None}

        def close(self):
            pass

    h = SlowHasher()
    t = ph.PrefixTracker(hasher=h, index=ph.PrefixIndex())
    fut = t.submit("the prompt")
    assert t.collect(fut) is None  # pending: the request path never waits on the worker
    h.gate.set()
    fut.result(timeout=5)
    info = t.collect(fut)
    assert info["prompt_prefix_sha256"] == ph.prefix_digest(b"the prompt").digest16
    assert info["prompt_blocks"] == 1 and info["prompt_reuse_blocks"] == 0
    assert t.stats()["index"]["requests"] == 1


def test_inline_hasher_satisfies_the_submit_contract():
    h = ph.InlinePrefixHasher()
    got = h.submit(b"abc").result(timeout=1)
    assert got.digest == ph.prefix_digest(b"abc").digest
    assert h.stats()["mode"] == "inline"
    h.close()
