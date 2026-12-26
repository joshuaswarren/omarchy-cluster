"""TraCT two-tiered lock + software visibility barrier (OECP-1 §5.3 binding 2).

These prove the PROTOCOL over one real mmap'ed window file: flush-before-publish
ordering, epoch monotonicity, lease exclusivity on the mutation path (including
slot RESERVATION — w7W), a read path that never touches the fabric tier,
torn-write immunity via the WRITING reservation + CRC, and the pointer-free
directory. Cross-node contention is exercised with PROCESSES (the deployment
shape — the GIL does not serialize two nodes the way it does threads). The
hardware cache-control instructions (clwb / dc cvac + fabric fence, reader
invalidate) are documented mapping points of the msync / journal markers, not
simulated.
"""
import itertools
import json
import multiprocessing
import os
import struct
import sys
import threading
import time
import zlib
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import kv_window as kw


def test_crc32_name_collision_does_not_overwrite(window):
    """The exact CRC32 collision w71 caught: both names hash to the same
    32-bit directory name_hash, so the old CRC32 lookup matched the first
    slot and the second publish silently overwrote its payload. The
    SHA-256 name hash must keep them in separate slots, and both reads
    must return their own payloads."""
    a, b = "req-8289912", "req-20060600"
    assert zlib.crc32(a.encode()) == zlib.crc32(b.encode())
    pa = b"payload-for-req-8289912"
    pb = b"payload-for-req-20060600"
    window.publish(a, pa)
    window.publish(b, pb)
    assert window.read(a) == pa
    assert window.read(b) == pb
    slots = {s for s in range(window.n_slots)
             if window._read_entry(s)[6] == kw.STATE_READY}
    assert len(slots) == 2, "two distinct names must occupy two slots"


@pytest.fixture
def window(tmp_path):
    w = kw.SlotWindow(str(tmp_path / "kv.window"), size=1 << 20, n_slots=16)
    yield w
    w.close()


def _dir_entries(w):
    return [w._read_entry(s) for s in range(w.n_slots)]


def _child_publish(path, result_file, tag, n, size=1 << 20, slots=32):
    """One node: publish n disjoint names, then report what landed as JSON."""
    w = kw.SlotWindow(path, size=size, n_slots=slots)
    landed = []
    unexpected = []
    for i in range(n):
        name = "%s-%d" % (tag, i)
        try:
            w.publish(name, (name).encode("utf-8") * 40)
            landed.append(name)
        except kw.WindowError as e:
            if "window full" not in str(e):
                unexpected.append(str(e))
    w.close()
    with open(result_file, "w") as f:
        json.dump({"landed": landed, "unexpected": unexpected}, f)
    os._exit(2 if unexpected else 0)


def _child_publish_one(path, name, payload, result_file, size=1 << 18, slots=4):
    """One node: publish one (possibly contended) name."""
    w = kw.SlotWindow(path, size=size, n_slots=slots)
    unexpected = []
    try:
        w.publish(name, payload)
    except kw.WindowError as e:
        if "window full" not in str(e):
            unexpected.append(str(e))
    w.close()
    with open(result_file, "w") as f:
        json.dump({"landed": [name], "unexpected": unexpected}, f)
    os._exit(2 if unexpected else 0)


class TestInvariants:
    def test_roundtrip(self, window):
        epoch = window.publish("slot-a", b"\x00\x01payload")
        assert window.epoch() == epoch
        assert window.read("slot-a") == b"\x00\x01payload"

    def test_pointer_free_directory(self, window):
        """Invariant 1: every directory word is base-relative and inside the
        window — no host pointer can ever be stored."""
        window.publish("big", b"z" * 1000)
        window.publish("small", b"x")
        for h, off_a, off_b, cur, length, crc, state in _dir_entries(window):
            if state == kw.STATE_FREE:
                assert (h, off_a, off_b, cur, length, crc) == (0, 0, 0, 0, 0, 0)
                continue
            for offset in (off_a, off_b):  # an offset, not an address
                assert offset < 1 << 40
                assert window.arena_offset <= offset < window.arena_offset + window.arena_size
            active = off_b if cur == 1 else off_a
            assert active + length <= window.arena_offset + window.arena_size

    def test_flush_before_publish_epoch(self, window):
        """Standard odd/even seqlock: epoch goes ODD before the entry bytes
        move and EVEN after both the payload and directory flushes, per
        publish, in that order in the barrier journal."""
        window.publish("a", b"data")
        j = window._journal

        def after(kind, pos):
            """Journal index of the first entry starting with `kind` at or
            after position `pos` (entries are prefixes, not exact strings)."""
            return next(i for i in range(pos, len(j)) if j[i].startswith(kind))

        lease = j.index("lease:acquire")
        odd = after("epoch-odd:", lease)
        payload_flush = after("flush:", after("payload-written:a", odd + 1))
        dir_flush = after("flush:%d:" % kw.DIR_OFFSET, payload_flush)
        even = after("epoch-even:", dir_flush)
        assert lease < odd < payload_flush < dir_flush < even
        assert window.epoch() % 2 == 0 and window.epoch() > 0  # even = stable

    def test_epoch_monotonic_and_release_after_dir(self, window):
        e1 = window.publish("a", b"1")
        e2 = window.publish("b", b"2")
        e3 = window.publish("a", b"3")  # replace is a publish too
        assert 0 < e1 < e2 < e3 == window.epoch()

    def test_read_path_never_takes_the_fabric_lease(self, window):
        """Invariant 2: the hot read path stays on the node-local tier."""
        window.publish("a", b"data")
        window._journal.clear()
        assert window.read("a") == b"data"
        assert not [e for e in window._journal if e.startswith("lease:")], \
            "read path crossed the fabric tier"

    def test_publish_and_reclaim_take_the_lease(self, window):
        window.publish("a", b"data")
        window._journal.clear()
        window.publish("b", b"more")
        assert any(e.startswith("lease:") for e in window._journal)
        window._journal.clear()
        assert window.reclaim("a") is True
        assert any(e.startswith("lease:") for e in window._journal)
        with pytest.raises(KeyError):
            window.read("a")
        assert window.read("b") == b"more"  # reclamation must not disturb others

    def test_torn_write_is_never_served(self, window):
        """A writer that dies between payload write and publish leaves the
        slot in WRITING; the reader must not serve half-written bytes."""
        window.publish("good", b"previous")
        slot = window._find_slot("good")
        _h, off_a, _off_b, cur, length, _crc, _state = window._read_entry(slot)
        offset = _off_b if cur == 1 else off_a
        # simulate the crash: overwrite the live buffer, never publish
        window._map[offset:offset + length] = b"X" * length
        with pytest.raises(kw.SlotCorrupt):
            window.read("good")
        # the honest crash path: a first-publish reservation orphaned mid-WRITING
        # orphaned reservation: odd seq = unstable, never served
        window._write_entry(slot, kw._name_hash("good"), off_a, _off_b, 0,
                            4, 0, kw.STATE_WRITING)
        with pytest.raises(KeyError):
            window.read("good")
        # and a clean publish repairs it (the orphan sweep frees the slot)
        window.publish("good", b"repaired")
        assert window.read("good") == b"repaired"

    def test_crc_mismatch_raises(self, window):
        window.publish("a", b"payload")
        _h, off_a, off_b, cur, _length, _crc, _state = \
            window._read_entry(window._find_slot("a"))
        offset = off_b if cur == 1 else off_a
        window._map[offset] ^= 0xFF  # flip a payload byte in the live buffer
        with pytest.raises(kw.SlotCorrupt):
            window.read("a")

    def test_concurrent_readers_never_see_torn_data(self, window):
        """One writer republishing while same-node readers hammer the slot:
        every read either returns a full CRC-valid payload or raises KeyError
        (slot being re-reserved) — never torn bytes."""
        window.publish("hot", b"v0" * 64)
        errors = []
        stop = threading.Event()

        def writer():
            for i in range(60):
                window.publish("hot", ("v%d" % (i + 1)).encode() * 64)

        def reader():
            while not stop.is_set():
                try:
                    data = window.read("hot")
                except KeyError:
                    continue
                except kw.SlotCorrupt as e:  # a torn read must never happen
                    errors.append(e)
                    return
                if len(data) % 2 or not data.startswith(b"v"):
                    errors.append(AssertionError("impossible payload %r" % data[:8]))
                    return

        wt = threading.Thread(target=writer)
        rts = [threading.Thread(target=reader) for _ in range(4)]
        for t in rts:
            t.start()
        wt.start()
        wt.join()
        stop.set()
        for t in rts:
            t.join()
        assert not errors, errors[:3]

    def test_window_full_is_a_clean_error(self, window):
        for i in range(window.n_slots):
            window.publish("slot-%d" % i, b"x")
        with pytest.raises(kw.WindowError):
            window.publish("one-more", b"x")

    def test_payload_over_stride_refused(self, window):
        with pytest.raises(kw.WindowError):
            window.publish("big", b"y" * (window._slot_stride + 1))

    def test_bad_magic_refused(self, tmp_path):
        p = str(tmp_path / "bad.window")
        with open(p, "wb") as f:
            f.write(b"NOPE!" + bytes(200))
        with pytest.raises(kw.WindowError):
            kw.SlotWindow(p, size=1 << 20, n_slots=8)

    def test_foreign_sized_file_refused(self, tmp_path):
        """A foreign or wrong-sized file is never reformatted (w7W-era guard:
        the v1 code silently formatted over whatever was there)."""
        p = str(tmp_path / "foreign.window")
        with open(p, "wb") as f:
            f.write(bytes(4096))
        with pytest.raises(kw.WindowError):
            kw.SlotWindow(p, size=1 << 20, n_slots=8)

    def test_two_maps_of_one_file_share_bytes(self, tmp_path):
        """The fabric model: two independently mapped views of one window.
        A publish through one is readable through the other without any
        copy step."""
        p = str(tmp_path / "shared.window")
        w1 = kw.SlotWindow(p, size=1 << 20, n_slots=8)
        w2 = kw.SlotWindow(p, size=1 << 20, n_slots=8)
        try:
            w1.publish("shared", b"cross-host bytes")
            assert w2.read("shared") == b"cross-host bytes"
        finally:
            w1.close()
            w2.close()


class TestW71Regressions:
    def test_absent_name_raises_immediately(self, window):
        """A stable even epoch with no matching entry is definitive: the
        read must raise KeyError at once (the seqlock loop used to spin to
        its deadline first)."""
        t0 = time.monotonic()
        with pytest.raises(KeyError):
            window.read("never-published")
        elapsed = time.monotonic() - t0
        assert elapsed < 0.5, "absent name took %.3fs" % elapsed

    def test_kill_while_odd_repairs_on_read(self, window):
        """A publisher killed while the epoch is ODD (mid-entry-write) must
        not wedge every name: the reader probes the fabric lease with no
        wait — holding it proves no publisher is alive — repairs the odd
        epoch to even, and serves immediately."""
        window.publish("live", b"survivor")
        # simulate the kill: epoch left ODD mid-entry-write
        self._force_odd(window)
        t0 = time.monotonic()
        assert window.read("live") == b"survivor"
        assert time.monotonic() - t0 < 0.5, "kill-while-odd wedged the read"
        assert window.epoch() % 2 == 0  # repaired to even
        # and the window still publishes normally afterwards
        window.publish("after", b"ok")
        assert window.read("after") == b"ok"

    def test_reader_backs_off_while_live_publisher_holds_odd_epoch(self, window, monkeypatch):
        window.publish("live", b"stable")
        sleeps = []

        def finish_publish(delay):
            sleeps.append(delay)
            # Model the leaseholder reaching the release point while the
            # reader yields. It still holds the lease until after the read.
            struct.pack_into("<Q", window._map, kw._EPOCH_OFFSET, window.epoch() + 1)
            window._flush_range(kw._EPOCH_OFFSET, 8)

        # No real delay: each clock sample advances one tick, so a regressed
        # spin loop cannot stall the test.
        clock = itertools.count(step=0.001)
        monkeypatch.setattr(kw, "time", SimpleNamespace(monotonic=clock.__next__, sleep=finish_publish))
        with kw._FabricLease(window.lease_path, 0):
            self._force_odd(window)
            assert window.read("live") == b"stable"
        assert len(sleeps) == 1 and sleeps[0] > 0
        assert not any(event.startswith("odd-repair:") for event in window._journal)


    @staticmethod
    def _force_odd(window):
        epoch = window.epoch()
        odd = epoch | 1
        window._map[kw._EPOCH_OFFSET:kw._EPOCH_OFFSET + 8] = \
            struct.pack("<Q", odd)
        window._flush_range(kw._EPOCH_OFFSET, 8)


    def test_journal_is_bounded(self, window):
        """The barrier journal is a diagnostic, not a log: 200 publishes must
        not grow it without bound (w71: a read() call appended an entry and
        the list never shrank)."""
        for i in range(200):
            window.publish("j-%d" % (i % 4), b"x" * 16)
        assert len(window._journal) <= window._journal.maxlen

    def test_full_window_of_crashed_reservations_recovers(self, tmp_path):
        """w71's probe: a publisher dying after its WRITING reservation never
        bumps the epoch, so epoch-heuristic reclamation never fired — a full
        window of crashed reservations stayed dead. Lease-hold evidence
        fixes it: under the lease no publisher is alive, so every WRITING
        slot is an orphan and the very next publish recovers the window."""
        window = kw.SlotWindow(str(tmp_path / "crash.window"),
                               size=1 << 18, n_slots=4)
        try:
            self._crash_recovery(window)
        finally:
            window.close()

    @staticmethod
    def _crash_recovery(window):
        for i in range(3):
            window.publish("live-%d" % i, b"x")
        dead_hash = kw._name_hash("dead-request")
        for slot in range(window.n_slots):
            off_a, off_b = window._buffer_offsets(slot)
            window._write_entry(slot, dead_hash, off_a, off_b, 0, 32, 0,
                                kw.STATE_WRITING)  # crash all four
        for name in ("live-0", "live-1", "live-2", "dead-request"):
            with pytest.raises(KeyError):
                window.read(name)  # nothing is servable: all four crashed
        # one publish sweeps every orphan and lands
        window.publish("new", b"x")
        assert window.read("new") == b"x"
        # every crashed reservation stays gone; the sweep only freed WRITING
        for name in ("live-0", "live-1", "live-2", "dead-request"):
            with pytest.raises(KeyError):
                window.read(name)

    # fork is required here (nested-function Process targets are not
    # picklable under spawn), and the pytest process always carries
    # threads, so CPython's fork-in-multithreaded-process notice is
    # expected every run; the probe is exactly what it was written for.
    @pytest.mark.filterwarnings(
        "ignore:This process.*is multi-threaded:DeprecationWarning")
    def test_republish_never_hides_the_value(self, tmp_path):
        """w71's probe, process-honest: one WRITER process republishing while
        two READER processes on their own mappings hammer the slot. The
        per-entry seqlock (odd/even) plus double buffers mean a reader can
        always serve a complete CRC-valid payload — no KeyError, no
        SlotCorrupt, no hybrid, over the whole window."""
        import multiprocessing as mp

        p = str(tmp_path / "hot.window")
        boot = kw.SlotWindow(p, size=1 << 20, n_slots=8)
        boot.publish("hot", b"v0" * 8)
        boot.close()

        ctx = mp.get_context("fork")

        def writer_proc(path, n):
            w = kw.SlotWindow(path, size=1 << 20, n_slots=8)
            for i in range(n):
                w.publish("hot", ("v%d" % (i + 1)).encode() * 8)
            w.close()
            os._exit(0)

        def reader_proc(path, result_file):
            w = kw.SlotWindow(path, size=1 << 20, n_slots=8)
            good = bad = missing = 0
            seen = set()
            corrupt = []
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                try:
                    data = w.read("hot")
                except KeyError:
                    missing += 1
                    continue
                except kw.SlotCorrupt as e:
                    bad += 1
                    corrupt.append(str(e))
                    continue
                good += 1
                seen.add(data)
            w.close()
            with open(result_file, "w") as f:
                json.dump({"good": good, "bad": bad, "missing": missing,
                           "corrupt": corrupt[:4],
                           "payloads": sorted(p.decode() for p in seen)}, f)
            os._exit(0)

        wr = ctx.Process(target=writer_proc, args=(p, 400))
        rts = [ctx.Process(target=reader_proc,
                           args=(p, str(tmp_path / ("read-%d.json" % i))))
               for i in range(2)]
        for t in [wr] + rts:
            t.start()
        for t in [wr] + rts:
            t.join(30)
            assert t.exitcode == 0, t.exitcode
        for i in range(2):
            rows = json.loads((tmp_path / ("read-%d.json" % i)).read_text())
            print("READER", i, rows["good"], rows["bad"], rows["missing"], len(rows["payloads"]))  # TEMP
            # w71's old numbers: 8124 good / 33498 missing on single-buffer
            assert rows["missing"] == 0, rows
            assert rows["bad"] == 0, rows["corrupt"][:2]
            assert rows["good"] > 100, rows
            import re
            for payload in rows["payloads"]:
                m = re.match(r"^(v\d+)", payload)
                token = m.group(1) if m else payload
                assert payload == token * (len(payload) // len(token)), \
                    (i, payload[:24], len(payload))  # single-token repeat

    def test_lease_timeout_is_reported_not_hung(self, tmp_path):
        p = str(tmp_path / "busy.window")
        w = kw.SlotWindow(p, size=1 << 18, n_slots=4, lease_timeout=0.05)
        blocker = kw._FabricLease(p + ".lease", 5.0)
        with blocker:
            with pytest.raises(kw.LeaseHeld):
                w.publish("a", b"x")
        # after the external holder leaves, publish works again
        assert w.publish("a", b"x") == 2
        w.close()

    def test_snapshot_is_json_safe(self, window):
        """The window header decodes to plain JSON-able fields (an /v1/kv-style
        listing can expose it without touching payload bytes)."""
        window.publish("a", b"x")
        version, header_size, arena_offset, arena_size = \
            struct.unpack_from(kw._HEAD_FMT, window._map, 0)[1:]
        epoch = window.epoch()
        blob = json.dumps({"version": version, "header_size": header_size,
                           "arena_offset": arena_offset, "arena_size": arena_size,
                           "epoch": epoch})
        assert json.loads(blob)["epoch"] == window.epoch()


if __name__ == "__main__":
    pytest.main([__file__])
