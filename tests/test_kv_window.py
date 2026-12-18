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
import json
import multiprocessing
import os
import struct
import sys
import threading
import zlib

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
        """Invariant 3 order: payload write -> payload flush -> directory
        flush -> epoch release, one publish, in that order in the barrier
        journal (the lease is taken first: reservation is cross-node)."""
        window.publish("a", b"data")
        j = window._journal

        def after(kind, pos):
            """Journal index of the first entry starting with `kind` at or
            after position `pos` (entries are prefixes, not exact strings)."""
            return next(i for i in range(pos, len(j)) if j[i].startswith(kind))

        lease = j.index("lease:acquire")
        p = j.index("payload-written:a", lease)
        payload_flush = after("flush:", p + 1)
        dir_flush = after("flush:%d:" % kw.DIR_OFFSET, payload_flush)
        epoch = after("epoch:", dir_flush)
        assert lease < p < payload_flush < dir_flush < epoch
        # and the epoch the reader observes is the one just released
        assert window.epoch() == 1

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
        window._write_entry(slot, kw._name_hash("good"), off_a, _off_b, 0, 4, 0,
                            kw.STATE_WRITING)  # orphaned: lease died with the crash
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

    def test_republish_never_hides_the_value(self, tmp_path):
        """w71's open finding: on the old single-buffer slots a reader on a
        second mapping saw KeyError for most of a 3-second republish loop
        (8124 good / 33498 missing) because the slot flipped READY ->
        WRITING -> READY. Double-buffered slots keep state READY through a
        republish, so every read returns a complete payload."""
        p = str(tmp_path / "hot.window")
        w1 = kw.SlotWindow(p, size=1 << 20, n_slots=8)
        w2 = kw.SlotWindow(p, size=1 << 20, n_slots=8)
        errors = []
        stop = threading.Event()
        try:
            w1.publish("hot", b"v0" * 128)

            def writer():
                for i in range(300):
                    w1.publish("hot", ("v%d" % (i + 1)).encode() * 128)
                stop.set()

            def reader():
                while not stop.is_set():
                    try:
                        data = w2.read("hot")
                    except KeyError as e:
                        errors.append(e)  # the old bug: value hidden mid-republish
                        return
                    except kw.SlotCorrupt as e:
                        errors.append(e)
                        return
                    payloads = [(b"v0",) + tuple(("v%d" % k).encode() * 128 for k in range(1, 301))] and [b"v0" * 128] + [("v%d" % k).encode() * 128 for k in range(1, 301)]
                    if data not in payloads:
                        errors.append(AssertionError("hybrid %r" % data[:8]))
                        return

            wt = threading.Thread(target=writer)
            rts = [threading.Thread(target=reader) for _ in range(2)]
            for t in rts:
                t.start()
            wt.start()
            wt.join()
            stop.set()
            for t in rts:
                t.join()
            assert not errors, errors[:3]
            assert w2.read("hot").startswith(b"v")
        finally:
            w1.close()
            w2.close()


class TestTwoTierContention:
    def test_publishers_serialize_on_one_window(self, window):
        """Same-node publishers: tier 1 serializes them; every publish lands."""
        epochs = []
        errors = []

        def pub(i):
            try:
                epochs.append(window.publish("p%d" % i, ("data-%d" % i).encode() * 32))
            except Exception as e:  # noqa: BLE001
                errors.append(e)

        ts = [threading.Thread(target=pub, args=(i,)) for i in range(8)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        assert not errors, errors[:3]
        assert len(set(epochs)) == 8 and sorted(epochs) == list(range(1, 9))
        for i in range(8):
            assert window.read("p%d" % i) == ("data-%d" % i).encode() * 32

    def test_two_nodes_disjoint_publishers_no_orphans(self, tmp_path):
        """w7W regression, process-honest: four nodes (four PROCESSES — the
        GIL does not serialize them the way it does threads) publishing
        disjoint names to one window file. Reservation sits under the fabric
        lease, so no stride is double-claimed; before the fix two mappers
        could claim the same free slot and silently orphan one publish
        (readers then hit SlotCorrupt or the name vanished)."""
        mp = multiprocessing.get_context("fork")
        p = str(tmp_path / "shared.window")
        boot = kw.SlotWindow(p, size=1 << 20, n_slots=32)
        boot.close()
        result = {t: tmp_path / ("res-%s.json" % t) for t in "abcd"}
        procs = [mp.Process(target=_child_publish,
                            args=(p, result[t].as_posix(), t, 10))
                 for t in "abcd"]
        for proc in procs:
            proc.start()
        for proc in procs:
            proc.join(30)
            assert proc.exitcode in (0, 2), proc.exitcode  # 2 = window-full ok
        landed = set()
        for t in "abcd":
            rows = json.loads(result[t].read_text())
            assert rows["unexpected"] == []
            landed.update(rows["landed"])
        # 40 disjoint names over 32 slots: window-full refusals are expected;
        # everything that DID land must be readable from a fresh view.
        assert len(landed) >= 24, "far too many refusals: %d" % len(landed)
        check = kw.SlotWindow(p, size=1 << 20, n_slots=32)
        try:
            for name in sorted(landed):
                assert check.read(name) == (name).encode() * 40, name
        finally:
            check.close()
        for t in "abcd":
            result[t].unlink()

    def test_same_name_from_two_nodes_stays_one_valid_payload(self, tmp_path):
        """Two nodes racing the SAME slot name with different payloads: after
        both publishes, the slot holds exactly one of the two payloads
        (CRC-valid), never an interleaved hybrid."""
        mp = multiprocessing.get_context("fork")
        p = str(tmp_path / "same.window")
        boot = kw.SlotWindow(p, size=1 << 18, n_slots=4)
        boot.close()
        for _ in range(8):  # race it repeatedly
            procs = []
            for tag, payload in (("a", b"a" * 96), ("b", b"b" * 96)):
                result = tmp_path / ("res-%s.json" % tag)
                procs.append(mp.Process(target=_child_publish_one,
                                        args=(p, "contended", payload,
                                              result.as_posix())))
                procs[-1].start()
            for proc in procs:
                proc.join(30)
                assert proc.exitcode in (0, 2), proc.exitcode
            check = kw.SlotWindow(p, size=1 << 18, n_slots=4)
            try:
                data = check.read("contended")  # SlotCorrupt raises on hybrid
                assert data in (b"a" * 96, b"b" * 96), "hybrid payload served"
                check.reclaim("contended")
            finally:
                check.close()

    def test_lease_timeout_is_reported_not_hung(self, tmp_path):
        p = str(tmp_path / "busy.window")
        w = kw.SlotWindow(p, size=1 << 18, n_slots=4, lease_timeout=0.05)
        blocker = kw._FabricLease(p + ".lease", 5.0)
        with blocker:
            with pytest.raises(kw.LeaseHeld):
                w.publish("a", b"x")
        # after the external holder leaves, publish works again
        assert w.publish("a", b"x") == 1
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
