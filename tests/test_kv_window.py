"""TraCT two-tiered lock + software visibility barrier (OECP-1 §5.3 binding 2).

These prove the PROTOCOL over one real mmap'ed window file: flush-before-publish
ordering, epoch monotonicity, lease exclusivity on the mutation path, a read
path that never touches the fabric tier, torn-write immunity via the WRITING
reservation + CRC, and the pointer-free directory. The hardware cache-control
instructions (clwb / dc cvac + fabric fence, reader invalidate) are documented
mapping points of the msync / journal markers, not simulated.
"""
import json
import os
import struct
import sys
import threading

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import kv_window as kw


@pytest.fixture
def window(tmp_path):
    w = kw.SlotWindow(str(tmp_path / "kv.window"), size=1 << 20, n_slots=16)
    yield w
    w.close()


def _dir_entries(w):
    return [w._read_entry(s) for s in range(w.n_slots)]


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
        for h, offset, length, crc, state in _dir_entries(window):
            if state == kw.STATE_FREE:
                assert (h, offset, length, crc) == (0, 0, 0, 0)
                continue
            assert offset < 1 << 40  # an offset, not an address
            assert window.arena_offset <= offset < window.arena_offset + window.arena_size
            assert offset + length <= window.arena_offset + window.arena_size

    def test_flush_before_publish_epoch(self, window):
        """Invariant 3 order: payload flush -> directory flush -> epoch write,
        per publish, in that order in the barrier journal."""
        window.publish("a", b"data")
        j = window._journal

        def after(kind, pos):
            """Journal index of the first entry starting with `kind` at or
            after position `pos` (entries are prefixes, not exact strings)."""
            return next(i for i in range(pos, len(j)) if j[i].startswith(kind))

        p = j.index("payload-written:a")
        payload_flush = after("flush:", p + 1)
        lease = after("lease:", payload_flush)
        dir_flush = after("flush:%d:" % kw.DIR_OFFSET, lease)
        epoch = after("epoch:", dir_flush)
        assert p < payload_flush < lease < dir_flush < epoch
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
        window.publish("a", b"data")  # journal gains lease:acquire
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
        # simulate the crash: overwrite payload bytes, never publish
        _h, offset, length, _crc, _state = window._read_entry(slot)
        window._map[offset:offset + length] = b"X" * length
        with pytest.raises(kw.SlotCorrupt):
            window.read("good")
        # the honest crash path: reservation made, epoch never released
        window._write_entry(slot, kw._name_hash("good"), offset, 4, 0, kw.STATE_WRITING)
        with pytest.raises(KeyError):
            window.read("good")
        # and a clean re-publish repairs it
        window.publish("good", b"repaired")
        assert window.read("good") == b"repaired"

    def test_crc_mismatch_raises(self, window):
        window.publish("a", b"payload")
        _h, offset, _length, _crc, _state = window._read_entry(window._find_slot("a"))
        # flip a payload byte in the arena
        window._map[offset] ^= 0xFF
        with pytest.raises(kw.SlotCorrupt):
            window.read("a")

    def test_concurrent_readers_never_see_torn_data(self, window):
        """One writer republishing while readers hammer the slot: every read
        either returns a full CRC-valid payload or raises KeyError (slot being
        re-reserved) — never torn bytes."""
        window.publish("hot", b"v0" * 64)
        errors: list[Exception] = []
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
        big = b"y" * (window._slot_stride + 1)
        with pytest.raises(kw.WindowError):
            window.publish("big", big)

    def test_bad_magic_refused(self, tmp_path):
        p = str(tmp_path / "bad.window")
        with open(p, "wb") as f:
            f.write(b"NOPE!" + bytes(200))
        with pytest.raises(kw.WindowError):
            kw.SlotWindow(p, size=1 << 20, n_slots=8)

    def test_two_windows_same_file_share_bytes(self, tmp_path):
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


class TestTwoTierContention:
    def test_publishers_serialize_under_the_lease(self, window):
        """Two publishers on one window: the fabric lease serializes their
        directory mutations; every publish lands and epochs stay distinct."""
        epochs: list[int] = []
        errors: list[Exception] = []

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
        assert len(set(epochs)) == 8 and sorted(epochs) == sorted(range(1, 9))
        for i in range(8):
            assert window.read("p%d" % i) == ("data-%d" % i).encode() * 32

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
        version, header_size, arena_offset, arena_size, epoch, _dir, crc = \
            struct.unpack_from("<IIQQQQQ", window._map, 6)
        blob = json.dumps({"version": version, "header_size": header_size,
                           "arena_offset": arena_offset, "arena_size": arena_size,
                           "epoch": epoch})
        assert json.loads(blob)["epoch"] == window.epoch()
