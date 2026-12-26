"""Host checks for roce_coalesce: batch framing, the adaptive tuner, and
the end-to-end message stream over a FakeShim pair — the same wire the
hardware path posts through, so the posts-per-message reduction is
measured in real protocol operations."""

import os
import sys
import threading

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import roce_transport
from omarchy_cluster.roce_coalesce import (BATCH_ENV, MAX_MSG, MSG_LEN,
                                           CoalesceReceiver, CoalesceSender,
                                           CoalesceTuner, pack_batch,
                                           run_burst, unpack_batch)
from omarchy_cluster.roce_transport import RING_WINDOW


def _pair():
    tx = roce_transport.FakeShim(qp=1)
    rx = roce_transport.FakeShim(qp=2)
    tx.open()
    rx.open()
    tx.peer = rx
    rx.peer = tx
    tx_link = roce_transport.RoceLink(tx, "sender", ring=True,
                                    local_ip="169.254.162.106")
    rx_link = roce_transport.RoceLink(rx, "receiver", ring=True,
                                    local_ip="169.254.162.106")
    tx_link.connect(rx_link.info)
    rx_link.connect(tx_link.info)
    return tx, rx, tx_link, rx_link


def _stream():
    _tx, _rx, tx_link, rx_link = _pair()
    return CoalesceSender(tx_link), CoalesceReceiver(rx_link), tx_link


def test_pack_unpack_roundtrip_preserves_order_and_bytes():
    msgs = [b"", b"a", os.urandom(517), b"z" * 4096]
    got, eos = unpack_batch(pack_batch(msgs))
    assert got == msgs
    assert eos is False


def test_empty_batch_is_the_end_of_stream_marker():
    msgs, eos = unpack_batch(pack_batch([]))
    assert msgs == [] and eos is True


@pytest.mark.parametrize("payload", [
    b"", b"\x01\x02",                          # shorter than the header
    BATCH_ENV.pack(0) + b"tail",               # EOS carrying extra bytes
    BATCH_ENV.pack(2) + MSG_LEN.pack(3),       # table truncated
    BATCH_ENV.pack(1) + MSG_LEN.pack(9) + b"ab",   # payload truncated
    BATCH_ENV.pack(1) + MSG_LEN.pack(1) + b"ab",   # bytes past the batch
])
def test_malformed_batch_is_refused(payload):
    with pytest.raises(ValueError):
        unpack_batch(payload)


def test_tuner_grows_on_full_flush_and_shrinks_on_single():
    t = CoalesceTuner()
    start = t.target
    t.observe_flush(64, start + 1)      # flush filled past the target
    assert t.target == start * 2
    for _ in range(20):
        t.observe_flush(1, 16)          # sparse single-message flushes
    assert t.target == t.floor


def test_tuner_target_is_bounded_by_the_slot_cap():
    t = CoalesceTuner()
    for _ in range(40):
        t.observe_flush(64, t.cap * 2)
    assert t.target == t.cap


def test_stream_delivers_every_message_in_order():
    sender, receiver, _link = _stream()
    msgs = [os.urandom(64 + i % 300) for i in range(600)]
    sent, got = run_burst(msgs, sender, receiver, deadline_s=30.0)
    assert sent == len(msgs)
    assert got == msgs


def test_coalesced_stream_posts_far_fewer_writes_than_solo():
    """The mechanism the module exists for: N smalls ride one slot post."""
    sender, receiver, tx_link = _stream()
    msgs = [os.urandom(200) for _ in range(500)]
    run_burst(msgs, sender, receiver, deadline_s=30.0)
    posts = [c for c in tx_link.shim.calls
             if isinstance(c, tuple) and c[0] == "post_write"]
    # 500 msgs x ~204B: at 32 KiB target that is ~16 batches + EOS — two
    # posted WRITEs (data + flag) per batch, i.e. ~34 vs the solo arm's
    # 500 * 2 + 2 = 1002.
    assert sender.batches <= 32
    assert len(posts) <= 2 * sender.batches + 2


def test_linger_flushes_a_stale_half_full_batch():
    sender, receiver, _link = _stream()
    sender.linger_s = 0.0  # any queued age is stale
    _sent, got = run_burst([b"first", b"second"], sender, receiver,
                         deadline_s=30.0)
    assert got == [b"first", b"second"]
    assert sender.batches == 2  # the aged head flushed before 'second' queued


def test_oversized_message_is_refused_by_name():
    sender, _receiver, _link = _stream()
    with pytest.raises(roce_transport.RoceUnavailable):
        sender.send(b"x" * (MAX_MSG + 1))


def test_sender_requires_a_ring_link():
    tx = roce_transport.FakeShim(qp=1)
    tx.open()
    link = roce_transport.RoceLink(tx, "sender",
                                 local_ip="169.254.162.106")
    with pytest.raises(roce_transport.RoceUnavailable):
        CoalesceSender(link)  # never connected: not windowed


def test_receiver_requires_a_ring_link():
    rx = roce_transport.FakeShim(qp=2)
    rx.open()
    link = roce_transport.RoceLink(rx, "receiver",
                                 local_ip="169.254.162.106")
    with pytest.raises(roce_transport.RoceUnavailable):
        CoalesceReceiver(link)


def test_credit_window_blocks_until_the_receiver_consumes():
    """With no receiver running, the window fills and the send refuses on
    deadline — pacing, not a silent slot overwrite."""
    sender, _receiver, _link = _stream()
    sender.tuner.target = 0  # every send posts its own batch
    for _ in range(RING_WINDOW):
        sender.send(b"x" * 16)
    with pytest.raises(roce_transport.RoceUnavailable):
        sender.send(b"x" * 16, deadline_s=0.2)


def test_poll_slices_do_not_starve_the_sender_window():
    """A consumer polling in slices still posts accrued credit, so the
    sender's window frees between polls."""
    sender, receiver, _link = _stream()
    msgs = [os.urandom(48) for _ in range(200)]
    receiver.arm()
    out = []
    err = []

    def rx():
        try:
            while not receiver.eos:
                out.extend(receiver.poll(30.0, max_msgs=17))
        except Exception as e:  # noqa: BLE001 - surfaced below
            err.append(e)

    th = threading.Thread(target=rx, daemon=True)
    th.start()
    try:
        for m in msgs:
            sender.send(m, 30.0)
        sender.close(30.0)
    finally:
        th.join(31.0)
    assert not err
    assert out == msgs
