"""Adaptive micro-batch coalescing + credit-paced stage pipelining for
small RoCEv2 messages.

Small-message sends pay fixed per-chunk costs that do not shrink with the
payload: every chunk of the ring stream is a data WRITE plus a slot-flag
WRITE (two posted queue-pair entries, two completions) and the framing +
credit accounting around them. A stream of 256 B messages posts that
fixed cost once per 256 B — on a measured 40-50 us RC flag round trip the
wire spends ~200x more time in overhead than in payload.

Two mechanisms, both on the existing ring layout (RING_SLOTS staging,
per-slot commit flags, one consumed-count ack word):

- ``CoalesceSender``    packs the queued smalls into one batch envelope —
                        count + length table + payloads — and posts it as
                        ONE framed chunk: one data post + one flag post
                        carries N messages instead of N posts of each.
                        Posts are credit-paced against the same
                        RING_WINDOW, so batch k+1 is packed and posted
                        while the receiver still owes consumed credit for
                        batch k — the pipelined stage overlap the
                        stop-and-wait file path does not have.
- ``CoalesceTuner``     adapts the batch-fill target: a flush that fills
                        the target doubles it toward the slot cap (a burst
                        keeps amortizing), a flush carrying a single small
                        message halves it toward the floor (sparse
                        arrivals stop paying queue time).

The receiver's ``poll`` unframes each slot's batch and yields the
messages in order; the stream's end is an explicit zero-count EOS batch,
not a declared total — a message stream does not know its size up front
the way a file does. ``CoalesceReceiver.poll`` flushes whatever ack
credit it accrued when it returns, so a producer that polls in slices
never leaves the sender's window waiting on an unposted count.
"""

import struct
import threading
import time
from collections import deque

from .roce_transport import (RING_PAYLOAD, RING_WINDOW, RoceUnavailable,
                             _spin_pause)

BATCH_ENV = struct.Struct("<I")     # u32 message count; 0 marks the end-of-stream batch
MSG_LEN = struct.Struct("<I")
STREAM_TOTAL = (1 << 31) - 1        # declared frame total: the stream ends at EOS, not a count
MAX_MSG = RING_PAYLOAD - BATCH_ENV.size - MSG_LEN.size  # a message must fit one slot envelope

LINGER_S = 0.0005                   # default queued-age bound before a due flush
TARGET_START = 32 << 10             # 32 KiB first batch-fill target
TARGET_FLOOR = 4 << 10              # sparse streams settle here, not at 0


def pack_batch(msgs):
    """One batch's wire payload: count + u32 length table + concatenated
    payloads. The zero-count batch is the stream's end-of-stream marker —
    the sender never flushes an empty queue, so count 0 is unambiguous."""
    msgs = [bytes(m) for m in msgs]
    return (BATCH_ENV.pack(len(msgs))
            + b"".join(MSG_LEN.pack(len(m)) for m in msgs)
            + b"".join(msgs))


def unpack_batch(payload):
    """Inverse of pack_batch: (messages, eos). A length table or payload
    that does not land exactly on the end of the buffer is not a batch."""
    if len(payload) < BATCH_ENV.size:
        raise ValueError("batch truncated: %d bytes" % len(payload))
    (count,) = BATCH_ENV.unpack_from(payload, 0)
    if count == 0:
        if len(payload) != BATCH_ENV.size:
            raise ValueError("end-of-stream batch carries %d extra bytes"
                             % (len(payload) - BATCH_ENV.size))
        return [], True
    off = BATCH_ENV.size
    lens = []
    for _ in range(count):
        if off + MSG_LEN.size > len(payload):
            raise ValueError("batch length table truncated at %d of %d"
                             % (off, len(payload)))
        lens.append(MSG_LEN.unpack_from(payload, off)[0])
        off += MSG_LEN.size
    msgs = []
    for n in lens:
        if off + n > len(payload):
            raise ValueError("batch message truncated at %d of %d"
                             % (off, len(payload)))
        msgs.append(bytes(payload[off:off + n]))
        off += n
    if off != len(payload):
        raise ValueError("batch declares %d bytes past its messages"
                         % (len(payload) - off))
    return msgs, False


class CoalesceTuner:
    """Adapts the batch-fill target between a floor and the slot cap.

    observe_flush fires once per posted batch:
    - a flush that reached the target (the burst still had bytes queued)
      doubles it, so a heavy stream keeps amortizing per-post costs;
    - a flush carrying a single message (arrivals sparser than the
      target) halves it, so a trickle stops paying queue time;
    - a partial multi-message fill holds: the target already splits
      arrivals into worthwhile posts.
    """

    def __init__(self, start=TARGET_START, floor=TARGET_FLOOR,
                 cap=MAX_MSG + MSG_LEN.size):
        self.floor = floor
        self.cap = cap
        self.target = start
        self.flushes = 0

    NEAR_FULL = 0.75   # a flush that filled this share of the target
                       # doubles it: flushes fire when the NEXT message
                       # would overflow, so a burst lands just under the
                       # target and an exact >= comparison never grew.

    def observe_flush(self, n_msgs, payload_bytes):
        self.flushes += 1
        if payload_bytes >= self.NEAR_FULL * self.target:
            self.target = min(self.target * 2, self.cap)
        elif n_msgs <= 1:
            self.target = max(self.target // 2, self.floor)


class CoalesceSender:
    """Message-stream sender over one windowed RoceLink (ring=True).

    send() queues a small message; flush() posts the queue as one framed
    batch chunk through the link's ring slot protocol — one data WRITE
    and one flag WRITE for the whole batch, credit-paced by RING_WINDOW
    like the file stream's chunks. A queued batch older than linger_s
    flushes on the next send() so a trickle producer does not hold a
    half-full batch open; drain()/close() always flush the tail."""

    def __init__(self, link, tuner=None, linger_s=LINGER_S):
        if link.role != "sender" or not link.windowed:
            raise RoceUnavailable(
                "coalescing needs a ring-connected sender link")
        self.link = link
        self.tuner = tuner or CoalesceTuner()
        self.linger_s = linger_s
        # a reused QP carries the previous stream's consumed count in the
        # ack word; clear it before the first post or the credit wait
        # passes on stale state (the same reset _send_windowed makes)
        self.link.shim.write_local(self.link._w_ack_off(),
                                   struct.pack("<I", 0))
        self._pending = []
        self._pending_bytes = 0
        self._first_at = None
        self._seq = 0
        self.msgs = 0            # payloads accepted for the stream
        self.batches = 0         # batch chunks posted
        self.window_wait_s = 0.0  # time spent at a full credit window

    def _credit(self, deadline):
        """Wait while RING_WINDOW batches are in flight — the window, not
        an ack per batch, is what paces posting."""
        t_wait = time.monotonic()
        while self._seq - self.link._ack_count() >= RING_WINDOW:
            if time.monotonic() > deadline:
                raise RoceUnavailable("receiver credit timeout")
            _spin_pause(time.monotonic() - t_wait)
        self.window_wait_s += time.monotonic() - t_wait

    def send(self, payload, deadline_s=600.0):
        """Queue one message; posts a batch when the fill target or the
        linger bound says so. A message bigger than the slot envelope
        belongs on send_file — coalescing is for smalls."""
        n = len(payload)
        if n > MAX_MSG:
            raise RoceUnavailable(
                "message %d B exceeds the %d B slot envelope; stream files "
                "with send_file instead" % (n, MAX_MSG))
        if self._pending:
            if self._pending_bytes + MSG_LEN.size + n >= self.tuner.target \
                    or (self.linger_s is not None
                        and self._first_at is not None
                        and time.monotonic() - self._first_at >= self.linger_s):
                self.flush(deadline_s)
        if not self._pending:
            self._first_at = time.monotonic()
        self._pending.append(bytes(payload))
        self._pending_bytes += MSG_LEN.size + n
        self.msgs += 1
        if self._pending_bytes >= self.tuner.target:
            self.flush(deadline_s)

    def due(self):
        """True when a pending batch is owed a post: the fill target is
        reached, or the oldest queued message has waited linger_s — the
        timer half of the linger bound, callable without a new arrival
        (send() checks it only on the next message). When linger_s is
        None, only the fill target can make a batch due."""
        if not self._pending:
            return False
        if self._pending_bytes >= self.tuner.target:
            return True
        return (self.linger_s is not None
                and self._first_at is not None
                and time.monotonic() - self._first_at >= self.linger_s)

    def flush(self, deadline_s=600.0):
        """Post the queued messages as one batch chunk. Returns the
        message count carried (0 when the queue was empty)."""
        if not self._pending:
            return 0
        deadline = time.monotonic() + deadline_s
        self._credit(deadline)
        n = len(self._pending)
        payload = pack_batch(self._pending)
        self.link._post_chunk(payload, self._seq, STREAM_TOTAL)
        self.tuner.observe_flush(n, len(payload))
        self._seq += 1
        self.batches += 1
        self._pending = []
        self._pending_bytes = 0
        self._first_at = None
        return n

    def close(self, deadline_s=600.0):
        """Flush, post the end-of-stream batch, then wait for the
        receiver's consumed count to cover every chunk posted. Returns
        the stream's message count."""
        self.flush(deadline_s)
        deadline = time.monotonic() + deadline_s
        self._credit(deadline)
        self.link._post_chunk(pack_batch([]), self._seq, STREAM_TOTAL)
        self._seq += 1
        t_wait = time.monotonic()
        while self.link._ack_count() < self._seq:
            if time.monotonic() > deadline:
                raise RoceUnavailable("receiver ack timeout")
            _spin_pause(time.monotonic() - t_wait)
        return self.msgs


class CoalesceReceiver:
    """Message-stream receiver over one windowed RoceLink (ring=True).

    poll() consumes flagged slots through the link's ring receive step —
    the same commit-flag, consumed-count credit protocol the file stream
    uses — unframes each batch, and returns its messages in order. The
    stream ends when the EOS batch lands; every poll also lands whatever
    ack credit it accrued so the sender's window is never held by an
    unposted count."""

    def __init__(self, link):
        if link.role != "receiver" or not link.windowed:
            raise RoceUnavailable(
                "coalescing needs a ring-connected receiver link")
        self.link = link
        self.eos = False
        self.msgs = 0
        self.batches = 0
        self._queue = deque()

    def arm(self):
        """Clear the ring's slot flags ahead of the stream — the same
        pre-arm recv_file needs before its sender's first chunk can
        land."""
        self.link.recv_arm()

    def _begin(self):
        if not getattr(self.link, "_w_armed", False):
            self.link._recv_begin()

    def poll(self, deadline_s=600.0, abort=None, max_msgs=None):
        """Consume flagged slots until EOS or max_msgs queued messages;
        returns the messages delivered by THIS call, in order.

        A step that raises after earlier batches already landed (a deadline
        on the NEXT slot, an abort mid-stream) does not discard them: the
        consumed count was flushed, so the messages are returned and the
        error is re-raised only when this call had nothing to hand over."""
        self._begin()
        deadline = time.monotonic() + deadline_s
        out = []
        error = None

        def sink(payload, _seq):
            msgs, eos = unpack_batch(payload)
            out.extend(msgs)
            self.msgs += len(msgs)
            self.batches += 1
            if eos:
                self.eos = True

        while not self.eos \
                and (max_msgs is None or len(out) < max_msgs):
            try:
                self.link._recv_step(sink, deadline, abort)
            except (RoceUnavailable, TimeoutError) as e:
                # what already arrived stays delivered; a later poll
                # resumes from the flushed consumed count
                error = e
                break
        if self.link._w_consumed:
            self.link._recv_flush_ack()
        if error is not None and not out:
            raise error
        return out


def run_burst(msgs, sender, receiver, deadline_s=600.0, abort=None):
    """Drive one burst end-to-end: the receiver polls on a spawned thread
    (the same two-thread shape the hardware path runs — the sender's
    credit window needs a live consumer), while this thread sends and
    closes. Returns (sent_messages, received_messages)."""
    got = []
    err = []
    receiver.arm()  # clear the slot flags before the first post can land

    def rx():
        try:
            got.extend(receiver.poll(deadline_s, abort))
        except Exception as e:  # noqa: BLE001 - surfaced to the caller
            err.append(e)

    th = threading.Thread(target=rx, daemon=True)
    th.start()
    try:
        for m in msgs:
            sender.send(m, deadline_s)
        sender.close(deadline_s)
    finally:
        th.join(deadline_s + 1.0)
    if err:
        raise err[0]
    return sender.msgs, got
