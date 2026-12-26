"""Zero-spawn multi-wire primitives over pre-connected RoceLinks and
RoceTensorChannels (the sushi v1.11.0 JACCL transfer: mesh multi-wire
gated at MESH_MULTI_WIRE_MIN_BYTES, driven from one thread).

Two primitives:

- ``WireGroup``            streams one file across W windowed RoceLinks:
                           chunk seq rides wire seq % W, every wire keeps
                           its own credit-paced window, and the receiver
                           writes each chunk at its absolute file offset -
                           arrival order across wires never matters. One
                           thread advances all W wires round-robin; no
                           process or thread is spawned per wire.
- ``multiwire_allreduce_f32``  a 2-rank f32 sum split across W connected
                           RoceTensorChannels: every slice's send posts
                           first (``wait_ack=False``), then each slice
                           completes round-robin with the shim's C add
                           kernel - the wire stays busy while Python
                           handles the previous slice's completion.
"""
import os
import time

from .roce_transport import (RING_MAX_WIRES, RING_PAYLOAD, RING_WINDOW,
                             RoceUnavailable, _spin_pause, whole_file)


class WireGroup:
    """W pre-connected windowed RoceLinks acting as one file stream."""

    def __init__(self, links):
        if not links or len(links) > len({id(l) for l in links}):
            raise ValueError("wire links must be distinct and non-empty")
        # the ring layout reserves flag and ack words for at most
        # RING_MAX_WIRES wires; a fifth wire would write past the MR
        if len(links) > RING_MAX_WIRES:
            raise ValueError(
                "WireGroup supports at most %d wires, got %d"
                % (RING_MAX_WIRES, len(links)))
        roles = {l.role for l in links}
        if len(roles) != 1:
            raise ValueError("wire links must share one role")
        for link in links:
            if not link.windowed:
                raise RoceUnavailable(
                    "WireGroup needs ring-connected links; %r is stop-and-wait"
                    % (link.role,))
        self.links = list(links)
        for k, link in enumerate(self.links):
            link.wire_index = k
            link.wire_stride = len(self.links)
        self.role = roles.pop()

    def _chunk_count(self, total):
        return [len(range(k, total, len(self.links)))
                for k in range(len(self.links))]

    def arm(self):
        """Receiver-side: clear every wire's slot flags ahead of the send.
        Call before the sender starts (see RoceLink.recv_arm)."""
        for link in self.links:
            link.recv_arm()

    def send_file(self, path, deadline_s=600.0):
        """Stream `path` across the wires. Returns the payload bytes sent."""
        if self.role != "sender":
            raise RoceUnavailable("send on a receiver group")
        wires = len(self.links)
        size = os.path.getsize(path)
        total = max(1, -(-max(size, 1) // RING_PAYLOAD))
        if total >= (1 << 31):
            raise RoceUnavailable("file too large for the ring seq space")
        counts = self._chunk_count(total)
        for link in self.links:
            link._write_u32(link._w_ack_off(), 0)
        deadline = time.monotonic() + deadline_s
        posted = [0] * wires
        sent = 0
        done = 0
        idle_start = None
        with open(path, "rb") as f:
            while done < total:
                advanced = False
                for k in range(wires):
                    if posted[k] >= counts[k]:
                        continue
                    link = self.links[k]
                    if posted[k] - link._ack_count() >= RING_WINDOW:
                        continue  # this wire's window is full; try the next
                    seq = k + posted[k] * wires
                    f.seek(seq * RING_PAYLOAD)
                    n = link._post_chunk_from_file(
                        f, seq, total, size, local_idx=posted[k])
                    if n is None:
                        n = link._post_chunk(
                            b"", seq, total, local_idx=posted[k])
                    sent += n
                    posted[k] += 1
                    done += 1
                    advanced = True
                if advanced:
                    idle_start = None
                else:
                    now = time.monotonic()
                    if now > deadline:
                        raise RoceUnavailable("receiver credit timeout")
                    if idle_start is None:
                        idle_start = now
                    _spin_pause(now - idle_start)
        # drain: every wire's chunks consumed
        for k, link in enumerate(self.links):
            t_wait = time.monotonic()
            while link._ack_count() < counts[k]:
                now = time.monotonic()
                if now > deadline:
                    raise RoceUnavailable("receiver ack timeout")
                _spin_pause(now - t_wait)
        return sent

    def recv_file(self, dst_path, deadline_s=600.0, abort=None):
        """Consume the group's stream into `dst_path`. Each chunk lands at
        its absolute offset (seq * payload), so per-wire arrival order is
        irrelevant. Returns bytes written."""
        if self.role != "receiver":
            raise RoceUnavailable("recv on a sender group")
        deadline = time.monotonic() + deadline_s
        for link in self.links:
            if not getattr(link, "_w_armed", False):
                link._recv_begin()
        try:
            return self._recv_into(dst_path, deadline, abort)
        finally:
            for link in self.links:
                link._w_armed = False

    def _recv_into(self, dst_path, deadline, abort):
        written = 0
        idle_start = None
        with whole_file(dst_path) as f:  # the wires write at their own offsets: a failed hop would leave holes
            def sink(payload, seq):
                nonlocal written
                f.seek(seq * RING_PAYLOAD)
                f.write(payload)
                written += len(payload)
            while True:
                stepped = False
                # every frame carries the file's total chunk count; each wire
                # owns count range(k, total, wires)
                total = next((l._w_total for l in self.links
                              if l._w_total is not None), None)
                # the wires must agree on it too: _recv_step pins each wire
                # against its own first frame, but a wire that consistently
                # declares a different total than its peers still satisfies
                # that check. The sender stamps one total on every frame of
                # every wire; a disagreement is not this transfer, and taking
                # the first wire's count could end the receive early with the
                # file short of what the sender framed.
                if len({l._w_total for l in self.links
                        if l._w_total is not None}) > 1:
                    raise ValueError(
                        "wires declare different transfer chunk counts: %s"
                        % sorted(l._w_total for l in self.links
                                 if l._w_total is not None))
                counts = self._chunk_count(total) if total is not None \
                    else None
                for k, link in enumerate(self.links):
                    if counts is not None and link._w_expect >= counts[k]:
                        continue  # this wire's share is fully consumed
                    t = link._recv_step(sink, deadline, abort,
                                        local_total=(counts[k]
                                                     if counts else None),
                                        zero_copy=True)
                    if t is not None:
                        stepped = True
                        # every frame of the transfer carries the file's one
                        # chunk count; _recv_step keeps each wire consistent
                        # with itself, but the group also derives the whole
                        # file's counts from the first wire that spoke - a
                        # wire declaring a different total is not this
                        # transfer, else its share would be short-counted and
                        # the truncated file could pass as complete
                        if total is not None and t != total:
                            raise ValueError(
                                "wire %d declares a %d-chunk transfer inside"
                                " a %d-chunk one" % (k, t, total))
                        total = t
                if counts is not None:
                    for k, link in enumerate(self.links):
                        # a chunk consumed while total was still unknown may
                        # have been the wire's last: flush its credit now
                        if link._w_consumed and link._w_expect >= counts[k]:
                            link._recv_flush_ack()
                    if all(link._w_expect >= counts[k]
                           for k, link in enumerate(self.links)):
                        break
                if stepped:
                    idle_start = None
                else:
                    now = time.monotonic()
                    if idle_start is None:
                        idle_start = now
                    _spin_pause(now - idle_start)
        return written


def multiwire_allreduce_f32(channels, buf, timeout_s=10.0):
    """In-place 2-rank float32 sum across W connected RoceTensorChannels.

    len(buf) must split into W equal f32-element slices. Every channel sees
    exactly one paired send on both ranks (its own monotonic seq), so the
    per-channel lockstep contract holds; the sends post wait_ack=False so
    all W wires are in flight before the first completion is handled."""
    wires = len(channels)
    if wires == 0:
        raise ValueError("multiwire_allreduce_f32 needs at least one channel")
    mv = memoryview(buf)
    if mv.format != "B":
        mv = mv.cast("B")  # array('f') and friends slice by element; bytes here
    n = len(mv)
    if n == 0:
        return buf
    if n % 4 != 0 or (n // 4) % wires != 0:
        raise ValueError(
            "buffer of %d bytes does not split into %d equal f32 slices"
            % (n, wires))
    count = n // 4 // wires
    if mv.readonly or not mv.c_contiguous:
        raise TypeError("writable C-contiguous buffer required")
    seqs = []
    for k, ch in enumerate(channels):
        sl = mv[k * count * 4:(k + 1) * count * 4]
        ch.send_tensor(sl, timeout_s=timeout_s, wait_ack=False)
        seqs.append(ch._seq)
    for k, ch in enumerate(channels):
        slot = seqs[k] & 1
        rx_off = ch.rx_slots[slot]
        ch.shim.wait_u64(rx_off + ch.flag_rel, seqs[k],
                         int(timeout_s * 1_000_000))
        sl = mv[k * count * 4:(k + 1) * count * 4]
        ch.shim.reduce_copy_add_f32(ch.tx_slots[slot], rx_off, sl, count)
    return buf
