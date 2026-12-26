"""Matched A/B bench: one message per ring chunk vs the coalescing
scheduler, on the same wire.

Both arms drive the identical ring slot/flag/credit protocol — the
solo arm wraps each message in its own batch envelope and posts it as
its own chunk, the coalesced arm runs CoalesceSender — so the delta
isolates coalescing: posted WRITE count, flag WRITEs, credit waits and
wall time. Runs in-process over a FakeShim pair by default (the fake
records every post_write call, so the overhead reduction is measured
in protocol operations, not asserted); point it at a live shim pair by
constructing real RoceLinks and calling run_arm directly.

    python -m omarchy_cluster.roce_coalesce_bench --msgs 4096 --bytes 256
"""

import argparse
import os
import threading
import time

from . import roce_transport
from .roce_coalesce import (CoalesceReceiver, CoalesceSender, CoalesceTuner,
                            STREAM_TOTAL, pack_batch)
from .roce_transport import RING_WINDOW, RoceUnavailable, _spin_pause


def _pair():
    """A connected ring-mode FakeShim pair — the same wire accounting the
    hardware path posts through."""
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


def _posts(shim):
    return [c for c in shim.calls
            if isinstance(c, tuple) and c[0] in ("post_write", "stage_write")]


def _send_solo(link, payloads, deadline_s):
    """Baseline: every message is its own batch chunk — one data post and
    one flag post each, paced by the same credit window."""
    seq = 0
    deadline = time.monotonic() + deadline_s
    window_wait = 0.0
    for m in payloads:
        t = time.monotonic()
        while seq - link._ack_count() >= RING_WINDOW:
            if time.monotonic() > deadline:
                raise RoceUnavailable("receiver credit timeout")
            _spin_pause(time.monotonic() - t)
        window_wait += time.monotonic() - t
        link._post_chunk(pack_batch([m]), seq, STREAM_TOTAL)
        seq += 1
    # the EOS batch is a posted chunk like any other: it waits for the
    # window too, or it overwrites the oldest in-flight slot's commit
    # flag and the receiver's poll deadlocks on the smeared flag
    t = time.monotonic()
    while seq - link._ack_count() >= RING_WINDOW:
        if time.monotonic() > deadline:
            raise RoceUnavailable("receiver credit timeout")
        _spin_pause(time.monotonic() - t)
    window_wait += time.monotonic() - t
    link._post_chunk(pack_batch([]), seq, STREAM_TOTAL)
    seq += 1
    t = time.monotonic()
    while link._ack_count() < seq:
        if time.monotonic() > deadline:
            raise RoceUnavailable("receiver ack timeout")
        _spin_pause(time.monotonic() - t)
    window_wait += time.monotonic() - t
    return window_wait


def _send_coalesced(sender, payloads, deadline_s):
    for m in payloads:
        sender.send(m, deadline_s)
    sender.close(deadline_s)
    return sender.window_wait_s


def run_arm(mode, payloads, deadline_s=60.0, tuner=None, linger_s=None):
    """One arm over a fresh pair; returns the arm's measured counters."""
    tx, rx, tx_link, rx_link = _pair()
    receiver = CoalesceReceiver(rx_link)
    receiver.arm()
    got = []
    err = []

    def rx_loop():
        try:
            got.extend(receiver.poll(deadline_s))
        except Exception as e:  # noqa: BLE001 - surfaced to the caller
            err.append(e)

    th = threading.Thread(target=rx_loop, daemon=True)
    th.start()
    t0 = time.monotonic()
    try:
        if mode == "solo":
            window_wait = _send_solo(tx_link, payloads, deadline_s)
            batches = len(payloads) + 1  # one chunk per message + EOS
        else:
            kwargs = {} if linger_s is None else {"linger_s": linger_s}
            sender = CoalesceSender(
                tx_link, tuner=tuner or CoalesceTuner(), **kwargs)
            window_wait = _send_coalesced(sender, payloads, deadline_s)
            batches = sender.batches + 1  # + EOS
        wall = time.monotonic() - t0
    finally:
        th.join(deadline_s + 1.0)
    if err:
        raise err[0]
    posts = len(_posts(tx))
    return {
        "arm": mode,
        "msgs": len(payloads),
        "batches": batches,
        "wall_s": wall,
        "msgs_per_s": len(payloads) / wall,
        "posts": posts,
        "posts_per_msg": posts / len(payloads),
        "window_wait_s": window_wait,
        "rx_ok": got == list(payloads),
    }


def run_bench(n_msgs=4096, msg_bytes=256, deadline_s=60.0,
              tuner=None, linger_s=None):
    payloads = [os.urandom(msg_bytes) for _ in range(n_msgs)]
    solo = run_arm("solo", payloads, deadline_s)
    coal = run_arm("coalesced", payloads, deadline_s,
                   tuner=tuner, linger_s=linger_s)
    return {"solo": solo, "coalesced": coal,
            "post_ratio": solo["posts"] / max(1, coal["posts"]),
            "speed_ratio": coal["msgs_per_s"] / max(1e-9, solo["msgs_per_s"])}


def format_report(rep):
    lines = ["arm          msgs/s      posts   posts/msg  batches  "
             "window_wait_s  rx_ok"]
    for arm in (rep["solo"], rep["coalesced"]):
        lines.append("%-11s %9.0f %8d %10.2f %8d %14.3f %6s" % (
            arm["arm"], arm["msgs_per_s"], arm["posts"],
            arm["posts_per_msg"], arm["batches"], arm["window_wait_s"],
            arm["rx_ok"]))
    lines.append("posts reduced %.1fx; end-to-end %.1fx" % (
        rep["post_ratio"], rep["speed_ratio"]))
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Coalesced vs one-chunk-per-message ring send A/B")
    p.add_argument("--msgs", type=int, default=4096)
    p.add_argument("--bytes", type=int, default=256)
    p.add_argument("--linger-s", type=float, default=None,
                   help="queued-age flush bound in seconds (default "
                        "CoalesceSender.LINGER_S; 0 flushes every send)")
    p.add_argument("--target", type=int, default=None,
                   help="initial batch-fill target bytes")
    p.add_argument("--deadline-s", type=float, default=60.0)
    args = p.parse_args(argv)
    tuner = CoalesceTuner(start=args.target) if args.target else None
    rep = run_bench(args.msgs, args.bytes, args.deadline_s,
                    tuner=tuner, linger_s=args.linger_s)
    print(format_report(rep))
    return 0 if rep["solo"]["rx_ok"] and rep["coalesced"]["rx_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
