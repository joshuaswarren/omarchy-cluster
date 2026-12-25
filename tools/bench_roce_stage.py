#!/usr/bin/env python3
"""bench_roce_stage.py — CP-KV staging overhead vs scatter-gather on a live
RoCEv2 link (arXiv:2612.26616v2; omarchy-cluster #13967/#13984).

Two processes on one host share one HCA port (loopback through the switch):
each opens its own Shim context, endpoints are exchanged over JSON files
next to --ep, both sides connect, and the sender moves N scattered KV
chunks to the peer by

  scatter-gather: N RDMA_WRITEs — one post + one poll per chunk
  staged (B=16):  gather the chunks into a staging MR in batch order,
                  then ceil(N/B) RDMA_WRITEs carry the packed batches

Both modes land the same bytes at the same offsets; the responder verifies
each layout (lossless gate) before the next mode, flips a flag word, and
the sender's report only prints after the final verified ack.

Usage (on the RoCE host, same --ep file for both processes):
  python3 tools/bench_roce_stage.py peer --ep /tmp/cpkv-ep.json [opts]
  python3 tools/bench_roce_stage.py send --ep /tmp/cpkv-ep.json [opts]
"""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                ".."))

from omarchy_cluster import roce_transport  # noqa: E402
from omarchy_cluster.roce_transport import (  # noqa: E402
    resolve_gid_index, scatter_write_chunks, stage_batches,
    stage_gather_write)

FLAG_OFF_FROM_END = 64


def round_chunks(n_chunks, chunk_size, src_gap=None):
    """Scattered sources: chunk i at src_gap * i so locality is defeated.
    Default stride is twice the chunk: adjacent but non-overlapping."""
    gap = chunk_size * 2 if src_gap is None else src_gap
    return [(i * gap, chunk_size) for i in range(n_chunks)]


def exchange(shim, role, ep_path, port, local_ip, sgid_index=None):
    """Publish our endpoint JSON, then wait for the peer's. An explicit
    sgid_index publishes that port GID directly (link-local loopback on
    hosts whose RoCE netdevs carry no IPv4, so there are no IPv4-mapped
    GID entries to resolve)."""
    if sgid_index is not None:
        gid_index = sgid_index
    else:
        gid_index = resolve_gid_index(shim, local_ip=local_ip, port=port)
    ep = {"gid": shim.gid(port, gid_index), "gid_index": gid_index,
          "qp": shim.qp_num(), "psn": shim.psn(), "rkey": shim.rkey(),
          "vaddr": shim.vaddr(), "len": shim.buf_len()}
    tmp = "%s.%s.tmp" % (ep_path, role)
    with open(tmp, "w") as f:
        json.dump(ep, f)
    os.replace(tmp, "%s.%s" % (ep_path, role))
    peer_role = "send" if role == "peer" else "peer"
    peer_path = "%s.%s" % (ep_path, peer_role)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if os.path.exists(peer_path):
            with open(peer_path) as f:
                return json.load(f), gid_index
        time.sleep(0.05)
    raise SystemExit("peer endpoint never appeared: %s" % peer_path)


def report(scatter_t, staged_t, n_chunks, chunk, batch, n_posts_staged):
    """The bench's three report lines, from per-leg wall-clock times. A leg
    with no recorded rounds, or whose median elapsed time is zero (a shim
    that does not advance the clock), measures nothing: the bench refuses
    rather than print an infinite rate or a 0.0x speedup."""
    if not scatter_t or not staged_t:
        raise SystemExit("bench_roce_stage: a leg recorded no rounds to "
                         "report on (warmup ate every round?)")
    med_s = statistics.median(scatter_t)
    med_g = statistics.median(staged_t)
    if not med_s or not med_g:
        raise SystemExit("bench_roce_stage: a leg reported no elapsed time "
                         "(zero median): the harness measured nothing")
    gbps_s = n_chunks * chunk / (med_s * 1e9)
    gbps_g = n_chunks * chunk / (med_g * 1e9)
    return [
        "scatter-gather: median %.3f ms | %.2f GB/s | %d posts"
        % (med_s * 1e3, gbps_s, n_chunks),
        "staged(B=%d):     median %.3f ms | %.2f GB/s | %d posts"
        % (batch, med_g * 1e3, gbps_g, n_posts_staged),
        "staged speedup: %.2fx | post reduction %d -> %d"
        % (med_s / med_g, n_chunks, n_posts_staged),
    ]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bench_roce_stage")
    ap.add_argument("role", choices=["peer", "send"])
    ap.add_argument("--ep", default="/tmp/cpkv-ep.json")
    ap.add_argument("--device-index", type=int, default=0)
    ap.add_argument("--port", type=int, default=1)
    ap.add_argument("--local-ip", default=None,
                    help="the NIC's IPv4 (picks the matching RoCEv2 GID)")
    ap.add_argument("--chunks", type=int, default=256)
    ap.add_argument("--chunk-size", type=int, default=65536)
    ap.add_argument("--src-gap", type=int, default=None,
                    help="source stride; default chunk*2 (scattered)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--mtu-enum", type=int, default=3, help="3 = MTU 1024")
    ap.add_argument("--sgid-index", type=int, default=None,
                    help="explicit source GID index (link-local loopback)")
    args = ap.parse_args(argv)

    # zero or negative counts make the legs empty or the report meaningless:
    # refuse at the boundary with a word, not a StatisticsError traceback
    for name in ("chunks", "chunk_size", "rounds", "batch"):
        if getattr(args, name) < 1:
            ap.error("--%s must be at least 1 (got %d)" % (name.replace("_", "-"), getattr(args, name)))
    if args.warmup < 0:
        ap.error("--warmup must not be negative (got %d)" % args.warmup)

    n_chunks = args.chunks
    chunk = args.chunk_size
    # a stride below the chunk size makes the chunks overlap - at 0 every
    # chunk shares one source offset and the last fill wins, and the peer's
    # scatter verify fails while the sender waits for the answer
    gap = args.src_gap if args.src_gap is not None else chunk * 2
    if gap < chunk:
        ap.error("--src-gap must be at least --chunk-size (got %d)" % gap)
    chunks = round_chunks(n_chunks, chunk, gap)
    scatter_span = n_chunks * gap + chunk
    staged_span = n_chunks * chunk
    my_len = max(scatter_span, staged_span) + FLAG_OFF_FROM_END + 4096
    flag_off = my_len - FLAG_OFF_FROM_END  # our own buffer's flag slot

    shim = roce_transport.load_shim(device_index=args.device_index)
    if shim is None:
        raise SystemExit(
            "libroce_shim.so missing (run tools/build-roce-shim.sh)")
    shim.register(my_len)
    local_ip = args.local_ip
    if local_ip is None:
        import socket
        try:
            local_ip = socket.gethostbyname(socket.gethostname())
        except OSError:
            local_ip = None

    ep, gid_index = exchange(shim, args.role, args.ep, args.port, local_ip,
                             sgid_index=args.sgid_index)
    roce_transport.connect_endpoint(shim, ep, gid_index,
                                           mtu_enum=args.mtu_enum)
    print("%s: connected (peer buffer %d bytes, gid index %d)"
          % (args.role, ep["len"], gid_index))

    peer_flag_dst = ep["len"] - FLAG_OFF_FROM_END
    if args.role == "peer":
        def verify(fill):
            for i in range(n_chunks):
                # both modes land chunk i contiguously at dst_base + i*chunk
                # (the source offsets are scattered at i*gap, the landing is
                # not); reading i*gap here asserted a layout nobody writes.
                want = bytes([i % 256]) * chunk
                off = i * chunk
                if shim.read(off, chunk) != want:
                    raise SystemExit("peer verify FAILED: %s chunk %d"
                                     % (fill, i))

        def answer(value):
            shim.write_local(flag_off, value.to_bytes(8, "little"))
            shim.post_write_to(peer_flag_dst, flag_off, 8)

        shim.wait_u64(flag_off, 1)
        verify("scatter")
        # clear the landed window BEFORE acking: scatter and staged write
        # the SAME bytes to the SAME offsets, so without this the staged
        # verify passes on scatter's leftovers even if every staged write
        # dropped (w71 on #266). The ack releases the sender's staged leg,
        # so the zero must land first or early batches get wiped.
        shim.write_local(0, b"\x00" * staged_span)
        answer(2)
        shim.wait_u64(flag_off, 3)
        verify("staged")
        answer(4)
        print("peer: both layouts verified lossless, ack 4 sent")
        shim.stage_free()
        return 0

    # ---- sender ----
    for i, (src_off, n) in enumerate(chunks):
        shim.write_local(src_off, bytes([i % 256]) * n)

    peer_flag_dst = ep["len"] - FLAG_OFF_FROM_END

    def post_flag(value):
        shim.write_local(flag_off, value.to_bytes(8, "little"))
        shim.post_write_to(peer_flag_dst, flag_off, 8)

    def timed(mode):
        times = []
        for r in range(args.warmup + args.rounds):
            t0 = time.monotonic()
            if mode == "scatter":
                scatter_write_chunks(shim, 0, chunks)
            else:
                stage_gather_write(shim, 0, chunks, batch=args.batch)
            times.append(time.monotonic() - t0)
        return times[args.warmup:]

    # the flag must be posted only after its leg's writes have completed —
    # the peer verifies on seeing the flag, and an early flag races the
    # not-yet-posted data writes (swe2high catch on #266). timed() returns
    # after every write of that mode was posted AND polled, so posting the
    # flag here orders it behind the whole leg on the same QP.
    scatter_t = timed("scatter")
    post_flag(1)
    shim.wait_u64(flag_off, 2, timeout_us=30_000_000)
    staged_t = timed("staged")
    post_flag(3)
    shim.wait_u64(flag_off, 4, timeout_us=30_000_000)
    print("peer verified both layouts lossless")

    for line in report(scatter_t, staged_t, n_chunks, chunk, args.batch,
                       len(stage_batches(chunks, batch=args.batch))):
        print(line)


if __name__ == "__main__":
    main()
