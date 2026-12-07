"""Random 17,825,792-byte reads (one Ergo MXFP4 expert projection) from cold files: the streamer's 4 pread threads
against one io_uring (O_DIRECT and buffered), arms alternated A B B A per round, page cache dropped for the files
before every arm (POSIX_FADV_DONTNEED); every arm of a round reads the same extents. Offsets are 4 KiB-aligned plus a fixed skew, as safetensors extents are.
Usage: python3 uring_read_bench.py N_READS ROUNDS FILE [FILE ...]"""
import os
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.environ.get("OC_ROOT", "."))
from omarchy_cluster import iobatch

n, rounds, paths = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
EXPERT = 17825792
SKEW = 520  # a safetensors data offset is 8 + header length: rarely 4 KiB-aligned


def drop():
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)


def picks(seed):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        p = rng.choice(paths)
        size = os.path.getsize(p)
        out.append((p, rng.randrange(0, size - EXPERT - 8192) // 4096 * 4096 + SKEW))
    return out


def pread4(work):
    fds = {p: os.open(p, os.O_RDONLY) for p in paths}
    with ThreadPoolExecutor(4) as ex:
        got = sum(len(b) for b in ex.map(lambda w: os.pread(fds[w[0]], EXPERT, w[1]), work))
    for fd in fds.values():
        os.close(fd)
    return got


def uring(direct, depth=64, chunk=1 << 20):
    def run(work):
        ring = iobatch.IoRing(depth=depth, chunk=chunk, direct=direct)
        reads = [ring.read(p, o, EXPERT) for p, o in work]
        got = sum(len(r.result()) for r in reads)
        ring.close()
        return got
    return run


_pooled = {}  # fixed_bytes -> the session's ring


def uring_pooled(window=8, fixed_bytes=iobatch.POOL_BYTES):
    """One ring for the whole session, `window` experts in flight, each buffer released after its bytes are read: the
    steady state of a stream-mode layer, where the same part sizes come round again. `fixed_bytes=0` reads into
    unregistered buffers."""
    def run(work):
        if fixed_bytes not in _pooled:
            _pooled[fixed_bytes] = iobatch.IoRing(fixed_bytes=fixed_bytes)
        ring, got, live = _pooled[fixed_bytes], 0, []
        for p, o in work:
            live.append(ring.read(p, o, EXPERT))
            if len(live) == window:
                r = live.pop(0)
                got += len(r.result())
                r.release()
        for r in live:
            got += len(r.result())
            r.release()
        return got
    return run


def uring_fresh(window=8):
    """The same window, with a new buffer for every read (no release)."""
    def run(work):
        ring, got, live = iobatch.IoRing(pool_bytes=0), 0, []
        for p, o in work:
            live.append(ring.read(p, o, EXPERT))
            if len(live) == window:
                got += len(live.pop(0).result())
        got += sum(len(r.result()) for r in live)
        ring.close()
        return got
    return run


arms = {"pread x4": pread4, "uring direct": uring(True), "uring buffered": uring(False)}
if os.environ.get("POOL"):
    arms = {"window fresh": uring_fresh(), "window pooled": uring_pooled()}
if os.environ.get("FIXED"):  # needs RLIMIT_MEMLOCK above the window's buffers, or every buffer reads unregistered
    arms = {"pooled plain": uring_pooled(fixed_bytes=0), "pooled fixed": uring_pooled()}
if os.environ.get("SWEEP"):
    arms = {"d%d c%dK" % (d, c >> 10): uring(True, d, c) for d in (16, 32, 64, 120) for c in (256 << 10, 1 << 20)}
mbps = {k: [] for k in arms}
cpu = {k: [] for k in arms}
names = list(arms)
for r in range(rounds):
    order = names + names[::-1] if r % 2 == 0 else names[::-1] + names
    for i, name in enumerate(order):
        drop()
        work = picks(r)  # every arm of a round reads the same extents
        t, c = time.perf_counter(), time.process_time()
        got = arms[name](work)
        dt, dc = time.perf_counter() - t, time.process_time() - c
        mbps[name].append(got / dt / 1e6)
        cpu[name].append(dc * 1e3 / (got / 1e9))
        print("round %d %-15s %d MB in %.3f s = %.0f MB/s, %.0f CPU ms/GB" % (r, name, got // 10**6, dt, got / dt / 1e6, cpu[name][-1]), flush=True)
for name in names:
    v = mbps[name]
    print("MEDIAN %-15s n=%d %.0f MB/s (min %.0f max %.0f), %.0f CPU ms/GB" % (name, len(v), statistics.median(v), min(v), max(v), statistics.median(cpu[name])))
for budget, ring in _pooled.items():
    print("ring fixed_bytes=%d registered_bytes=%d" % (budget, ring.registered_bytes))
