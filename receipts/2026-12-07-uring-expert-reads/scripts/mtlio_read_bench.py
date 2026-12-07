"""macOS: random 17,825,792-byte expert reads, the streamer's 4 pread threads (F_NOCACHE) against MTLIO with reused
buffers, 8 experts in flight, every arm of a round on the same extents, arms alternated A B B A. With PURGE=1 the
page cache is purged before every arm (`sudo -n purge`). Usage: python3 mtlio_read_bench.py N_READS ROUNDS FILE..."""
import fcntl
import os
import random
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.environ.get("OC_ROOT", "."))
from omarchy_cluster import mtlio

n, rounds, paths = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
EXPERT = 17825792
F_NOCACHE = 48


def purge():
    if os.environ.get("PURGE"):
        subprocess.run(["sudo", "-n", "purge"], check=True)


def picks(seed):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        p = rng.choice(paths)
        out.append((p, rng.randrange(0, os.path.getsize(p) - EXPERT - 8192) // 4096 * 4096 + 520))
    return out


def pread4(work):
    fds = {}
    for p in paths:
        fds[p] = os.open(p, os.O_RDONLY)
        fcntl.fcntl(fds[p], F_NOCACHE, 1)
    with ThreadPoolExecutor(4) as ex:
        got = sum(len(b) for b in ex.map(lambda w: os.pread(fds[w[0]], EXPERT, w[1]), work))
    for fd in fds.values():
        os.close(fd)
    return got


_q = []


def mtl(work, window=8):
    if not _q:
        _q.append(mtlio.MtlQueue())
    q, got, live = _q[0], 0, []
    for p, o in work:
        live.append(q.read(p, o, EXPERT))
        if len(live) == window:
            r = live.pop(0)
            got += len(r.result())
            r.release()
    for r in live:
        got += len(r.result())
        r.release()
    return got


arms = {"pread x4": pread4, "mtlio pooled": mtl}
mbps = {k: [] for k in arms}
cpu = {k: [] for k in arms}
names = list(arms)
for r in range(rounds):
    order = names + names[::-1] if r % 2 == 0 else names[::-1] + names
    for name in order:
        purge()
        work = picks(r)
        t, c = time.perf_counter(), time.process_time()
        got = arms[name](work)
        dt, dc = time.perf_counter() - t, time.process_time() - c
        mbps[name].append(got / dt / 1e6)
        cpu[name].append(dc * 1e3 / (got / 1e9))
        print("round %d %-13s %d MB in %.3f s = %.0f MB/s, %.0f CPU ms/GB" % (r, name, got // 10**6, dt, got / dt / 1e6,
                                                                          cpu[name][-1]), flush=True)
for name in names:
    v = mbps[name]
    print("MEDIAN %-13s n=%d %.0f MB/s (min %.0f max %.0f), %.0f CPU ms/GB" % (
        name, len(v), statistics.median(v), min(v), max(v), statistics.median(cpu[name])))
