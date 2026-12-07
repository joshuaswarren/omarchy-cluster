"""What a stream-mode expert read spends after the SSD: `ExpertSource.to_array`'s copy into an MLX array, per GB, beside
the pooled io_uring read of the same bytes. Usage: python3 copy_cost.py N_READS FILE [FILE ...]"""
import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.environ.get("OC_ROOT", "."))
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

from omarchy_cluster import iobatch  # noqa: E402

n, paths = int(sys.argv[1]), sys.argv[2:]
EXPERT = 17825792
rng = random.Random(4)
ring = iobatch.IoRing()
read_s, copy_s, copy_cpu = [], [], []
for _ in range(n):
    p = rng.choice(paths)
    fd = os.open(p, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)
    off = rng.randrange(0, os.path.getsize(p) - EXPERT - 8192) // 4096 * 4096 + 520
    t = time.perf_counter()
    r = ring.read(p, off, EXPERT)
    raw = r.result()
    read_s.append(time.perf_counter() - t)
    t, c = time.perf_counter(), time.process_time()
    a = mx.array(np.frombuffer(raw, np.uint32).reshape(-1, 1024))  # what to_array does for packed codes
    mx.eval(a)
    copy_s.append(time.perf_counter() - t)
    copy_cpu.append(time.process_time() - c)
    r.release()
gb = EXPERT / 1e9
print("mlx %s, %d reads of %d bytes" % (mx.__version__, n, EXPERT))
print("MEDIAN read (cold, io_uring O_DIRECT, pooled) %.1f ms = %.0f MB/s" % (1e3 * statistics.median(read_s), gb * 1e3 / statistics.median(read_s)))
print("MEDIAN to_array copy %.1f ms = %.0f MB/s, %.0f CPU ms/GB" % (1e3 * statistics.median(copy_s), gb * 1e3 / statistics.median(copy_s), 1e3 * statistics.median(copy_cpu) / gb))
print("copy share of read+copy: %.0f%%" % (100 * statistics.median(copy_s) / (statistics.median(copy_s) + statistics.median(read_s))))
