"""Random 17,825,792-byte preads (one Ergo MXFP4 expert projection) from one file, page cache dropped first:
1 thread vs 4 vs 8. Usage: python3 pread_threads_bench.py FILE [N_READS]"""
import os, random, sys, time
from concurrent.futures import ThreadPoolExecutor
path, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 32
size, chunk = os.path.getsize(path), 17825792
random.seed(1)
for threads in (1, 4, 8, 1):
    fd = os.open(path, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    offs = [random.randrange(0, size - chunk) // 4096 * 4096 for _ in range(n)]
    t = time.perf_counter()
    with ThreadPoolExecutor(threads) as ex:
        got = sum(len(b) for b in ex.map(lambda o: os.pread(fd, chunk, o), offs))
    dt = time.perf_counter() - t
    os.close(fd)
    print("%d threads: %d MB in %.3f s = %.0f MB/s" % (threads, got // 10**6, dt, got / dt / 1e6), flush=True)
