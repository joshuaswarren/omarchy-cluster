# io_uring expert reads (2026-12-07)

`omarchy_cluster/iobatch.py` reads a stream-mode expert projection on one io_uring: O_DIRECT, the 4 KiB-aligned span
around the range split into 1 MiB chunks, 64 in flight. `ExpertCache.submit` starts the reads and returns; `take`
reaps only what it needs. The four pread threads stay for HTTP Range reads and for hosts without liburing (macOS).

## Result

Random 17,825,792-byte reads (one Ergo MXFP4 expert projection), 64 per arm, page cache dropped for the files before
every arm, every arm of a round reading the same extents, arms alternated A B C C B A, 6 rounds (12 samples each).
Throughput is the bytes the reader delivers per second; both hosts store the files on btrfs with `compress=zstd:1`.

| Host | Files | pread x4 | io_uring O_DIRECT | io_uring buffered |
|---|---|---:|---:|---:|
| 13-inch M1, APPLE SSD AP2048Q | 9B gguf + safetensors, parakeet | 2570 MB/s (2307-2627) | **3003 MB/s** (2726-3058) | 2615 MB/s |
| 16-inch M1 Max, APPLE SSD AP4096R | Qwen4-35B-A3B oQ4e shards | 5234 MB/s (2582-5935) | **6195 MB/s** (5715-6926) | 2729 MB/s |

Medians, min-max in parentheses. Queue sweep on the 16-inch (`SWEEP=1`): 1 MiB chunks beat 256 KiB at every depth,
and depth 64 was the best of 16/32/64/120. The 16-inch ran beside other lanes' CPU jobs (load 6-23); the 13-inch was
quiet (load 2-5).

`results/` holds the raw output with kernel, SSD model, `nr_requests` and `max_sectors_kb`.
`scripts/uring_read_bench.py N_READS ROUNDS FILE...` reproduces it (`OC_ROOT` points at the package).

## Tests

`tests/test_iobatch.py` (8 cases: byte-exact ranges across chunks and past the queue depth, direct and buffered; a
range past the end fails by name; a file ending inside a block fails the range past it, direct and buffered; a refused submit neither loses its reads nor wedges `close()`; tmpfs falls back to buffered; the expert cache reads on the ring what pread reads)
passes on both hosts. With every chunk read into the start of its buffer, 4 of the first 5 fail; on the pre-fix short-read logic the end-of-file case hangs. `tests/test_experts_overlap.py`
and `tests/test_experts_mlx.py` give the same result with and without this change on the 16-inch (21 pass; the same
2 `test_experts_mlx` cases fail on main by one bfloat16 ulp).

## Not measured here

Ergo end to end on a lab Mac (626 GB does not fit their disks). O_DIRECT also stops the page cache from keeping
experts the LRU dropped; on a node with RAM to spare beyond the planner's resident budget that cache no longer helps.

## Buffer reuse

A read's buffer goes back to the ring once `ExpertCache` has copied it into an MLX array (`Read.release`), and the
next read of the same size takes it (up to 512 MiB kept free). A fresh 17.8 MB buffer cost a page fault per page for
the kernel to read into. `POOL=1` runs one ring per session with 8 experts in flight, each buffer released after its
bytes are read, against the same window with a new buffer per read; same extents per round, 6 rounds, 12 samples:

| Host | fresh buffers | reused buffers |
|---|---:|---:|
| 13-inch M1 | 3134 MB/s, 707 CPU ms/GB | **3471 MB/s, 84 CPU ms/GB** |
| 16-inch M1 Max | 6577 MB/s, 512 CPU ms/GB | **7544 MB/s, 110 CPU ms/GB** |

`results/pool-*.txt`. Tests: a released buffer serves the next read of its size and refuses release while in flight; a failed read keeps its buffer until the kernel has returned every chunk;
expert arrays keep their bytes after their buffer is reused (eight `take`s share one buffer; with the release removed
from `take`, eight buffers are taken and the test fails).
