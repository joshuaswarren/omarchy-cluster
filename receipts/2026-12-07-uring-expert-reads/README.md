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

## macOS: MTLIO (opt-in)

`omarchy_cluster/mtlio.py` gives macOS the same read/result/release interface on a concurrent MTLIO queue into
shared-storage MTLBuffers, reused by size; `mtlio_shim.m` is built with clang on first use. Expert streaming uses it
only with `OMARCHY_EXPERT_MTLIO=1`. Mac Studio M1 Ultra, macOS 26.6.2, `mtlio_read_bench.py 64 4`, page cache purged
before every arm, 8 experts in flight, A B B A, 8 samples per arm:

| Drive | pread x4 (F_NOCACHE) | MTLIO, reused buffers |
|---|---:|---:|
| internal SSD | 6489 MB/s, 190 CPU ms/GB | 6817 MB/s (+5%), 216 CPU ms/GB |
| external USB SSD | 815 MB/s, 223 CPU ms/GB | 814 MB/s, 224 CPU ms/GB |

A 5% edge on the internal drive and parity on USB (the link is the bound) do not justify a compile step by default,
so the pread pool stays the macOS default. `tests/test_mtlio.py` 4/4 on the Studio.

Repeat on 2026-12-08 at `175e39d`, internal SSD, `mtlio_read_bench.py 64 6`, same purge and arm alternation (raw:
`results/mtlio-studio-internal-ssd-2026-12-08.txt`; `tests/test_mtlio.py` 5/5):

| Drive | pread x4 (F_NOCACHE) | MTLIO, reused buffers |
|---|---:|---:|
| internal SSD | 7298 MB/s, 140 CPU ms/GB | 7418 MB/s (+1.6%), 159 CPU ms/GB |

The margin narrowed from +5% to +1.6% because both readers got faster between runs and the pread pool gained more:
pread 6489 -> 7298 MB/s (+12%), MTLIO 6817 -> 7418 MB/s (+9%).
The internal drive is close to its ceiling under either reader, so the macOS default stays the pread pool; MTLIO's edge shows up only where the queue absorbs the first-touch cost that pread pays per read.

## Cross-OS summary

Same 17.8 MB expert reads, matched cold-cache arms, batched reader against the 4-thread pread pool on each host.
Linux numbers are the non-pooled io_uring O_DIRECT baseline matched against pread x4; with reused buffers the same reads stack to 3471/7544 MB/s. macOS is the opt-in MTLIO reader.

| Host | OS | pread x4 | batched reader | throughput | CPU/GB |
|---|---|---:|---:|---:|---:|
| 13-inch M1, AP2048Q | Linux, btrfs zstd | 2570 MB/s | io_uring O_DIRECT 3003 MB/s | **+17%** | — |
| 16-inch M1 Max, AP4096R | Linux, btrfs zstd | 5234 MB/s | io_uring O_DIRECT 6195 MB/s | **+18%** | — |
| Mac Studio M1 Ultra, internal SSD | macOS 26.6.2 | 7298 MB/s | MTLIO pooled 7418 MB/s | +1.6% | 140 -> 159 ms |
| Mac Studio M1 Ultra, external USB SSD | macOS 26.6.2 | 815 MB/s | MTLIO pooled 814 MB/s | parity | 223 -> 224 ms |

The Linux wins stack on top of buffer reuse (3471/7544 MB/s, CPU 707->84 and 512->110 ms/GB, sections below) and
registered fixed buffers — neither was measured against pread, so the table pairs only direct comparisons. io_uring
pays where the drive is faster than the threads' syscall overhead (the Linux hosts are CPU-bound at their SSD
ceilings); MTLIO pays almost nothing on a drive that already saturates under four pread threads.

## Registered buffers

A pooled buffer is now registered with the ring once, in a sparse fixed-buffer table, and read with `read_fixed`. The
kernel stops pinning and unpinning its pages for every 1 MiB chunk. A buffer the pool drops is unregistered. The rank
lets the ring register up to `planner.in_flight_bytes` (`experts.reserve_read_buffers`).

`FIXED=1` runs two pooled rings, one with registration off (`fixed_bytes=0`) and one with it on, window 8, the same
extents per round, page cache dropped before every arm, 6 rounds (12 samples each). The file is 8 GiB of random bytes,
so btrfs stores every extent uncompressed (`filefrag` shows no encoded extent). Run 2026-12-07 at load 1.6-2.7.

| Host | registration off | registration on | rounds with less CPU |
|---|---:|---:|---:|
| 13-inch M1 | 3496 MB/s, 88 CPU ms/GB | 3494 MB/s, **74 CPU ms/GB** | 6 of 6 |
| 16-inch M1 Max | 9410 MB/s, 30 CPU ms/GB | 9416 MB/s, **24 CPU ms/GB** | 6 of 6 |

`results/fixed-*.txt`; each run ends with the bytes each ring registered (142,639,104 = the 8 buffers of the window).
Every arm of a round reads the same extents, so the SSD controller may serve some repeats from its cache; the
16-inch numbers are compared between the two arms only.

Registered pages count against RLIMIT_MEMLOCK. The lab Macs allow 8 MiB, less than one 17.8 MB expert buffer, so with
the default limit every expert read stays unregistered and nothing changes. The runs above raised the limit for the
bench process only (`sudo prlimit --memlock=unlimited:unlimited`, then `setpriv` back to the user). A rank gets the
gain only where its user's limit covers `planner.in_flight_bytes`; the agent is a user unit, so that limit comes from
the user manager (`/etc/systemd/system/user@.service.d/`, `LimitMEMLOCK=`), not from the agent unit.

Tests: registered reads come back byte-exact across chunks and past the depth, direct and buffered, and a reused
buffer keeps its slot; a buffer past the budget, or refused by the lock limit, reads unregistered and byte-exact; a
dropped buffer frees its slot. With `read_fixed` given the buffer start instead of each chunk's address, 3 of these
fail. `test_experts_mlx` fails the same 3 cases on main and on this branch on the 13-inch.
