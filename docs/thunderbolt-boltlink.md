# BoltLink (`tb_xdma`) over a Thunderbolt cable between two Linux Macs

[BoltLink](https://github.com/zachcolem/boltlink) is an out-of-tree Linux kernel module by Zach Coleman.
Two Linux hosts joined by a Thunderbolt 3/4 or USB4 cable that both load `tb_xdma.ko` get a character
device, `/dev/tb_xdmaN`, and frames written on one end land in the other end's memory without the
network stack. `omarchy_cluster/tbxdma_transport.py` is omarchy-cluster's backend for it.

This page is for the pair this was written for: an M1 Max with 64 GB and an M2 Max with 96 GB, both on
Omarchy M+ (kernel `linux-aurora`), 160 GB of memory between them.

## Status: read this first

- **Nothing here has run on real hardware.** The backend's tests use a pretend cable that follows the
  module's rules. No number on this page was measured on the M1 Max and M2 Max pair; the figures quoted
  from upstream are upstream's, on other machines.
- **Check that each Mac has a Thunderbolt domain under Linux before anything else**:
  `ls /sys/bus/thunderbolt/devices` must list a `domain0` on both. The module can do nothing without
  one. Upstream reports runs on M1 Pro pairs, an M4 Pro and Intel; it names no M2 Max.
- **It is opt-in and experimental.** omarchy-cluster never loads a kernel module. Detection reads sysfs
  and never opens the device. Upstream calls the module an experimental research module and says to
  keep a fallback boot path.
- **No engine routes through it yet.** `omarchy-cluster probe` records whether a pair could use it, the
  link check below says whether the cable carries messages, and the benchmark measures it against TCP.
  Route choice stays TCP.
- **It does not make a small message faster than TCP.** Every message pays one TCP round trip for its
  head and its confirmation, so a body of one frame (4096 bytes) or less is sent on the socket with its
  head and never touches the cable. The cable carries the bulk bytes. The latency upstream measures (a
  4 KiB round trip in 16 µs against 139 to 266 µs for TCP on the same cable, two M1 Pro) needs both
  programs polling the device in step, which is a job for the tensor collectives in omarchy-mlx. The
  benchmark times that floor on this pair too, so the number exists before anyone builds on it.

## 1. Build and load the module, on both Macs

Follow upstream's README; the backend is pinned to its ioctl layout at commit `a8e96d7`.

```sh
git clone https://github.com/zachcolem/boltlink && cd boltlink && git checkout a8e96d7
make sim-quick                 # upstream's simulator: no Thunderbolt hardware needed
make module                    # needs headers for the running kernel
sudo insmod ./tb_xdma.ko       # the same parameters on both Macs
```

- Build only for the running kernel. `linux-aurora` is built with Clang, so the module must be too
  (`clang`, `lld`, `llvm` installed). Upstream warns that a GCC-built module on such a kernel can crash
  the Mac at `insmod`; `make module` checks for the known cause.
- `hopid` (default 10) and `e2e` (default 0) must match on both peers. Between two Apple Silicon Macs
  either `e2e` value works as long as both use it.
- Leave `rx_cached` at its default, 1. On Apple's M1-class Thunderbolt controller a coherent receive
  pool is uncached memory. With `rx_cached=1` the module allocates a cacheable pool
  (`dma_alloc_noncoherent`) and syncs each frame before reading it. Upstream measured a 4 KiB sum on two
  M1 Pro going from 383.6 µs to 8.8 µs with it. `cat /sys/module/tb_xdma/parameters/rx_cached` prints `Y`.
- With the cable in and the module loaded on both ends, `/dev/tb_xdma0` appears on each. It is
  `root:root 0600`. For a test run, `sudo chown "$USER" /dev/tb_xdma0`; for a lasting rule see
  upstream's `contrib/70-tb-xdma.rules`.
- One process may hold a device. Stop whatever holds it before `sudo rmmod tb_xdma`.

## 2. See what omarchy-cluster sees

```sh
python -m omarchy_cluster.tbxdma_transport status   # on each Mac
omarchy-cluster probe                               # from either: prints a tb_xdma line per pair
```

`status` says why when it is not available: `tb_xdma module not loaded`, `module loaded, no Thunderbolt
peer running it`, or `no read/write access to /dev/tb_xdma0`. `probe` marks a pair eligible only when
both ends report a usable device and the same `hopid` and `e2e`, and warns when either has `rx_cached=0`.

## 3. Check the link

The link needs an IP path between the two Macs for its control channel, and both need the same cluster
token (`~/.config/omarchy-cluster/token`). Any path works: the LAN, or the cable's own network interface
if it is up alongside the module (not verified here).

```sh
python -m omarchy_cluster.tbxdma_transport serve --addr 10.0.0.2:8031          # on the M2 Max
python -m omarchy_cluster.tbxdma_transport check --addr 10.0.0.2:8031          # on the M1 Max
```

`check` prints the path it used (`tb_xdma` or `tcp`, with the reason), an echo throughput and five
ping times. It is a smoke test: it says whether the cable carries messages. Stop the `serve` before
the next step, because one process may hold the device.

## 4. Measure it against TCP

```sh
python -m omarchy_cluster.tbxdma_bench selftest                             # either Mac: is the harness sound here
python -m omarchy_cluster.tbxdma_bench serve --addr 10.0.0.2:8032 --cpu 4    # on the M2 Max
python -m omarchy_cluster.tbxdma_bench run --addr 10.0.0.2:8032 --cpu 4 \
    --gaps-us 0,2000 --label "M1 Max to M2 Max, e2e=0" --out tbxdma-bench.json   # on the M1 Max
```

`selftest` runs both ends in one process over a pretend cable. It proves the harness works on that
machine and measures nothing; its table says so on the first line.

One `run` times echo round trips at nine sizes from 64 bytes to 16 MiB over five paths. The paths take
turns at each size, so a machine that warms up or slows down during the run does so for all of them.
Every round trip is compared byte for byte with what was sent.

| Leg | What is timed | Cable |
|---|---|---|
| `tcp-raw` | Bare TCP on the link's own socket: no head, no checksum. | no |
| `link-tcp` | The checked link with every body on the socket. | no |
| `link-cable` | The checked link with every body on the cable, whatever its size. | yes |
| `cable-pingpong` | `SEND` then `RECV` on the device with nothing around them, up to one 64 KiB burst. | yes |
| `cable-exchange` | `EXCHANGE` on the device: both ends send and receive at once, up to the 512 KiB pool. | yes |

How to read the table:

- **`cable-pingpong` and `cable-exchange` are the floor**: what the module gives two programs that stay
  in step and check nothing. Upstream's C figures on two M1 Pro are 16.8 µs for a 4 KiB `SEND`/`RECV`
  round trip and 8.8 µs for a 4 KiB exchange with its sum. Ours pass through Python (a copy into and out of the
  device's pools, and the system calls), so expect more. `kernel_p50_us` in the JSON is the module's own
  clock for the same transfers, without Python.
- **`link-cable` against `link-tcp` says from which size the cable pays.** The table's last lines name
  that size and a `min_cable_bytes` to give `Link`. Until this pair has been measured the default stays
  at one frame.
- **`link-cable` against the floor is what the link's safety costs**: the head, the checksums, the
  confirmation on TCP.
- **Gbit/s is size × 8 / median round trip**: the bits that crossed in each direction per second of
  echoing. A one-way stream can reach up to twice that.
- **`--gaps-us 0,2000`** repeats the sizes up to 64 KiB with the client asleep for 2 ms before each
  round trip, for what a link that sat idle costs. Upstream saw its 4 KiB exchange and sum go from
  8.8 to 12.1 µs. The server waits in its receive meanwhile, so this idles one end only.
- **`--cpu`** pins each process to one CPU. Pick a performance core on each Mac; `lscpu -e` lists the
  cores with their top frequency. The example's CPU 4 is not checked for either machine.
- **A row marked `MIXED`** is `link-cable` where bodies fell back to TCP. It is not a cable
  measurement and is left out of the crossover. **A line starting `FAILED`** is a leg that went wrong;
  the cable is resynced and the run goes on, and that leg has no row at that size.
- **The two `device during the run` lines must read 0 CRC errors and 0 overruns.** Anything else means
  frames were lost or damaged and the times above them are suspect.
- **`--chunk-kib`** sets the burst (default 64). Raise it, up to 504, only to learn whether this pair
  holds a larger burst without overruns; both ends must be given it.

Keep the JSON. It records the kernel, the module's `hopid`, `e2e` and `rx_cached` and the link's speed
and width for both ends, and names no host and no address. That file is the first measurement this pair
will have.

## How the link stays safe

The kernel interface leaves three things to the caller: a frame has no length or sequence number, so a
receive must ask for exactly what was sent; a receive busy-polls a CPU until its timeout; and after any
error both ends must run the module's SYNC handshake. So:

- Every message is announced on the TCP channel by a 64-byte head: sequence number, length, CRC-32 of
  the payload, the link's epoch, and a CRC over the head. The receiver waits on the socket, not in a
  busy-polling ioctl, and knows each length before it touches the device.
- The body crosses the cable in chunks of 64 KiB. The receiver answers each chunk on the cable with the
  CRC it read, and the sender continues only on a match, so one chunk at most is in flight. This is
  the caller's job, not the module's: `SEND` pushes a whole transfer at once, and the module keeps 128
  receive buffers posted, so a 512 KiB transfer and its end marker are one frame more than a receiver
  that is not yet reading can hold. Sixteen frames is the burst upstream's own one-way soak sends
  between turns. The two ends agree on the chunk size when they connect.
- A body of one frame or less goes on the socket with its head, in one write. The socket runs with
  `TCP_NODELAY`: a head followed by its body is the write-write-read pattern that Nagle's algorithm
  holds back for the peer's delayed ACK, which cost about 90 ms a round trip on loopback before it was
  set.
- The receiver confirms the whole message on TCP. A message is delivered once, in order, or not at all.
- **Any device error, timeout or checksum mismatch switches the link to TCP**, and the same message is
  sent again on the socket. The cable is tried again after a cool-off (30 s, doubling) with a fresh SYNC
  and a nonce probe both ends confirm. After the first bring-up a link retries at most three times.
- The probe carries a nonce agreed on the authenticated socket, so a cable that ends at some other
  machine is not trusted.
- TCP keepalive probes (after 5 s idle, every 2 s, three tries) notice a host that vanished. Every
  device wait is bounded (2 s by default, 15 s for SYNC). A fault on the TCP channel itself ends the
  link with an error instead of guessing where the stream is.

Security: the connection is authenticated once, by HMAC with the cluster token. Later frames are not
signed and nothing is encrypted, on the socket or on the cable. Upstream's own note applies: connect only
trusted peers. Keep the control channel off shared networks.

## What BoltLink touches across Omarchy M+

| Track | What it could mean |
|---|---|
| omarchy-mlx | The largest gain. Upstream's C library has in-step FP32, FP16 and BF16 sums and a registered-memory mode that sends from, and receives into, pinned pages or a GPU dma-buf with no copy. That is the shape of the per-token activation exchange between ranks. It would be a collectives backend there, not this one. |
| omarchy-cluster | This backend: detection, pair eligibility, a checked bulk link with TCP fallback, and the link check. Engine routing waits for a measurement on real hardware. |
| ANE | No overlap in function. Both are out-of-tree modules for `linux-aurora`, so both need a rebuild for each kernel update, and a DKMS package would be the way to ship this one. |
| Mesa Honeykrisp | Only through zero-copy: the registered mode imports a dma-buf exported from the GPU. It does not wait on the buffer's fences, so the caller must order GPU work around each exchange. |
| macOS | None. The module is Linux-only and both ends need it. A macOS node, or a mixed pair, stays on TCP. |

## When it does not work

| `status`, `probe`, `check` or the benchmark says | Do |
|---|---|
| `tb_xdma module not loaded` | `sudo insmod ./tb_xdma.ko` on this Mac. |
| `module loaded, no Thunderbolt peer running it` | Load it on the other Mac; check the cable is a Thunderbolt or USB4 data cable; `dmesg \| grep tb_xdma`. |
| `no read/write access` | `chown` the device or install the udev rule. |
| `another process holds it` | One opener at a time: stop the other process. |
| `failed: sync or probe: ETIMEDOUT` | The peer did not reach SYNC in time, or the cable ends at another machine. |
| `hopid differs` or `e2e differs` | Reload the module with the same parameters on both. |
| `the peer does not hold this cluster's token` | Copy the same token to both. |
| bench: `skipped link-cable ... the cable is not in use` | The reason follows; `status` on each Mac says more. |
| bench: `FAILED cable-pingpong` or `cable-exchange` with `ETIMEDOUT` or `EIO` | The two ends lost step or a frame. If the error lines show overruns, try `e2e=1` on both; if it repeats at one size, keep the JSON and the `dmesg` lines. |
| bench: a `MIXED` row | A body failed on the cable and the link moved to TCP. `tb_reason_at_end` in the JSON says why. |
