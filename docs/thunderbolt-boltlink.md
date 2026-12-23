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
- **No engine routes through it yet.** `omarchy-cluster probe` records whether a pair could use it, and
  the link check below times it. Route choice stays TCP.
- **It does not make a small message faster than TCP.** Every message pays one TCP round trip for its
  head and its confirmation. The cable carries the bulk bytes. The latency upstream measures (a 4 KiB
  round trip in 16 µs against 139 to 266 µs for TCP on the same cable, two M1 Pro) needs both
  programs polling the device in step, which is a job for the tensor collectives in omarchy-mlx.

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

## 3. Check and time the link

The link needs an IP path between the two Macs for its control channel, and both need the same cluster
token (`~/.config/omarchy-cluster/token`). Any path works: the LAN, or the cable's own network interface
if it is up alongside the module (not verified here).

```sh
python -m omarchy_cluster.tbxdma_transport serve --addr 10.0.0.2:8031          # on the M2 Max
python -m omarchy_cluster.tbxdma_transport check --addr 10.0.0.2:8031          # on the M1 Max: the cable
python -m omarchy_cluster.tbxdma_transport check --addr 10.0.0.2:8031 --tcp    # the same over TCP only
```

`check` prints the path it used (`tb_xdma` or `tcp`, with the reason), the echo throughput and five
ping times. Compare the two runs: that comparison is the first measurement this pair will have. The
backend is Python and copies each chunk in and out of the device's buffers, so do not assume it reaches
the 16 to 18 Gbit/s upstream's C benchmark streamed at between two M1 Pro.

## How the link stays safe

The kernel interface leaves three things to the caller: a frame has no length or sequence number, so a
receive must ask for exactly what was sent; a receive busy-polls a CPU until its timeout; and after any
error both ends must run the module's SYNC handshake. So:

- Every message is announced on the TCP channel by a 64-byte head: sequence number, length, CRC-32 of
  the payload, the link's epoch, and a CRC over the head. The receiver waits on the socket, not in a
  busy-polling ioctl, and knows each length before it touches the device.
- The body crosses the cable in chunks of at most 512 KiB. The receiver answers each chunk on the cable
  with the CRC it read, and the sender continues only on a match.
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

| `status` or `check` says | Do |
|---|---|
| `tb_xdma module not loaded` | `sudo insmod ./tb_xdma.ko` on this Mac. |
| `module loaded, no Thunderbolt peer running it` | Load it on the other Mac; check the cable is a Thunderbolt or USB4 data cable; `dmesg \| grep tb_xdma`. |
| `no read/write access` | `chown` the device or install the udev rule. |
| `another process holds it` | One opener at a time: stop the other process. |
| `failed: sync or probe: ETIMEDOUT` | The peer did not reach SYNC in time, or the cable ends at another machine. |
| `hopid differs` or `e2e differs` | Reload the module with the same parameters on both. |
| `the peer does not hold this cluster's token` | Copy the same token to both. |
