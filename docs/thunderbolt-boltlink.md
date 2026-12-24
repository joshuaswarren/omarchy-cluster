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
- **Both ends must run Linux.** The module is a Linux kernel module. A Mac that is running macOS
  cannot be an end of this link and stays on TCP; that covers a Mac Studio kept on macOS and any
  dual-boot Mac while it is booted into macOS. `tbxdma_preflight local` says so in its first line.
- **Check that each Mac has a Thunderbolt domain under Linux before anything else**:
  `python -m omarchy_cluster.tbxdma_preflight local` reads it from sysfs. The module can do nothing
  without one. Upstream reports runs on M1 Pro pairs, an M4 Pro and Intel; it names no M2 Max. Read on
  2026-12-23, the M2 Max showed `domain0` with an eGPU on it, no other host on the bus, and no module
  loaded: the domain is there, the cable and the module are not yet.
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

Eligibility starts from each node's own state. With more than two Linux Macs, two that each hold a device need not
be cabled to each other, so each agent also reports its Thunderbolt bus (its own router ids, the hosts
on the bus, which device ends at which host) and `probe` adds `cabled to each other` or `not cabled to
each other` to the pair's line, with the device on each end. It says neither when an end reports no bus.
`omarchy-cluster check-links` ([command reference](cli.md)) then says, for each pair a cable joins,
whether `tb_xdma` can use it and why not, and whether the cluster still has the links it was built with.
When all usable devices on one end are known to lead to other hosts, that cable cannot carry this pair.
An unknown device endpoint is still left to the live handshake.

### A machine with two cables: one network per cable

This is about the IP network on the cable (`thunderbolt-net`), which the link's control channel, the
probe and every TCP fallback use. It applies to any machine in the middle of a chain of Macs and to every
machine of a closed ring.

Each cable gives a machine one interface (`thunderbolt0`, `thunderbolt1`), and NetworkManager's default
gives each a link-local address, all in `169.254.0.0/16`. A machine with two cables then has two routes
for that one network and sends everything for it out of the interface with the lower metric.

Read on 2026-12-23 from three lab Macs cabled M5 Max to M2 Max to M1 Max (sysfs and `/proc/net` only,
nothing sent): both cables negotiated 2 lanes at 20 Gb/s each way; the M2 Max had `169.254.0.0/16` on
`thunderbolt0` (metric 101, the M1 Max's cable) and on `thunderbolt1` (metric 102, the M5 Max's cable);
and its ARP table held the M5 Max's address as an unanswered entry on `thunderbolt0`, the wrong cable.

Run on Linux 7.0.14 with that addressing and those metrics, in three network namespaces joined by veth
pairs (not on the Macs, and not over Thunderbolt), one TCP connection each. The script and its output are
in [`receipts/2026-12-23-two-cables-one-network`](../receipts/2026-12-23-two-cables-one-network/README.md):

| From, to | As addressed | Source rule on the middle | Cable on its own /30 |
|---|---|---|---|
| middle to the neighbour on the higher-metric cable, plain connect | no connection | no connection | connects |
| the same, source address bound (as `probe` does) | no connection | connects | connects |
| that neighbour to the middle | no connection | connects | connects |
| middle and the other neighbour, either way | connects | connects | connects |
| the two ends to each other | no connection | not run | not run |

So as addressed, one of the two cables carries no IPv4, and the pair falls back to the LAN. `check-links`
reports it as a failed `direct-link` with the reason, and as an `addresses` warning on the machine in the
middle. A source rule (`ip rule add from <address> lookup <table>` with the network's route in that table)
is enough for the probe and for replies, but not for a program that connects without binding its source
address. A network of its own on each cable needs nothing of the programs. In the namespaces the change
was this, written with the interface names of the Macs:

```sh
# middle, on the interface of the cable in question    # the neighbour on that cable
ip addr del 169.254.25.1/16 dev thunderbolt1         ip addr del 169.254.2.5/16 dev thunderbolt0
ip addr add 10.78.0.1/30 dev thunderbolt1              ip addr add 10.78.0.2/30 dev thunderbolt0
```

On a machine where NetworkManager manages the interface, set the address in its connection instead, or it
puts the link-local address back; that has not been tried here. Use a different `/30` for each cable. After
the change run `omarchy-cluster probe` again: the stored table still holds the old addresses.

**In a closed ring of three Macs give every cable its own `/30`.** Every machine then has two cables, and a
cable works only when both its ends send out of it. As addressed by default at most one of the three works.
None does when each machine prefers the cable to the next one round: every pair is then on the LAN, and
pulling any cable makes another one work. A `/30` on one cable, enough for a row, gives two that work.
This is from `tests/test_ring_failover.py`, which runs the probe on a model of the routing above. The lab's
Macs are in a row, and no ring has been cabled.

The agent tells the cluster which bus device each Thunderbolt interface sits on, so with or without this
fault `probe` counts as a pair's cable only the interfaces of the cable that joins them.

## 3. Preflight: is this node ready, is this pair ready

The link needs an IP path between the two Macs for its control channel, and both need the same cluster
token (`~/.config/omarchy-cluster/token`). Any path works: the LAN, or the cable's own network interface
if it is up alongside the module (not verified here). Prefer the LAN. The control channel is also the
link's fallback, and the cable's own interface goes when the cable does: on that path a pulled cable
ends the link, where on the LAN it costs the cable and the messages carry on over TCP.
`link_discovery.control_route` picks the fastest measured route of a pair that is not on the Thunderbolt
bus, and `check-links` warns when a pair has none.

```sh
python -m omarchy_cluster.tbxdma_preflight local                              # on each Mac: reads sysfs, opens nothing
python -m omarchy_cluster.tbxdma_bench serve --addr 10.0.0.2:8032 --cpu 4     # on the M2 Max; leave it running
python -m omarchy_cluster.tbxdma_preflight pair --addr 10.0.0.2:8032          # on the M1 Max
```

Each prints one line per check (`ok`, `warn`, `fail` or `skip`) and ends `READY` or `NOT READY` with the
checks that failed; the exit code is 0 or 2. A node or a pair is ready when nothing failed.

`local` asks, from sysfs alone:

| Check | Fails when |
|---|---|
| `os` | The node is not running Linux. |
| `thunderbolt-domain` | The kernel shows no `domainN` under `/sys/bus/thunderbolt/devices`. |
| `thunderbolt-peer` | No other host is on the bus. A dock or an eGPU is listed but is not a host. Warns on one lane or uneven directions. |
| `module` | `tb_xdma` is not loaded. Warns on `rx_cached=0`. |
| `device` | There is no `/dev/tb_xdmaN`, or this user may not open it. It also says which host each device's cable ends at, when sysfs gives the id. |
| `token` | The cluster token is missing. |
| `busy` | A lock named with `--lock-file` is held by another job, or a file named with `--busy-file` exists. A receive busy-polls a CPU, and a run beside someone else's timed job would disturb it. `--lock-file` is for a `flock`-style lock such as a machine's GPU lock: it is taken without waiting and held until the command ends, so a job that honours the lock does not start during the run. The file is created when it is missing, as `flock` does. |
| `load` | Never fails. Warns when the 1-minute load is above 0.9. |

`pair` connects to the peer's `tbxdma_bench serve` and adds what only two ends can say:

| Check | What it establishes |
|---|---|
| `peer` | The peer's own `local` checks, run there (give its `serve` that machine's `--lock-file` or `--busy-file`). |
| `parameters` | `hopid` and `e2e` are the same on both ends. |
| `cable-ends` | Each end's sysfs names the other as the far end of its cable. A warning, not a failure, when the ids do not pair up: sysfs is a hint. |
| `code` | Both ends run the same commit from a clean checkout. A warning when they do not: the two ends must speak the same version of the link, and a receipt should name one commit. |
| `cable` | SYNC and a nonce probe, confirmed by both ends: this cable ends at the authenticated peer. |
| `link-speed` | Speed and lanes as both devices report them. Warns when the two ends differ. Fails when a device does not say its peer is ready. |
| `control-channel` | Interface, MTU and TCP segment size under the control channel on both ends. Warns when it is on Wi-Fi (every message's head and confirmation ride it) or the two MTUs differ. |
| `ping` | A round trip on the control channel. |
| `echo` | Messages of 4097 bytes and 256 KiB crossed the cable both ways intact, and none fell back. |
| `recovery-drill` | The cable is failed on purpose and must carry a message again after SYNC. `--no-drill` leaves it out. |
| `counters` | Neither device counted a CRC error or an overrun during these checks. |

On a node with more than one cable, the link picks the device whose cable ends at the peer: the two
ends tell each other their own Thunderbolt ids, and each looks for the device sysfs places at the far
end of that id. Whether Linux on these Macs reports those ids for another host has not been seen yet;
when they do not match, the first usable device is tried and the nonce probe decides. `--device` names
one by hand.

`python -m omarchy_cluster.tbxdma_transport serve` and `check` remain as a smaller smoke test of the
same link. One process may hold a device, so stop one server before starting another.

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
and width for both ends, and names no host and no address.

## 5. The run that counts

The first hardware run is held to criteria written before it, in `tbxdma_bench.PREREGISTERED` and
`tbxdma_bench.judge`. One command does all of it against the peer's `tbxdma_bench serve`:

```sh
python -m omarchy_cluster.tbxdma_preflight run --addr 10.0.0.2:8032 --cpu 4 \
    --lock-file /tmp/m1-gpu.lock --label "M1 Max to M2 Max, e2e=0" --receipt receipts/tbxdma-first-run
```

It runs the pair preflight and stops there, with exit code 2 and nothing measured, unless the pair is
ready. Then it runs the benchmark with the fixed configuration (the nine sizes, the five legs, 200 round
trips at most, three turns, gaps of 0 and 2 ms), applies the verdict and writes the receipt directory,
which must be new or empty:

| File | Holds |
|---|---|
| `preflight.json` | Every check on both ends. |
| `bench.json` | The benchmark report. |
| `verdict.json` | Each criterion, whether it was met and what was seen; the configuration it was held to. |
| `capture.json` | Kernel, boot id, module parameters, the Thunderbolt bus and kernel log lines for both ends, before and after. |
| `SHA256SUMS` | Digests of the files above. |

The run passes (exit code 0) when all of these hold, and fails (exit code 1) otherwise:

- a real cable was measured;
- the run finished;
- the cable was in use at the start and at the end;
- every leg has a row at every size up to 64 KiB;
- no leg failed;
- no `link-cable` row fell back to TCP;
- both devices counted 0 CRC errors and 0 overruns over the run.

A link lost before the measurement leaves `verdict.json` saying so, with exit code 2. There is no speed
threshold: the first run gives the first figures. `preflight.json` and `capture.json`
carry the Thunderbolt ids and kernel log lines of both machines, so read them before publishing a
receipt. Reading the kernel log may need root; when it cannot be read the capture says so and the run
goes on.

Do not run this on a machine someone else is timing something on. `--lock-file` is the guard: give each
end its own machine's lock (the `run` on one, the `serve` on the other), and the run refuses while
another job holds either. If the machine has its own tool for taking a turn under that lock, run the
command under the tool instead and leave `--lock-file` out; do not do both. A dual-boot Mac that is
doing timed work under macOS is not available at all: bringing it into Linux for this would end that
work.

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
- A cable body is not started until the receiver is reading. A message is taken from inside `recv()`,
  and a slower node, or one still computing, gets there late. The sender puts a ping ahead of the head
  and waits for its answer on the socket, for as long as the send itself may wait, before it touches
  the device. Without that it sat in a device wait (2 s, busy-polling a CPU) meanwhile, and a wait that
  ran out was taken for a dead cable: the cable was dropped for a cool-off and the body went by TCP
  with no frame lost. The cost is one more 64-byte head each way for a message that rides the cable, so
  `link-cable` in the benchmark carries it too. A receiver later than the send's own timeout ends the
  link, as a confirmation that never came always did.
- The link copies a cable body once each way and never on its own: each chunk goes from the caller's
  bytes into the device's send pool, and from the receive pool into the buffer the caller gets back.
  This is not the module's zero-copy mode. That is its registered mode, which sends from and receives
  into pinned pages; this backend does not use it.
- **Any device error, timeout or checksum mismatch switches the link to TCP**, and the same message is
  sent again on the socket. The cable is tried again after a cool-off (30 s, doubling) with a fresh SYNC
  and a nonce probe both ends confirm, at most three times in a row. Sixteen bodies in a row across the
  cable without a fault (`healthy_after`) and the cable has proven itself: its next failure starts from
  the first cool-off and a full count of tries. The count used to run for the life of the link, so a
  link that saw four faults, however far apart, stayed on TCP until it was closed. A retry happens
  inside a send of a message that would ride the cable, and waits for the peer as long as that send
  would.
- **A pulled cable takes its device with it.** The module removes `/dev/tb_xdmaN` and every call on a
  descriptor opened before answers `ENODEV` (`xdma_remove` in `driver/tb_xdma.c`, read at upstream
  `a8e96d7`). A cable that returns is a new device, possibly under another number. A link made by
  `connect_link` then opens the device again before it tries a SYNC: the one sysfs places at its peer,
  or one whose end sysfs does not say, never one that ends at another host. While there is none it
  looks again each cool-off without spending a retry or asking the peer. This is tested against the
  simulated device only; no cable was pulled on hardware for it.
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
