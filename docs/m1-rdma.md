# RDMA on M1 Macs: RoCEv2 over a Thunderbolt-tunneled ConnectX

This guide is the one-stop description of how we run RoCEv2 RDMA on an M1
Ultra Mac today, what the kernel does and does not provide, and what omarchy-cluster
builds on top. Every number here is measured, not estimated.

The short version: Apple's native RDMA family is missing from M1 Ultra kernel
caches, so a kext built on it cannot load there. We use a DriverKit driver with
its own verbs library instead. It owns a ConnectX-5 Ex in a Thunderbolt 4 dock
and speaks RoCEv2 to a ConnectX-7 peer over a direct cable. With driver 0.606 one
run reached 22.5 Gbit/s into the Mac, one run 13.8 Gbit/s out of it, and a 16 KiB
allreduce over both machines took 34 to 38 µs (older drivers: about 9.4 Gbit/s).
omarchy-cluster runs tensor collectives over the link with a transparent TCP fallback.

## Why Apple's native path is absent on M1

[Apple's RDMA over Thunderbolt tech note](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt)
covers Thunderbolt 5 Macs and does not provide RoCE for this card. The deeper
block is the kernel: `IORDMAFamily` is not present in the M1 Ultra images.

- The running arm64e boot image on the M1 Ultra (macOS 26.6.2, build 25G83) and
  `kernelcache.release.mac13j` from that same restore contain no `IORDMAFamily`.
- The M3 Ultra image from the same restore (`kernelcache.release.mac15j`) does
  contain it.
- Apple's 26A428 restore still omits the family on the M1 Ultra.

Community kexts such as
[MCDMA](https://github.com/ashhart/MCDMA/blob/c07ca4e28ed129f56c26ae25233b5063495b59f3/docs/install.md)
need that kernel family; an allowlist change will not make them load on these
builds. A DriverKit driver with its own verbs library does not need it. That is
the route described below.

## Hardware

| Part | Setup used |
| --- | --- |
| Mac | M1 Ultra Mac Studio, macOS 26.6.2 (25G83) |
| Dock | Powered Thunderbolt dock (`TB4 eGFX` class), PCIe tunneled through the T6000 controller; receptacle link 40 Gb/s |
| Mac NIC | Mellanox ConnectX-5 Ex, `15b3:1019`, PCIe Gen3 x4, QSFP28 |
| Linux peer | any host with a ConnectX-7 (`15b3:1021`); ours linked at 32 GT/s x4, port rate 100 Gb/s (4X EDR) |
| Cable | QSFP28 direct-attach copper, 100GBASE-CR4 |

The Mac-side card is PCI-tunneled (`IOPCITunnelled = Yes`), so the 40 Gb/s
Thunderbolt hop sits above the wire; both ends still advertise 100 Gb/s
Ethernet. The stock `AppleEthernetMLX5` driver binds the card for plain TCP
(see [the direct-link guide](mac-studio-spark-connectx.md)); RDMA needs the
DriverKit driver to take the card over instead, which intentionally removes the
BSD network interface.

## The DriverKit driver (MelonDMA dext)

The RDMA stack is a DriverKit dext (`com.melondma.rdma.dext`) with a userspace
verbs-compat library. The attach chain is:

```text
client -> libibverbs.dylib + librdma_shim.dylib -> MlxUserClient -> dext -> ConnectX
```

Three setup details matter and are easy to miss.

### 1. PCI-ID entitlement fix

`ioreg` reports the card as little-endian `vendor-id <b3150000>`,
`device-id <19100000>`, i.e. `0x15b3:0x1019`. The signed
`com.apple.developer.driverkit.transport.pci` entitlement may list only
`0x101515b3`, so the persona never matches `0x101915b3` hardware even when the
`IOPCIMatch` personality lists all three IDs. Both the `Info.plist` personality
and the entitlements file must carry the same set
(`0x101515b3 0x101715b3 0x101915b3`). After a reboot with the corrected,
re-signed build, `IODEXTMatchCount` shows 2 and the dext can take the provider.
`codesign --verify --strict` must pass on the inner dext and the outer app.

The client binary needs entitlement
`com.apple.developer.driverkit.userclient-access` = `com.melondma.rdma.dext`;
an ad-hoc unsigned tool is not the production open path (dev builds ran under
`sudo`).

### 2. The dext does not ARP

The Mac-side RoCE endpoint exists as a GID only — there is no BSD interface.
Linux will not resolve a GID-only peer without ARP, and the dext does not
answer ARP, so pin the neighbor on the Linux side:

```sh
sudo ip neigh replace <MAC_ROCE_IP> lladdr <MAC_ROCE_MAC> dev <PEER_IF> nud permanent
```

Use a link-local `169.254.x.x` pair on the RDMA cable (for example
`169.254.0.1` on the Mac side, `169.254.0.2/16` on the Linux peer), keep your
management network separate, and exchange QP number, PSN, the 16-byte GID and
the rkey/address range over ordinary LAN TCP. Do not reuse a numeric GID index
across opens; on the Linux peer the RoCEv2 GID index for the link-local address
was 3. Set `MELONDMA_LOCAL_IP`, `MELONDMA_LOCAL_MAC` and `MELONDMA_REMOTE_MAC`,
or call `ibv_mlx5_configure_roce()` after `ibv_open_device()`.

### 3. Path MTU above 1024 failed before 0.606

With MelonDMA 0.606 a bench run whose client asked for 4096 passed every payload check
([receipt](../receipts/2026-12-23-studio-spark-roce-melondma-0606/README.md)). The report does not hold the path MTU that the two ends agreed
on, so it does not prove that packets above 1024 crossed the cable. 1024 stays the default. The rest of this section is
about the builds before that.

Raising the path MTU above 1024 fails with completion error 12
(`IBV_WC_RETRY_EXC_ERR`): the QP reaches RTS, the WRITE is posted, retries run
out. The userspace path passes 2048 and 4096 through to the QP correctly. What
is missing is the port operational MTU: the dext programs
`nic_vport_context.roce_en` but issues no PAOS/PMTU write, and its port query
hardcodes the maximum MTU instead of reading the operational frame size, so
`ibv_query_port` publishes `active_mtu 4096` while the port still forwards at
the firmware default matching 1024. A QP configured for 2048 or 4096 therefore
emits frames the port does not carry. The fix is a small port-init change in
the dext (program the port MTU and report it), not a constant.

MelonDMA 0.607 no longer has this fault: on 2026-12-23 a Mac Studio to DGX Spark
link ran every transfer size at path MTU 4096 with no retries
(`receipts/2026-12-23-studio-spark-roce-ab/`). It was no faster than 1024 there.

### 4. A two-port card is two devices, and only the cabled one works

Each port of a ConnectX-5 Ex is its own RDMA device. The dext marks a port ready
only if its link is up when the dext starts, and the port with no cable stays
not-ready: `ibv_open_device` succeeds on it and every `ibv_reg_mr` then fails
with `kIOReturnNotReady` (`0xe00002d8`). Which port is device 0 changes from
boot to boot. `load_shim()` therefore opens the first device whose port is
ACTIVE; `OMARCHY_ROCE_DEVICE=<index>` names one outright.

## Measured results

All transfers below were payload-verified on both ends.

### Live RDMA WRITE, Mac to Linux peer, path MTU 1024

| Test | Result |
| --- | --- |
| Latency, 64 B, n=500 | min 6.62, typical 6.96, avg 6.97, p99 7.33, max 7.38 µs |
| Goodput, 1 MiB, queue depth 32, 3 s | 9.41 Gbit/s, 1122 ops/s (peer MTU 1500) |
| Same, peer MTU 9000 (`active_mtu` 4096) | 9.08 Gbit/s, 1082 ops/s |
| Path MTU sweep | 1024 works; 2048 and 4096 fail (retry exceeded) |

These runs are from a driver before 0.606.

### MelonDMA 0.606, Mac Studio and DGX Spark, 2026-12-23

`roce_bench --mode ab`, one run for each path MTU that the client asked for. The TCP column is the same bench on the
same cable, before the driver took the card.

| | Asked for 1024 | Asked for 4096 | TCP |
| --- | ---: | ---: | ---: |
| Spark to Mac, 16 MiB | **22.53 Gb/s** | 22.12 Gb/s | 17.1 to 20.2 Gb/s |
| Mac to Spark, 16 MiB | 9.75 Gb/s | **13.75 Gb/s** | 11.3 to 11.9 Gb/s |
| 16 KiB send with its acknowledgement, Spark to Mac, p50 | **19.81 µs** | 27.15 µs | 349 to 553 µs |
| 16 KiB float32 allreduce, p50 | 38.08 µs | **34.11 µs** | 234 to 393 µs |

The gain is in small messages. Two runs an hour later did not start, because the driver refused to register memory, so
these figures have not been repeated ([receipt](../receipts/2026-12-23-studio-spark-roce-melondma-0606/README.md)).

### Driver loopback (no wire), 64 iterations

| Size | µs/msg | Aggregate |
| --- | ---: | ---: |
| 64 KiB | 55.97 | 8.39 Gbit/s |
| 1 MiB | 866.73 | 9.76 Gbit/s |
| 4 MiB | 3460.89 | 9.72 Gbit/s |

The loopback ceiling mattered in that driver: the wire result matched it, so its
9.4 Gbit/s was a post/completion limit in the driver, not the 40 Gb/s
Thunderbolt tunnel. The 0.606 runs above are well past it into the Mac, and at
or past it out of the Mac.

### Contrast: plain TCP over the same cable

iperf3 through the Thunderbolt tunnel reached 12.30 Gbit/s toward the peer and
15.27 Gbit/s toward the Mac with the stock Ethernet driver
([method and tables](mac-studio-spark-connectx.md)).

Remeasured on 2026-12-23: 11.8 Gbit/s toward the peer and 20.8 Gbit/s toward
the Mac. At MTU 2034, the largest Apple's driver accepts for this card, it was
2% more toward the peer and 4% more toward the Mac
([receipt](../receipts/2026-12-23-studio-spark-cable-tcp-baseline/README.md)).

The dext takes the card from the Ethernet driver, so the cable has no TCP
interface while RoCE is up, and `roce_bench --mode ab` then runs its TCP arm
over another route. For a TCP figure from the same cable, run
`roce_bench --mode tcp` on both ends before the dext takes the card. It needs
no RDMA device, and its report names the addresses and segment size it used.

### Persistent transport, omarchy-cluster (#201)

Keeping the QP/MR registered and the link armed instead of re-opening per
transfer (100 iterations per size, sha256-verified per size):

| Payload | Fresh open per hop | Persistent QP/MR |
| --- | ---: | ---: |
| 4 KiB | 35.5 ms | 2.44 ms |
| 8 KiB | 39.4 ms | 3.12 ms |
| 16 KiB | 35.0 ms | 3.47 ms |
| 32 KiB | 31.4 ms | 3.58 ms |
| 64 KiB | 32.4 ms | 3.60 ms |

That is 9–14.6x per hop on the live link, and it is why the tensor channel
below keeps a persistent hop.

## Run one model on a Mac and a DGX Spark over the cable

`omarchy-cluster serve` runs the model. `melon_pair` gives it the environment that each end of this link needs, and
checks the link first. Write one file for the pair, with full paths, and keep it out of a public repository:

```json
{
  "mac":   {"node": "studio", "ssh": "me@studio", "lan_ip": "192.0.2.10",
            "roce_ip": "169.254.0.1", "roce_mac": "02:00:00:00:00:0a",
            "python": "/opt/roce/Python", "src": "/Users/me/.local/share/omarchy-cluster/src",
            "melondma_lib": "/Users/me/src/MelonDMA/src/dext/build"},
  "linux": {"node": "spark", "ssh": "me@spark", "lan_ip": "192.0.2.20",
            "roce_ip": "169.254.0.2", "roce_mac": "02:00:00:00:00:0b", "iface": "enp1s0f0np0",
            "python": "/usr/bin/python3", "src": "/home/me/.local/share/omarchy-cluster/src"},
  "rank0": "mac",
  "path_mtu": 1024
}
```

`node` is the name in `omarchy-cluster discover`. The Mac's `python` is the one with the user client entitlement (section 1
above). `src` is the checkout used by both the check and the launched rank, with `libroce_shim.so` built on each end by
`tools/build-roce-shim.sh`; `"shim"` names another place for it. `rank0` runs the last layers and answers requests.

```sh
python3 -m omarchy_cluster.melon_pair plan  pair.json --model <MODEL> --split 32,4   # print every command, run nothing
python3 -m omarchy_cluster.melon_pair check pair.json                                # over ssh, changes no setting
python3 -m omarchy_cluster.melon_pair serve pair.json --model <MODEL> --split 32,4   # check, then serve
```

- **`check` registers memory on both ends**, as a rank does. On 2026-12-23 the driver was listed as `activated enabled` and
  refused that ([receipt](../receipts/2026-12-23-studio-spark-roce-melondma-0606/README.md)). It also looks at the driver,
  the Linux port's IP, MAC, link and MTU, and the pinned neighbour. It reports and repairs nothing. `serve` starts nothing when
  one of these fails.
- **The transport is `roce`, not `auto`.** With `auto` a link that does not come up means a model that runs over the LAN,
  because the cable has no TCP interface while the driver has the card.
- **For a larger path MTU set `"path_mtu": 4096`.** Both ranks and both ends of the bench then ask for it. The Linux port
  needs an MTU of 4192 or more, and the driver 0.606.
- `plan` also prints the `roce_bench` command for each end. Run it once before the first model: `check` looks at each end
  by itself, and does not connect the two or send data over the cable. The report of the bench now has `path_mtu_used`, what the two ends agreed
  on, and `tcp_path`, the route of the TCP arm.
- Arguments after `--` go to `omarchy-cluster serve`.

This was tested without the machines: the commands go through the parsers of `serve`, `rank` and `roce_bench`, and two
ranks meet over a pretend device, also with a fault at either end or a link lost in a run (`tests/test_melon_pair.py`,
`tests/test_melon_pair_fallback.py`). It has not run on the pair.

## What omarchy-cluster builds on top

The cluster needs two things from the link: one-shot tensor handoffs for
pipeline parallelism, and allreduce-style collectives for tensor parallelism.

- `RoceTensorChannel` (#203) provides double-buffered tx/rx MR slots for
  zero-overwrite back-to-back exchanges, `send_tensor` / `recv_tensor` /
  `exchange_tensor` and a 2-node `ring_allreduce_f32`, with pipelined
  chunk copy + RDMA_WRITE overlap above 512 KiB and a fused scatter-reduce
  kernel in the C shim. A matched RoCEv2-vs-TCP A/B bench ships alongside it;
  the live CX7-vs-CX5 matrix passed 16/16 with zero drops.
- MR lifetime is safe by construction (#204): buffers are not freed until all
  derived memoryviews are released.
- `roce_distributed.py` (#205) exposes the channel as an `mx.distributed`
  group — `send` / `recv_like` / `all_gather` / `all_sum` — with automatic
  chunking, bit-for-bit dtype preservation, and clean fallback to persistent
  `TCP_NODELAY` on a missing shim or QP error. `rank.py --transport auto`
  negotiates this per run.
- The C shim gained a fused bf16/f16 allreduce and tensor-parallel GPU
  inference (#206).
- The Python `mx.eval()` collective floor (72 syncs per token) is replaced by a
  native C++ GPU-stream `all_sum` (#207): on CUDA it launches a single-block
  system-coherent PTX barrier kernel directly into MLX's CUDA graph; on macOS
  it encodes `MTLSharedEvent` signal/wait inline on the active Metal command
  stream. Both add under 10 µs per layer over a zero-communication identity,
  against roughly 1.5 ms per layer of host dispatch they remove.
- The CUDA barrier reads/writes the device-mapped staging memory coherently
  (`st.global.wt` / `ld.global.cv`) so large prefill reductions never read
  stale L1 lines (#208).
- The TCP fallback itself is negotiated and ack-free: when both ranks
  advertise "pipelined", the per-hop 8-byte app-ACK handshake disappears
  (16 KiB loopback medians of 300: send 204→24 µs, hop 206→36 µs; on a real
  LAN at least one RTT per hop) and receive staging buffers are pooled (#212).
- Pipelines longer than two ranks use the same negotiation per hop
  (`PipelineGroup`): rank r listens at its ring-hostfile address for rank
  r+1 and connects to rank r-1, and each pair settles RoCEv2 or TCP on its
  own. A Studio-Spark 100GbE hop and plain-LAN laptop hops therefore share
  one pipeline; `hop_transports` on the group and the rank log name the
  result per neighbour. `--transport roce` demands RoCEv2 on every hop.
  `all_gather` / `all_sum` walk the chain, which covers the load-time
  barrier and capability sums; tensor parallelism stays two-rank.

### When a hop's two ends differ, or one goes away

- **Path MTU.** Both ends of a hop put the smaller of their two announced path
  MTUs on their queue pair (`roce_transport.shared_mtu_enum`). Each end used to
  take the other's figure, which crossed them over whenever they differed: a Mac
  held at 1024 (above) and a Linux rank started with `--roce-mtu 4096` came up
  with 4096 on the Mac and 1024 on the Linux end.
- **Buffer size.** A RoCE hop needs both ends to register the same layout. Ranks
  given `max_bytes` further apart than one 64-byte slot cannot have it: under
  `auto` that hop comes up on TCP and carries the smaller size, under `roce` it
  is an error on both ends. Give every rank the same `max_bytes`.
- **A peer that is gone, RoCE hop.** Nothing tells the far end. Its next wait
  runs out after the hop's timeout (30 s by default) and raises.
- **A peer that is gone, TCP hop.** A peer whose process ended is an error at
  once. The hop's socket has no timeout, because a rank may rightly wait long
  for its neighbour's compute, so a peer whose machine vanished (power, cable)
  used to hold a `recv` for ever. TCP keepalive is now on for these sockets
  (probes after 15 quiet seconds, every 5 s, given up after 6): on Linux the
  wait ends with an error about 45 s after the machine goes. A system that
  lacks one of the three settings keeps its own default for it. Not covered: a machine that
  answers while its rank process has stopped, and a send already in flight when
  the machine went, which ends when the kernel's retransmissions give up.
- A rank that hits any of these raises; nothing reconnects a hop in place. The
  ranks are started again and each hop negotiates again, on TCP where RoCE no
  longer comes up.

These are tested on a pretend cluster of three to five ranks
(`tests/faultnet.py`, `tests/test_multinode_faults.py`,
`tests/test_link_recovery.py`): `FakeShim` for the RoCE hops and loopback TCP
for the rest, with a rank's exit, a cable cut at a chosen WRITE or a socket
pulled at a chosen byte. No cable and no ConnectX card is involved, and
`FakeShim` does not packetise, so the MTU tests check the number each end sets
and not what a wire carries. The keepalive test checks the socket options; a
machine actually vanishing has not been tested.

Environment switches: `--transport mlx-ring|auto|roce|tcp`,
`OMARCHY_ROCE_MTU` for the path MTU a rank asks for (default 1024),
`OMARCHY_ROCE_NATIVE=0` to opt out of the native primitive,
`OMARCHY_TCP_PIPELINED=0` for rollback or matched A/B runs,
`OMARCHY_ROCE_WIRES=1..4` (default 2) for the KV hop's wire count — the
arm/go handshake offers every opened link and a peer that answers with a
`wires` list streams the slot file across a `WireGroup`; an older agent
answers without the list and the hop collapses to one wire.

Two limits worth knowing before you build on this:

- Large weights and KV move with RDMA WRITE. A shared-storage Metal buffer can
  be registered (`melon_reg_metal_mr()`); a private `MTLBuffer` cannot, and the
  GPU does not ring the NIC doorbell — copies go through pinned staging memory.
- Keep the path MTU at 1024 unless both ends were started with a larger one and a
  bench run passed with it (section 3 above).
