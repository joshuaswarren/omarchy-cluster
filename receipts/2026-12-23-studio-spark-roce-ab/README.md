# 2026-12-23: RoCEv2 on the Mac Studio to DGX Spark 100GbE cable, against TCP on the same cable

The RoCE half of the comparison whose TCP half is `receipts/2026-12-23-studio-spark-cable-tcp-baseline/`.
`roce_bench --mode ab`, Spark as client, Studio as server, 22:05 to 22:15 CST (04:05 to 04:15Z on the 24th).
No inference was run.

## Result

Gb/s, with the p50 time of one transfer in microseconds in brackets. Every row in every file is `ok`.

| Arm | Size | Spark to Studio | Studio to Spark | Both ways | Ring all-reduce |
| --- | --- | ---: | ---: | ---: | ---: |
| RoCE, path MTU 4096, run 1 | 16 KiB | 3.62 (20) | 3.54 (32) | 7.04 (37) | 3.51 (34) |
| RoCE, path MTU 4096, run 1 | 64 KiB | 14.45 (36) | 7.60 (66) | 13.23 (76) | 5.76 (91) |
| RoCE, path MTU 4096, run 1 | 1 MiB | 21.23 (392) | 10.79 (748) | 16.80 (983) | 7.94 (1053) |
| RoCE, path MTU 4096, run 1 | 16 MiB | 22.47 (5977) | 10.40 (12436) | 15.96 (16241) | 8.86 (15096) |
| RoCE, path MTU 4096, run 2 | 16 KiB | 5.74 (20) | 2.75 (33) | 6.43 (37) | 3.78 (34) |
| RoCE, path MTU 4096, run 2 | 64 KiB | 13.45 (36) | 7.10 (67) | 13.74 (75) | 5.68 (91) |
| RoCE, path MTU 4096, run 2 | 1 MiB | 21.16 (397) | 10.85 (750) | 16.77 (988) | 7.90 (1067) |
| RoCE, path MTU 4096, run 2 | 16 MiB | 22.37 (5979) | 10.32 (12219) | 16.08 (16101) | 8.30 (16201) |
| RoCE, path MTU 1024 | 16 KiB | 4.75 (20) | 3.12 (32) | 6.44 (37) | 3.54 (34) |
| RoCE, path MTU 1024 | 64 KiB | 13.98 (36) | 7.13 (67) | 11.65 (76) | 5.73 (92) |
| RoCE, path MTU 1024 | 1 MiB | 21.27 (391) | 10.72 (761) | 16.86 (984) | 7.88 (1069) |
| RoCE, path MTU 1024 | 16 MiB | 22.31 (5993) | 10.17 (12404) | 16.06 (16309) | 8.33 (16158) |
| RoCE, path MTU 4096, device picked by the fix | 16 KiB | 5.00 (20) | 3.63 (32) | 6.26 (38) | 3.55 (35) |
| RoCE, path MTU 4096, device picked by the fix | 64 KiB | 14.61 (36) | 7.85 (66) | 13.68 (76) | 5.75 (91) |
| RoCE, path MTU 4096, device picked by the fix | 1 MiB | 21.44 (390) | 10.80 (762) | 16.83 (986) | 7.88 (1065) |
| RoCE, path MTU 4096, device picked by the fix | 16 MiB | 22.29 (6045) | 10.26 (12275) | 16.31 (16023) | 8.46 (16010) |
| TCP on the cable, same boot | 16 KiB | 0.19 (652) | 0.22 (600) | 0.71 (309) | 0.24 (514) |
| TCP on the cable, same boot | 64 KiB | 0.66 (654) | 0.85 (570) | 2.61 (344) | 0.56 (882) |
| TCP on the cable, same boot | 1 MiB | 6.43 (1056) | 4.66 (1631) | 12.74 (1266) | 3.91 (1923) |
| TCP on the cable, same boot | 16 MiB | 18.93 (6938) | 11.67 (11477) | 14.87 (17876) | 5.73 (22836) |

The TCP rows were taken on the cable 90 seconds after the Studio booted, before the RDMA driver took the card
(`results/tcp-on-cable-same-boot.json`). The TCP arm inside the RoCE files rode the Spark's 100 Mb/s management
port, because the cable carries TCP or RoCE and never both; ignore it.

## What the numbers say

- **Small transfers are 20 to 30 times quicker.** A 16 KiB send takes 20 us from the Spark and 32 us from the
  Studio, against 652 and 600 us over TCP. At 1 MiB it is 392 and 750 us against 1056 and 1631 us.
- **Bulk throughput has the same ceiling as TCP.** 16 MiB tensors: 22.3 to 22.5 Gb/s into the Studio (TCP 18.9) and
  10.2 to 10.4 Gb/s out of it (TCP 11.7). The card is PCIe Gen3 x4 behind a Thunderbolt dock, about 31.5 Gb/s
  before any protocol, so 100 Gb/s is not reachable through this Mac.
- **Path MTU made no difference.** 4096 against 1024: 10.4 and 10.3 against 10.2 Gb/s out of the Studio, 16.0 and
  16.1 against 16.1 both ways.
- **The link was clean.** Across each run the Spark port counted no CRC or symbol errors, no discards, no link drops,
  and no out-of-sequence packets, NAK retries or ACK timeouts. It received about 13,200 pause frames from the Mac
  per run and sent none.
- **Tails are wider than the medians.** 16 KiB p99 was 136 to 401 us from the Spark and 182 to 212 us from the Studio.
  The Studio was at load 14 to 30: it had booted 7 minutes before the first run.

## The fault this receipt found

`roce_bench --mode ab` failed at its first step on the Studio: `reg_mr failed: kr=0xe00002d8` (`kIOReturnNotReady`),
`results/c1-0607-mtu4096.server.log`.

The ConnectX-5 Ex has two ports, and each is its own RDMA device. The driver marks a port ready only if its link is
up when the driver starts; the port with no cable stays not-ready for good (`results/dext-start-2200.log`:
`phase2=degraded` for GUID ...2214, `phase2=ok` for ...2215). `load_shim()` opened device 0, and which port is
device 0 is the operating system's choice: a run on the boot of 20:22 CST opened device 0 and worked, so it was the cabled one then; it was the other one on the
boot of 21:58.

`load_shim()` now opens the first device whose port is ACTIVE (`roce_shim_port_state`, `pick_device_index`), or the
one named by `OMARCHY_ROCE_DEVICE`. Runs d1 to d3 forced device 1 from outside; run e1 is the fixed code choosing by
itself. On the Studio the port states read `[1, 4]` and it picks 1; on the Spark `[4, 1, 4, 1]` and it picks 0, as
before.

## Setup

| | Mac Studio | DGX Spark class peer |
| --- | --- | --- |
| Machine | M1 Ultra, macOS 26.6.2 (25G83) | Acer Veriton GN100, Linux 7.0.0-1019-nvidia |
| NIC | ConnectX-5 Ex (`15b3:1019`) in a Thunderbolt dock, PCIe Gen3 x4 | built-in ConnectX-7, `rocep1s0f0` |
| Driver | MelonDMA 0.607 DriverKit extension | in-kernel mlx5 |
| Link | 169.254.162.115, port MTU 4096 | 169.254.162.106/16, MTU 9000, RoCE active MTU 4096, GID index 3 |

The Studio does not answer ARP under this driver, so the Spark pins its neighbour entry.

## Not checked

- Inference over this link.
- Why the Studio sends slower than it receives.
- A second boot. All four RoCE runs are one boot of each machine and one driver start.
- The MelonDMA extension loses its registration on every plain restart of the Studio (the record table is rewritten
  empty at boot), and came back only after a new version was installed and the machine restarted again. That is a
  driver packaging fault, not fixed here.

## Files

`results/<run>.json` is the bench output, `.env.txt` the hosts' state before and after, `.counters.*.txt` the Spark
port counters around the run.
