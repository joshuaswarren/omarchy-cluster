# 2026-12-23: RoCEv2 on the Mac Studio to DGX Spark 100GbE cable with MelonDMA 0.606

The RoCE half of [the TCP receipt of the same cable and day](../2026-12-23-studio-spark-cable-tcp-baseline/README.md):
`roce_bench --mode ab`, once with the client asking for path MTU 1024 and once for 4096. **One run each.** Two later runs
did not start, so nothing here has been repeated. No inference was run.

## Result

| | Best figure | Client asked for path MTU | Same figure in the other run | TCP on this cable |
| --- | ---: | ---: | ---: | ---: |
| Spark to Mac, 16 MiB | 22.53 Gb/s | 1024 | 22.12 | 17.1 to 20.2 |
| Mac to Spark, 16 MiB | 13.75 Gb/s | 4096 | 9.75 | 11.3 to 11.9 |
| 16 KiB send and its acknowledgement, Spark to Mac, p50 | 19.81 us | 1024 | 27.15 | 349 to 553 |
| 16 KiB float32 allreduce over the two machines, p50 | 34.11 us | 4096 | 38.08 | 234 to 393 |

No single run gave all four best figures. The TCP column is `roce_bench --mode tcp` from the other receipt, four runs at
two MTUs.

- **The gain is in small messages.** A 16 KiB allreduce was 6 to 12 times faster than over TCP. Tensor parallelism
  does two for each layer and token.
- **For bulk data RoCE is a little faster into the Mac, and not clearly faster out of it.** The two runs out of the Mac lie
  on both sides of TCP.
- **100 Gb/s is the Ethernet link rate.** The Mac's card sits behind PCIe Gen3 x4 in a Thunderbolt dock, about 31.5 Gb/s
  before any protocol cost.

## All rows

Every row of both runs passed its payload check. `uni_c2s` is Spark to Mac, `uni_s2c` is Mac to Spark. The client takes
the time of each transfer with its acknowledgement: 100 at 16 and 64 KiB, 32 at 1 MiB, 12 at 16 MiB. With so few, the p99
is close to the slowest one.

p50 (p99) in microseconds:

| Path MTU asked | Size | uni_c2s | uni_s2c | bidir | ring_allreduce_f32 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1024 | 16 KiB | 19.81 (22.64) | 32.37 (196.86) | 37.41 (245.55) | 38.08 (156.62) |
| 1024 | 64 KiB | 36.42 (209.46) | 66.34 (218.29) | 78.40 (86.80) | 93.02 (119.86) |
| 1024 | 1 MiB | 393.39 (437.28) | 751.46 (1348.85) | 984.85 (1189.09) | 1056.10 (1177.36) |
| 1024 | 16 MiB | 5961.60 (6038.52) | 12284.52 (30573.23) | 16108.39 (28464.72) | 15634.77 (17658.29) |
| 4096 | 16 KiB | 27.15 (164.69) | 37.84 (104.66) | 40.42 (98.56) | 34.11 (174.00) |
| 4096 | 64 KiB | 37.15 (38.67) | 61.50 (102.38) | 60.46 (64.30) | 82.51 (103.79) |
| 4096 | 1 MiB | 391.49 (421.60) | 610.10 (974.42) | 804.67 (1076.46) | 866.19 (962.70) |
| 4096 | 16 MiB | 6006.36 (6654.80) | 9339.87 (16123.00) | 12502.33 (20554.04) | 12818.49 (13253.24) |

Gb/s. `bidir` is the sum of both directions; the allreduce rate is the size of the tensor over the time:

| Path MTU asked | Size | uni_c2s | uni_s2c | bidir | ring_allreduce_f32 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1024 | 16 KiB | 6.51 | 3.13 | 5.73 | 3.13 |
| 1024 | 64 KiB | 12.46 | 7.13 | 13.30 | 5.44 |
| 1024 | 1 MiB | 21.13 | 10.88 | 16.93 | 7.92 |
| 1024 | 16 MiB | 22.53 | 9.75 | 15.78 | 8.61 |
| 4096 | 16 KiB | 3.48 | 3.19 | 6.15 | 3.08 |
| 4096 | 64 KiB | 14.07 | 8.50 | 17.45 | 6.29 |
| 4096 | 1 MiB | 21.35 | 13.52 | 20.88 | 9.67 |
| 4096 | 16 MiB | 22.12 | 13.75 | 20.79 | 10.80 |

## Do not use the `tcp` arm of these files

It shows 0.08 to 0.09 Gb/s in each direction from 64 KiB up. While MelonDMA has the card, the cable has no TCP interface, so that arm took another
route between the machines. The TCP column above is from the cable.

That matters for a launch too: `--transport auto` falls back to that other route when RoCE does not come up, without an
error. Use `--transport roce` where the cable is the point.

## Two later runs did not start

At 21:33 and 21:36 CST, about an hour after the runs above and in the same boot of the Mac, the bench server stopped
before the first transfer. The driver was still `activated enabled`, and refused to register memory:

```text
librdma_shim: reg_mr failed: kr=0xe00002d8 out=24 mr=0 lkey=0x0 va=0x0 expected=0x46e800000
omarchy_cluster.roce_transport.RoceUnavailable: shim register failed: -1
```

`0xe00002d8` is `kIOReturnNotReady`. The cause is not known, and the driver was not restarted to look for it. A driver that
lists as enabled can therefore still be unable to carry data.

## Setup

| | Mac Studio | DGX Spark class peer |
| --- | --- | --- |
| Role | bench server | bench client |
| Machine | M1 Ultra, started 20:22 CST that day | Acer Veriton GN100 |
| Card | ConnectX-5 Ex in a Thunderbolt dock, `com.melondma.rdma.dext` 0.606 | built-in ConnectX-7 |
| Runs written | | 20:35 CST (1024), 20:37 CST (4096) |

## Files

- `results/mtu1024.json`, `results/mtu4096.json`: the reports of the bench client, unchanged.

## Not checked

- **The path MTU on the wire.** The two ends use the smaller of the two they ask for, and the report holds only what the
  client asked for. The server's command line was not kept, so the 4096 run may have used 1024.
- **Whether the differences between the two runs come from the MTU.** One run each, on a Mac that other
  jobs use too.
- Who started the two runs, and with which checkout of the bench. The files were found on the Spark after the fact.
- Inference over this link with 0.606.
