# 2026-12-23: TCP on the Mac Studio to DGX Spark 100GbE cable, before the RDMA driver takes the card

This is the TCP half of a matched TCP and RoCE comparison on one cable. The RoCE half is not in this receipt:
MelonDMA did not have the card that day. No inference was run.

On the Mac the RDMA driver takes the ConnectX-5 Ex away from Apple's Ethernet driver, and the cable's TCP interface
(`en24`) goes with it. So the cable carries TCP or RoCE, never both, and `roce_bench --mode ab` on a live RoCE link
runs its TCP arm over some other route. `roce_bench --mode tcp` (added with this receipt) runs the TCP arm alone, with
no RDMA device on either end, so it can be taken on the cable first.

## Result

Both ends linked at 100 Gb/s full duplex. TCP through the Thunderbolt dock reached about 21 Gb/s into the Mac and about
12 Gb/s out of it.

iperf3, 8 streams, 10 s, receiver rate. Order of runs: 1500, 2034, 2034, 1500.

| MTU (MSS) | Spark to Mac (Gb/s) | Sender retransmits | Mac to Spark (Gb/s) | Sender retransmits |
| --- | ---: | ---: | ---: | ---: |
| 1500 (1448) | 20.83, 20.84 | 2560, 276 | 11.79, 11.83 | 0, 4464 |
| 2034 (1982) | 21.69, 21.68 | 34, 77 | 12.12, 12.01 | 0, 0 |

`roce_bench --mode tcp`, Mac as server and Spark as client, two runs per MTU. Each cell is the p50 in microseconds of
run 1 and run 2; the 16 MiB rows add the rate in Gb/s in brackets. `uni_c2s` is Spark to Mac, `uni_s2c` is Mac to
Spark. Every transfer was payload-checked on the receiving end and every row passed.

| MTU | Size | uni_c2s | uni_s2c | bidir | ring_allreduce_f32 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1500 | 16 KiB | 410, 433 | 344, 509 | 205, 224 | 365, 393 |
| 1500 | 64 KiB | 631, 551 | 367, 431 | 250, 255 | 642, 540 |
| 1500 | 1 MiB | 807, 796 | 1063, 1188 | 1297, 1151 | 1652, 1513 |
| 1500 | 16 MiB | 6548, 7966 (20.2, 17.1) | 11496, 11373 (11.3, 11.6) | 16266, 16601 (16.1, 16.3) | 19395, 16617 (6.7, 8.1) |
| 2034 | 16 KiB | 349, 553 | 391, 397 | 156, 135 | 238, 234 |
| 2034 | 64 KiB | 424, 464 | 377, 529 | 260, 347 | 594, 739 |
| 2034 | 1 MiB | 991, 1134 | 1308, 1115 | 1151, 1165 | 1310, 1344 |
| 2034 | 16 MiB | 6918, 7072 (19.3, 18.9) | 11185, 11237 (11.9, 11.9) | 14690, 14811 (18.1, 16.1) | 16279, 17135 (8.4, 7.9) |

## What the numbers say

- **The limit is not packet count.** A segment 37% larger (MSS 1982 against 1448) moved 4% more into the Mac and about
  2% more out of it.
- **Larger frames are not available to TCP here.** Apple's driver reports a valid MTU range of 1280 to 2034 for this
  card (`networksetup -listvalidMTUrange en24`), so 9000 cannot be set.
- **The Mac's receive side holds the sender back.** The Spark port's `rx_pause_ctrl_phy` counter went from 1,242,008
  before these runs to 3,031,278 after them, and its `tx_pause_ctrl_phy` stayed at 0: every pause frame came from
  the Mac.
- **The card sits behind PCIe Gen3 x4** (8.0 GT/s, width x4, in a Thunderbolt dock): about 31.5 Gb/s before any
  protocol cost. 100 Gb/s is the Ethernet link rate, not a rate this Mac can reach through the dock.
- **A small message costs a third to half a millisecond per round trip.** A 16 KiB send with its acknowledgement took
  344 to 553 us at p50, and ping round trips on the cable were 0.28 to 0.82 ms. This is the figure a RoCE run on the same
  cable should be compared with.

The Mac was in use during the runs (load average 6 to 11), so treat single runs as noisy. The two iperf3 runs of each
arm agree within 1%.

## Setup

| | Mac Studio | DGX Spark class peer |
| --- | --- | --- |
| Machine | M1 Ultra, macOS 26.6.2 (25G83) | Acer Veriton GN100, Linux 7.0.0-1019-nvidia |
| Card | ConnectX-5 Ex `15b3:1019`, PCIe 8.0 GT/s x4 in a Thunderbolt dock, Apple's Ethernet driver | built-in ConnectX-7, `mlx5_core`, firmware 28.50.1002 |
| Interface | `en24`, 100GBase-CR4, flow control on | `enp1s0f0np0`, 100000 Mb/s full duplex, pause RX and TX on |
| iperf3 | 3.22.2 | 3.16 |
| Python | 3.13.18 | 3.12.3 |

The Mac kept its self-assigned link-local address on `en24`. The Spark port got a link-local address in the same /16
for the runs, removed afterwards. Both ports were at MTU 1500 before and after.

```sh
# Mac (server), from a checkout with libroce_shim built. We ran it under the Python build that carries the RDMA
# entitlement, the one the RoCE run needs.
python3 -m omarchy_cluster.roce_bench --role server --mode tcp --host <MAC_LINK_IP> --port 19485
# Spark (client)
python3 -m omarchy_cluster.roce_bench --role client --mode tcp --host <MAC_LINK_IP> --port 19485 --json

# iperf3: server on the Mac, client on the Spark; -R makes the Mac send
iperf3 -s -1 -B <MAC_LINK_IP> -p 5299
iperf3 -c <MAC_LINK_IP> -B <SPARK_LINK_IP> -p 5299 -P 8 -t 10 -J [-R]

# MTU 2034 arm, undone afterwards with 1500
sudo ifconfig en24 mtu 2034                      # Mac
sudo ip link set dev enp1s0f0np0 mtu 2034        # Spark
ping -c 3 -M do -s 2006 -I <SPARK_LINK_IP> <MAC_LINK_IP>   # 2034-byte packets passed unfragmented
```

Both ends used the C reduce kernel of `libroce_shim` (`"reduce_kernel": "c"` in each report), which is the kernel the
RoCE arm uses.

## Files

- `results/mtu1500-1.json`, `mtu1500-2.json`, `mtu2034-1.json`, `mtu2034-2.json`: the four `roce_bench --mode tcp`
  reports as the client printed them.
- `results/iperf-summary.json`: rate, retransmits and MSS of the eight iperf3 runs, taken from iperf3's own JSON.
- `results/ping.txt`: the three ping summaries (8 pings in all), so the round-trip range above is a small sample.

## Not checked

- RoCE on this cable. The comparison this receipt is half of needs `roce_bench --mode ab` once MelonDMA has the card.
- Inference over either transport.
- An idle Mac, one stream at MTU 2034, or socket buffers other than the bench's 4 MiB.
- Where in the Mac's receive path the limit sits (dock, PCIe tunnel or driver).
