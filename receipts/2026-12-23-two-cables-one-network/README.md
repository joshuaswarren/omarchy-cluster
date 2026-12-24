# Two Thunderbolt cables on one machine, one link-local network: what Linux does

## What this is

Three lab Macs running Linux were cabled in a row on 2026-12-23: M5 Max to M2 Max to M1 Max. Read from them
with `cat` and `ls` of sysfs and `/proc/net`, and nothing else:

- both cables negotiated 2 lanes each way at 20 Gb/s;
- the machine in the middle had two thunderbolt-net interfaces, both with an address in `169.254.0.0/16`, and
  so two routes for that network, metric 101 on the interface to one neighbour and 102 on the interface to the
  other;
- its ARP table held the address of the neighbour on the metric-102 cable as an unanswered entry on the
  metric-101 interface.

No command of this repo ran on the Macs, no traffic was sent over either cable, and no throughput was
measured. The second and third points say the middle machine looks for one neighbour on the cable to the
other; they do not show what a connection does.

`chain.sh` shows that. It rebuilds the addressing in three network namespaces joined by veth pairs and makes
one TCP connection for each case. It is not Thunderbolt and it is not the Macs' kernels: it shows how Linux
routes with those addresses and metrics, which does not depend on what the link is made of.

## Run it

```sh
unshare -Urnm bash chain.sh        # no root; python3 and iproute2
```

`results/run-linux-7.0.14.txt` is the output on Linux 7.0.14 (x86_64). Addresses are made up; the shape (one
/16 on both interfaces of the middle, the two metrics, reverse-path filter 1 for `all` and 2 on the two
interfaces) is as read.

`ARP_IGNORE=1 unshare -Urnm bash chain.sh` sets `arp_ignore` to 1 on the middle, which another lane read on
the middle Mac later that day: it then answers ARP for an address only on the interface that holds it.
`results/run-linux-7.0.14-arp-ignore-1.txt` is that run. Two cases change, T6 and T9 below; every other line
is the same.

## What it shows

`mid` is the machine with two cables: `tb0` to `lap` (metric 101), `tb1` to `big` (metric 102).

| | As addressed | A: source rule on `mid` | B: `big`'s cable on its own /30 |
|---|---|---|---|
| `mid` to `big`, plain connect | T1 no connection | A1 no connection | B1 connects |
| `mid` to `big`, source address bound | T2 no connection | A2 connects | B3 connects |
| `big` to `mid` | T3 no connection | A3 connects | B2 connects |
| `mid` to `lap` | T4 connects | A4 connects | B4 connects |
| `lap` to `mid` | T5 connects | A5 connects | B5 connects |
| `big` and `lap` to each other | T10, T11 no connection | not run | not run |

Also as addressed:

- T6, T9, with `arp_ignore` 0 (the kernel's default): `mid`'s `big`-facing address answers `lap`, and `lap`
  reaches it, over the cable to `lap`. An address pair that names one cable's interface can be carried by the
  other cable. With `arp_ignore` 1 on `mid` both fail: such a pair then carries nothing. Either way it is not
  the pair's cable.
- T7, T8: with the socket bound to the device (`SO_BINDTODEVICE`), `mid` reaches `big`, and `big` reaches a
  listener on `mid` that is bound to the device. omarchy-cluster does not do this: a probe that bound the
  device would pass on a cable that other programs' plain sockets still cannot use.
- After T1 `mid`'s neighbour table has `big`'s address as an incomplete entry on `tb0`, the cable to `lap`. The
  middle Mac's ARP table had the same.

## What omarchy-cluster does with it

- The agent reports which bus device each Thunderbolt interface sits on, and `probe` counts as a pair's cable
  only the interfaces of the cable that joins the pair. T6 and T9 are why: such an address pair is marked
  `other_cable` and is never measured for bandwidth or pinned.
- `check-links` warns (`addresses`) on a Linux node with two Thunderbolt interfaces in one network, and says
  so on the `direct-link` that carried nothing.
- The fix is on the machines, not in this repo: a network of its own for each cable (B). See
  [docs/thunderbolt-boltlink.md](../../docs/thunderbolt-boltlink.md#a-machine-with-two-cables-one-network-per-cable).

## Not shown

- Nothing here was run on the Macs or over Thunderbolt. Whether case B clears the fault on them is not known
  until it is set there and `omarchy-cluster probe` is run.
- macOS was not looked at.
- A is a rule added by hand in the namespace; no persistent form of it was tried.
