# A wired address at one end and a cable's address at the other: what Linux does

## What this is

[`2026-12-23-two-cables-one-network`](../2026-12-23-two-cables-one-network/README.md) rebuilt three machines in a
row, `big` - `mid` - `lap`, with both of `mid`'s cables in `169.254.0.0/16`. The probe also lists address pairs
with a cable's address at one end and the wired network's at the other. `mixed.sh` adds that network to the same
three namespaces and makes ten TCP connections. Six are such pairs, dialled with the source address bound, as the
probe dials (M1, M3, M5, M6, M7, M9). Four are plain, as an engine dials: to a cable's address (M2, M8) and to a
wired one (M4, M10).

Nothing here ran on the Macs or over Thunderbolt: the links are veth pairs and a bridge in private namespaces.
Addresses are made up.

```sh
unshare -Urnm bash mixed.sh                 # no root; python3 and iproute2
ARP_IGNORE=1 unshare -Urnm bash mixed.sh    # mid answers ARP only on the interface that holds the address
```

`results/` has both runs, on Linux 7.0.14 (x86_64). They give the same ten outcomes.

## Result

For `big` and `mid`, the pair whose cable loses out:

| Connection | How it is dialled | |
|---|---|---|
| `big` to `mid`'s cable address | source bound to `big`'s wired address (M1) | connects |
| `mid` to `big`'s wired address | source bound to `mid`'s cable address (M3) | connects |
| `big` to `mid`'s cable address | plain (M2) | no connection |

The probe binds the source address, so it sees M1 and M3: a route that works both ways. Each runs on two links. M1
goes out over the cable and is answered over the network; M3 goes out over the network and is answered over the
cable. An engine connects plain, which is M2.

With the cable that does carry IP, `lap` reaches `mid`'s cable address from its own wired one too (M7), again out
over the cable and back over the network. The other direction was not run. M8 is the same address dialled plain:
`lap` then uses its own cable address, and the connection is on the cable alone. It is the control, not such a pair.

## What omarchy-cluster does with it

The probe marks such a pair `two_links`. It is not decode-eligible, gets no bandwidth test, and is never pinned or
chosen as the control route of a cable link. Before, both could happen: `tests/test_row_failover.py` holds the
probe to it on a model of this routing, and holds the model to every line recorded here.

## Not shown

- Whether a probe on the three Macs has pinned such a pair, before the probe marked them. It depended on which of
  two nearly equal speeds measured higher.
- What happens to such a connection when the cable is pulled. One of its two directions is on the cable, so it
  should go with it, but no connection here was cut.
- macOS.
