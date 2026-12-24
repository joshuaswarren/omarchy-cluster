# A wired address at one end and a cable's address at the other: what Linux does

## What this is

[`2026-12-23-two-cables-one-network`](../2026-12-23-two-cables-one-network/README.md) rebuilt three machines in a
row, `big` - `mid` - `lap`, with both of `mid`'s cables in `169.254.0.0/16`. The probe also lists address pairs
with a cable's address at one end and the wired network's at the other. `mixed.sh` adds that network to the same
three namespaces and makes one TCP connection for each such pair.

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

The probe binds the source address, so it sees M1 and M3: a route that works both ways. It goes out over the cable
and comes back over the network. An engine connects plain, which is M2.

With the cable that does carry IP (`lap` and `mid`) the same kind of pair connects either way (M7, M8), and still
runs on two links: pull the cable and it is gone.

## What omarchy-cluster does with it

The probe marks such a pair `two_links`. It is not decode-eligible, gets no bandwidth test, and is never pinned or
chosen as the control route of a cable link. Before, both could happen: `tests/test_row_failover.py` holds the
probe to it on a model of this routing, and holds the model to every line recorded here.

## Not shown

- Whether a probe on the three Macs has pinned such a pair. It depends on which of two nearly equal speeds
  measured higher.
- macOS.
