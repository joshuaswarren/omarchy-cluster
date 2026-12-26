"""Topology-aware allreduce: a measured-link cost model picks the ring or
the tree per tensor size, then the plan runs over pairwise channels.

Why two plans exist: an allreduce's wall time is (steps x fixed hop
cost) + (bytes moved x per-byte cost), and the two shapes trade the
terms against each other.

- Ring (reduce-scatter then allgather, 2*(P-1) steps of n/P bytes over
  the ring's worst edge): 2(P-1) sequential hop round trips, but every
  step moves only n/P and every link works every step — bandwidth
  optimal. Wins when the byte term dominates: large prefill chunks.
- Tree (reduce up then broadcast down a spanning tree of the measured
  link set, 2*height levels of full n): only ~log2(P) sequential round
  trips but every level carries the whole tensor — latency optimal.
  Wins when the hop term dominates: small decode packets.

Neither shape is assumed to have a full mesh behind it: plans are built
only over edges the caller measured (links.json's route latency_us and
gbps rows, or an injected table), so a link that does not exist or was
never probed is never scheduled into a step. The ring order is the
lowest-worst-hop cycle the edge set admits (greedy nearest hop); the
tree is a Prim spanning tree minimizing the per-edge hop cost — on the
heterogeneous Mac Studio + DGX Spark + M5 Max fabric the weak link is
priced, not ignored.

The per-hop model is the same one roce_bench measures: a hop costs
latency_us fixed plus nbytes * 8 / gbps on the wire. plan_allreduce
prices both shapes at the caller's size and returns the cheaper plan;
crossover_bytes solves the model for the size where they tie, which is
what the sweep bench prints against its measured crossover.
"""

import math
import threading
from array import array

def F32(data=b""):
    return array("f", data)


class _Link:
    """One measured pairwise edge: its fixed cost and its per-byte cost."""

    __slots__ = ("us", "gbps")

    def __init__(self, us, gbps):
        self.us = float(us)
        self.gbps = float(gbps)

    def hop_us(self, nbytes):
        """Microseconds a payload of nbytes costs this edge: fixed + wire
        time (gbps in Gbit/s -> us is n*8 / (gbps * 1e3))."""
        return self.us + nbytes * 8.0 / (self.gbps * 1e3)


def edge_key(a, b):
    return (a, b) if str(a) <= str(b) else (b, a)


def link_metrics(pairs):
    """links.json 'pairs' rows -> {edge_key: _Link}, one entry per pair's
    live route — the pinned route when the sweep pinned one — conservative
    on rate (the slower direction paces an exchange) and fixed cost
    (latency_us, falling back to roce_ack_us when the latency probe did
    not run)."""
    out = {}
    for pair in pairs or []:
        a, b = pair.get("a"), pair.get("b")
        if a is None or b is None:
            continue
        routes = pair.get("routes") or []
        pin = pair.get("pinned")
        if pin:
            routes = [r for r in routes
                      if (r.get("a_ip"), r.get("b_ip"))
                      == (pin.get("a_ip"), pin.get("b_ip"))] or routes
        best = None
        for route in routes:
            g = route.get("gbps_a2b"), route.get("gbps_b2a")
            live = [x for x in g if isinstance(x, (int, float)) and x > 0]
            if not live:
                continue
            us = route.get("latency_us")
            if not isinstance(us, (int, float)) or not math.isfinite(us) \
                    or us <= 0:
                us = route.get("roce_ack_us")
            if not isinstance(us, (int, float)) or not math.isfinite(us) \
                    or us <= 0:
                continue
            link = _Link(us, min(live))
            if best is None or link.hop_us(0) < best.hop_us(0):
                best = link
        if best is not None:
            out[edge_key(a, b)] = best
    return out


def explicit_metrics(table):
    """{(a, b): (latency_us, gbps)} or {(a,b): _Link} -> the same dict a
    links.json pair list builds; for call sites that measure their own."""
    out = {}
    for (a, b), v in (table or {}).items():
        link = v if isinstance(v, _Link) else _Link(v[0], v[1])
        out[edge_key(a, b)] = link
    return out


def _edge(metrics, a, b):
    return metrics.get(edge_key(a, b))


def spanning_tree(ranks, metrics):
    """Prim over the measured edge set from the lowest-sorted rank: the
    minimum per-edge hop-cost spanning tree — the tree that prices every
    level at its weakest link. parent[rank] -> rank or None (root);
    children[rank] -> [rank]. Returns None on a disconnected edge set —
    no tree, so no tree plan."""
    if not ranks:
        return None
    root = sorted(ranks, key=str)[0]
    parent = {root: None}
    children = {r: [] for r in ranks}
    while len(parent) < len(ranks):
        best = None
        for r in list(parent):
            for q in ranks:
                if q in parent:
                    continue
                link = _edge(metrics, r, q)
                if link is None:
                    continue
                if best is None or link.hop_us(0) < best[0].hop_us(0):
                    best = (link, r, q)
        if best is None:
            return None
        _link, r, q = best
        parent[q] = r
        children[r].append(q)
    return {"root": root, "parent": parent, "children": children}


def ring_order(ranks, metrics):
    """Greedy lowest-worst-hop cycle over measured edges: start at the
    lowest-sorted rank, hop to the unvisited rank with the cheapest edge,
    close back to the start. Returns the order, or None when the edge set
    admits no cycle through every rank (a chain without a closing link,
    a star, a disconnected graph) — no cycle, so no ring plan."""
    ranks = list(ranks)
    if len(ranks) < 2:
        return None
    start = sorted(ranks, key=str)[0]
    order = [start]
    seen = {start}
    while len(order) < len(ranks):
        cur = order[-1]
        best = None
        for q in ranks:
            if q in seen:
                continue
            link = _edge(metrics, cur, q)
            if link is None:
                continue
            if best is None or link.hop_us(0) < best[0].hop_us(0):
                best = (link, q)
        if best is None:
            return None
        _link, q = best
        order.append(q)
        seen.add(q)
    if _edge(metrics, order[-1], order[0]) is None:
        return None
    return order


def _worst_hop_us(edges, metrics, nbytes):
    worst = 0.0
    for a, b in edges:
        link = _edge(metrics, a, b)
        if link is None:
            return None
        worst = max(worst, link.hop_us(nbytes))
    return worst


def ring_edges(order):
    p = len(order)
    return [(order[i], order[(i + 1) % p]) for i in range(p)]


def tree_edges(tree):
    return [(c, p) for c, p in tree["parent"].items() if p is not None]


def estimate_ring_us(nbytes, order, metrics):
    """2(P-1) sequential steps of n/P over the cycle's worst edge."""
    p = len(order)
    if p < 2:
        return None
    hop = _worst_hop_us(ring_edges(order), metrics, nbytes / p)
    if hop is None:
        return None
    return 2 * (p - 1) * hop


def estimate_tree_us(nbytes, tree, metrics):
    """2*height sequential levels of the full n over the tree's worst
    edge — each level's wall is its slowest link."""
    edges = tree_edges(tree)
    if not edges:
        return 0.0
    hop = _worst_hop_us(edges, metrics, nbytes)
    if hop is None:
        return None
    height = _height(tree["children"], tree["root"])
    return 2 * height * hop


def _height(children, node):
    kids = children.get(node, [])
    if not kids:
        return 0
    return 1 + max(_height(children, k) for k in kids)


def crossover_bytes(ranks, metrics):
    """The tensor size where the two plans tie: bisect
    est_tree(n) - est_ring(n) to its zero - the worst edge can change
    with n, so the estimates are evaluated, not solved linearly.
    Returns bytes; math.inf when the sign never flips on (0, 1 TiB]
    (one shape dominates the whole model); None when a shape has no
    plan."""
    order = ring_order(ranks, metrics)
    tree = spanning_tree(ranks, metrics)
    if order is None or tree is None or len(order) < 2:
        return None

    def gap(n):
        return (estimate_tree_us(n, tree, metrics)
                - estimate_ring_us(n, order, metrics))

    lo, hi = 1.0, float(1 << 40)
    if gap(lo) * gap(hi) >= 0:
        return math.inf
    for _ in range(64):
        mid = math.sqrt(lo * hi)       # geometric: sizes span decades
        if gap(mid) < 0:
            lo = mid
        else:
            hi = mid
    return lo


def plan_allreduce(nbytes, ranks, metrics):
    """Pick the allreduce shape for nbytes over the measured edge set.
    Returns {"kind", "est_us", "order"?, "tree"?, "alts"} — the chosen
    plan plus both estimates, or None when no shape can cover every
    rank."""
    ranks = list(ranks)
    if len(ranks) < 2:
        return {"kind": "local", "est_us": 0.0}
    order = ring_order(ranks, metrics)
    tree = spanning_tree(ranks, metrics)
    est_r = (estimate_ring_us(nbytes, order, metrics)
             if order is not None else None)
    est_t = (estimate_tree_us(nbytes, tree, metrics)
             if tree is not None else None)
    if est_r is None and est_t is None:
        return None
    if est_r is None or (est_t is not None and est_t <= est_r):
        return {"kind": "tree", "est_us": est_t, "tree": tree,
                "alts": {"ring_us": est_r, "tree_us": est_t}}
    return {"kind": "ring", "est_us": est_r, "order": order,
            "alts": {"ring_us": est_r, "tree_us": est_t}}


def _add_into(dst, off, payload):
    src = F32()
    src.frombytes(payload)
    for i, v in enumerate(src):
        dst[off + i] += v


def _slice(buf, i, parts):
    n = len(buf)
    lo = n * i // parts
    hi = n * (i + 1) // parts
    return lo, hi


def ring_allreduce(xchg, rank, order, buf):
    """Reduce-scatter + allgather over the rank cycle. xchg.send(peer,
    bytes) / xchg.recv(peer, nbytes) are the pairwise channels the plan
    priced; every rank must call this once."""
    p = len(order)
    pos = order.index(rank)
    left = order[(pos - 1) % p]
    right = order[(pos + 1) % p]
    parts = p
    elem = buf.itemsize
    for step in range(p - 1):
        send_i = (pos - step) % p
        recv_i = (pos - step - 1) % p
        lo, hi = _slice(buf, send_i, parts)
        xchg.send(right, buf[lo:hi].tobytes())
        rlo, rhi = _slice(buf, recv_i, parts)
        _add_into(buf, rlo, xchg.recv(left, (rhi - rlo) * elem))
    for step in range(p - 1):
        send_i = (pos - step + 1) % p
        recv_i = (pos - step) % p
        lo, hi = _slice(buf, send_i, parts)
        xchg.send(right, buf[lo:hi].tobytes())
        rlo, rhi = _slice(buf, recv_i, parts)
        buf[rlo:rhi] = F32(xchg.recv(left, (rhi - rlo) * elem))
    return buf


def _fan_out(fn, items):
    """Run fn(item) for every item on its own thread and join them all.
    A tree level's peer ops ride independent pairwise channels, so a
    parent issuing them serially pays degree x hop where the level's
    wall should be its slowest edge. The first error is re-raised."""
    errs = []
    ths = []

    def run(it):
        try:
            fn(it)
        except Exception as e:  # noqa: BLE001 - re-raised after the joins
            errs.append(e)

    for it in items:
        t = threading.Thread(target=run, args=(it,), daemon=True)
        t.start()
        ths.append(t)
    for t in ths:
        t.join()
    if errs:
        raise errs[0]


def tree_allreduce(xchg, rank, tree, buf):
    """Reduce up then broadcast down the spanning tree. A parent's
    children-peer ops run concurrently on their own channels, so every
    level costs its slowest child edge — the 2*height*hop the estimator
    prices — not the sum of a fan-out's serial sends and receives."""
    parent = tree["parent"]
    nbytes = len(buf) * buf.itemsize
    kids = tree["children"].get(rank, [])
    got = {}
    _fan_out(lambda c: got.__setitem__(c, xchg.recv(c, nbytes)), kids)
    for c in kids:
        _add_into(buf, 0, got[c])
    if parent[rank] is not None:
        xchg.send(parent[rank], buf.tobytes())
        buf[:] = F32(xchg.recv(parent[rank], nbytes))
    payload = buf.tobytes()
    _fan_out(lambda c: xchg.send(c, payload), kids)
    return buf


def allreduce(xchg, rank, plan, buf):
    """Execute the plan plan_allreduce returned. buf is an array('f');
    returns it with every rank's contribution summed in place."""
    kind = plan["kind"]
    if kind == "local":
        return buf
    if kind == "ring":
        return ring_allreduce(xchg, rank, plan["order"], buf)
    if kind == "tree":
        return tree_allreduce(xchg, rank, plan["tree"], buf)
    raise ValueError("unknown allreduce plan kind %r" % (kind,))


class ChannelExchange:
    """The pairwise channel surface the plans drive: {peer: channel} with
    channel.send_tensor(payload) / channel.recv_tensor(nbytes) — the
    RoceTensorChannel pair for one hop, one instance per rank."""

    def __init__(self, channels):
        self._channels = channels

    def send(self, peer, payload):
        self._channels[peer].send_tensor(payload)

    def recv(self, peer, nbytes):
        return self._channels[peer].recv_tensor(nbytes)


class InprocFabric:
    """In-process pairwise channels for tests and the bench: one mailbox
    deque per ordered (src, dst) pair, blocking recv, and an injectable
    per-hop cost — `latency_s` fixed plus `wire_bps` wire time per sent
    byte — so the measured wall tracks the same model the planner
    prices."""

    def __init__(self, latency_s=0.0, wire_bps=1e9):
        import threading
        from collections import deque
        self._cv = threading.Condition()
        self._box = {}
        self._deque = deque
        self.latency_s = latency_s
        self.wire_bps = wire_bps
        self.posts = 0

    def endpoint(self, rank):
        return _InprocEndpoint(self, rank)

    def _send(self, src, dst, payload):
        import time
        time.sleep(self.latency_s + len(payload) * 8.0 / self.wire_bps)
        with self._cv:
            self._box.setdefault((src, dst), self._deque()).append(payload)
            self.posts += 1
            self._cv.notify_all()

    def _recv(self, dst, src):
        with self._cv:
            while not self._box.get((src, dst)):
                self._cv.wait()
            return self._box[(src, dst)].popleft()


class _InprocEndpoint:
    def __init__(self, fabric, rank):
        self._fabric = fabric
        self._rank = rank

    def send(self, peer, payload):
        self._fabric._send(self._rank, peer, payload)

    def recv(self, peer, nbytes):
        return self._fabric._recv(self._rank, peer)
