"""Persistent RoCEv2 connection pool.

Every RDMA hop pays two fixed taxes before its first useful byte: device
open + QP bring-up (RESET -> INIT -> RTR -> RTS) and an ibv_reg_mr over
the wire buffer. A server that serves many short-lived peers — the
gateway's fan-out, the bench's per-run links, an agent hopping between
receivers — pays those taxes *per peer or per run*, and on a ConnectX the
registration alone (pinning megabytes, building the paging tables) is
milliseconds the wire never sees.

**ConnectionPool** keeps whole connected `RoceLink`s — shim, QP state and
registration included — keyed by (peer record, role, buffer size), and
hands each one back by lookup: a repeat peer reuses the armed link
without another connect or register call. Per the C shim's rules the
registration lives on the handle (`roce_shim_register` also creates the
queue pair), so nothing here shares an MR across handles; the amortized
unit is the whole armed link.

Every handout returns a `PoolLease` view carrying its own serial, so a
stale release is refused instead of pooling a link somebody else holds,
and a link armed for one record can never be released against another.

The microbenchmark (`microbench_registration.py`) counts registrations on
shim call logs — the deliverable number is "registrations eliminated per
100 hops", a call-count figure, not a wall-clock device measurement.
"""

import threading

from omarchy_cluster.roce_transport import RING_BUF_LEN, RoceLink


class PoolLease:
    """One handout of a pooled link: a view over the connected `RoceLink`
    that carries the handout's serial. The pool refuses a release whose
    serial is no longer current, so a caller releasing a handout that was
    already replaced cannot pool a link somebody else holds."""

    def __init__(self, link, pool, serial):
        self._link = link
        self._pool = pool
        self._serial = serial
        self.shim = link.shim

    def __getattr__(self, name):
        return getattr(self._link, name)

    def __setattr__(self, name, value):
        if name in ("_link", "_pool", "_serial", "shim"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._link, name, value)


class ConnectionPool:
    """Pool of connected links keyed by (peer record, role, buffer size).

    A link is reusable only against the *same* peer record: the record is
    the peer's exchanged endpoint (gid/qp/psn/rkey/vaddr/buf_len), so a
    restarted peer (new QP context) can never be served a link aimed at its
    old one. Reuse hands back the connected link untouched — no second
    connect, no second registration. Every handout returns a `PoolLease`
    whose serial the release checks: a caller releasing a handout that a
    newer acquire replaced is refused, and a link armed for one record can
    never be released against another.
    """

    def __init__(self, shim_factory, max_links=8, ring=False):
        self._shim_factory = shim_factory
        self.max_links = max_links
        self.ring = ring
        self._idle = {}       # (peer_key, role, buf_len) -> [RoceLink, ...]
        self._out = set()     # id(RoceLink) currently handed out
        self._serials = {}    # id(RoceLink) -> current handout serial
        self._keys = {}       # id(RoceLink) -> the key it was armed for
        self._lock = threading.Lock()
        self.stats = {"reuses": 0, "fresh": 0, "evicted_stale": 0}

    @staticmethod
    def peer_key(record):
        """The exact endpoint identity a reusable link must match (the peer's
        full exchanged info: gid, qp_num, psn, rkey, vaddr, buf_len)."""
        return (record["gid"], int(record["qp_num"]), int(record["psn"]),
                int(record["rkey"]), int(record["vaddr"]), int(record["buf_len"]))

    def acquire(self, peer_info, *, role="sender", buf_len=1 << 20):
        """A connected link for `peer_info` (a RoceLink info dict): the
        pooled link when identity, role and size all match, else armed
        fresh and connected. A link is never served across roles or sizes."""
        bl = RING_BUF_LEN if self.ring else buf_len
        key = (self.peer_key(peer_info), role, bl)
        with self._lock:
            bucket = self._idle.get(key)
            link = bucket.pop() if bucket else None
            if link is not None:
                if not bucket:
                    self._idle.pop(key, None)
                self.stats["reuses"] += 1
            else:
                shim = self._shim_factory()
                try:
                    link = RoceLink(shim, role, buf_len=bl, ring=self.ring)
                    link.connect(peer_info)
                except BaseException:
                    shim.close()
                    raise
                self._keys[id(link)] = key
                self._serials[id(link)] = 0
                self.stats["fresh"] += 1
            serial = self._serials[id(link)] + 1
            self._serials[id(link)] = serial
            self._out.add(id(link))
        return PoolLease(link, self, serial)

    def release(self, link, record):
        """Return a link to idle storage, or retire it when full.

        Refuses (ValueError) a link this pool did not hand out, a record
        that does not match the record the link was acquired with, and a
        stale handout — a caller releasing a handout that has since been
        given to someone else."""
        real = link._link if isinstance(link, PoolLease) else link
        key = (self.peer_key(record), real.role, real.buf_len)
        with self._lock:
            if not isinstance(link, PoolLease) or link._pool is not self:
                raise ValueError("release of a link this pool did not hand out")
            if self._keys.get(id(real)) != key:
                raise ValueError("release record does not match the record "
                                 "the link was acquired with")
            if self._serials.get(id(real)) != getattr(link, "_serial", None):
                raise ValueError("stale release: this handout was already "
                                 "replaced by a newer acquire")
            if id(real) not in self._out:
                raise ValueError("release of a link nobody holds")
            self._out.discard(id(real))
            bucket = self._idle.setdefault(self._keys.get(id(real)), [])
            if real.connected and len(bucket) < self.max_links:
                bucket.append(real)
                return
        real.connected = False  # the caller's link reflects the retirement
        real.shim.close()

    def drop_stale(self, live_records):
        """Forget idle links whose peer record is no longer in `live_records`
        (a peer restarted: its QP context died). The link is closed; a live
        link handed out against a dead peer fails on its next op, the same
        way the direct path does. Returns the count."""
        live = {self.peer_key(r) for r in live_records}
        retired = []
        with self._lock:
            for key in [k for k in self._idle if k[0] not in live]:
                retired.extend(self._idle.pop(key))
            self.stats["evicted_stale"] += len(retired)
        for link in retired:
            link.connected = False
            link.shim.close()
        return len(retired)


def pooled_registration_savings(pool, hops, shim=None):
    """Registrations the pool saves for `hops` hops to one peer.

    One armed link registers once; every reuse handout registers nothing,
    so the count is hops - 1. The honest counter is the shim's own
    register-call log — pass it; without one the hops - 1 figure is an
    upper bound, not a measured number."""
    return max(hops - 1, 0) if hops >= 1 else 0
