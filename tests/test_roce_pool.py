"""Persistent connection-pool unit tests: whole-link reuse (a repeat peer
never re-opens a shim), peer-identity pooling (a restarted peer never gets
a stale QP), handout serials (a stale release never frees a link somebody
else holds), stale eviction, and the honest registration counter.
Hardware-free over FakeShim; CI's CPU suite runs them."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from omarchy_cluster.microbench_registration import main as registration_bench
from omarchy_cluster.roce_pool import ConnectionPool, pooled_registration_savings
from omarchy_cluster.roce_transport import FakeShim, RoceLink, RoceUnavailable


def _opened_shim():
    shim = FakeShim()
    shim.open()
    return shim


def _peer(shim):
    return {"gid": shim.gid(), "qp_num": shim.qp_num(), "psn": shim.psn(),
            "rkey": shim.rkey(), "vaddr": shim.vaddr(), "buf_len": 1 << 20}


def _wire_pair():
    """A FakeShim sender/receiver pair whose WRITEs land on the shared wire."""
    tx = FakeShim(qp=1); rx = FakeShim(qp=2)
    tx.open(); rx.open()
    tx.peer = rx; rx.peer = tx
    return tx, rx


def test_connection_pool_reuses_same_peer_without_new_shim():
    shim = FakeShim(); shim.open()
    created = []
    pool = ConnectionPool(lambda: created.append(1) or shim, max_links=2)
    info = {"gid": shim.gid(), "qp_num": shim.qp_num(), "psn": shim.psn(),
            "rkey": shim.rkey(), "vaddr": shim.vaddr(), "buf_len": 1 << 20}
    a = pool.acquire(info)
    pool.acquire(info)
    assert pool.stats["fresh"] == 2 and pool.stats["reuses"] == 0
    pool.release(a, info)
    c = pool.acquire(info)
    assert c is not a                  # a fresh PoolLease per handout
    assert c.shim is a.shim            # the same armed link: zero new QP bring-up
    assert pool.stats["reuses"] == 1   # the repeat peer never re-opened a shim


def test_connection_pool_never_serves_a_restarted_peer():
    shim = FakeShim(); shim.open()
    created = []
    pool = ConnectionPool(lambda: created.append(1) or _opened_shim(), max_links=2)
    old = {"gid": shim.gid(), "qp_num": 11, "psn": 5, "rkey": 7,
           "vaddr": 0x1000, "buf_len": 1 << 20}
    link = pool.acquire(old)
    pool.release(link, old)
    # the peer restarted: new QP, new rkey — the pooled link must NOT be served
    new = dict(old, qp_num=12, rkey=8)
    fresh = pool.acquire(new)
    assert fresh.shim is not link.shim
    assert created == [1, 1]      # a fresh arm, the old link was never reused
    assert pool.stats["fresh"] == 2


def test_drop_stale_closes_evicted_peer_links():
    pool = ConnectionPool(_opened_shim, max_links=2)
    keep = _peer(_opened_shim())
    gone = dict(keep, qp_num=2)
    stale2 = dict(keep, qp_num=3)
    links = []
    for record in (keep, gone, stale2):
        link = pool.acquire(record)
        pool.release(link, record)
        links.append(link)
    dropped = pool.drop_stale([keep])
    assert dropped == 2
    assert pool.stats["evicted_stale"] == 2
    assert [link.shim.closed for link in links] == [False, True, True]


def test_pool_release_respects_max_links():
    pool = ConnectionPool(_opened_shim, max_links=1)
    info = _peer(_opened_shim())
    a = pool.acquire(info)
    b = pool.acquire(info)
    pool.release(a, info)
    pool.release(b, info)  # bucket full: b's link closed, not pooled
    assert pool.stats["reuses"] == 0
    c = pool.acquire(info)
    assert c is not a and c.shim is a.shim   # a's armed link is the pooled one
    assert b.shim.closed and not a.shim.closed


def test_idle_link_stays_armed_until_stale_eviction():
    created = []
    pool = ConnectionPool(lambda: created.append(1) or _opened_shim())
    peer = _peer(_opened_shim())
    link = pool.acquire(peer)
    pool.release(link, peer)
    assert created == [1]         # one link armed; the idle link is pooled
    again = pool.acquire(peer)
    assert again.shim is link.shim
    assert created == [1]         # the reuse re-armed nothing
    pool.release(again, peer)

    assert pool.drop_stale([]) == 1
    assert pool.drop_stale([]) == 0
    assert link.shim.closed       # eviction closes the armed link
    assert pool.acquire(peer).shim is not link.shim
    assert created == [1, 1]      # a fresh link after the eviction


def test_full_idle_bucket_retires_only_the_dropped_link():
    pool = ConnectionPool(_opened_shim, max_links=1)
    peer = _peer(_opened_shim())
    retained, dropped = pool.acquire(peer), pool.acquire(peer)

    pool.release(retained, peer)
    pool.release(dropped, peer)
    assert retained.connected and not dropped.connected
    assert not retained.shim.closed and dropped.shim.closed
    assert pool.drop_stale([]) == 1
    assert retained.shim.closed


def test_failed_unleased_connect_closes_its_shim():
    shim = _opened_shim()
    pool = ConnectionPool(lambda: shim)
    peer = dict(_peer(shim), buf_len=2 << 20)
    with pytest.raises(RoceUnavailable, match="mismatches local"):
        pool.acquire(peer)
    assert shim.closed
    assert pool.stats["fresh"] == 0   # a failed arm never entered service


def test_connect_failure_closes_its_shim_and_next_acquire_is_fresh():
    created = []
    pool = ConnectionPool(lambda: created.append(1) or _opened_shim())
    peer = _peer(_opened_shim())
    with pytest.raises(RoceUnavailable, match="mismatches local"):
        pool.acquire(dict(peer, buf_len=2 << 20))
    assert created == [1]                  # exactly one link was armed
    assert pool.acquire(peer).connected    # the next acquire arms fresh
    assert created == [1, 1]


def test_double_release_refuses_and_never_double_pools():
    """Releasing a link twice refuses: the second caller can never be handed
    a link the first caller still holds."""
    tx, _rx = _wire_pair()
    pool = ConnectionPool(lambda: tx)
    peer = _peer(tx)
    link = pool.acquire(peer)
    pool.release(link, peer)
    with pytest.raises(ValueError):
        pool.release(link, peer)
    one = pool.acquire(peer)
    two = pool.acquire(peer)
    assert one is not two                      # one idle link, not two handles


def test_stale_release_never_frees_the_next_holders_link():
    """Caller one acquires and releases; caller two acquires and holds;
    caller one releases again — refused, and the next acquire is fresh."""
    tx, _rx = _wire_pair()
    pool = ConnectionPool(lambda: tx)
    peer = _peer(tx)
    first = pool.acquire(peer)
    pool.release(first, peer)
    second = pool.acquire(peer)
    with pytest.raises(ValueError):
        pool.release(first, peer)
    third = pool.acquire(peer)
    assert third is not second


def test_pooled_link_is_never_served_across_roles():
    """A released sender link to a peer is not handed to a receiver acquire
    against the same peer record: role belongs in the pool key."""
    tx, _rx = _wire_pair()
    pool = ConnectionPool(lambda: tx)
    peer = _peer(tx)
    link = pool.acquire(peer, role="sender")
    again = pool.acquire(peer, role="receiver")
    assert again is not link and again.role == "receiver"


def test_a_wrong_size_is_refused_while_links_are_idle():
    """A 3 MiB acquire for a 1 MiB peer refuses every time, not only when
    nothing is idle: the requested size belongs in the pool key."""
    shim = FakeShim(qp=1); shim.open()
    peer = {"gid": shim.gid(), "qp_num": shim.qp_num(), "psn": shim.psn(),
            "rkey": shim.rkey(), "vaddr": shim.vaddr(), "buf_len": 1 << 20}
    pool = ConnectionPool(lambda: _opened_shim())
    pool.release(pool.acquire(peer), peer)
    with pytest.raises(Exception, match="mismatch"):
        pool.acquire(peer, buf_len=3 << 20)


def test_registration_bench_arms_and_reuses_links():
    result = registration_bench(["24"])
    assert result["one_shot_registrations"] == 24
    assert result["pooled_registrations"] == 1
    assert result["registrations_saved"] == 23
    assert result["fresh_links"] == 1
    assert result["reused_links"] == 23


def test_pooled_registration_savings_counts_the_win():
    shim = FakeShim(); shim.open()
    pool = ConnectionPool(lambda: shim, max_links=8)
    info = {"gid": shim.gid(), "qp_num": shim.qp_num(), "psn": shim.qp_num(),
            "rkey": shim.rkey(), "vaddr": shim.vaddr(), "buf_len": 1 << 20}
    pool.release(pool.acquire(info), info)
    pool.acquire(info)                                   # a pooled reuse
    saved = pooled_registration_savings(pool, 100, shim)
    assert saved == 100 - shim.calls.count("register") == 99
    assert pooled_registration_savings(pool, 100) == 99
    assert pooled_registration_savings(pool, 0, shim) == 0


def test_rocelink_rejects_an_unknown_role():
    shim = FakeShim(); shim.open()
    with pytest.raises(ValueError):
        RoceLink(shim, "send")
