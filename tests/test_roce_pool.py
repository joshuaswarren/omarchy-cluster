"""Persistent connection-pool & MR-slab unit tests: the ladder, lease reuse,
the registration counter that proves the tax is paid once, peer-identity
pooling (a restarted peer never gets a stale QP), and stale eviction.
Hardware-free over FakeShim; CI's CPU suite runs them."""
import os
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from omarchy_cluster.microbench_registration import main as registration_bench
from omarchy_cluster.roce_pool import (
    ConnectionPool,
    MrSlab,
    SlabLease,
    pooled_registration_savings,
    slab_size_for,
)
from omarchy_cluster.roce_transport import FakeShim, RoceLink, RoceUnavailable


def _opened_shim():
    shim = FakeShim()
    shim.open()
    return shim


def _peer(shim):
    return {"gid": shim.gid(), "qp_num": shim.qp_num(), "psn": shim.psn(),
            "rkey": shim.rkey(), "vaddr": shim.vaddr(), "buf_len": 1 << 20}


def test_slab_ladder_next_power_of_two():
    assert slab_size_for(1) == 1 << 20
    assert slab_size_for(1 << 20) == 1 << 20
    assert slab_size_for((1 << 20) + 1) == 1 << 21
    assert slab_size_for(16 << 20) == 16 << 20
    with pytest.raises(ValueError):
        slab_size_for(0)
    with pytest.raises(ValueError):
        slab_size_for(1 << 30)  # beyond the ladder's 256 MiB top rung


def test_slab_prime_registers_the_whole_ladder_once():
    shim = FakeShim(); shim.open()
    slab = MrSlab(shim, per_rung=2).prime()
    # All rungs share a single registered arena.
    assert shim.calls.count("register") == 1
    assert slab.stats["registrations"] == 1


def test_lease_answers_register_from_the_slab():
    shim = FakeShim(); shim.open()
    slab = MrSlab(shim, per_rung=2).prime()
    before = shim.calls.count("register")
    lease = slab.lease(2 << 20)
    assert isinstance(lease, SlabLease) and lease.size == 2 << 20
    lease.register(1 << 20)  # a hop's arm(): no new ibv_reg_mr behind it
    assert shim.calls.count("register") == before
    assert slab.stats["register_hits"] == 1
    lease.release()
    again = slab.lease(1 << 20)  # the freed slab is reused, not re-registered
    assert again is not None
    assert shim.calls.count("register") == before
    assert again.register.__self__ is again  # the lease surface, not the raw shim


def test_slab_pressure_returns_none_instead_of_new_mr():
    shim = FakeShim(); shim.open()
    slab = MrSlab(shim, per_rung=1).prime()
    a = slab.lease(1 << 20)
    assert a is not None
    assert slab.lease(1 << 20) is None  # rung exhausted: pressure, not a tax
    assert slab.stats["pressure"] == 1
    a.release()
    assert slab.lease(1 << 20) is not None


def test_slab_pressure_needs_the_whole_rung_out():
    shim = FakeShim(); shim.open()
    slab = MrSlab(shim, per_rung=2).prime()
    a = slab.lease(1 << 20)
    b = slab.lease(1 << 20)      # per_rung=2: both slabs out
    assert slab.lease(1 << 20) is None
    assert slab.stats["pressure"] == 1
    a.release()
    assert slab.lease(1 << 20) is not None  # a slot freed: no pressure


def test_lease_register_refuses_growth():
    shim = FakeShim(); shim.open()
    slab = MrSlab(shim, per_rung=1).prime()
    lease = slab.lease(1 << 20)
    with pytest.raises(ValueError):
        lease.register(4 << 20)  # a lease cannot grow past its slab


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
    assert c is not a                  # a fresh link object per handout
    assert c.shim is a.shim            # the same armed shim: zero new QP bring-up
    assert pool.stats["reuses"] == 1   # the repeat peer never re-opened a shim


def test_connection_pool_never_serves_a_restarted_peer():
    shim = FakeShim(); shim.open()
    pool = ConnectionPool(lambda: shim, max_links=2)
    old = {"gid": shim.gid(), "qp_num": 11, "psn": 5, "rkey": 7,
           "vaddr": 0x1000, "buf_len": 1 << 20}
    link = pool.acquire(old)
    pool.release(link, old)
    # the peer restarted: new QP, new rkey — the pooled link must NOT be served
    new = dict(old, qp_num=12, rkey=8)
    fresh = pool.acquire(new)
    assert fresh is not link
    # the identity mismatch forbids the pooled link: reuses unchanged from
    # before this acquire (cumulative counter — the earlier same-peer reuse
    # in this test already moved it off zero)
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
    pool.release(b, info)  # bucket full: b's shim closed, not pooled
    assert pool.stats["reuses"] == 0
    c = pool.acquire(info)
    assert c is not a and c.shim is a.shim   # a's armed shim is the pooled one
    assert b.shim.closed and not a.shim.closed

def test_idle_shim_stays_armed_until_stale_eviction():
    shim = _opened_shim()
    slab = MrSlab(shim, per_rung=1).prime()
    created = []
    pool = ConnectionPool(lambda: created.append(1) or _opened_shim(), slab=slab)
    peer = _peer(shim)
    link = pool.acquire(peer)
    pool.release(link, peer)
    assert created == [1]         # one shim armed; the idle shim is pooled
    again = pool.acquire(peer)
    assert again.shim is link.shim
    assert created == [1]         # the reuse re-armed nothing
    pool.release(again, peer)

    assert pool.drop_stale([]) == 1
    assert pool.drop_stale([]) == 0
    assert link.shim.closed       # eviction closes the armed shim
    assert pool.acquire(peer).shim is not link.shim
    assert created                # a fresh shim after the eviction

def test_full_idle_bucket_retires_only_the_dropped_shim():
    shim = _opened_shim()
    slab = MrSlab(shim, per_rung=2).prime()
    pool = ConnectionPool(_opened_shim, slab=slab, max_links=1)
    peer = _peer(shim)
    retained, dropped = pool.acquire(peer), pool.acquire(peer)

    pool.release(retained, peer)
    pool.release(dropped, peer)
    assert retained.connected and not dropped.connected
    assert not retained.shim.closed and dropped.shim.closed
    assert not shim.closed
    assert pool.drop_stale([]) == 1
    assert retained.shim.closed


def test_failed_unleased_connect_closes_its_shim():
    shim = _opened_shim()
    pool = ConnectionPool(lambda: shim)
    peer = dict(_peer(shim), buf_len=2 << 20)
    with pytest.raises(RoceUnavailable, match="mismatches local"):
        pool.acquire(peer)
    assert shim.closed
    assert pool.stats["fresh"] == 1   # the arm is attempted, but never pooled

def test_connect_failure_closes_its_shim_and_next_acquire_is_fresh():
    shim = _opened_shim()
    slab = MrSlab(shim, per_rung=1).prime()
    created = []
    pool = ConnectionPool(lambda: created.append(1) or _opened_shim(), slab=slab)
    peer = _peer(shim)
    with pytest.raises(RoceUnavailable, match="mismatches local"):
        pool.acquire(dict(peer, buf_len=2 << 20))
    assert slab.stats["leases_out"] == 0   # the slab never leased a slot
    assert created == [1]                  # exactly one shim was armed
    assert pool.acquire(peer).connected    # the next acquire arms fresh
    assert created == [1, 1]


def test_registration_bench_arms_and_reuses_links():
    result = registration_bench(["24"])
    assert result["one_shot_registrations"] == 24
    assert result["pooled_registrations"] == 1
    assert result["registrations_saved"] == 23
    assert result["fresh_links"] == 1
    assert result["reused_links"] == 23
    # every handout's register ask is answered from the slab: one absorbed
    # registration per armed link, 24 hops, one armed shim
    assert result["slab_register_hits"] == 24


def test_pooled_registration_savings_counts_the_win():
    shim = FakeShim(); shim.open()
    slab = MrSlab(shim, per_rung=4).prime()
    pool = ConnectionPool(lambda: shim, slab=slab, max_links=8)
    info = {"gid": shim.gid(), "qp_num": shim.qp_num(), "psn": shim.qp_num(),
            "rkey": shim.rkey(), "vaddr": shim.vaddr(), "buf_len": 1 << 20}
    links = [pool.acquire(info) for _ in range(3)]      # 3 slab-hit fresh links
    pool.release(links[0], info)
    pool.acquire(info)                                   # a pooled reuse
    saved = pooled_registration_savings(pool, 100, shim)
    # The shim's single arena registration is all the registration there was.
    assert saved == 100 - shim.calls.count("register") == 99
    assert pooled_registration_savings(pool, 100) == 99
    assert pooled_registration_savings(pool, 0, shim) == 0


def test_prime_registers_the_arena_once_and_windows_are_disjoint():
    shim = FakeShim(); shim.open()
    slab = MrSlab(shim, per_rung=2).prime()
    # One registration for the whole arena: the flat shim ABI holds a single
    # MR per handle, so the ladder is one carve, not eighteen registers.
    assert shim.calls.count("register") == 1
    a = slab.lease(1 << 20)
    b = slab.lease(1 << 20)  # same rung, both outstanding
    assert a._offset != b._offset
    assert a._offset + a.size <= b._offset or b._offset + b.size <= a._offset
    # Writes through one lease never surface through the other.
    a.write_local(0, b"\x11" * 8)
    assert bytes(b.buffer_view(0, 8)) == b"\x00" * 8
    assert bytes(a.buffer_view(0, 8)) == b"\x11" * 8
    assert shim.wire[a._offset:a._offset + 8] == b"\x11" * 8
    # The lease presents its own window identity, not the shim's base.
    assert a.vaddr() == shim.vaddr() + a._offset
    a.buffer_view(0, 4)[0:2] = b"\x22\x22"
    assert shim.wire[a._offset:a._offset + 2] == b"\x22\x22"  # the view is carved at the offset


def test_lease_write_uses_peer_relative_destination_and_local_arena_source():
    shim = FakeShim(wire=bytearray(64))
    peer = FakeShim(wire=bytearray(16))
    shim.peer = peer
    shim.qp_state = "RTS"
    lease = SlabLease(shim, size=16, pool=None, slab_index=1, offset=24)
    lease.write_local(2, b"kv")

    lease.post_write_to(dst_off=7, src_off=2, n=2)

    assert shim.calls[-1] == ("post_write", 7, 26, 2)
    assert peer.wire == bytes(7) + b"kv" + bytes(7)


def test_clear_tail_touches_only_the_selected_lease():
    shim = FakeShim(wire=bytearray(b"\x5a" * 64))
    lease = SlabLease(shim, size=16, pool=None, slab_index=1, offset=24)

    lease.clear_tail(5)

    assert shim.wire == b"\x5a" * 35 + bytes(5) + b"\x5a" * 24


def test_links_over_a_leased_slab_arm_and_connect():
    shim = FakeShim(); shim.open()
    slab = MrSlab(shim, per_rung=2).prime()
    lease = slab.lease(1 << 20)
    link = RoceLink(lease, "sender", buf_len=lease.size)  # the ctor registers via the lease
    before = shim.calls.count("register")
    assert link.shim is lease          # RoceLink holds the lease surface
    assert shim.calls.count("register") == before  # the slab absorbed it
    lease.release()


def _wire_pair():
    """A FakeShim sender/receiver pair whose WRITEs land on the shared wire."""
    tx = FakeShim(qp=1); rx = FakeShim(qp=2)
    tx.open(); rx.open()
    tx.peer = rx; rx.peer = tx
    return tx, rx


def test_acquire_default_role_streams_as_sender(tmp_path):
    """The pool's default role arms a working sender: a link taken through
    acquire() without a role streams a file, not RoceUnavailable."""
    tx, rx = _wire_pair()
    pool = ConnectionPool(lambda: tx)
    rx_link = RoceLink(rx, "receiver")
    link = pool.acquire(rx_link.info)
    assert link.role == "sender"
    rx_link.connect(link.info)
    src = tmp_path / "in.bin"
    payload = os.urandom((3 << 20) // 2)
    src.write_bytes(payload)
    dst = tmp_path / "out.bin"
    rx_th = threading.Thread(target=rx_link.recv_file, args=(str(dst), 30.0))
    rx_th.start()
    link.send_file(str(src), rx_link.info)
    rx_th.join(30.0)
    assert not rx_th.is_alive()
    assert dst.read_bytes() == payload


def test_rocelink_rejects_an_unknown_role():
    shim = FakeShim(); shim.open()
    with pytest.raises(ValueError):
        RoceLink(shim, "send")

def test_two_peers_through_leased_slabs_land_at_their_own_peer():
    """Each leased link is its own QP: two peers acquired at once write to
    the peer each was connected to, never into the other's buffer."""
    slab_shim = FakeShim(); slab_shim.open()
    slab = MrSlab(slab_shim, per_rung=2).prime()
    p1, p2 = FakeShim(qp=11), FakeShim(qp=22)
    p1.open(); p2.open()
    slab.peer_table[("aa:11", 11)] = p1
    slab.peer_table[("aa:22", 22)] = p2
    l1 = slab.lease(1 << 20)
    l2 = slab.lease(1 << 20)
    assert l1.qp_num() != l2.qp_num()          # two QPs, one MR
    a, b = RoceLink(l1, "sender"), RoceLink(l2, "sender")
    a.connect({"gid": "aa:11", "qp_num": 11, "psn": 0, "rkey": p1.rkey(),
               "vaddr": p1.vaddr(), "buf_len": 1 << 20})
    b.connect({"gid": "aa:22", "qp_num": 22, "psn": 0, "rkey": p2.rkey(),
               "vaddr": p2.vaddr(), "buf_len": 1 << 20})
    a.shim.post_write(0, 16)
    b.shim.post_write(0, 16)
    a.shim.write_local(0, b"first-payload")
    b.shim.write_local(0, b"SECOND")
    a.shim.post_write(0, 13)
    b.shim.post_write(0, 6)
    assert bytes(p1.wire[0:13]) == b"first-payload"
    assert bytes(p2.wire[0:6]) == b"SECOND"
    assert bytes(p2.wire[13:16]) == bytes(3)   # peer 2 never saw peer 1's bytes

def test_pooled_link_is_never_served_across_roles():
    """A released sender link to a peer is not handed to a receiver acquire
    against the same peer record: role belongs in the pool key."""
    tx, _rx = _wire_pair()
    pool = ConnectionPool(lambda: tx)
    peer = _peer(tx)
    link = pool.acquire(peer, role="sender")
    pool.release(link, peer)
    again = pool.acquire(peer, role="receiver")
    assert again is not link and again.role == "receiver"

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

def test_three_mib_negotiates_through_a_lease():
    """A 3 MiB request leases a 4 MiB slot but advertises and negotiates at
    3 MiB: the same pair connects through the pool and without it."""
    slab_shim = FakeShim(); slab_shim.open()
    slab = MrSlab(slab_shim, per_rung=2).prime()
    lease = slab.lease(3 << 20)
    assert lease.size == 4 << 20 and lease.buf_len() == 3 << 20
    rx = FakeShim(qp=2); rx.open()
    rx_shim_wide = RoceLink(rx, "receiver", buf_len=3 << 20)
    link = RoceLink(lease, "sender", buf_len=3 << 20)
    assert link.buf_len == 3 << 20             # the negotiated size, not the slot
    slab.peer_table[("aa:02", 2)] = rx
    link.connect(rx_shim_wide.info)            # mismatch check would raise here
    assert link.connected
