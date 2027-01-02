import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omarchy_cluster.roce_pool import ConnectionPool
from omarchy_cluster.roce_transport import FakeShim, Shim
from tests.test_pool_over_real_shim_403 import RecordingLib, real_shim, record


def test_a_reused_link_is_not_connected_or_registered_again():
    pool = ConnectionPool(lambda: real_shim(9))
    pool.release(pool.acquire(record(11)), record(11))
    RecordingLib.calls.clear()
    pool.acquire(record(11))
    assert (RecordingLib.calls.count("connect"), RecordingLib.calls.count("register")) == (0, 0)


def test_a_ring_link_can_be_released():
    def fresh():
        shim = FakeShim(qp=1); shim.open(); return shim
    from omarchy_cluster import roce_transport
    peer = record(11, roce_transport.RING_BUF_LEN)
    pool = ConnectionPool(fresh, ring=True)
    link = pool.acquire(peer)
    pool.release(link, peer)
    assert pool.stats["reuses"] == 0


def test_a_failed_register_closes_the_shim():
    closed = []
    class Bad(FakeShim):
        def register(self, size): raise RuntimeError("no memory")
        def close(self): closed.append(1)
    def fresh():
        shim = Bad(qp=1); shim.open(); return shim
    pool = ConnectionPool(fresh)
    with pytest.raises(RuntimeError):
        pool.acquire(record(11, 2 << 20), buf_len=2 << 20)
    assert closed


class CardRules(RecordingLib):
    """Like roce_shim.c: register makes the memory and the queue pair, and connect needs a fresh one."""
    def __init__(self, qp):
        super().__init__(qp)
        self.qp_state = None
        def register(h, size):
            self.calls.append("register"); self.qp_state = "RESET"; return self._register(h, size)
        def connect(*a):
            self.calls.append("connect")
            if self.qp_state is None: return -4
            if self.qp_state != "RESET": return -10
            self.qp_state = "RTS"; return 0
        def write(*a):
            self.calls.append("post_write_to"); return 0 if self.qp_state == "RTS" else -4
        self.roce_shim_register, self.roce_shim_connect, self.roce_shim_post_write_to = register, connect, write


def card(qp):
    shim = Shim(CardRules(qp)); shim.open(); return shim


def test_acquire_write_release_acquire_write():
    pool = ConnectionPool(lambda: card(9))
    for _ in range(3):
        link = pool.acquire(record(11))
        link.shim.write_local(0, b"hello")
        link.shim.post_write(0, 16)
        pool.release(link, record(11))
    assert pool.stats["fresh"] == 1 and pool.stats["reuses"] == 2
