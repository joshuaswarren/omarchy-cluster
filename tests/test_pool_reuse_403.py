import ctypes, os, sys
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omarchy_cluster.roce_pool import ConnectionPool, MrSlab
from omarchy_cluster.roce_transport import FakeShim
from tests.test_pool_over_real_shim_403 import RecordingLib, real_shim, record


@pytest.mark.parametrize("with_slab", [False, True])
def test_a_reused_link_is_not_connected_or_registered_again(with_slab):
    slab = MrSlab(real_shim(1)).prime() if with_slab else None
    pool = ConnectionPool(lambda: real_shim(9), slab=slab)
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


def test_the_slab_memory_is_used_by_pooled_links():
    slab = MrSlab(real_shim(1)).prime()
    pool = ConnectionPool(lambda: real_shim(9), slab=slab)
    RecordingLib.calls.clear()
    pool.acquire(record(11)); pool.acquire(record(22))
    assert RecordingLib.calls.count("register") == 0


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
