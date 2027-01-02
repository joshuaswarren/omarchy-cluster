"""The pool over the real `Shim` class, and a link that is released by somebody who no longer holds it."""
import ctypes
import os
import sys
from typing import ClassVar

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omarchy_cluster.roce_pool import ConnectionPool
from omarchy_cluster.roce_transport import FakeShim, Shim

MIB = 1 << 20


class RecordingLib:
    """Stands in for the compiled C library: real memory, and a log of each call that would reach the card."""

    calls: ClassVar[list] = []  # shared, so a fix may open one device handle per link

    def __init__(self, qp):
        self.buf = None
        for name, result in (("qp_num", qp), ("psn", 0), ("rkey", 7), ("vaddr", 0x1000), ("open", 0), ("connect", 0),
                             ("post_write_to", 0), ("close", 0)):
            self._add(name, lambda *a, _r=result: _r)
        self._add("register", self._register)
        self._add("buf_len", lambda h: len(self.buf))
        self._add("buf", lambda h: ctypes.addressof(self.buf))
        self._add("read", lambda h, off, n, out: ctypes.memmove(out, ctypes.byref(self.buf, off), n) and 0)
        self._add("write_local", lambda h, off, data, n: ctypes.memmove(ctypes.byref(self.buf, off), data, n) and 0)
        self._add("gid", self._gid)

    def _add(self, name, body):
        def call(*args):
            self.calls.append(name)
            return body(*args)
        setattr(self, "roce_shim_" + name, call)

    def _register(self, h, size):
        self.buf = (ctypes.c_ubyte * size)()
        return 0

    @staticmethod
    def _gid(h, port, index, out):
        if index > 1:
            return 1
        out.value = (b"%032x" % 1) if index == 0 else b"00000000000000000000ffffa9fea26a"
        return 0


@pytest.fixture(autouse=True)
def empty_log():
    RecordingLib.calls.clear()


def real_shim(qp):
    shim = Shim(RecordingLib(qp))
    shim.open()
    return shim


def record(qp, size=MIB):
    return {"gid": "aa:%02d" % qp, "qp_num": qp, "psn": 0, "rkey": 7, "vaddr": 0x1000, "buf_len": size}


def test_without_a_slab_the_pool_reaches_the_card():
    shim = real_shim(1)
    link = ConnectionPool(lambda: shim).acquire(record(11))
    link.shim.post_write(0, 16)
    assert shim.lib.calls.count("connect") == 1
    assert shim.lib.calls.count("post_write_to") == 1


def test_late_second_release_does_not_free_the_next_holders_link():
    tx, rx = FakeShim(qp=1), FakeShim(qp=2)
    tx.open()
    rx.open()
    pool = ConnectionPool(lambda: tx)
    first = pool.acquire(record(2))
    pool.release(first, record(2))
    second = pool.acquire(record(2))  # the next caller holds it now
    try:
        pool.release(first, record(2))  # the first caller releases again
    except ValueError:
        pass
    third = pool.acquire(record(2))
    assert third is not second


def test_release_with_another_record_does_not_aim_at_the_wrong_peer():
    def fresh():
        shim = FakeShim(qp=1)
        shim.open()
        return shim
    pool = ConnectionPool(fresh)
    link = pool.acquire(record(11))
    try:
        pool.release(link, record(22))
    except ValueError:
        pass
    got = pool.acquire(record(22))
    assert got.shim.connect_args["qp"] == 22


@pytest.mark.parametrize("pooled", [False, True])
def test_a_size_that_does_not_fit_the_peer_is_refused(pooled):
    def fresh():
        shim = FakeShim(qp=1)
        shim.open()
        return shim
    pool = ConnectionPool(fresh)
    if pooled:
        pool.release(pool.acquire(record(11)), record(11))
    with pytest.raises(Exception, match="mismatch"):
        pool.acquire(record(11), buf_len=3 * MIB)
