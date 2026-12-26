"""Exact TP parity for the thread-free TCP exchange over real sockets."""
import array
import random
import socket
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from types import SimpleNamespace

import pytest

from omarchy_cluster import roce_bench, roce_distributed

pytestmark = pytest.mark.skipif(
    not roce_bench._MSG_DONTWAIT or roce_bench._POLL is None,
    reason="thread-free exchange needs MSG_DONTWAIT and poll",
)


@contextmanager
def _groups(*, pipelined=True, max_bytes=192 << 10, legacy_peer=False):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        with socket.create_connection(listener.getsockname(), timeout=5) as client:
            server, _ = listener.accept()
            with server:
                groups = []
                for rank, sock in enumerate((server, client)):
                    sock.settimeout(5 if rank == 1 and legacy_peer else None)
                    ch = roce_bench.TcpTensorChannel(sock, ack=not pipelined)
                    # Less than either arm's tensor: exercise partial sends
                    # and simultaneous progress under write backpressure.
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
                    groups.append(roce_distributed.TensorDistributedGroup(
                        ch, rank, transport_name="tcp", max_bytes=max_bytes, native=False,
                    ))
                try:
                    yield groups
                finally:
                    for group in groups:
                        group.close()


def _both(groups, invoke):
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(invoke, g) for g in groups]
        try:
            return [job.result(timeout=10) for job in jobs]
        except BaseException:
            # Unblock the other rank before ThreadPoolExecutor joins it.
            for g in groups:
                with suppress(OSError):
                    g._channel.sock.shutdown(socket.SHUT_RDWR)
            raise


def _no_sender_thread(*_args, **_kwargs):
    pytest.fail("the exchange should not spawn a sender thread")


@pytest.mark.parametrize("pipelined", [True, False])
def test_packed_gather_handles_partial_tcp_sends_without_writer_threads(monkeypatch, pipelined):
    monkeypatch.setattr(roce_bench, "threading", SimpleNamespace(Thread=_no_sender_thread))
    with _groups(pipelined=pipelined, max_bytes=80 << 10) as groups:
        for round_id in range(3):
            size = (161 << 10) + round_id
            rng = random.Random(100 + round_id)
            panels = [rng.randbytes(size) for _ in groups]
            outputs = [bytearray(2 * size) for _ in groups]
            _both(groups, lambda g, panels=panels, outputs=outputs: g._gather_raw_into(
                memoryview(panels[g.rank()]), memoryview(outputs[g.rank()]),
            ))
            assert outputs == [panels[0] + panels[1]] * 2
        # The next point-to-point frame starts at exactly the right byte, in
        # both the ACK and no-ACK stream formats.
        marker = b"tail-frame"
        result = _both(groups, lambda g: g.send(marker, 1) if g.rank() == 0 else g.recv_like(marker, 0))
        assert result[1] == marker


@pytest.mark.parametrize("emulate_darwin", [
    False,
    pytest.param(True, marks=pytest.mark.skipif(sys.platform != "linux", reason="emulator uses Linux MSG_DONTWAIT")),
])
def test_two_ready_peers_gather_full_chunk_under_backpressure(monkeypatch, emulate_darwin):
    size = 16 << 20
    ready = roce_bench._exchange_ready
    ready_sizes = []

    def record(sock, src, dst):
        ready_sizes.append(len(src))
        return ready(sock, src, dst)

    class DarwinSend:
        """On XNU a send using only MSG_DONTWAIT still blocks."""
        def __init__(self, sock):
            self.sock = sock

        def __getattr__(self, name):
            return getattr(self.sock, name)

        def send(self, data, flags=0):
            return self.sock.send(data, socket.MSG_DONTWAIT if flags & 0x20000 else 0)

    monkeypatch.setattr(roce_bench, "_exchange_ready", record)
    monkeypatch.setattr(roce_bench, "threading", SimpleNamespace(Thread=_no_sender_thread))
    if emulate_darwin:
        monkeypatch.setattr(roce_bench, "sys", SimpleNamespace(platform="darwin"))

    with _groups(max_bytes=size) as groups:
        panels = [b"\x11" * size, b"\xd3" * size]
        outs = [memoryview(bytearray(2 * size)) for _ in groups]
        for g in groups:
            sock = g._channel.sock
            for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
                sock.setsockopt(socket.SOL_SOCKET, opt, 128 << 10)
                assert sock.getsockopt(socket.SOL_SOCKET, opt) < size
            if emulate_darwin:
                g._channel.sock = DarwinSend(sock)
        _both(groups, lambda g: g._gather_raw_into(panels[g.rank()], outs[g.rank()]))
        assert ready_sizes == [size, size]  # not the legacy writer or a series of tiny chunks
        for buf in outs:
            assert buf[:size] == panels[0]
            assert buf[size:] == panels[1]
        assert [g._channel.sock.gettimeout() for g in groups] == [None, None]


def test_ready_exchange_interoperates_with_legacy_writer_and_preserves_fp32(monkeypatch):
    ready = roce_bench._exchange_ready
    ready_sizes = []

    def record(sock, src, dst):
        ready_sizes.append(len(src))
        return ready(sock, src, dst)

    monkeypatch.setattr(roce_bench, "_exchange_ready", record)
    with _groups(legacy_peer=True) as groups:
        parts = [array.array("f", values) * (9 << 10) for values in (
            [-8.0, 1.5, -2.25, 9.0], [-0.5, 2.5, 2.5, -21.0],
        )]
        expected = (array.array("f", [-8.5, 4.0, 0.25, -12.0]) * (9 << 10)).tobytes()
        assert _both(groups, lambda g: g.all_sum(parts[g.rank()])) == [expected, expected]
        # Only rank zero uses readiness; the other uses the existing timed
        # threaded path for both reduce-scatter and all-gather halves.
        assert ready_sizes == [len(expected) // 2] * 2
        assert [g._channel.sock.gettimeout() for g in groups] == [None, 5]