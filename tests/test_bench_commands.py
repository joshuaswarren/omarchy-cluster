"""The benchmark half of the Studio<->Spark cable, as the scripts build and read it: the two roce_bench
commands the pair file turns into, the report the check prints, and the summary numbers the bench writes.
No machine is involved; every number and line here is written by hand."""

import pytest

from omarchy_cluster import melon_pair, roce_bench, roce_transport


def studio_spark(**over):
    pair_file = {
        "mac": {"node": "studio", "ssh": "studio", "lan_ip": "10.0.0.11", "roce_ip": "10.9.9.1",
                "roce_mac": "d2:cf:5a:07:11:23", "python": "/usr/bin/python3", "src": "/opt/omarchy-cluster"},
        "linux": {"node": "spark", "ssh": "spark", "lan_ip": "10.0.0.12", "roce_ip": "10.9.9.2",
                  "roce_mac": "b8:ce:f6:ff:3c:90", "python": "/usr/bin/python3", "src": "/opt/omarchy-cluster",
                  "iface": "enp1s0np1"},
    }
    pair_file.update(over)
    return melon_pair.validate(pair_file)


class TestBenchCommands:
    """The server starts on the Mac, the client on the Spark, and both ask for the same path MTU."""

    def test_the_pair_turns_into_a_server_then_a_client(self):
        commands = melon_pair.bench_commands(studio_spark(path_mtu=2048))
        assert [side for side, _ in commands] == ["mac", "linux"]
        server, client = commands[0][1], commands[1][1]
        assert "--role server" in server and "--json" not in server
        assert "--role client" in client and "--json" in client

    def test_both_ends_ask_for_the_negotiated_path_mtu(self):
        server, client = (command for _, command in melon_pair.bench_commands(studio_spark(path_mtu=4096)))
        assert "--path-mtu 4096" in server and "--path-mtu 4096" in client

    def test_the_host_is_the_mac_lan_and_each_end_sends_its_card_address(self):
        server, client = (command for _, command in melon_pair.bench_commands(studio_spark()))
        assert "--host 10.0.0.11" in server and "--host 10.0.0.11" in client  # the Mac's LAN name answers both
        assert "--local-ip 10.9.9.1" in server and "--local-ip 10.9.9.2" in client
        assert "--port %d" % melon_pair.BENCH_PORT in client

    def test_each_command_runs_the_module_on_its_own_end(self):
        server, client = (command for _, command in melon_pair.bench_commands(studio_spark()))
        assert "-m omarchy_cluster.roce_bench" in server and "-m omarchy_cluster.roce_bench" in client
        assert "MELONDMA_LOCAL_IP=10.9.9.1" in server  # the mac end carries its card env
        assert "MELONDMA_LOCAL_IP" not in client  # and the linux end does not
        plan = melon_pair.plan(studio_spark(), ["serve", "m.gguf"])  # the ssh name is prefixed when the plan prints it
        assert "studio$ env" in plan and "spark$ env" in plan

    def test_report_prints_one_line_per_row_with_its_end_and_node(self):
        rows = [{"status": "ok", "side": "mac", "name": "dext", "detail": "com.melondma.rdma.dext 0.606"},
                {"status": "fail", "side": "linux", "name": "port", "detail": "no active port"}]
        lines = melon_pair.report(studio_spark(), rows).splitlines()
        assert lines[0].startswith("ok  ") and "studio dext:" in lines[0]
        assert lines[1].startswith("fail") and "spark port:" in lines[1]


class TestBenchSummary:
    """The small pure helpers behind the numbers the bench prints."""

    def test_default_iters_shrink_as_the_transfer_grows(self):
        assert roce_bench._default_iters(64 * 1024) == (10, 100)
        assert roce_bench._default_iters(64 * 1024 + 1) == (4, 32)
        assert roce_bench._default_iters(1024 * 1024) == (4, 32)
        assert roce_bench._default_iters(1024 * 1024 + 1) == (2, 12)

    def test_percentile_picks_a_sample_not_an_interpolation(self):
        samples = [0.1, 0.2, 0.4, 0.8]
        assert roce_bench._pct(samples, 0.0) == 0.1
        assert roce_bench._pct(samples, 1.0) == 0.8
        assert roce_bench._pct(samples, 0.5) in samples
        assert roce_bench._pct(samples, 0.75) == 0.4  # round-half-even picks the lower neighbour here

    def test_percentile_of_nothing_is_zero(self):
        assert roce_bench._pct([], 0.5) == 0.0
        assert roce_bench._pct(None, 0.99) == 0.0


class TestTcpChannelGuards:
    """The TCP baseline channel's own validators: the same contract as the
    RoCE channel, refused in words before any byte moves."""

    @staticmethod
    def _tcp_pair():
        import socket as _socket
        srv = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        a = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
        a.connect(srv.getsockname())
        b, _ = srv.accept()
        srv.close()
        return a, b

    @classmethod
    def _channel(cls):
        a, b = cls._tcp_pair()
        return roce_bench.TcpTensorChannel(a), b

    def test_allreduce_refuses_a_rank_that_is_neither_zero_nor_one(self):
        ch, _peer = self._channel()
        for bad in (-1, 2, "0"):
            with pytest.raises(ValueError, match="rank 0 or 1"):
                ch._allreduce_typed(b"\x00" * 8, bad, roce_transport.DTYPE_F32, 4, "f32 allreduce")

    def test_allreduce_refuses_readonly_and_non_contiguous_buffers(self):
        ch, _peer = self._channel()
        with pytest.raises(TypeError, match="writable"):
            ch._allreduce_typed(b"\x00" * 8, 0, roce_transport.DTYPE_F32, 4, "f32 allreduce")
        view = memoryview(bytearray(16))[::2]  # strided: not C-contiguous
        with pytest.raises(ValueError, match="C-contiguous"):
            ch._allreduce_typed(view, 0, roce_transport.DTYPE_F32, 4, "f32 allreduce")

    def test_allreduce_refuses_a_length_that_is_not_an_even_element_count(self):
        ch, _peer = self._channel()
        with pytest.raises(ValueError, match="multiple of 8 bytes"):
            ch._allreduce_typed(bytearray(12), 0, roce_transport.DTYPE_F32, 4, "f32 allreduce")
        with pytest.raises(ValueError, match="multiple of 4 bytes"):
            ch._allreduce_typed(bytearray(6), 1, roce_transport.DTYPE_BF16, 2, "bf16 allreduce")

    def test_a_zero_length_allreduce_returns_without_touching_the_wire(self):
        ch, _peer = self._channel()
        assert ch._allreduce_typed(bytearray(), 0, roce_transport.DTYPE_F32, 4, "f32 allreduce") is None


class TestControlLine:
    """The JSON control line between the bench's two ends: one line, then a
    loud error when the peer hangs up mid-line."""

    @staticmethod
    def _pair():
        return TestTcpChannelGuards._tcp_pair()

    def test_json_lines_round_trip_one_object_per_line(self):
        a, b = self._pair()
        roce_bench._send_json_line(a, {"infos": [1, 2]})
        assert roce_bench._recv_json_line(b) == {"infos": [1, 2]}
        roce_bench._send_json_line(a, {"size": 5, "sha256": "ab" * 32})
        assert roce_bench._recv_json_line(b) == {"size": 5, "sha256": "ab" * 32}

    def test_a_peer_that_closes_mid_line_ends_the_read_with_eof(self):
        a, b = self._pair()
        a.sendall(b'{"size": 5')  # no newline, then hang up
        a.close()
        with pytest.raises(ConnectionError, match="EOF reading control line"):
            roce_bench._recv_json_line(b)

    def test_a_peer_that_closes_mid_payload_ends_the_read_as_closed(self):
        a, b = self._pair()
        a.close()
        with pytest.raises(ConnectionError, match="peer closed"):
            roce_bench._recv_exact(b, bytearray(8))


class TestKeepalive:
    """watch_peer turns on TCP keepalive, so a vanished machine ends a wait
    instead of holding a blocked recv for ever."""

    def test_the_channel_socket_keeps_alive_with_kernel_probes(self):
        import socket as _socket
        a, _b = TestTcpChannelGuards._tcp_pair()
        ch = roce_bench.TcpTensorChannel(a)
        # Linux reads the flag back as 1, macOS as its own nonzero encoding.
        assert a.getsockopt(_socket.SOL_SOCKET, _socket.SO_KEEPALIVE) != 0
        # macOS calls the idle-time option TCP_KEEPALIVE, like watch_peer does.
        idle_opt = getattr(_socket, "TCP_KEEPIDLE", getattr(_socket, "TCP_KEEPALIVE", None))
        if idle_opt is not None:
            assert a.getsockopt(_socket.IPPROTO_TCP, idle_opt) == 15
