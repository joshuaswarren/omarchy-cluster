"""The benchmark half of the Studio<->Spark cable, as the scripts build and read it: the two roce_bench
commands the pair file turns into, the report the check prints, and the summary numbers the bench writes.
No machine is involved; every number and line here is written by hand."""

import pytest

from omarchy_cluster import melon_pair, roce_bench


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
