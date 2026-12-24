"""CodeQL py/command-line-injection #2: /v1/iperf-* put request strings on the
iperf3 argv. Only literal IPs may reach the command; '-x'-shaped or hostname
values would be read by iperf3 as its own options."""
import os
import sys
from unittest import mock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import agent


def test_iperf_server_rejects_non_ip_bind_ip():
    for bad in ("--logfile=/tmp/x", "-R", "node two", "10.0.0.1 -o out", "", "example.com"):
        with pytest.raises(ValueError):
            agent.iperf_server(bad, 1)


def test_iperf_client_rejects_non_ip_args():
    for bad in ("--logfile=/tmp/x", "-1", "8.8.8.8 --json", "", "example.com"):
        with pytest.raises(ValueError):
            agent.iperf_client(bad, "10.0.0.2", 1)
        with pytest.raises(ValueError):
            agent.iperf_client("10.0.0.1", bad, 1)


def test_iperf_server_argv_for_valid_ip():
    ran = {}

    def fake_run(cmd, **kwargs):
        ran["cmd"] = cmd
        return mock.Mock(returncode=0)

    with mock.patch.object(agent.subprocess, "run", fake_run):
        assert agent.iperf_server("10.0.0.9", 1, port=5210) is True
    assert ran["cmd"] == ["iperf3", "-s", "-1", "-B", "10.0.0.9", "-p", "5210"]


def test_iperf_client_argv_normalized_ip():
    ran = {}

    def fake_run(cmd, **kwargs):
        ran["cmd"] = cmd
        payload = {"end": {"sum_sent": {"bits_per_second": 1e9},
                           "sum_received": {"bits_per_second": 2e9}}}
        return mock.Mock(returncode=0, stdout=agent.json.dumps(payload))

    with mock.patch.object(agent.subprocess, "run", fake_run):
        res = agent.iperf_client("10.0.0.1", "10.0.0.2", 1)
    assert res["ok"] is True if "ok" in res else res["gbps_received"] == 2.0
    assert "--logfile" not in " ".join(ran["cmd"])
    assert ran["cmd"][0] == "iperf3"
