"""The mDNS browse parsers that put peers on the topology map, against samples shaped like the real
tools' output. No network: `_run` is a table, so the parsing is what is under test, not the daemons.

`_browse_avahi` reads avahi-browse's `=;epoch;IP;name;svc;domain;host;ip;port` rows; `_browse_dns_sd`
walks dns-sd's three stages (-B browse, -L reach, -G addresses). The same peer must be discovered
either way, with the global address preferred over a link-local one and loopback never reported."""

import unittest.mock

import pytest

from omarchy_cluster import discover

AVAHI_ROWS = "\n".join([
    "=;1699999999;IPv4;studio-1;_omarchy-cluster._tcp;local;studio-1.local;10.0.0.11;8600",
    "=;1699999999;IPv4;spark;_omarchy-cluster._tcp;local;spark.local;10.0.0.12;8601",
    "=;1699999999;IPv6;studio-1;_omarchy-cluster._tcp;local;studio-1.local;fe80::1;8600",
    "R;1699999999;IPv4;gone;_omarchy-cluster._tcp;local;gone.local;10.0.0.99;8602",
    "=;1699999999;IPv4;badport;_omarchy-cluster._tcp;local;badport.local;10.0.0.13;notaport",
    "=;1699999999;IPv4;short;_omarchy-cluster._tcp;local",
])

B_LINES = "\n".join([
    "15:33:25.518  Add  2  5  local.  _omarchy-cluster._tcp.  studio-1",
    "15:33:26.011  Rmv  1  5  local.  _omarchy-cluster._tcp.  removed-peer",
    "15:33:26.500  Add  2  5  local.  _other._tcp.  not-ours",
    "15:33:27.000  Add  2  5  local.  _omarchy-cluster._tcp.  studio-1",  # re-added: listed once
])
L_LINE = ("16:04:01.123  studio-1._omarchy-cluster._tcp.local. can be reached at "
          "studio-1.local.:8600 (interface 5)")
G_LINES = "\n".join([
    "16:04:01.456  Add  2  0  studio-1.local.  169.254.7.7",
    "16:04:01.457  Add  2  0  studio-1.local.  10.0.0.11",
    "16:04:01.458  Add  2  0  studio-1.local.  127.0.0.1",
])


def avahi_browse(rows):
    with unittest.mock.patch.object(discover, "_run", lambda *a, **k: rows):
        return discover._browse_avahi(4.0)


def dns_sd_stages(browse_out, reach_out, addr_out):
    def run(argv, timeout):
        if "-B" in argv:
            return browse_out
        if "-L" in argv:
            return reach_out
        if "-G" in argv:
            return addr_out
        return ""

    with unittest.mock.patch.object(discover, "_run", run):
        return discover._browse_dns_sd(4.0)


def test_avahi_rows_parse_to_peers_with_host_ip_and_port():
    assert avahi_browse(AVAHI_ROWS) == {
        "studio-1": {"name": "studio-1", "host": "studio-1.local", "ip": "10.0.0.11",
                     "ips": ["10.0.0.11"], "port": 8600},
        "spark": {"name": "spark", "host": "spark.local", "ip": "10.0.0.12",
                  "ips": ["10.0.0.12"], "port": 8601},
    }


def test_ipv6_removed_badport_and_short_rows_invent_no_peer():
    assert avahi_browse(AVAHI_ROWS).keys() == {"studio-1", "spark"}
    assert avahi_browse("") == {}
    assert avahi_browse("garbage with no semicolons") == {}


def test_dns_sd_walks_browse_reach_and_address_stages_for_every_name_once():
    assert dns_sd_stages(B_LINES, L_LINE, G_LINES) == {
        "studio-1": {"name": "studio-1", "host": "studio-1.local.", "ip": "10.0.0.11",
                     "ips": ["10.0.0.11", "169.254.7.7"], "port": 8600},
    }


def test_a_global_address_beats_a_link_local_one_and_loopback_is_never_reported():
    got = dns_sd_stages(B_LINES, L_LINE, G_LINES)["studio-1"]
    assert got["ip"] == "10.0.0.11" and "127.0.0.1" not in got["ips"]
    loopback_only = "16:04:01.458  Add  2  0  studio-1.local.  127.0.0.1"
    assert dns_sd_stages(B_LINES, L_LINE, loopback_only) == {}


def test_a_name_that_cannot_be_reached_or_resolved_is_skipped():
    assert dns_sd_stages(B_LINES, "nothing useful", "") == {}


def test_browse_dispatches_by_the_daemon_installed(monkeypatch):
    monkeypatch.setattr(discover, "_browse_avahi", lambda timeout: {"via": "avahi"})
    monkeypatch.setattr(discover, "_browse_dns_sd", lambda timeout: {"via": "dns-sd"})
    monkeypatch.setattr(discover.shutil, "which", lambda name: "/usr/bin/avahi-browse")
    assert discover.browse() == {"via": "avahi"}
    monkeypatch.setattr(discover.shutil, "which", lambda name: None)
    assert discover.browse() == {"via": "dns-sd"}


def test_the_hosts_file_takes_names_bare_or_pinned_and_skips_comments(tmp_path):
    hosts = tmp_path / "hosts"
    hosts.write_text("# a comment\nstudio\nspark=10.0.0.12\n  \nstudio=10.0.0.99\n")
    assert discover.read_hostfile(hosts) == {"studio": "10.0.0.99", "spark": "10.0.0.12"}


def test_a_missing_hosts_file_is_no_entries():
    assert discover.read_hostfile(tmp_path_none()) == {}


def tmp_path_none():
    from pathlib import Path

    return Path("/nonexistent/hosts-file")
