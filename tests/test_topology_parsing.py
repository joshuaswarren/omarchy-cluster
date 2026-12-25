"""The parsers of a topology, against the two topologies the cluster is built from: three Macs cabled in a
Thunderbolt ring, and a Mac Studio against a DGX Spark over one 100GbE RoCEv2 cable (MelonDMA). No machine
is involved: the parsers read tables, pair files and tool output, and every sample here is written by hand.

 melon_pair.validate  — the Studio<->Spark pair file (ends, addresses, card, path MTU)
 probe.link_class     — what kind of link a route is, in plain words
 probe.parse_ibv_port — ibv_devinfo text -> port state and path MTU (the enum or the byte count)
 cli._engine_ip       — where a rank finds rank 0's engine in a ring table
 melon_pair._version  — the driver version line, and the 0.606 gate on a path MTU above 1024
"""

import itertools
import json

import pytest

from omarchy_cluster import cli, melon_pair, probe

LAPTOPS = ("big", "lap", "mid")
RING = "the ring address of rank 0"
FIRST = "the first address of rank 0 that answers"


def address(node, towards):
    """This laptop's end of its cable to the other one (each pair has a /30 on 169.254)."""
    net = 10 + sum(map(LAPTOPS.index, (node, towards)))
    return "169.254.%d.%d" % (net, 1 + LAPTOPS.index(node))


def pair(a, b, carries=True):
    route = {"a_node": a, "a_ip": address(a, b), "b_node": b, "b_ip": address(b, a), "gbps_a2b": 9.0,
             "gbps_b2a": 9.0 if carries else None, "rtt_tcp_ms": 0.2, "eligible_for_decode": True}
    return {"a": a, "b": b, "routes": [route], "pinned": probe.pin_pair([route])}


def ring():
    return [pair(a, b) for a, b in itertools.combinations(LAPTOPS, 2)]


def engine_ip(tmp_path, rank0, asks, pairs):
    path = tmp_path / "links.json"
    path.write_text(json.dumps({"pairs": pairs}))
    return cli._engine_ip(rank0, asks, str(path), RING, lambda: FIRST)


def studio_spark(**over):
    """A Studio<->Spark pair over one direct cable: 10.9.9.0/30 carries the frames, the LAN reaches the ends."""
    pair_file = {
        "mac": {"node": "studio", "ssh": "studio", "lan_ip": "10.0.0.11", "roce_ip": "10.9.9.1",
                "roce_mac": "D2:CF:5A:07:11:23", "python": "/usr/bin/python3", "src": "/opt/omarchy-cluster"},
        "linux": {"node": "spark", "ssh": "spark", "lan_ip": "10.0.0.12", "roce_ip": "10.9.9.2",
                  "roce_mac": "b8:ce:f6:ff:3c:90", "python": "/usr/bin/python3", "src": "/opt/omarchy-cluster",
                  "iface": "enp1s0np1"},
    }
    pair_file.update(over)
    return melon_pair.validate(pair_file)


class TestStudioSpark:
    """The pair file of the 100GbE cable: what passes, and every way a wrong line is named and refused."""

    def test_a_studio_spark_pair_parses_with_defaults_and_a_normalized_card(self):
        got = studio_spark()
        assert got["rank0"] == "mac"
        assert got["path_mtu"] == 1024
        assert got["mac"]["roce_mac"] == "d2:cf:5a:07:11:23"  # the card address is read case-insensitively
        assert got["linux"]["iface"] == "enp1s0np1"

    def test_the_path_mtu_takes_the_enum_and_nothing_else(self):
        for mtu in (256, 512, 1024, 2048, 4096):  # roce_transport.MTU_ENUM, the values the driver's port can be set to
            assert studio_spark(path_mtu=mtu)["path_mtu"] == mtu
        for wrong in (8192, 4096.0, "4096", None):
            with pytest.raises(ValueError, match="path_mtu"):
                studio_spark(path_mtu=wrong)

    def test_rank0_must_be_one_of_the_two_ends(self):
        assert studio_spark(rank0="linux")["rank0"] == "linux"
        with pytest.raises(ValueError, match="rank0"):
            studio_spark(rank0="gpu")

    def test_an_unknown_field_is_named_where_it_stands(self):
        with pytest.raises(ValueError, match='wants "mac"'):
            studio_spark(extra=True)
        with pytest.raises(ValueError, match=r"mac\.gpu_fw: unknown field"):
            studio_spark(mac={"node": "studio", "ssh": "studio", "lan_ip": "10.0.0.11", "roce_ip": "10.9.9.1",
                              "roce_mac": "d2:cf:5a:07:11:23", "python": "/p", "src": "/p", "gpu_fw": "x"})

    def test_an_address_that_cannot_be_one_machine_is_refused(self):
        bad = dict.fromkeys(("0.0.0.0", "127.0.0.1", "224.0.0.1", "240.0.0.1"), "is not the address of one machine")
        bad["::1"] = "is no IPv4 address"
        for field in ("lan_ip", "roce_ip"):
            for text, why in bad.items():
                end = {"node": "studio", "ssh": "studio", "lan_ip": "10.0.0.11", "roce_ip": "10.9.9.1",
                       "roce_mac": "d2:cf:5a:07:11:23", "python": "/p", "src": "/p"}
                end[field] = text
                with pytest.raises(ValueError) as e:
                    studio_spark(mac=end)
                assert why in str(e.value) and field in str(e.value)

    def test_the_card_is_unicast_and_six_groups(self):
        for mac in ("01:00:5e:00:00:01", "00:00:00:00:00:00", "d2:cf:5a:07:11"):  # multicast bit, all zero, five groups
            with pytest.raises(ValueError, match="roce_mac"):
                studio_spark(mac={"node": "studio", "ssh": "studio", "lan_ip": "10.0.0.11", "roce_ip": "10.9.9.1",
                                  "roce_mac": mac, "python": "/p", "src": "/p"})

    def test_a_field_that_reaches_a_shell_may_not_start_a_flag(self):
        with pytest.raises(ValueError, match="expected text"):
            studio_spark(linux={"node": "-rf", "ssh": "spark", "lan_ip": "10.0.0.12", "roce_ip": "10.9.9.2",
                                "roce_mac": "b8:ce:f6:ff:3c:90", "python": "/p", "src": "/p", "iface": "enp1s0np1"})

    def test_lan_ips_may_not_sit_on_the_roce_cable(self):
        with pytest.raises(ValueError, match="no TCP interface"):
            studio_spark(linux={"node": "spark", "ssh": "spark", "lan_ip": "10.9.9.1", "roce_ip": "10.9.9.2",
                                "roce_mac": "b8:ce:f6:ff:3c:90", "python": "/p", "src": "/p", "iface": "enp1s0np1"})


class TestThreeMacRing:
    """Three laptops cabled in a Thunderbolt ring: every rank finds rank 0's engine through the table."""

    def test_every_rank_reaches_rank0_over_its_own_cable(self, tmp_path):
        for rank0 in LAPTOPS:
            for ask in LAPTOPS:
                if ask == rank0:
                    assert engine_ip(tmp_path, rank0, rank0, ring()) == RING
                else:
                    assert engine_ip(tmp_path, rank0, ask, ring()) == address(rank0, ask)

    def test_a_table_without_rank0_gives_everyone_the_ring_address(self, tmp_path):
        table = [pair(a, b) for a, b in itertools.combinations(LAPTOPS[1:], 2)]  # rank0's node was added later
        for ask in LAPTOPS:
            assert engine_ip(tmp_path, LAPTOPS[0], ask, table) == RING

    def test_rank0_present_but_uncabled_gives_the_first_address_instead(self, tmp_path):
        table = [pair("big", "lap")]  # "mid" knows rank0 exists, but no cable to it is in the table
        assert engine_ip(tmp_path, "big", "mid", table) == FIRST
        assert engine_ip(tmp_path, "big", "lap", table) == address("big", "lap")  # the cabled pair still resolves

    def test_a_pair_the_cable_cannot_tell_is_not_pinned(self):
        one_way = pair("big", "lap", carries=False)
        assert one_way["pinned"] is None  # no measured direction back: never pinned
        assert pair("big", "lap")["pinned"] is not None  # the pair that works both ways is

    def test_the_link_is_named_in_plain_words(self):
        cable = {"thunderbolt": True}
        wifi = {"media": "wifi"}
        wired = {"media": "ethernet"}
        assert probe.link_class(cable) == "cable"
        assert probe.link_class(wifi) == "wifi"
        assert probe.link_class(wired) == "network"


class TestMelonDmaVersion:
    """The driver line of the Mac end, and the gate that ties a path MTU above 1024 to 0.606."""

    @staticmethod
    def extension_line(version, state="activated enabled"):
        return "com.melondma.rdma.dext (%s/1) [%s]" % (version, state)

    def test_the_version_line_is_read_as_numbers(self):
        assert melon_pair._version("0.605") == (0, 605)
        assert melon_pair._version("0.606 (build 421)") == (0, 606, 421)

    def test_a_path_mtu_above_1024_needs_0606(self):
        pair_file = studio_spark(path_mtu=2048)
        assert melon_pair._extension(pair_file, self.extension_line("0.606"))[0] == melon_pair.OK
        assert melon_pair._extension(pair_file, self.extension_line("0.607"))[0] == melon_pair.OK
        state, message = melon_pair._extension(pair_file, self.extension_line("0.605.2"))
        assert state == melon_pair.FAIL and "0.606" in message

    @pytest.mark.parametrize("unknown", ["build 606", "606", "0.606-preview1"])
    def test_an_unrecognized_version_cannot_qualify_for_a_larger_mtu(self, unknown):
        state, message = melon_pair._extension(studio_spark(path_mtu=2048), self.extension_line(unknown))
        assert state == melon_pair.FAIL
        assert "cannot read the driver version" in message and "needs 0.606 or later" in message
        assert melon_pair._extension(studio_spark(path_mtu=1024), self.extension_line(unknown))[0] == melon_pair.OK

    def test_1024_runs_on_an_older_driver(self):
        pair_file = studio_spark(path_mtu=1024)
        assert melon_pair._extension(pair_file, self.extension_line("0.512"))[0] == melon_pair.OK

    def test_an_extension_that_is_not_live_is_named(self):
        state, message = melon_pair._extension(studio_spark(), self.extension_line("0.606", "activated disabled"))
        assert state == melon_pair.FAIL and "not activated and enabled" in message
        state, message = melon_pair._extension(studio_spark(), "")
        assert state == melon_pair.FAIL and "not activated and enabled" in message


class TestIbvPort:
    """ibv_devinfo of the Spark's ConnectX port: the MTU arrives as an enum or as bytes."""

    def test_the_enum_and_the_byte_count_mean_the_same(self):
        for text, mtu in (("active_mtu: 4", 2048), ("active_mtu: 1", 256), ("active_mtu: 4096", 4096),
                          ("active_mtu: 1024", 1024)):
            got = probe.parse_ibv_port("STATE: PORT_ACTIVE\\n" + text)
            assert got == {"active": True, "path_mtu": mtu}

    def test_an_inactive_or_unknown_port_has_no_path_mtu(self):
        assert probe.parse_ibv_port("") is None
        assert probe.parse_ibv_port("STATE: PORT_DOWN\\nactive_mtu: 4") is None
        got = probe.parse_ibv_port("STATE: PORT_ACTIVE\\nactive_mtu: 7")
        assert got == {"active": True, "path_mtu": None}


class TestIbvPortEdges:
    """Sharper corners of the devinfo parse: a port that reports no mtu line at all."""

    def test_an_active_port_without_an_mtu_line_reports_active_with_no_mtu(self):
        assert probe.parse_ibv_port("STATE: PORT_ACTIVE\nhca_id: mlx5_0") == {"active": True, "path_mtu": None}

    def test_every_enum_value_maps_off_the_verbs_table(self):
        for enum, mtu in ((1, 256), (2, 512), (3, 1024), (4, 2048), (5, 4096)):
            assert probe.parse_ibv_port("STATE: PORT_ACTIVE\nactive_mtu: %d" % enum) == {
                "active": True, "path_mtu": mtu}


class TestMlxLat:
    """mlx_lat output: the three figures, read whichever order the tool or prose writes them in."""

    def test_the_tool_order_ops_first_reads_all_three(self):
        got = probe.parse_mlx_lat_out("typical 12.5 usec\nops/s 91234.5\n78.4 Gbit/s")
        assert got == {"latency_us": 12.5, "gbps": 78.4, "ops_s": 91234}

    def test_the_prose_order_ops_last_reads_the_same(self):
        got = probe.parse_mlx_lat_out("91234.5 ops/s (typical 12.5 usec), goodput 78.4 Gbit/s")
        assert got == {"latency_us": 12.5, "gbps": 78.4, "ops_s": 91234}

    def test_the_figures_are_independent_and_default_to_none(self):
        assert probe.parse_mlx_lat_out("typical 3") == {"latency_us": 3.0, "gbps": None, "ops_s": None}
        assert probe.parse_mlx_lat_out("only 60 Gbit/s here") == {"latency_us": None, "gbps": 60.0, "ops_s": None}
        assert probe.parse_mlx_lat_out("") == {"latency_us": None, "gbps": None, "ops_s": None}
        assert probe.parse_mlx_lat_out("nothing useful") == {"latency_us": None, "gbps": None, "ops_s": None}
        assert probe.parse_mlx_lat_out(None) == {"latency_us": None, "gbps": None, "ops_s": None}

    def test_ops_is_an_integer_count_despite_a_fractional_print(self):
        assert probe.parse_mlx_lat_out("ops/s 91234.5")["ops_s"] == 91234


class TestRoceRouteFacts:
    """The merged live facts of a RoCE route: an inactive port proves nothing about the path."""

    def test_an_inactive_port_yields_no_facts_at_all(self):
        assert probe.roce_route_facts("STATE: PORT_DOWN\nactive_mtu: 4", "typical 1") == {}
        assert probe.roce_route_facts("", "") == {}

    def test_an_active_port_carries_roce_the_mtu_and_the_lat_figures(self):
        got = probe.roce_route_facts("STATE: PORT_ACTIVE\nactive_mtu: 2048",
                                     "typical 8.5 usec\nops/s 100\n60 Gbit/s")
        assert got == {"roce": True, "latency_us": 8.5, "gbps": 60.0, "ops_s": 100, "path_mtu": 2048}

    def test_an_active_port_with_an_unknown_mtu_keeps_the_lat_figures(self):
        got = probe.roce_route_facts("STATE: PORT_ACTIVE\nactive_mtu: 7", "typical 2\n50 Gbit/s")
        assert got == {"roce": True, "latency_us": 2.0, "gbps": 50.0, "ops_s": None, "path_mtu": None}
