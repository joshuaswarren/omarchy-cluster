"""The config of the two cables, validated as the parsers read it: the path MTU the two ends of a RoCE hop
agree on, the environment a rank is started with, and what the boltlink check says about a Thunderbolt pair.
No machine is involved; every sample is written by hand."""

import pytest

from omarchy_cluster import cli, link_discovery, melon_pair, roce_transport
from omarchy_cluster import tbxdma_transport as tbx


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


class TestSharedMtu:
    """The path MTU both ends of the 100GbE hop put on their queue pairs: the smaller of the two."""

    def test_the_smaller_announcement_wins_so_neither_end_crosses_over(self):
        assert roce_transport.shared_mtu_enum(4096, 2048) == 4
        assert roce_transport.shared_mtu_enum(2048, 4096) == 4  # the same from the other end
        assert roce_transport.shared_mtu_enum(4096, 4096) == 5
        assert roce_transport.shared_mtu_enum(1024, 4096) == 3

    def test_an_end_that_announces_nothing_counts_as_1024(self):
        for quiet in (None, "", 0, -5, "junk", object()):
            assert roce_transport._announced_mtu(quiet) == 1024
        assert roce_transport.shared_mtu_enum(4096, None) == 3
        assert roce_transport.shared_mtu_enum(None, None) == 3

    def test_the_answer_is_always_one_of_the_enum_values(self):
        for a, b in ((4096, 2048), (512, None), (999, 333), (4096, 1)):
            assert roce_transport.shared_mtu_enum(a, b) in set(roce_transport.MTU_ENUM.values())

    def test_a_non_enum_announcement_floors_to_the_largest_size_it_fits(self):
        # An end that announces a real-but-unlisted size must not be sent a
        # bigger packet: 700 floors to 512, not the old flat 1024 fallback.
        size_of = {v: k for k, v in roce_transport.MTU_ENUM.items()}
        assert size_of[roce_transport.shared_mtu_enum(700, 4096)] == 512
        assert size_of[roce_transport.shared_mtu_enum(4096, 700)] == 512  # symmetric
        assert size_of[roce_transport.shared_mtu_enum(300, 2048)] == 256
        # Nothing expressible fits a sub-256 announcement: the smallest enum wins.
        assert size_of[roce_transport.shared_mtu_enum(255, 512)] == 256
        # Two ends that both announce a non-enum size now agree on the
        # largest listed one, where the old lookup fell back to 1024.
        assert size_of[roce_transport.shared_mtu_enum(9000, 9000)] == 4096
        assert size_of[roce_transport.shared_mtu_enum(3000, 3000)] == 2048
        # Enum entries and the sizes above them are unchanged.
        assert size_of[roce_transport.shared_mtu_enum(1500, 4096)] == 1024
        assert size_of[roce_transport.shared_mtu_enum(9000, 2048)] == 2048


class TestRankEnvironment:
    """What each end needs to open its card, and how the two ranks are told about it."""

    def test_the_mac_end_is_told_both_addresses_and_its_library(self):
        pair_file = studio_spark()
        pair_file["mac"]["melondma_lib"] = "/opt/melondma/lib"
        pair_file["mac"]["shim"] = "/opt/shim.so"
        env = melon_pair.side_env(pair_file, "mac")
        assert env["MELONDMA_LOCAL_IP"] == "10.9.9.1"
        assert env["MELONDMA_LOCAL_MAC"] == "d2:cf:5a:07:11:23"
        assert env["MELONDMA_REMOTE_MAC"] == "b8:ce:f6:ff:3c:90"
        assert env["DYLD_LIBRARY_PATH"] == "/opt/melondma/lib"
        assert env["OMARCHY_ROCE_SHIM"] == "/opt/shim.so"

    def test_the_linux_end_gets_the_shim_and_no_melondma_variables(self):
        pair_file = studio_spark(linux={"node": "spark", "ssh": "spark", "lan_ip": "10.0.0.12",
                                        "roce_ip": "10.9.9.2", "roce_mac": "b8:ce:f6:ff:3c:90",
                                        "python": "/p", "src": "/p", "iface": "enp1s0np1", "shim": "/opt/shim.so"})
        env = melon_pair.side_env(pair_file, "linux")
        assert env == {"OMARCHY_ROCE_SHIM": "/opt/shim.so"}

    def test_serve_argv_ranks_the_ends_by_rank0_and_names_the_mtu(self):
        pair_file = studio_spark(path_mtu=2048)
        argv = melon_pair.serve_argv(pair_file, "m.gguf", "4,4", transport="roce")
        text = " ".join(argv)
        assert "--nodes studio,spark" in text  # rank0 "mac": the mac end is rank 0
        assert "OMARCHY_ROCE_MTU=2048" in text
        assert "OMARCHY_RANK_TRANSPORT=roce" in text
        assert "0:MELONDMA_LOCAL_IP=10.9.9.1" in text  # rank 0 carries the mac end of the card
        assert "1:OMARCHY_ROCE_LOCAL_IP=10.9.9.2" in text  # and rank 1 the linux end

    def test_rank0_linux_flips_the_rank_order(self):
        pair_file = studio_spark(rank0="linux")
        argv = melon_pair.serve_argv(pair_file, "m.gguf", "4,4")
        text = " ".join(argv)
        assert "--nodes spark,studio" in text
        assert "0:OMARCHY_ROCE_LOCAL_IP=10.9.9.2" in text  # the linux end is rank 0 now

    def test_extra_arguments_come_last_and_so_win(self):
        argv = melon_pair.serve_argv(studio_spark(), "m.gguf", "4,4", extra=("--ring-ip", "studio=10.0.0.11"))
        assert argv[-2:] == ["--ring-ip", "studio=10.0.0.11"]


class TestRankEnvOption:
    """--rank-env NAME=VALUE for every rank, RANK:NAME=VALUE for one rank over the shared value."""

    def test_shared_and_rank_scoped_values(self, capsys):
        args = type("A", (), {"rank_env": ["OMARCHY_RANK_TRANSPORT=roce", "1:EXPERTS=4", "0:EXPERTS=8"]})()
        assert cli._rank_env(args, 0)["EXPERTS"] == "8"
        assert cli._rank_env(args, 1)["EXPERTS"] == "4"
        assert cli._rank_env(args, 0)["OMARCHY_RANK_TRANSPORT"] == "roce"

    def test_a_malformed_entry_exits_with_the_option_named(self, capsys):
        args = type("A", (), {"rank_env": ["VALUE_WITHOUT_NAME"]})()
        with pytest.raises(SystemExit, match="--rank-env"):
            cli._rank_env(args, 0)


class TestBoltlinkCheck:
    """What the 3-Mac ring's check says about a Thunderbolt pair, per what the two ends report."""

    @staticmethod
    def check(cable, eligible, reason=None, warning=None):
        pair = {"a": "big", "b": "lap"}
        fa = fb = {"transports": {}}
        with pytest.MonkeyPatch.context() as m:
            answer = {"eligible": eligible}
            if reason:
                answer["reason"] = reason
            if warning:
                answer["warning"] = warning
            m.setattr(tb_xdma_module(), "pair_eligible", lambda a, b: answer)
            record = link_discovery._boltlink_check(pair, cable, fa, fb)
        return None if record is None else (record["status"], record["detail"])

    def test_a_cable_both_ends_see_and_a_usable_module_is_ok(self):
        cable = {"cabled": True, "a_sees_b": True, "b_sees_a": True, "a_device": "01", "b_device": "02"}
        state, message = self.check(cable, eligible=True)
        assert state == "ok" and "a Thunderbolt cable joins them" in message

    def test_a_cable_tb_xdma_cannot_use_warns_and_stays_on_tcp(self):
        cable = {"cabled": True, "a_sees_b": True, "b_sees_a": True, "a_device": "01", "b_device": "02"}
        state, message = self.check(cable, eligible=False, reason="no uapi device")
        assert state == "warn" and "stays on TCP" in message and "no uapi device" in message

    def test_a_one_sided_cable_warns_with_its_reason_even_when_eligible(self):
        cable = {"cabled": True, "a_sees_b": True, "b_sees_a": False, "a_device": "01", "b_device": "02",
                 "reason": "the other end does not see this one"}
        state, message = self.check(cable, eligible=True)
        assert state == "warn" and "the other end does not see this one" in message

    def test_each_end_linked_to_another_host_is_skipped(self):
        cable = {"cabled": False, "a_device": "01", "b_device": "02", "reason": "both sides are cabled elsewhere"}
        state, message = self.check(cable, eligible=True)
        assert state == "skip" and "to another host" in message

    def test_a_device_pair_without_a_placed_cable_warns_about_the_nonce_probe(self):
        state, message = self.check({"cabled": None, "a_device": "01", "b_device": "02", "reason": "sysfs has no pci slot for either end"}, eligible=True)
        assert state == "warn" and "nonce probe" in message

    def test_no_cable_and_no_devices_says_nothing(self):
        assert self.check({"cabled": None, "a_device": "", "b_device": "", "reason": "nothing seen"}, eligible=False) is None


def tb_xdma_module():
    from omarchy_cluster import tbxdma_transport
    return tbxdma_transport
