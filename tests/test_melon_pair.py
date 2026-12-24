"""omarchy_cluster.melon_pair without a Mac, a Spark or a cable: the commands go through the real parsers of serve, rank and
roce_bench, ssh is a function that answers from a table, and the RDMA device is FakeShim."""

import copy
import json
import shlex
import threading

import pytest

from omarchy_cluster import bootstrap, cli, melon_pair, rank, roce_bench, roce_distributed, roce_transport

PAIR = {
    "mac": {"node": "studio", "ssh": "me@studio", "lan_ip": "192.0.2.10", "roce_ip": "169.254.0.1", "roce_mac": "02:00:00:00:00:0A",
            "python": "/opt/roce/Python", "src": "/opt/cluster/src", "melondma_lib": "/opt/MelonDMA/build"},
    "linux": {"node": "spark", "ssh": "me@spark", "lan_ip": "192.0.2.20", "roce_ip": "169.254.0.2", "roce_mac": "02:00:00:00:00:0b",
              "iface": "enp1s0f0np0", "python": "/usr/bin/python3", "src": "/srv/cluster/src"},
}
# As printed on the Mac on 2026-12-23, with 0.606 in use and the version before it on its way out.
EXTENSIONS = """2 extension(s)
--- com.apple.system_extension.driver_extension
enabled	active	teamID	bundleID (version)	name	[state]
		TEAMID0000	com.melondma.rdma.dext (0.605/0.605)	MelonDMA	[terminated waiting to uninstall on reboot]
*	*	TEAMID0000	com.melondma.rdma.dext (0.606/0.606)	MelonDMA	[activated enabled]
"""
REGISTERED = json.dumps({"ok": True, "gid_index": 3, "registered_bytes": 67109184})


def pair(**changes):
    """PAIR, validated, with fields replaced: pair(path_mtu=4096, mac__python="/x")."""
    raw = copy.deepcopy(PAIR)
    for name, value in changes.items():
        side, _, field = name.partition("__")
        if field:
            raw[side][field] = value
        else:
            raw[name] = value
    return melon_pair.validate(raw)


def address(ip="169.254.0.2", mtu=9000, flags=("BROADCAST", "MULTICAST", "UP", "LOWER_UP"), mac="02:00:00:00:00:0b"):
    return json.dumps([{"ifname": "enp1s0f0np0", "flags": flags, "mtu": mtu, "address": mac,
                        "addr_info": [{"family": "inet", "local": ip, "prefixlen": 16}]}])


def neighbour(mac="02:00:00:00:00:0a", state="PERMANENT", ip="169.254.0.1"):
    return json.dumps([{"dst": ip, "lladdr": mac, "state": [state]}])


def machines(**answers):
    """An ssh function for a healthy pair. answers replaces one, as driver=, address=, neighbour=, mac= or linux= (the last two
    are what `here` prints): the output, (exit code, output, error output) or an exception."""
    said = dict({"driver": EXTENSIONS, "address": address(), "neighbour": neighbour(), "mac": REGISTERED, "linux": REGISTERED}, **answers)
    calls = []

    def ssh(target, command, stdin=None):
        calls.append((target, command))
        name = ("driver" if command.startswith("systemextensionsctl") else "address" if " addr " in command
                else "neighbour" if " neigh " in command else "mac" if target == "me@studio" else "linux")
        answer = said[name]
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, tuple) else (0, answer, "")
    ssh.calls = calls
    return ssh


def failed(ssh, which=None):
    rows = melon_pair.check(which or pair(), ssh)
    assert len(rows) == 5  # one failure does not hide the next
    return {"%s %s" % (r["side"], r["name"]): r["detail"] for r in rows if r["status"] == melon_pair.FAIL}


# -- the pair file --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("change, message", [
    ({"path_mtu": 3000}, "path_mtu must be one of"), ({"rank0": "studio"}, 'rank0 must be "mac" or "linux"'),
    ({"mac__lan_ip": "studio.local"}, "mac.lan_ip: 'studio.local' is no IPv4 address"),
    ({"linux__roce_mac": "02:00"}, "linux.roce_mac: '02:00' is no MAC address"),
    ({"mac__python": "~/Python"}, "mac.python: '~/Python' must be a full path"),
    ({"linux__melondma_lib": "/x"}, "linux.melondma_lib: unknown field"), ({"mac__ssh": "-oProxyCommand=x"}, "mac.ssh: expected text"),
    ({"mac__node": "spark"}, "node is 'spark' on both ends"), ({"linux__roce_ip": "169.254.0.1"}, "roce_ip is '169.254.0.1' on both ends"),
    # JSON values that are no text or whole number: 4096.0 equals 4096, and roce_bench cannot parse it
    ({"path_mtu": 4096.0}, "path_mtu must be one of"), ({"path_mtu": [1024]}, "path_mtu must be one of"),
    ({"rank0": ["mac"]}, 'rank0 must be "mac" or "linux"'), ({"rank0": {}}, 'rank0 must be "mac" or "linux"'),
    ({"mtu": 4096}, "the pair file wants"),  # not run at 1024 without a word
    ({"mac__node": ""}, "mac.node: expected text"), ({"linux__iface": 5}, "linux.iface: expected text"),
    # control traffic on the cable, which has no TCP interface while MelonDMA has the card
    ({"mac__lan_ip": "169.254.0.1"}, "mac.lan_ip: '169.254.0.1' is on the RoCE cable"),
    ({"linux__lan_ip": "169.254.0.1"}, "linux.lan_ip: '169.254.0.1' is on the RoCE cable"),
    # addresses that no single machine can have
    ({"mac__roce_ip": "0.0.0.0"}, "mac.roce_ip: '0.0.0.0' is not the address of one machine"),
    ({"linux__lan_ip": "127.0.0.1"}, "linux.lan_ip: '127.0.0.1' is not the address of one machine"),
    ({"linux__roce_ip": "224.0.0.1"}, "linux.roce_ip: '224.0.0.1' is not the address of one machine"),
    ({"mac__roce_ip": "255.255.255.255"}, "mac.roce_ip: '255.255.255.255' is not the address of one machine"),
    ({"mac__roce_mac": "00:00:00:00:00:00"}, "mac.roce_mac: '00:00:00:00:00:00' is not the address of one card"),
    ({"linux__roce_mac": "FF:FF:FF:FF:FF:FF"}, "linux.roce_mac: 'ff:ff:ff:ff:ff:ff' is not the address of one card"),
    ({"linux__roce_mac": "01:00:5e:00:00:01"}, "linux.roce_mac: '01:00:5e:00:00:01' is not the address of one card"),
])
def test_a_pair_file_that_is_wrong_names_the_field(change, message):
    with pytest.raises(ValueError) as e:
        pair(**change)
    assert message in str(e.value)


def test_a_missing_field_is_named(tmp_path, capsys):
    raw = copy.deepcopy(PAIR)
    del raw["linux"]["iface"]
    path = tmp_path / "pair.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(SystemExit) as e:
        melon_pair.main(["check", str(path)], ssh=None)
    assert e.value.code == 2 and "linux.iface: missing" in capsys.readouterr().err


# -- the commands ---------------------------------------------------------------------------------------------------------

def served(monkeypatch, argv):
    """What the real `omarchy-cluster serve` parser makes of the command."""
    got = []
    monkeypatch.setattr(cli, "cmd_serve", got.append)
    cli.main(argv[argv.index("serve"):])
    return got[0]


def test_serve_gives_each_rank_its_own_end_of_the_link(monkeypatch):
    args = served(monkeypatch, melon_pair.serve_argv(pair(path_mtu=4096), "org/model", "32,4"))
    assert (args.model, args.nodes, args.split) == ("org/model", "studio,spark", "32,4")
    assert args.ring_ip == ["studio=192.0.2.10", "spark=192.0.2.20"]  # the cable has no TCP interface under the driver
    assert (args.python_mac, args.python_linux) == ("/opt/roce/Python", "/usr/bin/python3")
    both = {"OMARCHY_RANK_TRANSPORT": "roce", "OMARCHY_ROCE_MTU": "4096"}
    assert cli._rank_env(args, 0) == dict(both, OMARCHY_ROCE_LOCAL_IP="169.254.0.1", MELONDMA_LOCAL_IP="169.254.0.1",
                                          MELONDMA_LOCAL_MAC="02:00:00:00:00:0a", MELONDMA_REMOTE_MAC="02:00:00:00:00:0b",
                                          DYLD_LIBRARY_PATH="/opt/MelonDMA/build", PYTHONPATH="/opt/cluster/src")
    assert cli._rank_env(args, 1) == dict(both, OMARCHY_ROCE_LOCAL_IP="169.254.0.2", PYTHONPATH="/srv/cluster/src")


def test_the_spark_can_be_rank_0(monkeypatch):
    args = served(monkeypatch, melon_pair.serve_argv(pair(rank0="linux"), "m", "4,32"))
    assert args.nodes == "spark,studio"
    assert "MELONDMA_LOCAL_IP" not in cli._rank_env(args, 0) and cli._rank_env(args, 1)["MELONDMA_LOCAL_IP"] == "169.254.0.1"
    assert [cli._rank_env(args, r)["PYTHONPATH"] for r in range(2)] == ["/srv/cluster/src", "/opt/cluster/src"]


def test_what_the_user_adds_wins(monkeypatch):
    extra = ["--rank-env", "OMARCHY_ROCE_MTU=2048", "--port", "9000"]
    args = served(monkeypatch, melon_pair.serve_argv(pair(), "m", "1,1", extra=extra))
    assert (cli._rank_env(args, 1)["OMARCHY_ROCE_MTU"], args.port) == ("2048", 9000)


def test_both_ends_of_the_bench_ask_for_the_same_path_mtu(monkeypatch):
    got = []
    monkeypatch.setattr(roce_bench, "run_ab", lambda role, **options: got.append((role, options)) or {})
    for side, command in melon_pair.bench_commands(pair(path_mtu=4096)):
        words = shlex.split(command)
        assert words[0] == "env" and "PYTHONPATH=%s" % PAIR[side]["src"] in words
        assert ("MELONDMA_REMOTE_MAC=02:00:00:00:00:0b" in words) == (side == "mac")
        roce_bench.main(words[words.index("omarchy_cluster.roce_bench") + 1:])
    assert [(role, o["host"], o["local_ip"], o["path_mtu"]) for role, o in got] == [
        ("server", "192.0.2.10", "169.254.0.1", 4096), ("client", "192.0.2.10", "169.254.0.2", 4096)]


def test_two_ranks_started_like_this_meet_over_roce(monkeypatch):
    """The whole way without the machines: serve's command, each rank's environment, rank's own parser, and two ranks that
    connect and exchange over a pretend device."""
    args = served(monkeypatch, melon_pair.serve_argv(pair(path_mtu=4096), "org/model", "32,4"))
    configs = []
    monkeypatch.setattr(rank, "serve_engine", lambda *a, dist_cfg=None, **k: configs.append(dist_cfg))
    monkeypatch.setattr(rank, "rank1_worker", lambda *a, dist_cfg=None, **k: configs.append(dist_cfg))
    monkeypatch.setattr(rank, "_raise_nofile", lambda: None)
    for number in (0, 1):
        with monkeypatch.context() as m:
            for name, value in cli._rank_env(args, number).items():
                m.setenv(name, value)
            rank.main(["--model", args.model, "--layers", args.split, "--rank", str(number), "--engine", "http://192.0.2.10:8031"])
    assert [(c["transport"], c["local_ip"], c["path_mtu"]) for c in configs] == [("roce", "169.254.0.1", 4096), ("roce", "169.254.0.2", 4096)]

    shims = [roce_transport.FakeShim(qp=101 + i, local_ip=c["local_ip"]) for i, c in enumerate(configs)]
    shims[0].peer, shims[1].peer = shims[1], shims[0]
    for shim in shims:
        shim.open()
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    groups, got = [None, None], [None, None]

    def run(number):
        c = configs[number]
        groups[number] = roce_distributed.connect_distributed_group(
            rank=number, host="127.0.0.1", port=port, transport=c["transport"], local_ip=c["local_ip"], path_mtu=c["path_mtu"],
            max_bytes=4096, connect_wait_s=10.0, shim_loader=lambda: shims[number])
        got[number] = bytes(groups[number].all_gather(b"rank%d" % number))
    threads = [threading.Thread(target=run, args=(number,), daemon=True) for number in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20.0)
    try:
        assert got == [b"rank0rank1", b"rank0rank1"]
        assert [[call[2] for call in shim.calls if call[0] == "connect"] for shim in shims] == [[roce_transport.MTU_ENUM[4096]]] * 2
    finally:
        for group in groups:
            if group is not None:
                group.close()


# -- the check ------------------------------------------------------------------------------------------------------------

def test_a_healthy_pair_passes_and_nothing_is_changed():
    ssh = machines()
    assert failed(ssh, pair(path_mtu=4096)) == {}
    assert not any(word in command for _, command in ssh.calls for word in ("sudo", "replace", " set ", " add "))


def test_a_driver_that_is_enabled_and_registers_nothing_fails():
    """2026-12-23, 21:33: `activated enabled`, and no memory for the bench."""
    reason = "the device opened, but gave no registered buffer: shim register failed: -1"
    found = failed(machines(mac=(1, json.dumps({"ok": False, "reason": reason}), "librdma_shim: reg_mr failed: kr=0xe00002d8")))
    assert found == {"mac register": reason}


@pytest.mark.parametrize("answers, name, message", [
    ({"driver": EXTENSIONS.replace("activated enabled", "activated waiting for user")}, "mac driver", "0.606 [activated waiting for user]"),
    ({"driver": "0 extension(s)\n"}, "mac driver", "not listed"),
    ({"address": address(ip="169.254.9.9")}, "linux address", "enp1s0f0np0 has no address 169.254.0.2"),
    ({"address": (1, "", 'Device "enp1s0f0np0" does not exist.')}, "linux address", "does not exist"),
    ({"address": address(flags=["NO-CARRIER", "BROADCAST", "MULTICAST", "UP"])}, "linux address", "enp1s0f0np0 has no link"),
    ({"address": address(flags=["BROADCAST", "MULTICAST"])}, "linux address", "enp1s0f0np0 has no link"),
    ({"address": address(mac="02:00:00:00:00:ff")}, "linux address", "reports MAC 02:00:00:00:00:ff"),
    ({"address": address(mac=None)}, "linux address", "reports MAC unknown"),
    ({"address": address().replace("enp1s0f0np0", "enp1s0f0np1")}, "linux address", "enp1s0f0np0 has no address"),
    ({"neighbour": "[]"}, "linux neighbour", "sudo ip neigh replace 169.254.0.1 lladdr 02:00:00:00:00:0a dev enp1s0f0np0 nud permanent"),
    ({"neighbour": neighbour(state="STALE")}, "linux neighbour", "answers no ARP"),
    ({"neighbour": neighbour(mac="02:00:00:00:00:ff")}, "linux neighbour", "answers no ARP"),
    ({"neighbour": neighbour(ip="169.254.0.9")}, "linux neighbour", "answers no ARP"),
    ({"linux": (1, "", "/usr/bin/python3: No module named omarchy_cluster.melon_pair")}, "linux register", "/srv/cluster/src on spark has no melon_pair"),
    ({"linux": (1, "", "ModuleNotFoundError: No module named 'numpy'")}, "linux register", "cannot be read: ModuleNotFoundError: No module named 'numpy'"),
    ({"mac": (142, "", "Alarm clock: 14")}, "mac register", "exited 142 with output that cannot be read: Alarm clock"),
    ({"mac": (1, REGISTERED, "remote command failed")}, "mac register", "exited 1 despite reporting success"),
    ({"linux": REGISTERED.replace("true", '"false"')}, "linux register", "output that cannot be read"),
    ({"linux": REGISTERED.replace("67109184", "4096")}, "linux register", "output that cannot be read"),
    ({"mac": bootstrap.BootstrapError("ssh to me@studio timed out")}, "mac register", "timed out"),
])
def test_each_fault_is_found_and_named(answers, name, message):
    found = failed(machines(**answers))
    assert list(found) == [name] and message in found[name]


def test_a_larger_path_mtu_needs_the_port_and_the_driver():
    small = machines(address=address(mtu=1500), driver=EXTENSIONS.replace("(0.606/0.606)", "(0.554/0.554)"))
    assert failed(small) == {}  # 1024 fits
    found = failed(small, pair(path_mtu=4096))
    assert "has MTU 1500; a path MTU of 4096 needs 4192 or more" in found["linux address"]
    assert "0.554: a path MTU of 4096 needs 0.606 or later" in found["mac driver"]


@pytest.mark.parametrize("path_mtu, least", [(1024, 1120), (4096, 4192)])
def test_the_port_mtu_the_check_asks_for_is_the_least_that_passes(path_mtu, least):
    assert failed(machines(address=address(mtu=least)), pair(path_mtu=path_mtu)) == {}
    assert list(failed(machines(address=address(mtu=least - 1)), pair(path_mtu=path_mtu))) == ["linux address"]


def opened(ip, kind=roce_transport.FakeShim):
    """A device as load_shim returns it."""
    shim = kind(local_ip=ip)
    shim.open()
    return shim


def test_here_opens_registers_and_closes():
    shim = opened("169.254.0.1")
    result = melon_pair.here("169.254.0.1", max_bytes=4096, shim_loader=lambda: shim)
    assert result["ok"] and result["registered_bytes"] > 4 * 4096 and shim.closed


def test_here_does_not_accept_an_ipv6_gid_with_the_right_ipv4_suffix():
    shim = opened("169.254.0.1")
    shim.gid_table = ["fe800000000000000000ffffa9fe0001"]
    result = melon_pair.here("169.254.0.1", 4096, max_bytes=4096, shim_loader=lambda: shim)
    assert not result["ok"] and "no RoCEv2 GID entry" in result["reason"]
    assert shim.closed


@pytest.mark.parametrize("delta", [-64, 64])
def test_here_rejects_a_registration_that_cannot_connect_to_a_rank(delta):
    class DifferentSize(roce_transport.FakeShim):
        def register(self, size):
            super().register(size + delta)

    shim = opened("169.254.0.1", DifferentSize)
    result = melon_pair.here("169.254.0.1", 4096, max_bytes=4096, shim_loader=lambda: shim)
    assert not result["ok"] and "the rank needs exactly" in result["reason"]
    assert shim.closed


def test_here_closes_the_device_on_an_address_that_is_none():
    shim = opened("169.254.0.1")
    assert not melon_pair.here("studio", max_bytes=4096, shim_loader=lambda: shim)["ok"] and shim.closed


def test_here_says_what_is_missing():
    assert "did not open" in melon_pair.here("169.254.0.1", shim_loader=lambda: None)["reason"]
    other = melon_pair.here("169.254.0.1", max_bytes=4096, shim_loader=lambda: opened("169.254.7.7"))
    assert other == {"ok": False, "reason": "the port has no GID for 169.254.0.1; the nearest is 169.254.7.7"}

    class Refuses(roce_transport.FakeShim):
        def register(self, size):
            raise roce_transport.RoceUnavailable("shim register failed: -1")
    shim = opened("169.254.0.1", Refuses)
    result = melon_pair.here("169.254.0.1", shim_loader=lambda: shim)
    assert not result["ok"] and "gave no registered buffer: shim register failed: -1" in result["reason"] and shim.closed


# -- the command line -----------------------------------------------------------------------------------------------------

@pytest.fixture
def pair_file(tmp_path):
    path = tmp_path / "pair.json"
    path.write_text(json.dumps(PAIR))
    return str(path)


def test_serve_starts_nothing_on_a_pair_that_is_not_ready(pair_file, capsys):
    started = []
    options = [pair_file, "--model", "m", "--split", "32,4"]
    assert melon_pair.main(["serve", *options], ssh=machines(neighbour="[]"), call=started.append) == 1
    out = capsys.readouterr()
    assert started == [] and "fail  spark neighbour" in out.out and "Nothing was started" in out.err
    assert melon_pair.main(["serve", *options, "--", "--port", "9000"], ssh=machines(), call=lambda argv: started.append(argv) or 0) == 0
    assert started == [melon_pair.serve_argv(pair(), "m", "32,4", extra=["--port", "9000"])]


def test_the_exit_code_of_check_says_whether_the_pair_is_ready(pair_file, capsys):
    assert melon_pair.main(["check", pair_file], ssh=machines()) == 0
    assert melon_pair.main(["check", pair_file], ssh=machines(neighbour="[]")) == 1
    assert "The pair is not ready." in capsys.readouterr().err


@pytest.mark.parametrize("result, code, status", [
    (json.loads(REGISTERED), 0, melon_pair.OK), ({"ok": False, "reason": "no device"}, 1, melon_pair.FAIL)])
def test_here_as_check_starts_it_over_ssh_prints_what_check_reads(monkeypatch, capsys, result, code, status):
    """From the words of the remote command, by way of sys.argv, to the row in the report. The device is not opened."""
    asked, alarms = [], []
    monkeypatch.setattr(melon_pair, "here", lambda *a: asked.append(a) or result)
    monkeypatch.setattr(melon_pair.signal, "alarm", alarms.append)
    which = pair(path_mtu=4096)
    command, read = next((c, r) for side, name, c, r in melon_pair._probes(which) if (side, name) == ("mac", "register"))
    words = shlex.split(command)
    monkeypatch.setattr("sys.argv", words[words.index("omarchy_cluster.melon_pair"):])
    assert melon_pair.main() == code
    assert asked == [("169.254.0.1", 4096)] and alarms == [melon_pair.REGISTER_TIMEOUT_S, 0]
    assert read(which, capsys.readouterr().out)[0] == status


def test_plan_runs_nothing_and_prints_all(pair_file, capsys):
    assert melon_pair.main(["plan", pair_file, "--model", "m", "--split", "32,4"], ssh=None, call=None) == 0
    out = capsys.readouterr().out
    assert "me@studio$ systemextensionsctl list" in out and "--role client" in out and "omarchy_cluster.cli serve m" in out


@pytest.mark.parametrize("fragment", [
    "is not activated and enabled:",
    "a path MTU of 4096 needs 0.606 or later",
    "has no address ",
    "has no link: the port is down, or the cable is out",
    "reports MAC ",
    "has MTU 1500; a path MTU of 4096 needs 4192 or more",
    "the Mac answers no ARP: run `sudo ip neigh replace",
])
def test_every_check_refusal_is_in_the_troubleshooting_doc(fragment):
    """docs/troubleshooting.md carries a row for every refusal `melon_pair check`
    can print, in the validator's own words. A message that changes wording
    without the doc breaks this test, so the operator page cannot drift from
    what the checks actually say."""
    from pathlib import Path as _Path
    doc = (_Path(__file__).resolve().parents[1] / "docs" / "troubleshooting.md").read_text(encoding="utf-8")
    assert fragment in doc, fragment
