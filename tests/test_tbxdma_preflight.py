"""tbxdma_preflight: what one node and one pair are asked before a hardware
run, which cable goes to which peer, and the pre-registered run with its
receipt. The Thunderbolt sysfs tree used here has the layout read from an M2
Max under linux-aurora (a host router, a retimer, an eGPU), with made-up ids."""
import hashlib
import json
import os
import platform
import socket
import threading
import time

import pytest

from omarchy_cluster import tbxdma_bench as bench
from omarchy_cluster import tbxdma_preflight as pf
from omarchy_cluster import tbxdma_sim
from omarchy_cluster import tbxdma_transport as tbx

HERE, THERE, OTHER = ("aaaaaaaa-0000-4000-8000-000000000001", "bbbbbbbb-0000-4000-8000-000000000002",
                      "cccccccc-0000-4000-8000-000000000003")


def tb_sysfs(tmp_path, peers=(), domain=True):
    """A Thunderbolt bus as sysfs shows it; ``peers`` are (name, unique_id) of hosts cabled to this one."""
    root = tmp_path / "tb"

    def node(name, devtype, **attrs):
        d = root / name
        d.mkdir(parents=True)
        (d / "uevent").write_text("DEVTYPE=%s\n" % devtype)
        for k, v in attrs.items():
            (d / k).write_text(v + "\n")
        return d

    root.mkdir(parents=True)
    if domain:
        node("domain0", "thunderbolt_domain", security="user")
        node("0-0", "thunderbolt_device", unique_id=HERE, vendor_name="Apple Inc.", device_name="iOS")
        node("0-0:1.1", "thunderbolt_retimer")
        node("0-1", "thunderbolt_device", unique_id=OTHER, vendor_name="TREBLEET", device_name="TBT5 eGPU",
             rx_speed="20.0 Gb/s", tx_speed="20.0 Gb/s", rx_lanes="2", tx_lanes="2")
    for name, uid in peers:
        d = node(name, "thunderbolt_xdomain", unique_id=uid, vendor_name="Linux", device_name="peer",
                 rx_speed="20.0 Gb/s", tx_speed="20.0 Gb/s", rx_lanes="2", tx_lanes="2")
        (d / (name + ".1")).mkdir()  # the service the tb_xdma device hangs off
    return str(root)


def xdma_class(tmp_path, sys_tb, links):
    """/sys/class/tb_xdma with one entry per (device name, peer's bus name)."""
    cls = tmp_path / "class"
    cls.mkdir()
    for dev, peer in links:
        (cls / dev).mkdir()
        os.symlink(os.path.join(sys_tb, peer, peer + ".1"), str(cls / dev / "device"))
    return str(cls)


def found(devices=("/dev/tb_xdma0",), reason="module loaded, 1 link(s)", **params):
    p = {"hopid": 10, "e2e": False, "rx_cached": True}
    p.update(params)
    return {"available": bool(devices), "reason": reason, "devices": list(devices), "params": p}


def status(checks):
    return {c["check"]: c["status"] for c in checks}


def detail(checks, name):
    return next(c["detail"] for c in checks if c["check"] == name)


# ---- which cable goes where ----

def test_the_bus_is_read_as_sysfs_lays_it_out(tmp_path):
    bus = tbx.thunderbolt(tb_sysfs(tmp_path))
    assert bus["domains"] == ["domain0"] and bus["local_uuids"] == [HERE] and bus["peers"] == []
    assert [d["device_name"] for d in bus["devices"]] == ["TBT5 eGPU"]  # an eGPU is not a host
    bus = tbx.thunderbolt(tb_sysfs(tmp_path / "b", peers=[("0-3", THERE)]))
    assert [(p["name"], p["unique_id"], p["rx_speed"], p["rx_lanes"]) for p in bus["peers"]] == [
        ("0-3", THERE, "20.0 Gb/s", "2")]
    assert tbx.thunderbolt(str(tmp_path / "absent")) == {"domains": [], "local_uuids": [], "peers": [], "devices": []}


def test_each_device_is_matched_to_the_host_its_cable_ends_at(tmp_path):
    sys_tb = tb_sysfs(tmp_path, peers=[("0-2", OTHER), ("0-3", THERE)])
    cls = xdma_class(tmp_path, sys_tb, [("tb_xdma0", "0-2"), ("tb_xdma1", "0-3")])
    peers = tbx.device_peers(cls, "/dev")
    assert peers == {"/dev/tb_xdma0": OTHER, "/dev/tb_xdma1": THERE}
    both = found(["/dev/tb_xdma0", "/dev/tb_xdma1"])
    assert tbx.choose_device([THERE], found=both, peers=peers) == (
        "/dev/tb_xdma1", "sysfs says this cable ends at the peer")
    # ids are a hint, never a verdict: with no match the first usable device is tried and the probe decides
    path, why = tbx.choose_device(["dddddddd-0000-4000-8000-000000000004"], found=both, peers=peers)
    assert path == "/dev/tb_xdma0" and why.startswith("first usable device")
    assert tbx.choose_device([], found=both, peers={})[0] == "/dev/tb_xdma0"
    assert tbx.choose_device([THERE], "/dev/tb_xdma9", found=both, peers=peers) == ("/dev/tb_xdma9", "named by hand")
    none = {"available": False, "reason": "tb_xdma module not loaded", "devices": []}
    assert tbx.choose_device([THERE], found=none, peers={}) == (None, "tb_xdma module not loaded")
    assert tbx.device_peers(str(tmp_path / "absent")) == {}


def test_the_two_ends_introduce_themselves_and_a_bad_introduction_ends_the_link():
    a, b = socket.socketpair()
    got = []
    t = threading.Thread(target=lambda: got.append(tbx.introduce(b, 2, uuids=[THERE])), daemon=True)
    t.start()
    assert tbx.introduce(a, 2, uuids=[HERE]) == {"uuids": [THERE]}
    t.join(5)
    assert got == [{"uuids": [HERE]}]
    for raw in (b"\xff\xff\xff\x7f", b"\x02\x00\x00\x00[]", b"\x03\x00\x00\x00{{{"):
        a, b = socket.socketpair()
        b.sendall(raw)
        with pytest.raises(tbx.LinkError, match="introduction"):
            tbx.introduce(a, 2, uuids=[])


def test_connect_link_picks_the_cable_that_ends_at_the_peer(monkeypatch):
    da, db = tbxdma_sim.sim_cable()
    wrong, _ = tbxdma_sim.sim_cable()
    devices = {"/dev/tb_xdma0": wrong, "/dev/tb_xdma1": da, "/dev/tb_xdma7": db}
    opened = []
    monkeypatch.setattr(tbx, "thunderbolt", lambda *a: {"local_uuids": [HERE, THERE]})
    monkeypatch.setattr(tbx, "device_peers", lambda *a: {"/dev/tb_xdma0": OTHER, "/dev/tb_xdma1": THERE})
    monkeypatch.setattr(tbx, "detect", lambda: found(["/dev/tb_xdma0", "/dev/tb_xdma1"]))
    monkeypatch.setattr(tbx, "open_device", lambda path: (opened.append(path), (devices[path], None))[1])
    sa, sb = socket.socketpair()
    out = []
    kw = dict(io_timeout_s=0.3, sync_timeout_s=1.0)
    t = threading.Thread(target=lambda: out.append(tbx.connect_link(sb, "k", False, "/dev/tb_xdma7", **kw)),
                         daemon=True)
    t.start()
    link, note = tbx.connect_link(sa, "k", True, **kw)
    t.join(5)
    assert note == "/dev/tb_xdma1: sysfs says this cable ends at the peer" and link.tb_ok
    assert sorted(opened) == ["/dev/tb_xdma1", "/dev/tb_xdma7"] and out[0][0].tb_ok
    assert out[0][1] == "/dev/tb_xdma7: named by hand"
    sa, sb = socket.socketpair()
    t = threading.Thread(target=lambda: out.append(tbx.connect_link(sb, "k", False, use_cable=False)), daemon=True)
    t.start()
    link, note = tbx.connect_link(sa, "k", True, use_cable=False)
    t.join(5)
    assert link.path() == "tcp" and note == "the cable was left out on request"
    sa, sb = socket.socketpair()
    t = threading.Thread(target=lambda: out.append(pytest.raises(tbx.LinkError, tbx.connect_link, sb, "other", False)),
                         daemon=True)
    t.start()
    with pytest.raises(tbx.LinkError, match="token"):
        tbx.connect_link(sa, "k", True)
    t.join(5)
    assert sa.fileno() == -1  # a link that did not come up leaves no socket behind
    # nor a device: any failure after the device was opened gives it back, whatever kind of failure it is
    sa, sb = socket.socketpair()
    spare, _ = tbxdma_sim.sim_cable()
    devices["/dev/tb_xdma1"] = spare
    t = threading.Thread(target=lambda: out.append(pytest.raises(tbx.LinkError, tbx.connect_link, sb, "k", False,
                                                                 use_cable=False)), daemon=True)
    t.start()
    with pytest.raises(ValueError, match="chunk_bytes"):
        tbx.connect_link(sa, "k", True, chunk_bytes=1000)
    t.join(5)
    assert spare.closed and sa.fileno() == -1


def test_the_cable_that_came_back_is_found_under_any_number_and_another_pairs_cable_is_never_taken():
    first, new = "/dev/tb_xdma0", "/dev/tb_xdma3"
    two, both = found([first, new]), {first: OTHER, new: THERE}
    # the kernel gave the peer's cable another number: sysfs still says where it ends
    assert tbx.device_again([THERE], found=two, peers=both) == new
    # the peer gave no ids, or other ones: the host the link's first device ended at is still the one to look for
    assert tbx.device_again([], THERE, found=two, peers=both) == new
    assert tbx.device_again([HERE], THERE, found=two, peers={new: THERE}) == new
    # the cable is still out and the only device here is another pair's: nothing to open, where the first
    # choice would have tried it
    only = found(["/dev/tb_xdma0"])
    assert tbx.device_again([THERE], found=only, peers={"/dev/tb_xdma0": OTHER}) is None
    assert tbx.choose_device([THERE], found=only, peers={"/dev/tb_xdma0": OTHER})[0] == "/dev/tb_xdma0"
    # a device whose end sysfs does not say cannot be ruled out, and the probe decides; one that sysfs places
    # at the peer is taken before it
    assert tbx.device_again([THERE], found=two, peers={first: OTHER, new: None}) == new
    assert tbx.device_again([THERE], found=two, peers={first: None, new: THERE}) == new
    assert tbx.device_again([THERE], found=two, peers={}) == first
    # with nothing known of where the peer is, no device can be ruled out either
    assert tbx.device_again([], found=two, peers=both) == first
    # a path named by hand is the one tried, whatever is there; and no module, no device
    assert tbx.device_again([THERE], None, "/dev/tb_xdma9", found=only, peers={}) == "/dev/tb_xdma9"
    none = {"available": False, "reason": "module loaded, no Thunderbolt peer running it", "devices": []}
    assert tbx.device_again([THERE], THERE, found=none, peers={}) is None


def test_connect_link_takes_its_cable_back_under_another_number_and_leaves_another_pairs_alone(monkeypatch):
    da, db = tbxdma_sim.sim_cable()
    theirs, _ = tbxdma_sim.sim_cable()  # this node's cable to a third host
    devices = {"/dev/tb_xdma0": theirs, "/dev/tb_xdma1": da, "/dev/tb_xdma7": db}
    ends = {"/dev/tb_xdma0": OTHER, "/dev/tb_xdma1": THERE}
    opened = []
    monkeypatch.setattr(tbx, "thunderbolt", lambda *a: {"local_uuids": [HERE, THERE]})
    monkeypatch.setattr(tbx, "device_peers", lambda *a: dict(ends))
    monkeypatch.setattr(tbx, "detect", lambda: found(sorted(ends)))
    monkeypatch.setattr(tbx, "open_device", lambda path: (opened.append(path), (devices.get(path), None))[1])
    sa, sb = socket.socketpair()
    out = []
    kw = dict(io_timeout_s=2.0, sync_timeout_s=5.0, cooloff_s=0)
    t = threading.Thread(target=lambda: out.append(tbx.connect_link(sb, "k", False, "/dev/tb_xdma7", **kw)),
                         daemon=True)
    t.start()
    a, _note = tbx.connect_link(sa, "k", True, **kw)
    t.join(60)
    b = out[0][0]
    assert a.tb_ok and b.tb_ok and opened.count("/dev/tb_xdma0") == 0

    def carry(body):
        got = []
        rx = threading.Thread(target=lambda: got.append(b.recv(60)), daemon=True)
        rx.start()
        path = a.send(body)
        rx.join(120)
        assert got == [body]
        return path

    body = os.urandom(70000)
    assert carry(body) == "tb_xdma"
    da.unplug()  # the cable to the peer is pulled: its devices are gone, the third host's is still there
    del devices["/dev/tb_xdma1"], devices["/dev/tb_xdma7"], ends["/dev/tb_xdma1"]
    assert [carry(body) for _ in range(4)] == ["tcp"] * 4
    # each send looked for the device (no cool-off here) and none took the third host's cable or asked the peer
    assert opened.count("/dev/tb_xdma0") == 0 and a.stats["resyncs"] == 0 and not theirs.closed
    na, nb = tbxdma_sim.sim_cable()  # back in, and the kernel numbers it afresh on this end
    devices.update({"/dev/tb_xdma2": na, "/dev/tb_xdma7": nb})
    ends["/dev/tb_xdma2"] = THERE
    assert carry(body) == "tb_xdma"
    assert a.device is na and b.device is nb and da.closed and db.closed
    assert opened[-2:] == ["/dev/tb_xdma2", "/dev/tb_xdma7"] and opened.count("/dev/tb_xdma0") == 0
    assert (a.stats["reopens"], b.stats["reopens"], a.stats["resyncs"]) == (1, 1, 1)
    for link in (a, b):
        link.close()


# ---- one node ----

def test_a_node_with_cable_module_device_and_token_is_ready(tmp_path):
    bus = tbx.thunderbolt(tb_sysfs(tmp_path, peers=[("0-3", THERE)]))
    checks = pf.local_checks(found=found(), bus=bus, peers={"/dev/tb_xdma0": THERE}, token_present=True,
                             load=0.2, system="Linux")
    assert status(checks) == {"os": "ok", "thunderbolt-domain": "ok", "thunderbolt-peer": "ok", "module": "ok",
                              "device": "ok", "token": "ok", "busy": "skip", "load": "ok"}
    assert pf.ready(checks)
    assert detail(checks, "thunderbolt-peer") == ("0-3: peer (Linux) 20.0 Gb/s x 2 lanes; also on the bus: "
                                                  "TBT5 eGPU")
    assert detail(checks, "device") == "/dev/tb_xdma0, cable ends at " + THERE
    assert detail(checks, "module") == "hopid=10 e2e=False rx_cached=True"


def test_a_macos_node_is_told_it_stays_on_tcp():
    checks = pf.local_checks(system="Darwin", token_present=True, load=0.1)
    assert status(checks)["os"] == "fail" and not pf.ready(checks)
    assert "Linux kernel module: this node runs Darwin and stays on TCP" in detail(checks, "os")
    assert [status(checks)[k] for k in ("thunderbolt-domain", "thunderbolt-peer", "module", "device")] == ["skip"] * 4


def test_each_thing_that_stops_a_run_is_named(tmp_path):
    unloaded = {"available": False, "reason": "tb_xdma module not loaded", "devices": []}
    # the M2 Max as it was read: a domain and an eGPU, no other host, no module
    bus = tbx.thunderbolt(tb_sysfs(tmp_path))
    checks = pf.local_checks(found=unloaded, bus=bus, peers={}, token_present=False, load=1.4, system="Linux")
    assert status(checks) == {"os": "ok", "thunderbolt-domain": "ok", "thunderbolt-peer": "fail", "module": "fail",
                              "device": "skip", "token": "fail", "busy": "skip", "load": "warn"}
    assert detail(checks, "thunderbolt-peer").endswith("boot the other end into Linux; also on the bus: TBT5 eGPU")
    assert "busy-polls one CPU" in detail(checks, "load")
    nobus = tbx.thunderbolt(tb_sysfs(tmp_path / "n", domain=False))
    checks = pf.local_checks(found=unloaded, bus=nobus, peers={}, token_present=True, load=0.0, system="Linux")
    assert status(checks)["thunderbolt-domain"] == "fail" and "no Thunderbolt domain" in detail(
        checks, "thunderbolt-domain")
    bus = tbx.thunderbolt(tb_sysfs(tmp_path / "p", peers=[("0-3", THERE)]))
    locked = found([], "no read/write access to /dev/tb_xdma0", rx_cached=False)
    checks = pf.local_checks(found=locked, bus=bus, peers={}, token_present=True, load=0.0, system="Linux")
    assert (status(checks)["module"], status(checks)["device"]) == ("warn", "fail")
    assert "uncached memory" in detail(checks, "module") and "no read/write access" in detail(checks, "device")
    one_lane = dict(bus, peers=[dict(bus["peers"][0], rx_lanes="1", tx_lanes="1")])
    checks = pf.local_checks(found=found(), bus=one_lane, peers={}, token_present=True, load=0.0, system="Linux")
    assert status(checks)["thunderbolt-peer"] == "warn" and "check the cable" in detail(checks, "thunderbolt-peer")


def test_a_busy_file_keeps_a_machine_out_of_a_run(tmp_path):
    lock = tmp_path / "gpu.lock"
    free = pf.local_checks([str(lock)], system="Darwin", token_present=True, load=0.0)
    assert status(free)["busy"] == "ok"
    lock.write_text("held")
    held = pf.local_checks([str(lock)], system="Darwin", token_present=True, load=0.0)
    assert status(held)["busy"] == "fail" and "another job owns this machine" in detail(held, "busy")


def test_a_machines_lock_is_taken_for_the_run_or_the_machine_is_left_alone(monkeypatch, tmp_path):
    import fcntl
    monkeypatch.setattr(pf, "_HELD", {})
    ours, theirs = str(tmp_path / "gpu.lock"), str(tmp_path / "other.lock")
    someone = open(theirs, "w")
    fcntl.flock(someone, fcntl.LOCK_EX)  # another job holds its lock the way `flock` does
    locks = pf.take_locks([ours, theirs, str(tmp_path / "absent" / "x.lock")])
    assert locks == {ours: "taken", theirs: "held by another job",
                     str(tmp_path / "absent" / "x.lock"): "cannot open: ENOENT"}
    probe = open(ours)
    with pytest.raises(OSError):  # and it is really held: nobody else gets it while this process lives
        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert pf.take_locks([ours]) == {ours: "taken"}
    checks = pf.local_checks(locks=locks, system="Darwin", token_present=True, load=0.0)
    assert status(checks)["busy"] == "fail" and "other.lock (held by another job)" in detail(checks, "busy")
    checks = pf.local_checks(locks={ours: "taken"}, system="Darwin", token_present=True, load=0.0)
    assert status(checks)["busy"] == "ok" and detail(checks, "busy") == "holding %s for this run" % ours
    fcntl.flock(someone, fcntl.LOCK_UN)
    assert pf.take_locks([theirs]) == {theirs: "taken"}
    for f in (someone, probe):
        f.close()


# ---- the pair ----

GOOD_LOCAL = [{"check": "os", "status": "ok", "detail": "Linux"},
              {"check": "module", "status": "ok", "detail": "hopid=10 e2e=False rx_cached=True",
               "params": {"hopid": 10, "e2e": False, "rx_cached": True}}]


class Pair:
    """A client Link whose peer serves bench commands in a thread, with both ends' node facts stubbed."""

    def __init__(self, monkeypatch, dev_a=None, dev_b=None, peer_local=None, sysfs_pairs=True, **kw):
        monkeypatch.setattr(pf, "local_checks",
                            lambda busy=(), locks=None: GOOD_LOCAL if peer_local is None else peer_local)
        monkeypatch.setattr(tbx, "thunderbolt", lambda *a: {"local_uuids": [HERE, THERE], "domains": ["domain0"],
                                                           "peers": [], "devices": []})
        monkeypatch.setattr(tbx, "device_peers", lambda *a: (
            {"/dev/tb_xdma0": THERE, "/dev/tb_xdma1": HERE} if sysfs_pairs else {"/dev/tb_xdma0": OTHER,
                                                                               "/dev/tb_xdma1": OTHER}))
        for dev, path in ((dev_a, "/dev/tb_xdma0"), (dev_b, "/dev/tb_xdma1")):
            if dev is not None:
                dev.path = path
        sa, sb = socket.socketpair()
        kw.setdefault("io_timeout_s", 0.3)
        kw.setdefault("sync_timeout_s", 1.0)
        kw.setdefault("min_cable_bytes", 0)
        self.link = tbx.Link(sa, dev_a, initiator=True, **kw)
        self.peer = tbx.Link(sb, dev_b, initiator=False, **kw)
        self.err = None
        self.t = threading.Thread(target=self._serve, daemon=True)
        self.t.start()
        self.link.handshake()

    def _serve(self):
        try:
            self.peer.handshake()
            bench.serve_link(self.peer, io_timeout_s=0.3)
        except BaseException as e:  # noqa: BLE001 - handed to the test thread
            self.err = e

    def done(self):
        bench._say(self.link, op="bye")
        self.link.close()
        self.t.join(10)
        assert not self.t.is_alive(), "the serving thread hung"
        return self.err


def test_a_good_pair_passes_every_check_including_the_recovery_drill(monkeypatch):
    da, db = tbxdma_sim.sim_cable()
    p = Pair(monkeypatch, da, db)
    out = pf.pair_checks(p.link, GOOD_LOCAL)
    got = status(out["checks"])
    assert got.pop("code") in ("ok", "warn", "skip")  # ok from a clean checkout, warn from one being worked on
    assert got == {"peer": "ok", "parameters": "ok", "cable-ends": "ok", "cable": "ok", "link-speed": "ok",
                   "control-channel": "skip", "ping": "ok", "echo": "ok", "recovery-drill": "ok", "counters": "ok"}
    assert pf.ready(out["checks"]) and p.link.tb_ok and p.link.stats["resyncs"] == 1
    assert detail(out["checks"], "echo") == "4 round trips of 4097 and 262144 bytes crossed the cable intact"
    assert "failed on purpose and carried a message again" in detail(out["checks"], "recovery-drill")
    assert out["link"]["device_peer"] == THERE and out["peer_link"]["device_peer"] == HERE
    assert out["peer_local"] == GOOD_LOCAL and da.overrun_errors == db.overrun_errors == 0
    quick = pf.pair_checks(p.link, GOOD_LOCAL, drill=False)
    assert status(quick["checks"])["recovery-drill"] == "skip" and p.link.stats["resyncs"] == 1
    assert p.done() is None


def test_a_pair_without_a_working_cable_is_not_ready_and_says_why(monkeypatch):
    p = Pair(monkeypatch)
    out = pf.pair_checks(p.link, GOOD_LOCAL)
    got = status(out["checks"])
    assert got["cable"] == "fail" and (got["echo"], got["recovery-drill"], got["counters"]) == ("skip",) * 3
    assert detail(out["checks"], "cable") == "the cable is not in use: no local tb_xdma device"
    assert got["cable-ends"] == "skip" and got["link-speed"] == "skip" and not pf.ready(out["checks"])
    assert p.done() is None


def test_what_the_peer_reports_and_parameters_that_differ_fail_the_pair(monkeypatch):
    theirs = [{"check": "os", "status": "ok", "detail": "Linux"},
              {"check": "busy", "status": "fail", "detail": "/tmp/gpu.lock exists: another job owns this machine"},
              {"check": "module", "status": "ok", "detail": "", "params": {"hopid": 11, "e2e": False}}]
    da, db = tbxdma_sim.sim_cable()
    p = Pair(monkeypatch, da, db, peer_local=theirs, sysfs_pairs=False)
    out = pf.pair_checks(p.link, GOOD_LOCAL, drill=False)
    got = status(out["checks"])
    assert (got["peer"], got["parameters"], got["cable-ends"]) == ("fail", "fail", "warn")
    assert detail(out["checks"], "peer") == "busy: /tmp/gpu.lock exists: another job owns this machine"
    assert detail(out["checks"], "parameters").startswith("hopid must be the same on both ends")
    assert "the nonce probe is what counts" in detail(out["checks"], "cable-ends")
    assert got["cable"] == "ok" and not pf.ready(out["checks"])  # the cable works and the pair is still not ready
    assert p.done() is None


def test_a_peer_on_other_code_is_reported_not_crashed_on(monkeypatch):
    p = Pair(monkeypatch, peer_local=["nonsense", {"check": "os", "status": 3, "detail": None}, {"check": "x"}])
    out = pf.pair_checks(p.link, GOOD_LOCAL, drill=False)
    assert status(out["checks"])["peer"] == "fail" and detail(out["checks"], "peer") == "the peer sent no checks"
    assert out["peer_local"] == [] and not pf.ready(out["checks"])
    assert p.done() is None


def test_a_cable_that_damages_data_fails_the_echo_and_one_that_cannot_resync_fails_the_drill(monkeypatch):
    da, db = tbxdma_sim.sim_cable()
    p = Pair(monkeypatch, da, db)
    da.corrupt = 1
    out = pf.pair_checks(p.link, GOOD_LOCAL)
    got = status(out["checks"])
    assert got["echo"] == "fail" and "were not intact or left the cable" in detail(out["checks"], "echo")
    assert got["recovery-drill"] == "ok" and p.link.tb_ok  # the drill's resync brought the cable back
    da.fail_sync = True
    out = pf.pair_checks(p.link, GOOD_LOCAL)
    got = status(out["checks"])
    assert (got["echo"], got["recovery-drill"]) == ("ok", "fail")
    assert "did not come back after a deliberate failure" in detail(out["checks"], "recovery-drill")
    assert p.done() is None


def test_the_two_ends_are_told_when_they_do_not_run_the_same_code(monkeypatch):
    versions = iter([{"commit": "a" * 40, "clean": True}, {"commit": "b" * 40, "clean": True},
                     {"commit": "c" * 40, "clean": True}, {"commit": "c" * 40, "clean": False},
                     {"commit": None, "clean": None}, {"commit": "c" * 40, "clean": True}])
    monkeypatch.setattr(pf, "code_version", lambda: next(versions))
    p = Pair(monkeypatch)
    for want, words in (("warn", "the ends run different commits (bbbbbbbbbbbb here, aaaaaaaaaaaa at the peer)"),
                        ("warn", "both ends run cccccccccccc; a checkout has uncommitted changes"),
                        ("skip", "one end does not run from a git checkout: commits not compared")):
        out = pf.pair_checks(p.link, GOOD_LOCAL, drill=False)
        assert (status(out["checks"])["code"], detail(out["checks"], "code")) == (want, words)
    assert p.done() is None


def test_the_control_channel_is_described_and_wifi_or_uneven_mtu_is_flagged(monkeypatch):
    srv = socket.create_server(("127.0.0.1", 0))
    c = socket.create_connection(srv.getsockname())
    s, _ = srv.accept()
    srv.close()
    facts = pf.socket_facts(c)
    assert facts["tcp"] and facts["mss"] > 0 and facts.get("iface") in (None, "lo")
    if facts.get("iface"):
        assert facts["mtu"] > 0 and facts["wireless"] is False
    assert pf.socket_facts(socket.socketpair()[0]) == {"tcp": False}
    c.close()
    s.close()
    wifi = {"tcp": True, "iface": "wlan0", "mtu": 1500, "mss": 1448, "wireless": True, "driver": "brcmfmac"}
    wired = {"tcp": True, "iface": "enu1", "mtu": 9000, "mss": 1448, "wireless": False, "driver": "r8152"}
    sides = iter([wifi, wired])
    monkeypatch.setattr(pf, "socket_facts", lambda sock: next(sides))
    p = Pair(monkeypatch)
    out = pf.pair_checks(p.link, GOOD_LOCAL)
    text = detail(out["checks"], "control-channel")
    assert status(out["checks"])["control-channel"] == "warn"
    assert "on Wi-Fi" in text and "differ in MTU" in text and "wlan0 mtu 1500 mss 1448" in text
    assert p.done() is None


# ---- the pre-registered run ----

SMALL = {"question": bench.PREREGISTERED["question"], "floor_bytes": 1 << 16,
         "config": {"sizes": [64, 4096, 65536], "legs": list(bench.LEGS), "iters": 6, "rounds": 2, "warmup": 0,
                    "gaps_us": [0], "budget_bytes": 1 << 20}}


def test_the_run_writes_a_receipt_with_its_verdict_and_refuses_to_write_one_twice(monkeypatch, tmp_path):
    monkeypatch.setattr(bench, "PREREGISTERED", SMALL)
    da, db = tbxdma_sim.sim_cable()
    p = Pair(monkeypatch, da, db)
    receipt = tmp_path / "receipt"
    said = []
    assert pf.hardware_run(p.link, str(receipt), label="unit", progress=said.append) == 0
    assert sorted(os.listdir(receipt)) == ["SHA256SUMS", "bench.json", "capture.json", "preflight.json",
                                          "verdict.json"]
    verdict = json.loads((receipt / "verdict.json").read_text())
    assert verdict["passed"] and verdict["measured"] and all(c["met"] for c in verdict["criteria"])
    assert verdict["preregistered"] == SMALL and len(verdict["criteria"]) == 7
    assert json.loads((receipt / "preflight.json").read_text())["ready"] is True
    assert json.loads((receipt / "bench.json").read_text())["label"] == "unit"
    capture = json.loads((receipt / "capture.json").read_text())
    assert set(capture) == {"before", "after"} and set(capture["after"]) == {"here", "peer"}
    assert capture["after"]["peer"]["system"] == platform.system()
    for line in (receipt / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((receipt / name).read_bytes()).hexdigest() == digest
    assert said[-1] == "VERDICT: PASS" and p.t.join(10) is None and p.err is None  # the runner said bye
    with pytest.raises(ValueError, match="written once"):
        pf.hardware_run(p.link, str(receipt))
    p.link.close()


def test_a_pair_that_is_not_ready_is_not_measured(monkeypatch, tmp_path):
    monkeypatch.setattr(bench, "PREREGISTERED", SMALL)
    p = Pair(monkeypatch)
    receipt = tmp_path / "receipt"
    said = []
    assert pf.hardware_run(p.link, str(receipt), progress=said.append) == 2
    assert sorted(os.listdir(receipt)) == ["SHA256SUMS", "preflight.json", "verdict.json"]
    verdict = json.loads((receipt / "verdict.json").read_text())
    assert verdict["measured"] is False and verdict["passed"] is False
    assert said[-1] == "VERDICT: NOT READY, nothing measured" and "NOT READY: cable (the pair)" in said[0]
    p.t.join(10)
    p.link.close()


def test_a_link_lost_before_the_measurement_still_leaves_a_receipt_that_says_so(monkeypatch, tmp_path):
    monkeypatch.setattr(bench, "PREREGISTERED", SMALL)
    p = Pair(monkeypatch, *tbxdma_sim.sim_cable())
    bench._say(p.link, op="bye")
    p.t.join(10)
    p.peer.close()  # the peer is gone before the run starts
    receipt = tmp_path / "receipt"
    said = []
    assert pf.hardware_run(p.link, str(receipt), progress=said.append) == 2
    assert sorted(os.listdir(receipt)) == ["SHA256SUMS", "verdict.json"]
    verdict = json.loads((receipt / "verdict.json").read_text())
    assert verdict["measured"] is False and verdict["passed"] is False
    assert verdict["reason"].startswith("the link was lost before anything was measured: ")
    assert said[-1] == "VERDICT: NOT READY, nothing measured"
    p.link.close()


def test_a_capture_names_no_host_and_survives_a_kernel_log_it_may_not_read():
    got = pf.capture()
    assert {"utc", "system", "release", "machine", "boot_id", "module", "thunderbolt", "code", "kernel_log"} <= set(got)
    assert "lines" in got["kernel_log"] or "error" in got["kernel_log"]
    if len(platform.node()) > 3:
        assert platform.node() not in json.dumps(got["module"]) + json.dumps(got["code"])


# ---- command line ----

def test_local_prints_the_checks_and_exits_2_when_not_ready(monkeypatch, capsys, tmp_path):
    from omarchy_cluster import token
    monkeypatch.setattr(token, "read", lambda: "a cluster token")
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    out = tmp_path / "local.json"
    assert pf.main(["local", "--out", str(out)]) == 2
    text = capsys.readouterr().out
    assert "this node" in text and text.rstrip().endswith("NOT READY: os (this node)")
    assert json.loads(out.read_text())["ready"] is False


def test_pair_and_run_over_loopback_tcp_report_not_ready_without_a_cable(monkeypatch, capsys, tmp_path):
    from omarchy_cluster import token
    monkeypatch.setattr(token, "read", lambda: "a cluster token")
    monkeypatch.setattr(tbx, "detect", lambda: {"available": False, "reason": "tb_xdma module not loaded",
                                                "devices": []})

    def against_a_server(argv):
        """Run one preflight command against a `tbxdma_bench serve --once` of its own."""
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            addr = "127.0.0.1:%d" % probe.getsockname()[1]
        server = threading.Thread(target=bench.main, args=(["serve", "--once", "--addr", addr],), daemon=True)
        server.start()
        try:
            for attempt in range(50):
                try:
                    return pf.main(argv + ["--addr", addr])
                except SystemExit as e:
                    if not str(e).startswith("cannot connect to " + addr):
                        raise
                    time.sleep(0.1)  # the serving thread has not bound yet
        finally:
            server.join(10)
            assert not server.is_alive()

    assert against_a_server(["pair"]) == 2
    text = capsys.readouterr().out
    assert "the pair" in text and "NOT READY" in text and "cable (the pair)" in text
    receipt = tmp_path / "receipt"
    assert against_a_server(["run", "--receipt", str(receipt)]) == 2
    assert json.loads((receipt / "verdict.json").read_text())["measured"] is False
    with pytest.raises(SystemExit, match="written once"):
        against_a_server(["run", "--receipt", str(receipt)])


def test_a_node_that_cannot_read_its_load_omits_the_check_instead_of_guessing(tmp_path, monkeypatch):
    """`load` never fails, and it does not invent a reading: with getloadavg
    erroring there is no `load` row at all and the node is still ready."""
    bus = tbx.thunderbolt(tb_sysfs(tmp_path, peers=[("0-3", THERE)]))

    def broken():
        raise OSError("getloadavg unavailable")

    monkeypatch.setattr(pf.os, "getloadavg", broken)
    checks = pf.local_checks(found=found(), bus=bus, peers={"/dev/tb_xdma0": THERE}, token_present=True,
                             system="Linux")
    assert "load" not in status(checks) and pf.ready(checks)


def test_a_control_channel_socket_that_says_nothing_is_reported_as_no_tcp():
    closed = socket.socket()
    closed.close()
    assert pf.socket_facts(closed) == {"tcp": False}
    unix = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        assert pf.socket_facts(unix) == {"tcp": False}
    finally:
        unix.close()
