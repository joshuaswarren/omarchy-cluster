"""A four-node cluster with every kind of link omarchy-cluster knows, for the
tests. No hardware, and no network beyond loopback sockets.

The model, by role. The speeds, times and memory sizes are the model's own
numbers, set so that every pair has one best route; they are not measurements
of any machine (the lab's M5 Max has 128 GB: see test_fleet_placement.py).

  studio  macOS. LAN at 10 Gb/s, a 100GbE port cabled to spark with an RDMA
          interface on it, and IP over a Thunderbolt cable to m5. macOS has
          no tb_xdma and reports no Thunderbolt ids.
  spark   Linux. LAN at 10 Gb/s and the other end of the 100GbE cable, an
          active hardware RDMA port. No Thunderbolt.
  m5      Linux on Apple Silicon. LAN at 2.5 Gb/s, Wi-Fi, a Thunderbolt cable
          to m2max carrying thunderbolt-net (link-local addresses) and
          tb_xdma, and the cable to studio.
  m2max   Linux on Apple Silicon. LAN at 2.5 Gb/s and the cable to m5.

What runs for real: discovery (``discover.discover_nodes``), the probe
(``probe.probe_all``: route enumeration, liveness, bandwidth, RoCE
verification, pinning), the links table, ``link_discovery``, the planner's
ring order, the CLI commands, ``tbxdma_transport.Link`` with its
authentication, introduction, device choice, handshake, fallback and resync,
and ``roce_transport.RoceLink`` with its framing, commit flags and acks.

What is pretend:

- The agents. ``Cluster.post`` answers the agent routes the probe calls. An
  address answers another only while a link that is up holds both, and the
  control plane reaches a node only over such a link from the machine the CLI
  runs on (studio).
- Bandwidth and round-trip times: each link's fixed numbers.
- The RDMA hardware: ``roce_transport.FakeShim`` pairs. A WRITE lands in the
  peer's buffer while the link carries RDMA, and ends in a completion error
  when it does not. The hop time a verify transfer reports is the link's fixed
  number, not a clock reading: Python threads on one machine time nothing
  about a NIC.
- The Thunderbolt cable: ``tbxdma_sim`` (the module's pool mode as read from
  its source, never compared with a real cable), plus an unplugged state in
  which every call fails with ENODEV. That state is the module's own: on
  unplug ``xdma_remove`` (driver/tb_xdma.c at boltlink a8e96d7) destroys the
  device and every later ioctl on a descriptor opened before answers ENODEV,
  so a cable that returns is a new device, here as there.
- A node's sysfs and interfaces: the facts below. A fault changes them as
  the kernel would: an unplugged cable leaves no host on the bus, no tb_xdma
  device and no thunderbolt-net interface; an unplugged 100GbE port is no
  longer an active RDMA port on Linux.
- A machine losing power (``power_off``): its agent stops answering and the
  far end of each of its cables goes, which the node at the other end of a
  cable sees as that cable unplugged. ``kill`` is the agent alone going: the
  machine and its cables stay. How long a real node takes to notice either
  is not modelled: the change is there at the next call.
- The TCP connection under a ``Link``: a real one, on loopback. It stands
  for the route the link's control channel rides and is shut when that route
  goes down or either node dies.

``Relay`` is the tests' own: it moves a payload from node to node the way
the links table says each pair can. Nothing in the engines routes through
tb_xdma yet, and the joint engine's own RoCE path is exercised separately,
through ``joint_engine.joint_generate``.
"""
import copy
import hashlib
import itertools
import os
import queue
import socket
import threading
import time
import urllib.error

from omarchy_cluster import agent, discover, link_discovery, probe, roce_transport, tbxdma_sim
from omarchy_cluster import tbxdma_transport as tbx
from test_tbxdma_transport import Bg

TOKEN = "hetero-cluster-token"
PORT = 8025
GB = 1 << 30
ID = {"m5": "55555555-0000-4000-8000-000000000005", "m2max": "22222222-0000-4000-8000-000000000002",
      "studio": "11111111-0000-4000-8000-000000000001"}  # studio's is what m5's bus shows; studio reports none
PARAMS = {"hopid": 10, "e2e": False, "rx_cached": True}
RETRY_EXCEEDED = 12  # IBV_WC_RETRY_EXC_ERR: how a WRITE ends on a path that carries nothing

LAN = {"studio": "192.168.2.10", "spark": "192.168.2.20", "m5": "192.168.2.30", "m2max": "192.168.2.40"}
WIFI_M5 = "192.168.2.31"
ROCE = {"studio": "10.77.0.1", "spark": "10.77.0.2"}            # the 100GbE cable, a /30 of its own
TB_BOLT = {"m5": "169.254.10.1", "m2max": "169.254.10.2"}       # thunderbolt-net on the cable tb_xdma also uses
TB_BRIDGE = {"studio": "10.78.0.1", "m5": "10.78.0.2"}          # IP over the studio-m5 cable
CABLES = {"100g": ("spark", "studio"), "tb-m5-m2max": ("m2max", "m5"), "tb-studio-m5": ("m5", "studio")}


def _iface(name, ip, prefix, mbps, **flags):
    out = {"name": name, "ips": [{"ip": ip, "prefix": prefix}], "speed_mbps": mbps, "wireless": False,
           "thunderbolt": False, "rdma": False}
    out.update(flags)
    return out


def _tbx(reason, devices=(), params=None):
    out = {"available": bool(devices), "reason": reason, "devices": list(devices)}
    if params is not None:
        out["params"] = dict(params)
    return out


def _peer(name, uid, lanes="2", speed="20.0 Gb/s"):
    return {"name": name, "unique_id": uid, "rx_speed": speed, "tx_speed": speed, "rx_lanes": lanes,
            "tx_lanes": lanes}


def _bus(uid=None, peers=(), device_peers=None):
    return {"local_uuids": [uid] if uid else [], "peers": list(peers), "device_peers": dict(device_peers or {})}


def _node(name, os_name, arch, chip, backend, mem_gb, interfaces, tb, mcdma, bus, iperf3):
    return {"agent_version": "sim", "name": name, "os": os_name, "arch": arch, "chip": chip, "gpu_backend": backend,
            "unified_memory": True, "memory_total_bytes": mem_gb * GB, "memory_free_bytes": int(mem_gb * 0.8) * GB,
            "interfaces": interfaces, "boot_id": "boot-%s-1" % name, "tools": {"iperf3": iperf3},
            "transports": {"mcdma": mcdma, "tb_xdma": tb}, "thunderbolt": bus}


def build_facts():
    """Every node's facts with all links up, as its agent would report them."""
    no_ib = {"available": False, "reason": "no /sys/class/infiniband devices", "devices": []}
    return {
        "studio": _node("studio", "macOS 26.6.2", "arm64", "Apple M1 Ultra", "metal", 128, [
            _iface("en0", LAN["studio"], 24, 10000),
            _iface("en24", ROCE["studio"], 30, 100000, rdma=True),
            _iface("en5", TB_BRIDGE["studio"], 30, None, thunderbolt=True),
        ], _tbx("tb_xdma is a Linux kernel module"),
            {"available": True, "reason": "rdma_ctl enabled", "devices": ["rdma_en24"]}, _bus(), False),
        "spark": _node("spark", "Ubuntu 24.04.3 LTS", "aarch64", "Cortex-X925", "cuda", 128, [
            _iface("enP7s7", LAN["spark"], 24, 10000),
            _iface("enp1s0f0np0", ROCE["spark"], 30, 100000, rdma=True),
        ], _tbx("tb_xdma module not loaded"),
            {"available": False, "reason": "no MCDMA peer tool at ~/.local/libexec/mcdma", "devices": ["mlx5_0/1"],
             "soft_transport": False}, _bus(), True),
        "m5": _node("m5", "Omarchy Linux", "aarch64", "Apple M5", "vulkan", 32, [
            _iface("enp4s0u1", LAN["m5"], 24, 2500),
            _iface("wlan0", WIFI_M5, 24, None, wireless=True),
            _iface("thunderbolt0", TB_BOLT["m5"], 16, None, thunderbolt=True),
            _iface("thunderbolt1", TB_BRIDGE["m5"], 30, None, thunderbolt=True),
        ], _tbx("module loaded, 1 link(s)", ["/dev/tb_xdma0"], PARAMS), no_ib,
            _bus(ID["m5"], [_peer("0-1", ID["m2max"]), _peer("1-1", ID["studio"])], {"/dev/tb_xdma0": ID["m2max"]}),
            True),
        "m2max": _node("m2max", "Omarchy Linux", "aarch64", "Apple M2 Max", "vulkan", 96, [
            _iface("enp3s0u2", LAN["m2max"], 24, 2500),
            _iface("thunderbolt0", TB_BOLT["m2max"], 16, None, thunderbolt=True),
        ], _tbx("module loaded, 1 link(s)", ["/dev/tb_xdma0"], PARAMS), no_ib,
            _bus(ID["m2max"], [_peer("0-1", ID["m5"])], {"/dev/tb_xdma0": ID["m5"]}), True),
    }


class Segment:
    """One physical link, or the LAN: the addresses on it and what it carries."""

    def __init__(self, name, ips, gbps, rtt_ms, caps=None, hop_us=None, path_mtu=None):
        self.name, self.ips, self.rtt_ms = name, set(ips), rtt_ms
        self._gbps, self.caps = gbps, dict(caps or {})  # caps: {address: Gb/s} where a port is slower than the link
        self.hop_us, self.path_mtu = hop_us, path_mtu
        self.up = True
        self.rdma_status = 0         # the completion status every RDMA WRITE here ends with; 0 is success
        self.rdma_from = None        # when set, only WRITEs sent from this address fail
        self.rdma_fail_after = None  # when set, the WRITEs on this link fail once this many more have landed

    def gbps(self, src, dst):
        rate = self._gbps[(src, dst)] if isinstance(self._gbps, dict) else self._gbps
        return min([rate] + [self.caps[ip] for ip in (src, dst) if ip in self.caps])


class Device(tbxdma_sim.SimDevice):
    """One end of the pretend cable, with the path a node would open it by. It tells its cable of every call,
    so that a test can pull the cable at a call of its choosing."""
    path = "/dev/tb_xdma0"
    cable = None

    def _live(self):
        if self.cable is not None:
            self.cable.called()

    def info(self):
        self._live()
        return super().info()

    def sync(self, timeout_ms):
        self._live()
        return super().sync(timeout_ms)

    def send(self, data, timeout_ms):
        self._live()
        return super().send(data, timeout_ms)

    def recv(self, nbytes, timeout_ms):
        self._live()
        return super().recv(nbytes, timeout_ms)

    def exchange(self, data, timeout_ms):
        self._live()
        return super().exchange(data, timeout_ms)


class Cable:
    """Both ends of one pretend tb_xdma cable, which can be pulled: now, or on a device call still to come."""

    def __init__(self):
        a, b = Device(), Device()
        a.peer, b.peer, a.cable, b.cable = b, a, self, self
        self.ends, self.calls, self.pull_on, self._lock = (a, b), 0, None, threading.Lock()

    def called(self):
        """One more call on either device. The cable goes at the call numbered ``pull_on``, before it runs."""
        with self._lock:
            self.calls += 1
            now = self.pull_on is not None and self.calls >= self.pull_on
        if now:
            self.pull()

    def pull(self):
        self.ends[0].unplug()


def _cable():
    return Cable().ends


class Shim(roce_transport.FakeShim):
    """FakeShim on one of the cluster's links: each WRITE asks the link how it
    ends (``live``: 0, or a completion status), so a fault put on the link
    reaches a transfer that is under way. It also says when a receiver has
    cleared its commit flag and is polling (the moment the probe allows
    0.3 s for on hardware)."""
    watch = None       # (offset, threading.Event)
    live = None        # callable -> completion status

    def write_local(self, off, data):
        super().write_local(off, data)
        if self.watch and off == self.watch[0]:
            self.watch[1].set()

    def post_write_to(self, dst_off, src_off, n):
        status = self.live() if self.live else 0
        if status:
            raise roce_transport.RoceUnavailable("completion status %d" % status)
        super().post_write_to(dst_off, src_off, n)


class _Quick:
    """The time module as the probe sees it, without its settling sleeps: the pretend agents answer in the
    right order without them (a sink waits for its blast, a sender for its receiver)."""

    def __getattr__(self, name):
        return getattr(time, name)

    @staticmethod
    def sleep(_seconds):
        time.sleep(0)


def _http(code, message):
    return urllib.error.HTTPError("https://sim", code, message, None, None)


class Cluster:
    """The four nodes, their links, and the faults a test can inject."""

    def __init__(self, tmp_path, cli_host="studio"):
        self.tmp, self.cli_host = str(tmp_path), cli_host
        self._base = build_facts()
        self.dead, self.unplugged = set(), {}  # nodes whose agent is gone; the cables that are pulled
        self.off = set()                       # nodes without power: dead, and no far end for their cables
        self.segments = {s.name: s for s in (
            Segment("lan", list(LAN.values()) + [WIFI_M5], 10.0, 0.35,
                    caps={LAN["m5"]: 2.5, LAN["m2max"]: 2.5, WIFI_M5: 0.4}),
            Segment("100g", ROCE.values(), {(ROCE["studio"], ROCE["spark"]): 12.30,
                                           (ROCE["spark"], ROCE["studio"]): 15.27}, 0.12, hop_us=6.96, path_mtu=1024),
            Segment("tb-m5-m2max", TB_BOLT.values(), 18.0, 0.20),
            Segment("tb-studio-m5", TB_BRIDGE.values(), 14.0, 0.20))}
        self.slow_ms = {WIFI_M5: 2.0}
        self.devices = dict(zip(("m5", "m2max"), _cable()))
        # Patience, generous so that a loaded machine does not turn a slow thread into a fault: a verify
        # receiver's for its file (its sender tells it sooner when a WRITE fails), and an RDMA sender's for the
        # receiver's ack. A test whose fault swallows acks lowers the second.
        self.recv_wait_s, self.send_wait_s = 30.0, 10.0
        self.calls, self._watchers = [], []
        self._sinks = {}  # node -> the queue of the sink it is serving now
        self._listening, self._by_qp, self._armed = {}, {}, {}
        self._qp = itertools.count(100)
        self._lock = threading.Lock()
        self.facts = {}
        self._refresh()

    # -- what the nodes report --
    def _refresh(self):
        facts = copy.deepcopy(self._base)

        def drop_iface(node, name):
            facts[node]["interfaces"] = [i for i in facts[node]["interfaces"] if i["name"] != name]

        def iface(node, name):
            return next(i for i in facts[node]["interfaces"] if i["name"] == name)

        # A cable carries nothing when it is pulled and when the machine at either end has no power: the node
        # at the other end sees the same thing either way.
        # No carrier: Linux's port is no longer ACTIVE and reports no speed. The Mac's flag follows rdma_ctl and
        # its rdma_en interface, not the carrier, and stays.
        if self._out("100g"):
            iface("spark", "enp1s0f0np0").update(rdma=False, speed_mbps=None)
            iface("studio", "en24").update(speed_mbps=None)
        if self._out("tb-m5-m2max"):  # the host leaves the bus and takes the device and the interface along
            for node, other in (("m5", "m2max"), ("m2max", "m5")):
                drop_iface(node, "thunderbolt0")
                bus = facts[node]["thunderbolt"]
                bus["peers"] = [p for p in bus["peers"] if p["unique_id"] != ID[other]]
                bus["device_peers"] = {}
                facts[node]["transports"]["tb_xdma"] = _tbx("module loaded, no Thunderbolt peer running it", (),
                                                            PARAMS)
        if self._out("tb-studio-m5"):
            drop_iface("studio", "en5")
            drop_iface("m5", "thunderbolt1")
            bus = facts["m5"]["thunderbolt"]
            bus["peers"] = [p for p in bus["peers"] if p["unique_id"] != ID["studio"]]
        self.facts = facts

    def edit(self, fn):
        """Change what a node reports with all links up (``fn`` gets the facts of every node), for a test's own
        topology: a module not loaded, a parameter that differs, an older agent."""
        fn(self._base)
        self._refresh()

    def ips(self, node):
        return [ip for _, ip in probe.iface_ips(self.facts[node])]

    def owner(self, ip):
        if ip == "127.0.0.1":
            return self.cli_host
        return next((n for n in self.facts if ip in self.ips(n)), None)

    def kv_dir(self, node):
        path = os.path.join(self.tmp, "kv", node)
        os.makedirs(path, exist_ok=True)
        return path

    # -- the network --
    def segment(self, a_ip, b_ip):
        """The link that carries traffic between two addresses now, or None."""
        a, b = self.owner(a_ip), self.owner(b_ip)
        if a is None or b is None or a in self.dead or b in self.dead:
            return None
        return next((s for s in self.segments.values() if s.up and a_ip in s.ips and b_ip in s.ips), None)

    def reachable(self, ip):
        """Whether the machine the CLI runs on reaches an agent at this address."""
        node = self.owner(ip)
        if node is None or node in self.dead:
            return False
        return node == self.cli_host or any(self.segment(mine, ip) for mine in self.ips(self.cli_host))

    def watch(self, fn):
        self._watchers.append(fn)

    def unwatch(self, fn):
        if fn in self._watchers:
            self._watchers.remove(fn)

    def _changed(self):
        self._refresh()
        for fn in list(self._watchers):
            fn()

    # -- faults --
    def _out(self, name):
        """Whether a link carries nothing: it is pulled, or the machine at one end of the cable has no power."""
        return name in self.unplugged or any(node in self.off for node in CABLES.get(name, ()))

    def _relink(self, readdress=None, renumber=None):
        """Bring every link to the state the faults in force leave it in. The tb_xdma cable takes its devices
        with it when it goes and comes back as new ones (see ``replug`` for ``readdress`` and ``renumber``)."""
        for name, seg in self.segments.items():
            was, seg.up = seg.up, not self._out(name)
            if name != "tb-m5-m2max" or was == seg.up:
                continue
            if not seg.up:
                self.devices["m5"].cable.pull()
                continue
            self.devices = dict(zip(("m5", "m2max"), _cable()))
            for node in ("m5", "m2max"):
                facts = self._base[node]
                if readdress:
                    ifc = next(i for i in facts["interfaces"] if i["name"] == "thunderbolt0")
                    seg.ips.discard(ifc["ips"][0]["ip"])
                    ifc["ips"][0]["ip"] = readdress[node]
                    seg.ips.add(readdress[node])
                if renumber:
                    other = ID["m2max" if node == "m5" else "m5"]
                    facts["transports"]["tb_xdma"]["devices"] = [renumber]
                    facts["thunderbolt"]["device_peers"] = {renumber: other}
                if facts["transports"]["tb_xdma"]["devices"]:  # the new device has the path the node reports
                    self.devices[node].path = facts["transports"]["tb_xdma"]["devices"][0]
        self._changed()

    def unplug(self, name):
        """Pull a cable. For the tb_xdma cable every call on the open devices fails with ENODEV from here on,
        which is what the module does (see the top of this file)."""
        self.unplugged[name] = True
        self._relink()

    def quiet(self, on=True):
        """The tb_xdma cable stops carrying frames while both devices stay (``on``), or carries them again: a
        far end that no longer answers on its rings. Nothing a node reports changes, and no call fails at
        once: frames vanish, SYNC goes unanswered, and every wait runs out."""
        for dev in self.devices.values():
            dev.fail_sync, dev.mangle = bool(on), ((lambda frames, n: []) if on else None)

    def replug(self, name, readdress=None, renumber=None):
        """Put a cable back. A tb_xdma device opened before the pull stays dead, as a descriptor on a device node
        the kernel removed would: the cable comes back as new devices, which a link gets by opening them.
        For the tb_xdma cable, ``readdress`` ({node: address}) brings its thunderbolt-net interfaces up under
        other self-assigned addresses, and ``renumber`` (a device path) gives the new devices another number.
        Neither does anything while the cable stays out for another reason (a machine at one end is off)."""
        self.unplugged.pop(name, None)
        self._relink(readdress, renumber)

    def kill(self, node):
        """The node's agent goes: it answers nothing and every connection to it ends. The machine keeps its
        power, so its neighbours see its cables as they were (``power_off`` is the machine going)."""
        self.dead.add(node)
        self._changed()

    def revive(self, node):
        self.dead.discard(node)
        self._base[node]["boot_id"] += "+1"
        self._changed()

    def power_off(self, node):
        """The machine goes: its agent with it, and the far end of each of its cables, which the node at the
        other end of a cable cannot tell from that cable being pulled."""
        self.off.add(node)
        self.dead.add(node)
        self._relink()

    def power_on(self, node, readdress=None, renumber=None):
        """The machine boots: a new boot id, and its cables carry again unless they are pulled or the machine
        at their other end is off. ``readdress`` and ``renumber`` are ``replug``'s, for the tb_xdma cable."""
        self.off.discard(node)
        self.dead.discard(node)
        self._base[node]["boot_id"] += "+1"
        self._relink(readdress, renumber)

    def open_device(self, node, path):
        """The node's end of the tb_xdma cable, as ``open_device`` would hand it out; None when it is not there."""
        dev = self.devices.get(node)
        return dev if dev is not None and path == dev.path and not self._out("tb-m5-m2max") else None

    # -- discovery --
    def browse(self, timeout=4.0):
        found = {}
        for name in self.facts:
            if name in self.dead:
                continue
            ips = sorted(self.ips(name), key=lambda ip: ip.startswith("169.254."))
            found[name] = {"name": name, "host": name + ".local", "ip": ips[0], "ips": ips, "port": PORT}
        return found

    def fetch_facts(self, ip, port, timeout=4, token=None, pin=None):
        if not self.reachable(ip):
            raise urllib.error.URLError("timed out")
        return dict(copy.deepcopy(self.facts[self.owner(ip)]), heartbeat_seq=1, heartbeat_age_s=0.1)

    def install(self, monkeypatch):
        """Put the pretend agents under discovery and the probe, and the state files under the test's directory."""
        monkeypatch.setattr(probe, "post", self.post)
        monkeypatch.setattr(probe, "_kv_request", self.kv_request)
        monkeypatch.setattr(probe, "time", _Quick())
        monkeypatch.setattr(probe, "STATE_DIR", os.path.join(self.tmp, "state"))
        monkeypatch.setattr(discover, "browse", self.browse)
        monkeypatch.setattr(discover, "fetch_facts", self.fetch_facts)
        monkeypatch.setattr(discover, "read_hostfile", lambda path=None: {})
        monkeypatch.setattr(discover.platform, "node", lambda: self.cli_host)
        for name in self.facts:  # what `join` records for each node (conftest points the record at a temp file)
            if name != self.cli_host:
                discover.remember_joined(name, self.ips(name), PORT)
        return self

    def discover(self):
        return discover.discover_nodes(mdns_timeout=0)

    def probe(self, nodes=None, names=None):
        """Discover, then probe, as ``omarchy-cluster probe`` does. Returns (nodes, links)."""
        nodes = self.discover() if nodes is None else nodes
        live = {n: d for n, d in nodes.items() if d.get("facts")}
        return nodes, probe.probe_all(live, seconds=0.01, names=names)

    # -- the agents' routes --
    def post(self, ip, port, path, payload, timeout=60):
        node = self.owner(ip)
        with self._lock:
            self.calls.append((node, path))
        if not self.reachable(ip):
            raise urllib.error.URLError("timed out")
        route = {"/v1/rtt": self._rtt, "/v1/blast": self._blast, "/v1/sink-serve": self._sink,
                 "/v1/iperf-server": lambda n, p: {"ok": True}, "/v1/iperf-client": self._iperf,
                 "/v1/roce-listen": self._roce_listen, "/v1/roce-arm": self._roce_arm,
                 "/v1/roce-recv": self._roce_recv, "/v1/roce-go": self._roce_go}.get(path)
        if route is None:
            raise _http(404, "not found")
        return route(node, payload)

    def kv_request(self, ip, port, name, data=None, method=None, timeout=30):
        if not self.reachable(ip):
            raise urllib.error.URLError("timed out")
        path = os.path.join(self.kv_dir(self.owner(ip)), name)
        if method == "DELETE":
            there = os.path.exists(path)
            if there:
                os.unlink(path)
            return {"deleted": there}
        with open(path, "wb") as f:
            f.write(data)
        return {"bytes": len(data)}

    def _between(self, node, p):
        """The link from this node's ``bind_ip`` to ``ip``, or None."""
        return self.segment(p.get("bind_ip"), p["ip"]) if self.owner(p.get("bind_ip")) == node else None

    def _rtt(self, node, p):
        seg = self._between(node, p)
        ms = None if seg is None else seg.rtt_ms + sum(self.slow_ms.get(ip, 0.0) for ip in (p["bind_ip"], p["ip"]))
        return {"tcp_ms": ms, "udp_ms": ms}

    def _sink_of(self, node, wait=30.0):
        """The queue of the sink this node is serving, once it is: the probe starts the sink first and the blast
        may still get here before the sink's thread does. None when no sink shows up."""
        if node is None or node in self.dead or not any(self.reachable(ip) for ip in self.ips(node)):
            return None  # the probe could not have started one there
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            with self._lock:
                box = self._sinks.get(node)
            if box is not None:
                return box
            time.sleep(0.002)
        return None

    def _blast(self, node, p):
        seg = self._between(node, p)
        box = self._sink_of(self.owner(p["ip"]))
        if seg is None or box is None:
            if box is not None:
                box.put(0)  # the sink is told: it does not wait out a blast that never came
            raise _http(500, "connection timed out" if seg is None else "connection refused")
        sent = int(seg.gbps(p["bind_ip"], p["ip"]) * 1e9 / 8 * p.get("seconds", 10.0))
        box.put(sent)
        return {"sent_bytes": sent}

    def _sink(self, node, p):
        box = queue.Queue()  # one sink, one blast: a count can never be left over for the next measurement
        with self._lock:
            self._sinks[node] = box
        try:
            got = box.get(timeout=30.0)
        except queue.Empty:
            got = 0
        finally:
            with self._lock:
                if self._sinks.get(node) is box:
                    del self._sinks[node]
        return {"received_bytes": got, "elapsed_s": p.get("seconds", 10.0)}

    def _iperf(self, node, p):
        seg = self._between(node, p)
        if seg is None:
            return {"ok": False}
        rate = seg.gbps(p["bind_ip"], p["ip"])
        return {"ok": True, "gbps_sent": rate, "gbps_received": rate}

    # -- RDMA: FakeShim pairs joined while the link carries RDMA --
    def _has_rdma(self, node, ip):
        return any(ifc.get("rdma") for ifc, addr in probe.iface_ips(self.facts[node]) if addr == ip)

    def rdma_status(self, src_ip, dst_ip):
        """How an RDMA WRITE from one address to another ends now: 0, or a completion status."""
        seg = self.segment(src_ip, dst_ip)
        if seg is None:
            return RETRY_EXCEEDED
        with self._lock:
            if seg.rdma_fail_after is not None:
                if seg.rdma_fail_after <= 0:
                    return RETRY_EXCEEDED
                seg.rdma_fail_after -= 1
        return seg.rdma_status if seg.rdma_from in (None, src_ip) else 0

    def roce_pair(self, sender_ip, receiver_ip):
        """A sender's and a receiver's shim for a hop between two addresses, joined over whatever link holds
        both: a WRITE lands while that link is up and carries RDMA, and ends in a completion error otherwise."""
        tx, rx = Shim(qp=next(self._qp), local_ip=sender_ip), Shim(qp=next(self._qp), local_ip=receiver_ip)
        tx.open()
        rx.open()
        self._join(tx, rx, sender_ip, receiver_ip)
        return tx, rx

    def _join(self, tx, rx, sender_ip, receiver_ip):
        tx.peer, rx.peer = rx, tx
        tx.live = lambda: self.rdma_status(sender_ip, receiver_ip)
        rx.live = lambda: self.rdma_status(receiver_ip, sender_ip)  # the receiver's acks are WRITEs too
        return self.segment(sender_ip, receiver_ip)

    def wire_joint(self, monkeypatch, route, slot_dir):
        """Put this cluster under the joint engine's RoCE hop for ``route`` (a pinned route carrying the decode
        host's ``local_ip``): the decode host's own shim (``load_shim``) and the prefill node's agent routes
        /v1/roce-arm and /v1/roce-go (``_post_agent_json``), which send the slot file out of ``slot_dir`` and
        keep the armed link for the next hop as the agent does. Returns the list of control calls made."""
        local_ip = route["local_ip"]
        calls, armed, held = [], {}, {}
        monkeypatch.setattr(roce_transport, "_HOP_STATE", {})

        def load(device_index=0):
            shim = held.get("rx")
            if shim is None or shim.closed:  # one context hosts one QP: asked again, the same one, and one wire
                shim = held["rx"] = Shim(qp=next(self._qp), local_ip=local_ip)
                shim.open(device_index)
            return shim

        def post(ip, port, payload, timeout=600.0):
            calls.append("go" if payload.get("go") else "arm")
            if not self.reachable(ip):
                raise roce_transport.RoceUnavailable("agent roce-send unreachable: timed out")
            if payload.get("go"):
                name = payload["name"] if payload["name"] in armed else next(iter(armed), None)
                if name is None:
                    raise roce_transport.RoceUnavailable("agent roce-send answered 404")
                shim, sender = armed[name]
                try:
                    if not sender.connected:
                        sender.connect(payload)
                    n = sender.send_file(os.path.join(slot_dir, payload["name"]), payload,
                                         deadline_s=self.send_wait_s)
                except roce_transport.RoceUnavailable:
                    armed.pop(name)
                    shim.close()
                    raise
                return dict(sender.info, bytes=n)
            sender_ip = payload["sender_ip"]
            if not self._has_rdma(self.owner(ip), sender_ip):
                raise roce_transport.RoceUnavailable("agent roce-send answered 503")
            shim = Shim(qp=next(self._qp), local_ip=sender_ip)
            shim.open()
            sender = agent.build_sender_link(shim, int(payload["buf_len"]), payload, sender_ip)
            self._join(shim, held["rx"], sender_ip, local_ip)
            armed[payload["name"]] = (shim, sender)
            return dict(sender.info)

        monkeypatch.setattr(roce_transport, "load_shim", load)
        monkeypatch.setattr(roce_transport, "_post_agent_json", post)
        return calls

    def _roce_listen(self, node, p):
        ip = p.get("local_ip")
        if not self._has_rdma(node, ip):
            raise _http(503, "no RoCE shim on this host")
        shim = Shim(qp=next(self._qp), local_ip=ip)
        shim.open()
        link = roce_transport.RoceLink(shim, "receiver", buf_len=int(p.get("buf_len") or 1 << 20),
                                       path_mtu=p.get("path_mtu"), local_ip=ip)
        sess = {"shim": shim, "link": link, "ip": ip, "ready": threading.Event(), "abort": threading.Event()}
        shim.watch = (link.flag_off, sess["ready"])
        token = "%016x" % shim.qp_n
        with self._lock:
            self._listening[token] = self._by_qp[shim.qp_n] = sess
        return dict(link.info, token=token)

    def _roce_arm(self, node, p):
        ip = p.get("sender_ip")
        if not self._has_rdma(node, ip):
            raise _http(503, "no RoCE shim on this host")
        rx = self._by_qp[p["qp_num"]]
        shim = Shim(qp=next(self._qp), local_ip=ip)
        shim.open()
        link = agent.build_sender_link(shim, int(p["buf_len"]), p, ip)  # the agent's own way to build it
        seg = self._join(shim, rx["shim"], ip, rx["ip"])
        with self._lock:
            self._armed[(node, p["name"])] = {"shim": shim, "link": link, "rx": rx, "seg": seg}
        return dict(link.info)

    def _roce_recv(self, node, p):
        with self._lock:
            sess = self._listening.pop(p.get("token"), None)
        if sess is None:
            raise _http(404, "no armed receiver for token")
        path = os.path.join(self.kv_dir(node), p["name"] + ".rx")
        try:
            sess["link"].connect(p["peer"])
            n = sess["link"].recv_file(path, deadline_s=min(float(p.get("seconds", 60)), self.recv_wait_s),
                                       abort=sess["abort"])
            with open(path, "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()
            return {"bytes": n, "sha256": digest}
        except (roce_transport.RoceUnavailable, OSError) as e:
            raise _http(503, str(e))
        finally:
            if os.path.exists(path):
                os.unlink(path)
            sess["shim"].close()

    def _roce_go(self, node, p):
        with self._lock:
            armed = self._armed.pop((node, p.get("name")), None)
        if armed is None:
            raise _http(404, "no armed link for %r" % p.get("name"))
        info = {k: p[k] for k in ("qp_num", "psn", "gid", "rkey", "vaddr", "buf_len", "path_mtu")}
        if not armed["rx"]["ready"].wait(30.0):  # a WRITE before the receiver polls would be wiped by its own reset
            armed["shim"].close()
            raise _http(503, "the receiver never started polling")
        try:
            armed["link"].connect(info)
            n = armed["link"].send_file(os.path.join(self.kv_dir(node), p["name"]), info,
                                        deadline_s=self.send_wait_s)
        except roce_transport.RoceUnavailable as e:
            armed["rx"]["abort"].set()  # on hardware the receiver waits out its deadline; here it is told
            raise _http(503, str(e))
        finally:
            armed["shim"].close()
        return dict(armed["link"].info, bytes=n, hop_us=armed["seg"].hop_us)


class HopFailed(Exception):
    """A payload could not be moved between two nodes: the route under them is gone."""


class _Pair:
    """Both ends of one pair's link: an authenticated ``tbxdma_transport.Link`` each, on a loopback TCP
    connection that stands for the route its control channel rides, with the tb_xdma device on each end when
    the links table says tb_xdma can carry the pair."""

    def __init__(self, relay, entry):
        c = self.cluster = relay.cluster
        self.a, self.b, self.entry = entry["a"], entry["b"], entry
        self.pinned = entry.get("pinned")
        if not self.pinned:
            raise HopFailed("no route between %s and %s carried traffic" % (self.a, self.b))
        self.carriers = link_discovery.carriers(entry)
        cabled = self.carriers["bulk"] == "tb_xdma"
        self.control = link_discovery.control_route(entry) if cabled and relay.control_off_cable else self.pinned
        if not self.up():
            raise HopFailed("%s <-> %s: nothing answers on %s -> %s" % (
                self.a, self.b, self.control["a_ip"], self.control["b_ip"]))
        with socket.create_server(("127.0.0.1", 0)) as srv:
            srv.settimeout(30)
            sa = socket.create_connection(srv.getsockname(), timeout=30)
            sb, _ = srv.accept()
            sb.settimeout(None)
        sa.settimeout(None)
        self.socks, self.notes = (sa, sb), {}

        def end(node, sock, initiator):
            # connect_link's own steps, with this node's facts where connect_link reads the local machine's sysfs
            facts = c.facts[node]
            tbx.authenticate(sock, TOKEN, initiator=initiator)
            peer = tbx.introduce(sock, uuids=facts["thunderbolt"]["local_uuids"])
            device = None
            if cabled:
                path, why = tbx.choose_device(peer.get("uuids"), found=facts["transports"]["tb_xdma"],
                                              peers=facts["thunderbolt"]["device_peers"])
                device = c.open_device(node, path) if path else None
                self.notes[node] = "%s: %s" % (path, why)
                was = facts["thunderbolt"]["device_peers"].get(path)

            def reopen():
                """This node's device again, chosen from what it reports now, as connect_link's reopen does."""
                now = c.facts[node]
                again = tbx.device_again(peer.get("uuids"), was, found=now["transports"]["tb_xdma"],
                                         peers=now["thunderbolt"]["device_peers"])
                return c.open_device(node, again) if again else None

            link = tbx.Link(sock, device, initiator=initiator, reopen=reopen if cabled else None, **relay.link_kw)
            link.handshake()
            return link

        other = Bg(end, self.b, sb, False)
        self.links = {self.a: end(self.a, sa, True)}
        self.links[self.b] = other.result(60)

    def up(self):
        return self.cluster.segment(self.control["a_ip"], self.control["b_ip"]) is not None

    def sever(self):
        for s in self.socks:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def close(self):
        for link in self.links.values():
            link.close()


class Relay:
    """Moves payloads from node to node the way the links table says each pair can.

    A "hop" payload (a small one that pays for latency) goes by RDMA when the pinned route passes
    ``prefer_roce``, and by the pair's TCP channel otherwise or when the RDMA hop fails. A "bulk" payload
    goes through the pair's ``Link``: over the tb_xdma cable when the table says the pair has one, with the
    link's own fallback to TCP. ``control_off_cable`` puts a cabled pair's TCP channel on
    ``link_discovery.control_route`` (the default) or on the pinned route."""

    def __init__(self, cluster, links, control_off_cable=True, **link_kw):
        self.cluster, self.links, self.control_off_cable = cluster, links, control_off_cable
        # Device waits long enough that only an injected fault runs one out, and a cool-off no test waits for:
        # a test moves a link past it by hand.
        self.link_kw = dict({"io_timeout_s": 2.0, "sync_timeout_s": 5.0, "cooloff_s": 1000.0}, **link_kw)
        self.pairs, self.log, self._n = {}, [], itertools.count()
        cluster.watch(self._fault)

    def _fault(self):
        for pair in self.pairs.values():
            if not pair.up():
                pair.sever()

    def pair(self, a, b):
        key = frozenset((a, b))
        if key not in self.pairs:
            entry = next((p for p in self.links.get("pairs", []) if {p.get("a"), p.get("b")} == {a, b}), None)
            if entry is None or entry.get("error"):
                raise HopFailed("%s <-> %s is not in the links table" % (a, b))
            self.pairs[key] = _Pair(self, entry)
        return self.pairs[key]

    def _roce(self, pair, src, dst, payload):
        c, r = self.cluster, pair.pinned
        s_ip, d_ip = (r["a_ip"], r["b_ip"]) if src == r["a_node"] else (r["b_ip"], r["a_ip"])
        name = "hop-%d.bin" % next(self._n)
        src_path, dst_path = os.path.join(c.kv_dir(src), name), os.path.join(c.kv_dir(dst), name)
        with open(src_path, "wb") as f:
            f.write(payload)
        tx, rx = c.roce_pair(s_ip, d_ip)
        try:
            sender = roce_transport.RoceLink(tx, "sender", path_mtu=r.get("path_mtu"), local_ip=s_ip)
            receiver = roce_transport.RoceLink(rx, "receiver", path_mtu=r.get("path_mtu"), local_ip=d_ip)
            sender.connect(receiver.info)
            receiver.connect(sender.info)
            ready, abort = threading.Event(), threading.Event()
            rx.watch = (receiver.flag_off, ready)
            got = Bg(receiver.recv_file, dst_path, c.recv_wait_s, abort)
            if not ready.wait(30.0):  # the harness's own failure, not a fault of the link: do not fall back on it
                abort.set()
                raise AssertionError("the pretend receiver never started polling: %r" % (got.err,))
            try:
                sender.send_file(src_path, receiver.info, deadline_s=c.send_wait_s)
            except roce_transport.RoceUnavailable:
                abort.set()
                got.t.join(30)
                raise
            got.result(60)
            with open(dst_path, "rb") as f:
                return f.read()
        finally:
            tx.close()
            rx.close()
            for path in (src_path, dst_path):
                if os.path.exists(path):
                    os.unlink(path)

    def hop(self, src, dst, payload, kind="bulk"):
        """Move one payload; returns (the bytes that arrived, a record of how). HopFailed when the route under
        the pair is gone."""
        pair = self.pair(src, dst)
        rec = {"src": src, "dst": dst, "kind": kind, "bytes": len(payload), "path": None, "fell_from": None}
        data = None
        if kind == "hop" and pair.carriers["hop"] == "rocev2":
            try:
                data, rec["path"] = self._roce(pair, src, dst, payload), "rocev2"
            except roce_transport.RoceUnavailable as e:  # what the joint engine catches before it uses HTTP
                rec["fell_from"] = "rocev2: %s" % e
        if data is None:
            tx, rx = pair.links[src], pair.links[dst]
            waiting = Bg(rx.recv, 60)
            try:
                rec["path"] = tx.send(payload, cable=(kind == "bulk"))
                data = bytes(waiting.result(60))
            except tbx.LinkError as e:
                pair.sever()
                waiting.t.join(30)
                assert not waiting.t.is_alive(), "the receiving end outlived its severed link"
                self.pairs.pop(frozenset((src, dst)), None)
                raise HopFailed("%s -> %s: %s" % (src, dst, e))
            if (kind == "bulk" and pair.carriers["bulk"] == "tb_xdma" and rec["path"] == "tcp"
                    and len(payload) > tx.min_cable_bytes):
                rec["fell_from"] = "tb_xdma: %s" % tx.tb_reason
        self.log.append(rec)
        return data, rec

    def ring(self, order, payload, kind="bulk"):
        """Pass a token once round the closed ring ``order``. Every stage appends its name to what it received
        and sends that on, so what comes back to the first stage shows every hop delivered what it was given.
        Returns (the token after the lap, the hops' records)."""
        data, recs = bytes(payload), []
        for i, src in enumerate(order):
            dst = order[(i + 1) % len(order)]
            data, rec = self.hop(src, dst, data + b"|" + src.encode(), kind)
            recs.append(rec)
        return data, recs

    def close(self):
        self.cluster.unwatch(self._fault)
        for pair in self.pairs.values():
            pair.close()
        self.pairs = {}


def lap(order, payload):
    """What ``Relay.ring`` hands back when every hop delivered what it was given."""
    return bytes(payload) + b"".join(b"|" + n.encode() for n in order)


def ring_edges(order):
    return {frozenset((order[i], order[(i + 1) % len(order)])) for i in range(len(order))}


def status(report, check, pair=None, node=None):
    """The statuses of one check in a link_discovery report, for a pair, a node or the cluster."""
    return [c["status"] for c in report["checks"] if c["check"] == check
            and (pair is None or set(c.get("pair") or ()) == set(pair)) and (node is None or c.get("node") == node)]


def detail(report, check, pair=None, node=None):
    return [c["detail"] for c in report["checks"] if c["check"] == check
            and (pair is None or set(c.get("pair") or ()) == set(pair)) and (node is None or c.get("node") == node)]
