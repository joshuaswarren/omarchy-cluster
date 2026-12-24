"""Three Macs in a row on two Thunderbolt cables, with cables that come and go. No hardware and no sockets.

The machines are ``chain_shapes``' (``big`` - ``mid`` - ``lap``: an M5 Max, an M2 Max and an M1 Max as they
reported themselves), with the wired network and the Wi-Fi all three are on. ``chain_shapes.carries`` says by
hand which address pairs answer with everything plugged in. Here that is worked out, so that it can be asked
again after a cable goes: ``Row.connect`` picks the interface as Linux does (a source rule, then the longest
prefix, then the lowest metric), asks for the address on that interface's link alone, and does the same at the
other end for the reply. ``test_row_failover`` holds it against every connection recorded from a real kernel in
``receipts/2026-12-23-two-cables-one-network`` and ``receipts/2026-12-23-mixed-address-routes``.

What runs for real on top of it is ``probe.probe_all``. The agents are pretend and are reached out of band, so
a node still answers the probe when its network is out. The speeds are the model's own numbers.

Not modelled: how long a machine takes to notice a cable, the addresses and metrics NetworkManager gives a
cable that comes back (here the ones it had), reverse-path filtering (loose on the middle machine, as read).
"""
import collections
import copy
import ipaddress

import chain_shapes as cs
from hetero import _Quick
from omarchy_cluster import probe

CABLES = {"big-mid": (("big", "thunderbolt0"), ("mid", "thunderbolt1")),
          "mid-lap": (("mid", "thunderbolt0"), ("lap", "thunderbolt0"))}
PAIRS = (("big", "lap"), ("big", "mid"), ("lap", "mid"))
GBPS = {"big-mid": 8.8, "mid-lap": 8.8, "lan": 2.3, "wifi": 0.4}
RTT_MS = {"big-mid": 0.2, "mid-lap": 0.2, "lan": 0.35, "wifi": 3.0}

Conn = collections.namedtuple("Conn", "link src")  # the link a connection runs on, and the address it is from


class Row:
    """``own_network`` gives the big-mid cable a /30; without it both of mid's cables are in 169.254.0.0/16, as
    the machines were found. ``second`` is the cable whose route on mid then has the higher metric (big-mid, as
    read). ``arp_ignore`` is mid's setting."""

    def __init__(self, own_network=False, second="big-mid", arp_ignore=0):
        self.second, self.arp_ignore = second, arp_ignore
        self.out = set()  # links that carry nothing: a pulled cable, a dead switch ("lan"), no Wi-Fi ("wifi")
        self.off = set()  # machines without power
        self.rules = {}   # {(machine, source address): interface}: ``ip rule add from ADDRESS lookup TABLE``
        self._base = {f["name"]: f for f in cs.chain(own_network=own_network)}
        for f in self._base.values():
            f["interfaces"] = [i for i in f["interfaces"] if i["name"] != "tailscale0"]
            f["tools"] = {"iperf3": True}

    # -- what is plugged in --

    def link(self, node, iface):
        for name, ends in CABLES.items():
            if (node, iface) in ends:
                return name
        return "wifi" if iface.startswith("wl") else None if iface.startswith("docker") else "lan"

    def dead(self, link):
        return link in self.out or any(node in self.off for node, _ in CABLES.get(link, ()))

    def facts(self, node):
        """What the node's agent reports now. A cable that is out takes its interface and its bus entry along."""
        f = copy.deepcopy(self._base[node])
        gone = [i for i in f["interfaces"] if i["thunderbolt"] and self.dead(self.link(node, i["name"]))]
        f["interfaces"] = [i for i in f["interfaces"] if i not in gone]
        ports = [i["tb_peer"] for i in gone]
        f["thunderbolt"]["peers"] = [p for p in f["thunderbolt"]["peers"] if p["name"] not in ports]
        return f

    def nodes(self):
        return {name: {"ip": name, "port": 8025, "facts": None if name in self.off else self.facts(name)}
                for name in self._base}

    # -- the kernel --

    def _addresses(self, node):
        """[(interface, address, its network)], in the order the node lists them."""
        return [(i["name"], a["ip"], ipaddress.ip_network("%s/%d" % (a["ip"], a["prefix"]), strict=False))
                for i in self.facts(node)["interfaces"] for a in i["ips"]]

    def _metric(self, node, iface):
        link = self.link(node, iface)
        if link in CABLES:
            return 102 if node == "mid" and link == self.second else 101
        return 600 if link == "wifi" else 100

    def route(self, node, dst, src=None):
        """The interface this node sends out of for ``dst``, or None when it has no route there."""
        ruled = self.rules.get((node, src))
        if ruled:
            return ruled
        found = [(-net.prefixlen, self._metric(node, iface), iface) for iface, _, net in self._addresses(node)
                 if ipaddress.ip_address(dst) in net]
        return min(found)[2] if found else None

    def neighbour(self, node, iface, ip):
        """The machine that answers for ``ip`` on the link behind this interface, or None."""
        link = self.link(node, iface)
        if link is None or self.dead(link):
            return None
        for other in self._base:
            if other == node or other in self.off:
                continue
            here = [i for i, _, _ in self._addresses(other) if self.link(other, i) == link]
            holds = [i for i, addr, _ in self._addresses(other) if addr == ip]
            strict = other == "mid" and self.arp_ignore
            if here and holds and (holds[0] in here or not strict):
                return other
        return None

    def connect(self, client, dst, src=None, dev=None, listen_dev=None):
        """One TCP connection: a ``Conn``, or None when it times out. ``src`` binds the source address, as the
        probe does; without it the connection is plain, as the engines' are. ``dev`` and ``listen_dev`` bind
        either end to an interface."""
        out = dev or self.route(client, dst, src)
        if client in self.off or out is None:
            return None
        src = src or next(addr for iface, addr, _ in self._addresses(client) if iface == out)
        server = self.neighbour(client, out, dst)
        back = server and (listen_dev or self.route(server, src, dst))
        if not back or self.neighbour(server, back, src) != client:
            return None
        return Conn(self.link(client, out), src)

    # -- the agents' routes --

    def post(self, node, port, path, payload, timeout=60):
        if path == "/v1/iperf-server":
            return {"ok": True}
        conn = self.connect(node, payload["ip"], payload["bind_ip"])
        if path == "/v1/rtt":
            ms = RTT_MS[conn.link] if conn else None
            return {"tcp_ms": ms, "udp_ms": ms}
        assert path == "/v1/iperf-client", path
        return {"ok": True, "gbps_sent": GBPS[conn.link], "gbps_received": GBPS[conn.link]} if conn else {"ok": False}

    def install(self, monkeypatch):
        monkeypatch.setattr(probe, "post", self.post)
        monkeypatch.setattr(probe, "time", _Quick())
        return self

    def probe(self):
        """The links table ``omarchy-cluster probe`` would write now."""
        return probe.probe_all(self.nodes(), seconds=0.01)
