"""Link discovery checks: the links the nodes' own facts say exist, held
against the route table ``omarchy-cluster probe`` measured (links.json).

  omarchy-cluster check-links [--links PATH] [--baseline PATH] [--json] [--strict]

``probe`` measures every route of every pair and pins the fastest one that
carried traffic. It does not say what should have been there. A cluster with
more than one kind of link (a 100GbE RoCE port between two machines, a
Thunderbolt cable between two others, the LAN under all of them) keeps
working when a fast link is down or was never addressed: the pair is pinned
to the LAN and nothing says so. These checks say so.

What is read, and from where:

- Each node's facts: its interfaces with their addresses and the
  ``thunderbolt`` and ``rdma`` flags, its tb_xdma state, and its Thunderbolt
  bus (its own router ids, the hosts cabled to it, which tb_xdma device ends
  at which host).
- links.json: every route with what it measured, the pinned route, the RoCE
  verification and the tb_xdma eligibility of each pair.

What is checked, per node, per pair and for the cluster:

  facts              the node's agent answered.
  thunderbolt-lanes  a Thunderbolt cable to another host runs on one lane or
                     unevenly (warn).
  thunderbolt-guest  a host on this node's Thunderbolt bus is no node that
                     reports its ids. Ok when a node that reports none (macOS)
                     has a Thunderbolt route to this one that carried traffic:
                     it is taken to be that host. Otherwise a warning: the
                     host has not joined, or its agent is down. A node that
                     reports no ids is taken to be one host, not several.
  probed             the pair is in links.json and its probe did not fail.
  route              a route carried traffic both ways and is pinned. Warns
                     when the pinned route is Wi-Fi or an overlay.
  direct-link        a link the two nodes hold between them carried traffic:
                     both ends on the Thunderbolt bus, or both on an active
                     RDMA port, with addresses in one subnet, or both in a
                     point-to-point subnet (a /30 or /31). Fails when it did
                     not. Warns when it is not the pinned route or its two
                     ends report different speeds.
  rdma               an RDMA route was verified by a real transfer and its
                     hop is inside the bound ``prefer_roce`` uses. Warns when
                     it was not, with the reason: the pair stays on TCP.
  boltlink           a Thunderbolt cable joins the two (both ends' sysfs) and
                     tb_xdma can use it. Warns when the cable is there and the
                     module state is not, or when only one end sees the other.
  control-channel    a pair tb_xdma can carry has a measured route that is not
                     on the Thunderbolt bus for the link's TCP channel. Warns
                     when the cable is the pair's only link: pulling it would
                     then take the fallback with it.
  drift              links.json still describes the nodes: the pinned route's
                     addresses are on them (fails when not), the cable and
                     the RDMA port it was measured over are still reported
                     (warn). Probe again when it does not.
  baseline           with ``--baseline``, a links.json saved when the cluster
                     was as built: every Thunderbolt or RDMA route that
                     carried traffic there, and every pinned route, carries
                     traffic now (fails when not; warns under half the speed
                     or when a verified RoCE path is no longer one), and
                     tb_xdma can still carry the pairs it could.
  stale              links.json names a node that was not found now (warn).
  connected          every node reaches every other over pinned routes.
  ring               an order of all nodes closes a ring over pinned routes;
                     says the weakest hop (warn when none closes).

A check is ok, warn, fail or skip. The cluster's links are as discovered when
nothing failed; ``--strict`` counts a warning as a failure. Nothing here
opens a device, sends traffic or changes links.json: run ``probe`` again to
measure again.

Limits. A link that dies can take with it the facts that showed it: an
unplugged port stops being an active RDMA port, an unplugged cable leaves no
host on the bus. After the next ``probe`` nothing in the nodes' facts or in
links.json says the link was ever there. ``drift`` catches it between the
fault and that probe; ``--baseline`` catches it afterwards, and is the check
to gate on. A direct link is told from addresses, so two ports that are cabled
but have no address, or addresses in different subnets, are not seen. In
169.254.0.0/16 every self-assigned interface shares the subnet: there a
Thunderbolt route counts only when sysfs names a cable between the two, and
any other route only when it answered. Thunderbolt ids come from Linux sysfs:
a macOS node reports none, so a cable to it shows as a guest on the Linux
end. Sysfs ids are a hint (tbxdma_transport.choose_device): the handshake's
nonce probe is what proves a cable.
"""
from __future__ import annotations

import ipaddress
import time

from . import planner, probe
from . import tbxdma_transport as tbx
from .roce_transport import prefer_roce

SCHEMA = "omarchy-cluster/link-discovery/1"
OK, WARN, FAIL, SKIP = "ok", "warn", "fail", "skip"
LINK_LOCAL = ipaddress.ip_network("169.254.0.0/16")
ROCE_MAX_US = 50.0  # prefer_roce's default bound
SLOW = 0.5          # a route under this share of its baseline speed is reported


def _check(name, status, detail, **extra):
    out = {"check": name, "status": status, "detail": detail}
    out.update(extra)
    return out


def ready(checks, strict=False):
    bad = (FAIL, WARN) if strict else (FAIL,)
    return not any(c["status"] in bad for c in checks)


def _number(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _clean(facts):
    """A node's facts with the parts read here in the shape they should have,
    or None when they are no object at all. They come from another machine: a
    value is taken for what it is only where it has the expected shape, and
    one that has not is left out, not crashed on."""
    if not isinstance(facts, dict):
        return None
    out = dict(facts)
    raw = facts.get("interfaces")
    out["interfaces"] = [
        dict(ifc, ips=[a for a in (ifc["ips"] if isinstance(ifc.get("ips"), list) else [])
                       if isinstance(a, dict) and isinstance(a.get("ip"), str)])
        for ifc in (raw if isinstance(raw, list) else []) if isinstance(ifc, dict) and isinstance(ifc.get("name"), str)]
    raw = facts.get("transports")
    out["transports"] = {}
    for key, t in (raw.items() if isinstance(raw, dict) else ()):
        if isinstance(t, dict):
            out["transports"][key] = {k: v for k, v in t.items() if k != "params" or isinstance(v, dict)}
    return out


def _route(r):
    out = dict(r, **{k: _number(r.get(k)) for k in ("gbps_a2b", "gbps_b2a", "rtt_tcp_ms", "latency_us")})
    out.update({k: r.get(k) if isinstance(r.get(k), str) else None  # what routes are matched and named by
                for k in ("a_node", "b_node", "a_iface", "b_iface")})
    out["errors"] = r["errors"] if isinstance(r.get("errors"), list) else []
    return out


def table(links):
    """A links table with every pair and route in the shape the checks read,
    or None when it is no table. A pair or a route that is not is left out,
    as is a route without its two addresses; a measurement that is no number
    counts as not measured; a pinned route that is none of the pair's routes
    is no pin."""
    if not isinstance(links, dict) or not isinstance(links.get("pairs"), list):
        return None
    pairs = []
    for p in links["pairs"]:
        if not (isinstance(p, dict) and isinstance(p.get("a"), str) and isinstance(p.get("b"), str)):
            continue
        routes = [_route(r) for r in (p["routes"] if isinstance(p.get("routes"), list) else [])
                  if isinstance(r, dict) and isinstance(r.get("a_ip"), str) and isinstance(r.get("b_ip"), str)]
        pin = p["pinned"] if isinstance(p.get("pinned"), dict) else None
        pairs.append(dict(p, routes=routes, pinned=next((r for r in routes if _same(r, pin)), None),
                          tb_xdma=p["tb_xdma"] if isinstance(p.get("tb_xdma"), dict) else None))
    return dict(links, pairs=pairs)


def _facts(nodes):
    """{name: facts} of the nodes whose agent answered with facts."""
    out = {}
    for name, d in sorted((nodes or {}).items()):
        facts = _clean(d.get("facts")) if isinstance(d, dict) else None
        if facts:
            out[name] = facts
    return out


def _network(facts, ip):
    """The subnet ``ip`` sits in on this node, or None when no interface there holds it with a prefix. A prefix
    of 0 is how an agent says it does not know one."""
    for ifc, addr in probe.iface_ips(facts):
        if addr == ip:
            prefix = next((a.get("prefix") for a in ifc.get("ips", []) if a.get("ip") == ip), None)
            try:
                return ipaddress.ip_network("%s/%d" % (ip, int(prefix)), strict=False) if prefix else None
            except (ValueError, TypeError):
                return None
    return None


def _speed(facts, name):
    return next((ifc.get("speed_mbps") for ifc in (facts or {}).get("interfaces", []) if ifc.get("name") == name),
                None)


def _route_name(r):
    return "%s %s -> %s %s" % (r.get("a_iface"), r.get("a_ip"), r.get("b_iface"), r.get("b_ip"))


def _same(r, other):
    return bool(other) and (r.get("a_ip"), r.get("b_ip")) == (other.get("a_ip"), other.get("b_ip"))


def strangers(facts_by_name):
    """Hosts cabled to a node over Thunderbolt that are none of the nodes
    reporting their ids: [{"node", "bus_name", "unique_id"}]."""
    known = {u for f in facts_by_name.values() for u in (tbx.bus_of(f) or {}).get("local_uuids", [])}
    out = []
    for name, f in sorted(facts_by_name.items()):
        for p in (tbx.bus_of(f) or {}).get("peers", []):
            if p.get("unique_id") and p["unique_id"] not in known:
                out.append({"node": name, "bus_name": p.get("name"), "unique_id": p["unique_id"]})
    return out


def shared_networks(facts):
    """Networks that more than one Thunderbolt interface of this node has an address in: [(network, [interface
    names])], the widest network of each group. A cable reaches one machine, and a kernel sends what is for a
    network out of one interface, so of two cables in one network only one carries it."""
    held = []
    for ifc in (facts or {}).get("interfaces", []):
        if not isinstance(ifc, dict) or not ifc.get("thunderbolt"):
            continue
        for addr in ifc.get("ips", []):
            net = _network(facts, addr.get("ip"))
            if net is not None:
                held.append((net, ifc.get("name")))
    groups = []
    for net, name in sorted(held, key=lambda h: (h[0].prefixlen, str(h[0]), str(h[1]))):  # widest first
        group = next((g for g in groups if net.overlaps(g[0])), None)
        if group is None:
            groups.append((net, [name]))
        elif name not in group[1]:
            group[1].append(name)
    return [(net, sorted(names)) for net, names in groups if len(names) > 1]


def _shared_note(facts, iface):
    """The words for a link that carried nothing, when its interface on this Linux node shares its network with
    another cable of the node: the likely cause, said as what is known."""
    if (facts or {}).get("os") != "Linux":
        return None
    for net, names in shared_networks(facts):
        if iface in names:
            return "%s has %s in one network, %s, and sends what is for it out of one of them only" % (
                facts.get("name"), " and ".join(names), net)
    return None


def direct_routes(pair, fa, fb, cable=None):
    """The pair's routes that are a link of their own between the two nodes:
    both ends on the Thunderbolt bus or both on an active RDMA port, with
    addresses in one subnet, or both ends in a subnet that holds two hosts.
    [(route, kind, sure)]: kind is "rdma", "thunderbolt" or "point-to-point";
    ``sure`` is False when the subnet is link-local and nothing else places
    the link between these two, so that only an answer counts."""
    cable = cable or tbx.pair_cable(fa, fb)
    out = []
    for r in pair.get("routes", []):
        na, nb = _network(fa, r.get("a_ip")), _network(fb, r.get("b_ip"))
        if na is None or na != nb:
            continue
        kind = "rdma" if r.get("rdma_capable") else ("thunderbolt" if r.get("thunderbolt") else (
            "point-to-point" if na.prefixlen >= 30 else None))
        if not kind:
            continue
        sure = na.prefixlen >= 30 or not na.subnet_of(LINK_LOCAL)
        if not sure and kind == "thunderbolt":
            if cable["cabled"] is False:
                continue  # each has a Thunderbolt interface, to some other host
            sure = cable["cabled"] is True
        out.append((r, kind, sure))
    return out


def control_route(pair):
    """The route a ``tbxdma_transport.Link`` between the pair should run its
    TCP channel on: the fastest measured route that is not on the Thunderbolt
    bus; failing that, one off the bus that answered (wired before Wi-Fi,
    then by round trip); failing that, the pin if revalidated against the
    route rows. The cable's own network interface goes away with the cable, and the link's fallback is
    that TCP channel: on any other route a pulled cable costs the cable only.
    A route that answered counts though it has no measured speed: the probe
    measures Wi-Fi only for a pair with nothing better, and a pair with a
    cable has, so two laptops on Wi-Fi and a cable have no other measured
    route, and still have one that outlives the cable."""
    off = [r for r in pair.get("routes", []) if not r.get("thunderbolt") and probe.usable(r)]
    measured = probe.rank_routes(off)
    if measured:
        return measured[0]
    answered = sorted((r for r in off if r.get("rtt_tcp_ms") is not None),
                      key=lambda r: (not r.get("eligible_for_decode"), r["rtt_tcp_ms"]))
    return answered[0] if answered else probe.current_pin(pair)


def carriers(pair):
    """What the measured table lets each kind of traffic between a pair ride:
    {"hop", "bulk"}. ``hop`` is "rocev2" when the pinned route passes
    ``roce_transport.prefer_roce`` (what the joint engine asks before it uses
    RDMA), else "tcp", or None without a pinned route. ``bulk`` is "tb_xdma"
    when the pair is eligible and not known to lack a cable, else "tcp".
    Nothing in the engines routes through tb_xdma yet: that entry says what
    a caller that opens a ``tbxdma_transport.Link`` between the two would
    get, subject to the handshake."""
    pin = pair.get("pinned")
    tb = pair.get("tb_xdma") or {}
    return {"hop": None if not pin else ("rocev2" if prefer_roce(pin, ROCE_MAX_US) else "tcp"),
            "bulk": None if not pin else ("tb_xdma" if tb.get("eligible") and tb.get("cabled") is not False
                                          else "tcp")}


# ---- the checks ---------------------------------------------------------------

def _node_checks(nodes, facts, links):
    checks = []
    for name, d in sorted((nodes or {}).items()):
        if name not in facts:
            why = d.get("error") if isinstance(d, dict) else None
            if isinstance(d, dict) and d.get("facts"):
                why = "what it sent as its facts is no object"
            checks.append(_check("facts", FAIL, "the agent did not answer%s: its links cannot be checked"
                                 % (" (%s)" % why if why else ""), node=name))
    for name, f in facts.items():
        odd = [p for p in (tbx.bus_of(f) or {}).get("peers", []) if p.get("rx_lanes") and (
            p.get("rx_lanes") != p.get("tx_lanes") or p.get("rx_speed") != p.get("tx_speed")
            or p["rx_lanes"] == "1")]
        if odd:
            checks.append(_check("thunderbolt-lanes", WARN, "one lane or uneven directions on %s: check the cable"
                                 % ", ".join("%s (%s x %s in, %s x %s out)" % (
                                     p.get("name"), p.get("rx_speed"), p.get("rx_lanes"), p.get("tx_speed"),
                                     p.get("tx_lanes")) for p in odd), node=name))
    for name, f in facts.items():
        # Observed on Linux only (three network namespaces, 7.0.14): the machine on the cable whose route has the
        # higher metric is reached neither way at its address in the shared network.
        for net, names in shared_networks(f) if f.get("os") == "Linux" else []:
            checks.append(_check("addresses", WARN, "%s each have an address in %s: this machine sends what is for "
                                 "that network out of one of them only, so a machine on another of these cables is "
                                 "not reached there. Give each cable a network of its own "
                                 "(docs/thunderbolt-boltlink.md)" % (" and ".join(names), net), node=name))
    unknown = {}
    for s in strangers(facts):
        unknown.setdefault(s["node"], []).append(s)
    for node, hosts in unknown.items():
        # a node that reports no ids cannot be matched by id; one with a Thunderbolt route here that carried
        # traffic is on the other end of some cable of this node
        silent = sorted(n for n, f in facts.items() if n != node and not (tbx.bus_of(f) or {}).get("local_uuids")
                        and any(r.get("thunderbolt") and probe.measured_gbps(r) > 0
                                for p in (links or {}).get("pairs", []) if {p.get("a"), p.get("b")} == {n, node}
                                for r in p.get("routes", [])))
        if silent and len(silent) < len(hosts):
            # Each such node is one host, and stands in for one. It used to stand in for every host on the bus
            # that nothing accounted for, so a machine cabled here whose agent was down went unreported as soon
            # as a Mac was cabled here too. Which of the hosts is the Mac the facts do not say.
            checks.append(_check("thunderbolt-guest", WARN, "%d hosts on its Thunderbolt bus are no nodes that "
                                 "report their ids (%s); %s, which reports no ids and has a Thunderbolt route here "
                                 "that carried traffic, can be %d of them: the other %d has not joined or its agent "
                                 "is down" % (len(hosts), ", ".join("%s: id %s" % (s["bus_name"], s["unique_id"])
                                                                    for s in hosts), " or ".join(silent),
                                              len(silent), len(hosts) - len(silent)), node=node))
            continue
        for s in hosts:
            where = "the host at %s of its Thunderbolt bus (id %s) is no node that reports that id" % (
                s["bus_name"], s["unique_id"])
            if silent:
                checks.append(_check("thunderbolt-guest", OK, "%s; %s reports no ids and has a Thunderbolt route "
                                     "here that carried traffic: taken to be that host" % (where, " or ".join(silent)),
                                     node=node))
            else:
                checks.append(_check("thunderbolt-guest", WARN, "%s: it has not joined or its agent is down"
                                     % where, node=node))
    return checks


def _direct_checks(pair, fa, fb, cable):
    checks, names = [], (pair["a"], pair["b"])
    pin = pair.get("pinned")
    found = direct_routes(pair, fa, fb, cable)
    # In 169.254.0.0/16 every Thunderbolt interface of one node shares the subnet with every one of the other, and
    # facts without "tb_peer" (macOS, an older agent) do not say which interface sits on which cable. Where they
    # do, `probe` leaves one Thunderbolt route a cable and this is moot. Such routes of a pair are judged together: once
    # one of them carried traffic the cable is accounted for and the rest are combinations across cables; when
    # none did, that is one fault, reported once.
    loose = [r for r, kind, _ in found if kind == "thunderbolt"
             and _network(fa, r.get("a_ip")).prefixlen < 30 and _network(fa, r.get("a_ip")).subnet_of(LINK_LOCAL)]
    accounted, told = any(probe.measured_gbps(r) > 0 for r in loose), False
    for r, kind, sure in found:
        what = "the %s link %s" % ({"thunderbolt": "Thunderbolt", "rdma": "RDMA"}.get(kind, kind), _route_name(r))
        carried = probe.measured_gbps(r) > 0
        if not carried:
            shared = any(r is x for x in loose)
            if shared and (accounted or told):
                continue
            if not sure and r.get("rtt_tcp_ms") is None:
                continue  # link-local, and nothing answered: not evidence of a link between these two
            told = told or shared
            others = len(loose) - 1 if shared else 0
            why = (_shared_note(fa, r.get("a_iface")) or _shared_note(fb, r.get("b_iface"))) if (
                kind == "thunderbolt") else None
            checks.append(_check("direct-link", FAIL, "%s did not carry traffic both ways%s%s: the pair is on %s%s" % (
                what, " (%s)" % "; ".join(str(e) for e in r["errors"]) if r.get("errors") else "",
                ", nor did the %d other Thunderbolt route(s) between them in that subnet" % others if others else "",
                _route_name(pin) if pin else "no route at all", "; " + why if why else ""), pair=names))
            continue
        notes = []
        sa, sb = _speed(fa, r.get("a_iface")), _speed(fb, r.get("b_iface"))
        if sa and sb and sa != sb:
            notes.append("the two ends report different speeds (%s and %s Mb/s)" % (sa, sb))
        if not _same(r, pin):
            notes.append("it is not the pinned route (%.2f Gb/s against %.2f on %s)" % (
                probe.measured_gbps(r), probe.measured_gbps(pin or {}), _route_name(pin or {})))
        checks.append(_check("direct-link", WARN if notes else OK, "%s carried %.2f Gb/s%s"
                             % (what, probe.measured_gbps(r), "; " + "; ".join(notes) if notes else ""), pair=names))
    return checks


def _rdma_checks(pair):
    checks, names = [], (pair["a"], pair["b"])
    pin = pair.get("pinned")
    for r in pair.get("routes", []):
        if not r.get("rdma_capable") or r.get("rtt_tcp_ms") is None:
            continue  # an RDMA route that did not answer is the direct-link check's to report
        where = _route_name(r)
        verify = r.get("roce_verify")
        if verify != "verified":
            checks.append(_check("rdma", WARN, "%s is not verified (%s): hops stay on TCP" % (
                where, verify or "no verify transfer was run: probe again"), pair=names))
        elif not prefer_roce(r, ROCE_MAX_US):
            checks.append(_check("rdma", WARN, "%s is verified but its hop took %s us, over the %d us bound: hops stay "
                                 "on TCP" % (where, r.get("latency_us"), ROCE_MAX_US), pair=names))
        elif not _same(r, pin):
            checks.append(_check("rdma", WARN, "%s is verified (%s us) but is not the pinned route, and only the "
                                 "pinned route is offered to the engine: hops stay on TCP"
                                 % (where, r.get("latency_us")), pair=names))
        else:
            checks.append(_check("rdma", OK, "%s is verified by a transfer each way: hop %s us, path MTU %s"
                                 % (where, r.get("latency_us"), r.get("path_mtu")), pair=names))
    return checks


def _boltlink_check(pair, cable, fa, fb, *, eligible=None):
    """The cable and the module as the two nodes report them now. What the table recorded of either when it
    was measured is the drift check's to compare."""
    tb = tbx.pair_eligible(fa, fb) if eligible is None else eligible
    names = (pair["a"], pair["b"])
    ends = " (%s on %s, %s on %s)" % (cable["a_device"], names[0], cable["b_device"], names[1]) \
        if cable["a_device"] and cable["b_device"] else ""
    one_sided = cable["cabled"] and not (cable["a_sees_b"] and cable["b_sees_a"])
    if cable["cabled"] and tb.get("eligible"):
        note = tb.get("warning") or (cable["reason"] if one_sided else None)
        return _check("boltlink", WARN if note else OK, "a Thunderbolt cable joins them and tb_xdma can use it%s%s"
                      % (ends, "; " + note if note else ""), pair=names)
    if cable["cabled"]:
        return _check("boltlink", WARN, "a Thunderbolt cable joins them but tb_xdma cannot use it (%s): the pair "
                      "stays on TCP%s" % (tb.get("reason"), "; " + cable["reason"] if one_sided else ""), pair=names)
    if not tb.get("eligible"):
        return None  # no cable seen and no device pair: nothing to say
    if cable["cabled"] is False:
        return _check("boltlink", SKIP, "each has a tb_xdma link, to another host: %s" % cable["reason"], pair=names)
    return _check("boltlink", WARN, "both report a usable tb_xdma device but %s, so sysfs cannot place a cable "
                  "between them: the handshake's nonce probe decides" % cable["reason"], pair=names)


def _control_check(pair):
    tb, names = pair.get("tb_xdma") or {}, (pair["a"], pair["b"])
    if not (tb.get("eligible") and tb.get("cabled") is not False):
        return None
    route = control_route(pair)
    if route is None:
        return _check("control-channel", WARN, "no usable TCP route for the tb_xdma link's control channel",
                      pair=names)
    if not route.get("thunderbolt"):
        if route.get("eligible_for_decode"):
            return _check("control-channel", OK, "a tb_xdma link's TCP channel can ride %s, which a pulled cable "
                          "leaves standing" % _route_name(route), pair=names)
        return _check("control-channel", WARN, "the only route off the cable is %s (%s): a tb_xdma link's TCP "
                      "channel on it outlives a pulled cable, and every message's head and confirmation ride it"
                      % (_route_name(route), route.get("media")), pair=names)
    return _check("control-channel", WARN, "the Thunderbolt cable is the pair's only link that answered: a tb_xdma "
                  "link's TCP channel would ride it, and pulling the cable would end the link, not move it to TCP",
                  pair=names)


def _drift_checks(pair, fa, fb, cable):
    """Where the stored table no longer describes the nodes as they report themselves now."""
    checks, names = [], (pair["a"], pair["b"])
    pin = pair.get("pinned")
    if pin:
        gone, moved = [], []
        for side, node, facts in (("a", names[0], fa), ("b", names[1], fb)):
            ip, iface = pin.get(f"{side}_ip"), pin.get(f"{side}_iface")
            owners = [i.get("name") for i, addr in probe.iface_ips(facts) if addr == ip]
            if not owners:
                gone.append(f"{ip} on {node}")
            elif iface and iface not in owners:
                moved.append(f"{ip} on {node} is no longer on {iface}")
        if gone:
            checks.append(_check("drift", FAIL, "links.json pins a route whose address is gone (%s): probe again"
                                 % ", ".join(gone), pair=names))
        if moved:
            checks.append(_check("drift", FAIL, "links.json pins a route whose address has moved (%s): probe again"
                                 % ", ".join(moved), pair=names))
        if not gone and not moved and pin.get("rdma_capable"):
            off = [node for node, f, name in ((names[0], fa, pin.get("a_iface")), (names[1], fb, pin.get("b_iface")))
                   if not any(i.get("name") == name and i.get("rdma") for i in f.get("interfaces", []))]
            if off:
                checks.append(_check("drift", WARN, "the pinned route was measured over an RDMA port that %s no "
                                     "longer reports as active: probe again" % " and ".join(off), pair=names))
    tb = pair.get("tb_xdma") or {}
    if tb.get("cabled") and not cable["cabled"]:
        checks.append(_check("drift", WARN, "links.json was measured with a Thunderbolt cable between them and now "
                             "%s: probe again" % cable["reason"], pair=names))
    elif tb.get("eligible"):
        now = tbx.pair_eligible(fa, fb)
        if not now["eligible"]:
            checks.append(_check("drift", WARN, "tb_xdma could carry the pair when links.json was measured and "
                                 "cannot now (%s): probe again" % now["reason"], pair=names))
    return checks


def _route_key(r):
    return frozenset(((r.get("a_node"), r.get("a_ip")), (r.get("b_node"), r.get("b_ip"))))


def against_baseline(baseline, links):
    """The links of a table saved when the cluster was as built, held against
    the table measured now. Watched in the baseline: every Thunderbolt or RDMA
    route that carried traffic, every pinned route, and every pair tb_xdma
    could carry."""
    checks = []
    now = {frozenset((p.get("a"), p.get("b"))): p for p in (links or {}).get("pairs", [])}
    for old in (baseline or {}).get("pairs", []):
        names = (old.get("a"), old.get("b"))
        old_pin = planner.pinned_route({"pairs": [old]}, *names)
        watched = [r for r in old.get("routes", []) if probe.measured_gbps(r) > 0
                   and (r.get("thunderbolt") or r.get("rdma_capable") or _same(r, old_pin))]
        tb0 = old.get("tb_xdma") or {}
        could = bool(tb0.get("eligible") and tb0.get("cabled") is not False)
        cur = now.get(frozenset(names))
        if cur is None or cur.get("error"):
            if watched or could:
                checks.append(_check("baseline", FAIL, "the baseline has links between them and links.json has %s"
                                     % ("no such pair" if cur is None else "a failed probe: %s" % cur["error"]),
                                     pair=names))
            continue
        routes = {_route_key(r): r for r in cur.get("routes", [])}
        held = {_route_key(r) for r in watched}
        for r in watched:
            c = routes.get(_route_key(r)) or {}
            was, got = probe.measured_gbps(r), probe.measured_gbps(c)
            where = _route_name(r)
            if got <= 0:
                # The same link under other addresses: a cable that was pulled and put back, or a node that
                # booted, can come up with new self-assigned addresses and another interface number. A route of
                # the same kind between the two (Thunderbolt or not, RDMA or not, the same medium) that carries
                # traffic now, and is no other route the baseline holds, is that link.
                kind = ("thunderbolt", "rdma_capable")
                moved = probe.rank_routes([x for x in cur.get("routes", []) if _route_key(x) not in held
                                           and x.get("media") == r.get("media")
                                           and all(bool(x.get(k)) == bool(r.get(k)) for k in kind)])
                if moved:
                    c, got = moved[0], probe.measured_gbps(moved[0])
                    held.add(_route_key(c))
                    where = "%s, now %s," % (where, _route_name(c))
            if got <= 0:
                checks.append(_check("baseline", FAIL, "%s carried %.2f Gb/s in the baseline and carries nothing now%s"
                                     % (where, was, " (%s)" % "; ".join(str(e) for e in c["errors"])
                                        if c.get("errors") else ""), pair=names))
            elif got < was * SLOW:
                checks.append(_check("baseline", WARN, "%s carries %.2f Gb/s, under half the baseline's %.2f"
                                     % (where, got, was), pair=names))
            elif prefer_roce(r, ROCE_MAX_US) and not prefer_roce(c, ROCE_MAX_US):
                checks.append(_check("baseline", WARN, "%s was a verified RoCE path in the baseline and is not now "
                                     "(%s; hop %s us): hops stay on TCP" % (where, c.get("roce_verify") or "no verify "
                                                                            "transfer was run", c.get("latency_us")),
                                     pair=names))
            else:
                checks.append(_check("baseline", OK, "%s carries %.2f Gb/s (baseline %.2f)" % (where, got, was),
                                     pair=names))
        if could:
            tb1 = cur.get("tb_xdma") or {}
            if tb1.get("eligible") and tb1.get("cabled") is not False:
                checks.append(_check("baseline", OK, "tb_xdma can carry the pair, as in the baseline", pair=names))
            else:
                gone = tb1.get("cabled") is False or (tb0.get("cabled") and not tb1.get("cabled"))
                checks.append(_check("baseline", FAIL if gone else WARN, "tb_xdma could carry the pair in the "
                                     "baseline and cannot now (%s)" % (
                                         (tb1.get("cable") if gone else tb1.get("reason"))
                                         or "the pair's tb_xdma state is not recorded"), pair=names))
    return checks


def _pair_checks(facts, links):
    checks, summary = [], []
    by_pair = {frozenset((p.get("a"), p.get("b"))): p for p in (links or {}).get("pairs", [])}
    names = list(facts)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pair = by_pair.get(frozenset((a, b)))
            if pair is None:
                checks.append(_check("probed", FAIL, "not in links.json: run omarchy-cluster probe", pair=(a, b)))
                continue
            if pair.get("error"):
                checks.append(_check("probed", FAIL, "the probe failed: %s" % pair["error"], pair=(a, b)))
                continue
            # the table's a and b may be the other way round: every route in it reads a -> b
            fa, fb = facts[pair["a"]], facts[pair["b"]]
            cable = tbx.pair_cable(fa, fb)
            pin = planner.pinned_route({"pairs": [pair]}, a, b)
            pair = dict(pair, pinned=pin)
            if not pin:
                checks.append(_check("route", FAIL, "no route carried traffic both ways (%d tried)"
                                     % len(pair.get("routes", [])), pair=(pair["a"], pair["b"])))
            else:
                slow = not pin.get("eligible_for_decode")
                checks.append(_check("route", WARN if slow else OK, "pinned %s %s, %.2f Gb/s%s" % (
                    pin.get("media"), _route_name(pin), probe.measured_gbps(pin),
                    ": only Wi-Fi or overlay routes carried traffic" if slow else ""), pair=(pair["a"], pair["b"])))
            checks += _direct_checks(pair, fa, fb, cable)
            checks += _rdma_checks(pair)
            eligible = tbx.pair_eligible(fa, fb)
            # Fresh facts can rule out a stored carrier, but do not certify a
            # new one. Keep the original row for the drift comparison.
            live_pair = pair
            if not eligible["eligible"] or cable["cabled"] is False:
                live_pair = dict(pair, tb_xdma={"eligible": False})
            checks += [c for c in (_boltlink_check(pair, cable, fa, fb, eligible=eligible), _control_check(live_pair)) if c]
            checks += _drift_checks(pair, fa, fb, cable)
            summary.append({"a": pair["a"], "b": pair["b"], "cabled": cable["cabled"],
                            "pinned": None if not pin else {
                                "media": pin.get("media"), "a_iface": pin.get("a_iface"), "b_iface": pin.get("b_iface"),
                                "gbps": probe.measured_gbps(pin)}, **carriers(live_pair)})
    return checks, summary


def _cluster_checks(facts, links, pair_checks):
    checks = []
    links = links or {"pairs": []}
    gone = sorted({n for p in links.get("pairs", []) for n in (p.get("a"), p.get("b"))} - set(facts))
    if gone:
        checks.append(_check("stale", WARN, "links.json names %s, not found now: probe again once the nodes are "
                             "settled" % ", ".join(str(n) for n in gone)))
    names = list(facts)
    if len(names) < 2:
        checks.append(_check("connected", SKIP, "fewer than two nodes answered"))
        return checks
    # A failed probe or a stale pinned address cannot be an edge, even if the old pin is still in the table.
    unavailable = {frozenset(c["pair"]) for c in pair_checks
                   if c["status"] == FAIL and c["check"] in ("probed", "drift")}
    links = {"pairs": [p for p in links.get("pairs", []) if frozenset((p["a"], p["b"])) not in unavailable]}
    groups = {n: {n} for n in names}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if planner.pinned_route(links, a, b) and groups[a] is not groups[b]:
                merged = groups[a] | groups[b]
                for n in merged:
                    groups[n] = merged
    parts = sorted({frozenset(g) for g in groups.values()}, key=lambda g: sorted(g))
    if len(parts) > 1:
        checks.append(_check("connected", FAIL, "no pinned route joins these groups: %s"
                             % " | ".join(", ".join(sorted(g)) for g in parts)))
        return checks
    checks.append(_check("connected", OK, "every node reaches every other over pinned routes"))
    if len(names) < 3:
        return checks
    order = planner.order_ring_by_links(names, links)
    hops = planner.ring_hops(links, order)
    if min(hops) <= 0:
        checks.append(_check("ring", WARN, "no order of all %d nodes closes a ring: a hop of every order has no "
                             "pinned route" % len(names), order=order))
    else:
        weak = hops.index(min(hops))
        checks.append(_check("ring", OK, "%s closes; weakest hop %s -> %s at %.2f Gb/s" % (
            " -> ".join(order + order[:1]), order[weak], order[(weak + 1) % len(order)], hops[weak]),
            order=order, hops=hops))
    return checks


def check(nodes, links, baseline=None, strict=False):
    """All the checks, as one report. ``nodes`` is what ``discover.discover_nodes`` returns ({name: {"facts",
    "error", ...}}); ``links`` is probe's table, or None when there is none yet; ``baseline`` is a table saved
    when the cluster was as built, or None. ``strict`` makes a warning count against ``ready``."""
    facts = _facts(nodes)
    given, links, baseline = links, table(links), table(baseline)
    checks = _node_checks(nodes, facts, links)
    if given is not None and links is None:
        checks.append(_check("probed", FAIL, "links.json is not a links table: run omarchy-cluster probe"))
    pair_checks, summary = _pair_checks(facts, links)
    checks += pair_checks + (against_baseline(baseline, links) if baseline else []) + _cluster_checks(facts, links, pair_checks)
    return {"schema": SCHEMA, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "links_generated": (links or {}).get("generated"),
            "baseline_generated": (baseline or {}).get("generated"), "nodes": sorted(nodes or {}),
            "strict": bool(strict), "ready": ready(checks, strict), "checks": checks, "pairs": summary}


def format_report(report, strict=None):
    strict = report.get("strict", False) if strict is None else strict
    def scope(c):
        if c.get("pair"):
            return "%s <-> %s" % tuple(c["pair"])
        return c.get("node") or "cluster"
    width = max([len(scope(c)) for c in report["checks"]] + [7])
    lines = ["link discovery: %d node(s), links.json %s%s" % (
        len(report["nodes"]), report.get("links_generated") or "missing",
        ", baseline %s" % report["baseline_generated"] if report.get("baseline_generated") else "")]
    lines += ["  %-4s %-17s %-*s  %s" % (c["status"], c["check"], width, scope(c), c["detail"])
              for c in report["checks"]]
    for p in report["pairs"]:
        lines.append("  %s <-> %s: hops ride %s, bulk rides %s%s" % (
            p["a"], p["b"], p["hop"] or "nothing", p["bulk"] or "nothing",
            "" if p["cabled"] is None else (", Thunderbolt cable" if p["cabled"] else ", no Thunderbolt cable")))
    bad = [c for c in report["checks"] if c["status"] in ((FAIL, WARN) if strict else (FAIL,))]
    lines.append("LINKS AS DISCOVERED" if not bad else "NOT AS DISCOVERED: " + "; ".join(
        "%s (%s)" % (c["check"], scope(c)) for c in bad))
    return "\n".join(lines)
