"""RoCE verify when the receiving agent is late, slow or never answers.

A probe proves an RDMA route with one small transfer each way through the two agents and records a latency for
it; ``prefer_roce`` lets hops use the route only at or under 50 us. The latency used to be the sender's wait for
the *receiving agent's* ack. That agent is started 0.3 s ahead of the sender and its receive loop sleeps 1 ms
between polls by then, so the number was mostly that sleep and how busy the receiving host was. Here:

- the sender times one RDMA WRITE by itself (post to completion: the link, nothing of the other host's software)
  and the probe uses that; the ack wait is kept beside it as what it is;
- a send whose receiver never acks gives the agent back after the caller's own ``seconds``. The agent holds its
  RoCE lock while it sends, and with no bound that was every listen, arm and go on the agent for 600 s.

No adapter is involved: the scripted shim below says what each WRITE costs and a clock run by hand says when.
"""
import json
import os
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hetero import Cluster, status
from omarchy_cluster import agent
from omarchy_cluster import link_discovery as ld
from omarchy_cluster import probe
from omarchy_cluster import roce_transport as rt
from omarchy_cluster import token as cluster_token

TOKEN = "late-peer-token"
QP_KEYS = ("qp_num", "psn", "gid", "rkey", "vaddr", "buf_len", "path_mtu")


# -- the transport: two timings, kept apart --

class Clock:
    """roce_transport's clock, run by hand: reading it costs 0.1 us and a sleep takes exactly what it asks."""

    def __init__(self):
        self.now, self.slept = 50.0, []

    def monotonic(self):
        self.now += 1e-7
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


class Scripted(rt.FakeShim):
    """A sender's adapter with a script: what each WRITE costs before the call returns (the far adapter's
    acknowledgement), and how long after a chunk's flag the far *process* writes its ack into our tail."""

    def __init__(self, clock, write_costs, ack_after_s):
        super().__init__(qp=11, local_ip="169.254.1.1")
        self.clock, self.write_costs, self.ack_after_s = clock, list(write_costs), ack_after_s
        self.flagged_at, self.acked, self.ack_off = None, 0, None

    def post_write_to(self, dst_off, src_off, n):
        super().post_write_to(dst_off, src_off, n)
        self.clock.now += self.write_costs.pop(0)
        if n == 4:
            self.flagged_at = self.clock.now

    def read(self, off, n):
        if off == self.ack_off and self.flagged_at is not None and self.clock.now >= self.flagged_at + self.ack_after_s:
            self.acked, self.flagged_at = self.acked + 1, None
            self.wire[off:off + 4] = struct.pack("<I", self.acked)
        return super().read(off, n)


def scripted_sender(monkeypatch, tmp_path, write_costs, ack_after_s, size=256):
    clock = Clock()
    monkeypatch.setattr(rt, "time", clock)
    shim = Scripted(clock, write_costs, ack_after_s)
    shim.open()
    link = rt.RoceLink(shim, "sender", local_ip="169.254.1.1")
    shim.ack_off = link.ack_off
    far = rt.FakeShim(qp=22, local_ip="169.254.1.2")
    far.open()
    link.connect(rt.RoceLink(far, "receiver", local_ip="169.254.1.2").info)
    path = tmp_path / "payload"
    path.write_bytes(os.urandom(size))
    return link, clock, str(path)


def test_the_write_is_timed_by_itself_and_a_receiver_asleep_between_polls_is_not_in_it(monkeypatch, tmp_path):
    # the data WRITE costs 12 us, the flag WRITE 7 us, and the far process wakes 640 us after the flag landed
    link, _clock, path = scripted_sender(monkeypatch, tmp_path, [12e-6, 7e-6], ack_after_s=640e-6)
    assert link.send_file(path, {}, deadline_s=5) == 256
    assert link.last_write_s == pytest.approx(7.1e-6, abs=0.2e-6)  # the flag WRITE and one reading of the clock
    assert 640e-6 <= link.last_ack_wait_s < 800e-6  # the far process's sleep, to the sender's own poll step
    assert link.last_write_s * 1e6 <= 50 < link.last_ack_wait_s * 1e6  # which side of prefer_roce's bound each is


def test_a_receiver_whose_queue_pair_came_up_late_costs_the_first_write_not_the_timed_one(monkeypatch, tmp_path):
    """The adapter repeats a WRITE that a queue pair was not ready for, 67 ms apart by the shim's settings
    (roce_shim.c: timeout 14). That lands on the chunk's data WRITE, which goes first; the flag WRITE after it
    crosses a path that is up."""
    link, _clock, path = scripted_sender(monkeypatch, tmp_path, [67e-3, 7e-6], ack_after_s=300e-6)
    link.send_file(path, {}, deadline_s=5)
    assert link.last_write_s == pytest.approx(7.1e-6, abs=0.2e-6)


def test_over_several_chunks_the_shortest_write_is_kept_and_the_ack_waits_add_up(monkeypatch, tmp_path):
    chunk = rt.chunk_len(1 << 20)
    costs = [40e-6, 30e-6, 40e-6, 9e-6, 40e-6, 21e-6]  # data, flag for each of three chunks
    link, _clock, path = scripted_sender(monkeypatch, tmp_path, costs, ack_after_s=200e-6, size=2 * chunk + 100)
    assert link.send_file(path, {}, deadline_s=5) == 2 * chunk + 100
    assert link.last_write_s == pytest.approx(9.1e-6, abs=0.2e-6)
    assert 590e-6 <= link.last_ack_wait_s < 700e-6  # three waits of 200 us, less the clock readings before each


def test_a_link_that_is_slow_is_still_reported_slow(monkeypatch, tmp_path):
    link, _clock, path = scripted_sender(monkeypatch, tmp_path, [200e-6, 180e-6], ack_after_s=10e-6)
    link.send_file(path, {}, deadline_s=5)
    assert link.last_write_s == pytest.approx(180.1e-6, abs=0.2e-6)  # a quick receiver does not hide a slow link


def test_an_ack_that_never_comes_ends_the_send_at_its_deadline(monkeypatch, tmp_path):
    link, clock, path = scripted_sender(monkeypatch, tmp_path, [12e-6, 7e-6], ack_after_s=1e9)
    t0 = clock.now
    with pytest.raises(rt.RoceUnavailable, match="receiver ack timeout"):
        link.send_file(path, {}, deadline_s=3.0)
    assert 3.0 <= clock.now - t0 < 3.01


def test_a_send_that_fails_leaves_no_write_time_from_the_one_before(monkeypatch, tmp_path):
    """A link is kept and used again. What it reports is of the last transfer, or nothing."""
    link, _clock, path = scripted_sender(monkeypatch, tmp_path, [12e-6, 7e-6, 12e-6, 9e-6], ack_after_s=100e-6)
    link.send_file(path, {}, deadline_s=5)
    assert link.last_write_s == pytest.approx(7.1e-6, abs=0.2e-6)
    link.shim.ack_after_s = 1e9  # the second transfer's ack never comes
    with pytest.raises(rt.RoceUnavailable, match="receiver ack timeout"):
        link.send_file(path, {}, deadline_s=1.0)
    assert link.last_write_s is None


# -- the agent --

def _req(url, method, path, body=None, timeout=20):
    req = urllib.request.Request(url + path, data=body, method=method,
                                 headers={"X-Cluster-Token": TOKEN, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _post(url, path, obj, timeout=20):
    return _req(url, "POST", path, body=json.dumps(obj).encode(), timeout=timeout)


class Polled(rt.FakeShim):
    """A receiving end that says when its owner first looks at the commit flag: the flag word is cleared and
    the receive loop is polling, so a sender let go now is not ahead of its receiver."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.polling = threading.Event()

    def read(self, off, n):
        if n == 4 and off == len(self.wire) - 4:
            self.polling.set()
        return super().read(off, n)


@pytest.fixture
def one_agent(monkeypatch, tmp_path):
    """The real Handler with a FakeShim pair behind load_shim: the first link an agent opens is the receiving
    end, the second the sending end, and a WRITE through one lands in the other's buffer. Yields the agent's
    address, its KV directory and the receiving end's shim."""
    monkeypatch.setattr(cluster_token, "read", lambda: TOKEN)
    monkeypatch.setattr(agent, "KV_DIR", str(tmp_path))
    rx, tx = Polled(qp=22, local_ip="169.254.1.2"), rt.FakeShim(qp=11, local_ip="169.254.1.1")
    rx.peer, tx.peer = tx, rx
    order = iter([rx, tx])

    def load(device_index=0):
        shim = next(order)
        shim.open(device_index)
        return shim

    monkeypatch.setattr(agent.roce_transport, "load_shim", load)
    monkeypatch.setattr(agent.Handler, "agent", SimpleNamespace(hb=SimpleNamespace(seq=0, age=lambda: 0.0),
                                                                facts=lambda: {}))
    monkeypatch.setattr(agent.Handler, "roce_armed", {})
    monkeypatch.setattr(agent.Handler, "roce_recv", {})
    monkeypatch.setattr(agent.Handler, "roce_lock", threading.Lock())
    server = ThreadingHTTPServer(("127.0.0.1", 0), agent.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield "http://127.0.0.1:%d" % server.server_port, str(tmp_path), rx
    finally:
        server.shutdown()
        server.server_close()
        rx.close()
        tx.close()


def armed_pair(url, kv_dir, name):
    with open(os.path.join(kv_dir, name), "wb") as f:
        f.write(bytes(range(256)))
    listen = _post(url, "/v1/roce-listen", {"local_ip": "169.254.1.2", "path_mtu": 1024})[1]
    arm = _post(url, "/v1/roce-arm", {"name": name, "sender_ip": "169.254.1.1", **{k: listen[k] for k in QP_KEYS}})[1]
    return listen, arm


def test_go_reports_the_write_time_beside_the_ack_wait(one_agent):
    url, kv_dir, rx = one_agent
    listen, arm = armed_pair(url, kv_dir, ".late-a")
    got = {}
    receiver = threading.Thread(target=lambda: got.update(_post(url, "/v1/roce-recv", {
        "token": listen["token"], "peer": arm, "name": ".late-a-rx", "seconds": 60}, timeout=90)[1]), daemon=True)
    receiver.start()
    assert rx.polling.wait(60), "the receiving end never began to poll"
    code, go = _post(url, "/v1/roce-go", {"name": ".late-a", "seconds": 60, **{k: listen[k] for k in QP_KEYS}},
                     timeout=90)
    receiver.join(90)
    assert code == 200 and go["bytes"] == got["bytes"] == 256
    link = agent.Handler.roce_armed[".late-a"][1][0]  # kept armed: the link that sent
    assert go["write_us"] == max(round(link.last_write_s * 1e6, 1), 0.1)  # its own WRITE time, in microseconds
    assert go["hop_us"] == round(link.last_ack_wait_s * 1e6, 1)  # and the ack wait under its old name


def test_a_go_whose_receiver_never_acks_gives_the_agent_back_in_the_callers_own_seconds(one_agent):
    url, kv_dir, _rx = one_agent
    listen, _arm = armed_pair(url, kv_dir, ".late-b")
    t0 = time.monotonic()
    code, go = _post(url, "/v1/roce-go", {"name": ".late-b", "seconds": 1, **{k: listen[k] for k in QP_KEYS}})
    took = time.monotonic() - t0
    assert (code, go["error"]) == (503, "receiver ack timeout") and 1.0 <= took < 15
    # the agent's RoCE lock is free again: the next verify on this agent is not held behind the lost one
    assert agent.Handler.roce_lock.acquire(timeout=5)
    agent.Handler.roce_lock.release()


@pytest.mark.parametrize("seconds, status_code", [("soon", 400), (float("nan"), 400), (-5, 503)])
def test_a_seconds_field_that_is_not_a_time_is_refused_and_one_too_small_is_raised(one_agent, seconds, status_code):
    """Text is a bad request, and so is NaN, which would make a deadline that never arrives. A negative wait
    is raised to the 1 s floor: the send is tried, and ends there."""
    url, kv_dir, _rx = one_agent
    listen, _arm = armed_pair(url, kv_dir, ".late-c")
    code, _go = _post(url, "/v1/roce-go", {"name": ".late-c", "seconds": seconds, **{k: listen[k] for k in QP_KEYS}})
    assert code == status_code
    assert agent.Handler.roce_lock.acquire(timeout=5)
    agent.Handler.roce_lock.release()


def test_the_receiving_side_refuses_a_wait_that_is_not_a_number_too(one_agent):
    url, kv_dir, _rx = one_agent
    listen, arm = armed_pair(url, kv_dir, ".late-d")
    code, said = _post(url, "/v1/roce-recv", {"token": listen["token"], "peer": arm, "name": ".late-d-rx",
                                               "seconds": float("nan")})
    assert (code, said["error"]) == (400, "seconds is not a number")


def test_wait_seconds_holds_a_request_to_its_bounds():
    assert agent.wait_seconds(None, 600.0, 1.0, 600.0) == 600.0  # a caller from before the field
    assert agent.wait_seconds(30, 600.0, 1.0, 600.0) == 30.0
    assert agent.wait_seconds("45.5", 60.0, 0.0, 120.0) == 45.5
    assert agent.wait_seconds(0, 600.0, 1.0, 600.0) == 1.0 and agent.wait_seconds(1e9, 600.0, 1.0, 600.0) == 600.0
    assert agent.wait_seconds(float("inf"), 60.0, 0.0, 120.0) == 120.0
    for bad in ("soon", float("nan"), [30], {}):
        with pytest.raises((ValueError, TypeError)):
            agent.wait_seconds(bad, 60.0, 0.0, 120.0)


# -- the probe --

INFO = {"qp_num": 22, "psn": 0, "gid": "00" * 10 + "ffff" + "0a000002", "rkey": 7, "vaddr": 4096,
        "buf_len": 1 << 20, "path_mtu": 1024, "gid_index": 3}
NODES = {"a": {"ip": "192.0.2.1", "port": 8025}, "b": {"ip": "192.0.2.2", "port": 8025}}


def verified(monkeypatch, go_reply):
    """probe.verify_roce on one route, with agents that answer go as `go_reply(sender_ip)` says."""
    import hashlib
    payload = bytes((i * 37 + 19) & 0xFF for i in range(probe.VERIFY_BYTES))
    asked = []

    def post(ip, port, path, body, timeout=60):
        asked.append((ip, path, body))
        if path == "/v1/roce-listen":
            return {"token": "t", **INFO}
        if path == "/v1/roce-arm":
            return dict(INFO)
        if path == "/v1/roce-recv":
            return {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        return {"bytes": len(payload), **go_reply(ip)}

    monkeypatch.setattr(probe, "post", post)
    monkeypatch.setattr(probe, "_kv_request", lambda *a, **k: {"deleted": True})
    monkeypatch.setattr(probe, "time", SimpleNamespace(sleep=lambda s: None))
    route = {"a_node": "a", "b_node": "b", "a_ip": "10.0.0.1", "b_ip": "10.0.0.2", "rdma_capable": True,
             "latency_us": None, "path_mtu": None}
    probe.verify_roce(route, NODES)
    return route, asked


def test_the_probe_takes_the_write_time_as_the_latency_and_keeps_the_ack_wait_beside_it(monkeypatch):
    late = {"192.0.2.1": {"hop_us": 612.4, "write_us": 6.9}, "192.0.2.2": {"hop_us": 1043.0, "write_us": 7.3}}
    route, asked = verified(monkeypatch, lambda ip: late[ip])
    assert (route["roce_verify"], route["latency_us"], route["roce_ack_us"]) == ("verified", 7.3, 1043.0)
    assert rt.prefer_roce(route)  # two agents that answered a millisecond late do not cost the pair its link
    goes = [body for _ip, path, body in asked if path == "/v1/roce-go"]
    assert len(goes) == 2 and all(body["seconds"] == 30 for body in goes)  # each sender is told how long to wait


def test_a_slow_link_is_not_preferred_however_quickly_its_agents_answer(monkeypatch):
    route, _ = verified(monkeypatch, lambda ip: {"hop_us": 9.0, "write_us": 180.0})
    assert (route["roce_verify"], route["latency_us"]) == ("verified", 180.0) and not rt.prefer_roce(route)


def test_an_agent_from_before_this_still_gives_its_ack_wait_and_the_slower_direction_decides(monkeypatch):
    old_and_new = {"192.0.2.1": {"hop_us": 640.0}, "192.0.2.2": {"hop_us": 700.0, "write_us": 7.0}}
    route, _ = verified(monkeypatch, lambda ip: old_and_new[ip])
    assert (route["latency_us"], route["roce_ack_us"]) == (640.0, 700.0) and not rt.prefer_roce(route)
    route, _ = verified(monkeypatch, lambda ip: {"hop_us": 6.9})  # both old, and quick: as before
    assert (route["latency_us"], route["roce_ack_us"]) == (6.9, 6.9) and rt.prefer_roce(route)


def test_a_direction_with_no_timing_at_all_still_fails_the_verify(monkeypatch):
    route, _ = verified(monkeypatch, lambda ip: {"write_us": 7.0} if ip == "192.0.2.1" else {})
    assert route["roce_verify"].startswith("failed") and route["latency_us"] is None and route["roce_ack_us"] is None
    assert not rt.prefer_roce(route)


def test_a_write_time_alone_is_enough_for_a_direction(monkeypatch):
    route, _ = verified(monkeypatch, lambda ip: {"write_us": 7.0 if ip == "192.0.2.1" else 9.5})
    assert (route["roce_verify"], route["latency_us"], route["roce_ack_us"]) == ("verified", 9.5, None)
    assert rt.prefer_roce(route)


# -- the four-node cluster: Studio and Spark on 100GbE, with agents that answer late --

def late_agents(cluster, monkeypatch, ack_us, write_us):
    """The pretend cluster's go, answering as agents that took `ack_us` to ack; `write_us` None is an agent from
    before the write time was reported."""
    def post(ip, port, path, payload, timeout=60):
        reply = cluster.post(ip, port, path, payload, timeout)
        if path == "/v1/roce-go":
            reply = dict(reply, hop_us=ack_us)
            if write_us is not None:
                reply["write_us"] = write_us
        return reply

    monkeypatch.setattr(probe, "post", post)


def studio_spark(links):
    return next(p for p in links["pairs"] if {p["a"], p["b"]} == {"studio", "spark"})


def test_studio_and_spark_keep_rdma_when_their_agents_answer_the_verify_a_millisecond_late(tmp_path, monkeypatch):
    cluster = Cluster(tmp_path).install(monkeypatch)
    late_agents(cluster, monkeypatch, ack_us=940.0, write_us=6.96)
    nodes, links = cluster.probe()
    pinned = studio_spark(links)["pinned"]
    assert (pinned["roce_verify"], pinned["latency_us"], pinned["roce_ack_us"]) == ("verified", 6.96, 940.0)
    assert ld.carriers(studio_spark(links))["hop"] == "rocev2"
    assert status(ld.check(nodes, links), "rdma", pair=("studio", "spark")) == ["ok"]


def test_with_agents_from_before_the_same_lateness_holds_the_pair_on_tcp_with_a_warning(tmp_path, monkeypatch):
    """What every pair got before: the ack wait as the latency. check-links says so; nothing breaks."""
    cluster = Cluster(tmp_path).install(monkeypatch)
    late_agents(cluster, monkeypatch, ack_us=940.0, write_us=None)
    nodes, links = cluster.probe()
    pinned = studio_spark(links)["pinned"]
    assert (pinned["roce_verify"], pinned["latency_us"]) == ("verified", 940.0)
    assert ld.carriers(studio_spark(links))["hop"] == "tcp"
    assert status(ld.check(nodes, links), "rdma", pair=("studio", "spark")) == ["warn"]
