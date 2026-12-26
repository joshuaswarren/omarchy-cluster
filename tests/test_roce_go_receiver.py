"""/v1/roce-go writes into the memory of the receiver that asked, and of no other.

One prefill agent keeps the links it armed, so that a repeat hop costs one POST. Several decode hosts can hold such a
link at the same time. These tests run the real agent Handler with one FakeShim pair per decode host: a WRITE through a
host's sending link lands in that host's buffer, whatever name the go carried."""
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from omarchy_cluster import agent, roce_transport
from omarchy_cluster import token as cluster_token

TOKEN = "roce-go-receiver-test"


def _post(url, path, payload):
    req = urllib.request.Request(url + path, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "X-Cluster-Token": TOKEN})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


class DecodeHost:
    """A decode host: the receiving link it keeps between hops, and the sending shim that the agent opens for it."""

    def __init__(self, fleet, qp):
        self.url, self.tmp = fleet.url, fleet.tmp
        self.tx, self.rx = roce_transport.FakeShim(qp=qp), roce_transport.FakeShim(qp=qp + 1)
        self.tx.peer, self.rx.peer = self.rx, self.tx
        self.tx.open()
        self.rx.open()
        self.link = roce_transport.RoceLink(self.rx, "receiver")
        self.fleet = fleet

    def arm(self, name):
        self.fleet.shims.append(self.tx)
        code, reply = _post(self.url, "/v1/roce-arm", {"name": name, "sender_ip": "169.254.162.106", **self.link.info})
        assert code == 200, reply
        self.link.connect(reply)

    def go(self, name):
        """One hop with the link as it is. Returns the agent's status code and the bytes this host received."""
        out, abort = self.tmp / ("%d-%s" % (self.rx.qp_num(), name)), threading.Event()
        self.link.recv_arm()

        def receive():
            try:
                self.link.recv_file(str(out), 20.0, abort=abort)
            except roce_transport.RoceUnavailable:
                pass  # aborted below: the agent refused the hop

        receiver = threading.Thread(target=receive, daemon=True)
        receiver.start()
        code, _reply = _post(self.url, "/v1/roce-go", {"name": name, "go": True, "seconds": 1, **self.link.info})
        if code != 200:
            abort.set()
        receiver.join(25)
        assert not receiver.is_alive()
        return code, out.read_bytes() if out.exists() else None

    def memory(self):
        return bytes(self.rx.wire)


@pytest.fixture
def fleet(monkeypatch, tmp_path):
    """The prefill agent on an ephemeral port, with four slot files that name themselves."""
    kv = tmp_path / "kv"
    kv.mkdir()
    for name in ("one", "two", "three", "four"):
        (kv / name).write_bytes(b"slot " + name.encode())
    shims = []
    monkeypatch.setattr(cluster_token, "read", lambda: TOKEN)
    monkeypatch.setattr(agent, "KV_DIR", str(kv))
    monkeypatch.setattr(roce_transport, "load_shim", lambda: shims.pop(0) if shims else None)
    monkeypatch.setattr(agent.Handler, "agent", SimpleNamespace(hb=SimpleNamespace(seq=0, age=lambda: 0.0),
                                                                facts=lambda: {}))
    monkeypatch.setattr(agent.Handler, "roce_armed", {})
    monkeypatch.setattr(agent.Handler, "roce_lock", threading.Lock())
    server = ThreadingHTTPServer(("127.0.0.1", 0), agent.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield SimpleNamespace(url="http://127.0.0.1:%d" % server.server_port, tmp=tmp_path, shims=shims)
    finally:
        server.shutdown()
        server.server_close()


def test_the_repeat_hop_of_a_second_receiver_reaches_that_receiver(fleet):
    first, second = DecodeHost(fleet, 10), DecodeHost(fleet, 20)
    first.arm("one")
    assert first.go("one") == (200, b"slot one")
    second.arm("two")
    assert second.go("two") == (200, b"slot two")
    before = first.memory()
    assert second.go("three") == (200, b"slot three")
    assert first.memory() == before
    assert first.go("four") == (200, b"slot four")  # and the first one still has its own link


def test_a_name_that_another_receiver_armed_goes_to_the_one_that_asks(fleet):
    first, second = DecodeHost(fleet, 10), DecodeHost(fleet, 20)
    first.arm("one")
    assert first.go("one") == (200, b"slot one")
    second.arm("two")
    assert second.go("two") == (200, b"slot two")
    before = first.memory()
    assert second.go("one") == (200, b"slot one")
    assert first.memory() == before


@pytest.mark.parametrize("name", ["one", "two"])
def test_a_receiver_without_a_link_is_refused_and_nobody_is_written_to(fleet, name):
    """The link it once had may be reaped by now. Its caller falls back to HTTP and arms again at the next hop."""
    first, stranger = DecodeHost(fleet, 10), DecodeHost(fleet, 20)
    first.arm("one")
    assert first.go("one") == (200, b"slot one")
    before = first.memory()
    code, reply = _post(fleet.url, "/v1/roce-go", {"name": name, "go": True, "seconds": 1, **stranger.link.info})
    assert code == 404, reply
    assert first.memory() == before


def test_a_superseded_receiver_does_not_take_the_link_of_the_one_that_armed_last(fleet):
    first, second = DecodeHost(fleet, 10), DecodeHost(fleet, 20)
    first.arm("one")
    second.arm("one")  # the same slot: this closes the link that the first one armed
    before = second.memory()
    assert first.go("one") == (404, None)
    assert second.memory() == before
    assert second.go("one") == (200, b"slot one")
