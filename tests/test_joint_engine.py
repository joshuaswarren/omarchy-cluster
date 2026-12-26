"""Joint-engine (prefill -> KV handoff -> decode) loopback/mock tests.

Two fake llama-servers stand in for Spark (prefill) and Mac (decode). The KV
file hops through each fake's slot-save dir the way --slot-save-path would, so
the whole phase chain runs on loopback without hardware.
"""
import hashlib
import io
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import joint_engine as je
from omarchy_cluster import llamacpp_engine as lce

from conftest import cfg_for


def test_prefill_save_transport_restore_decode(llama_pair):
    prefill, decode = llama_pair
    res = je.joint_generate(cfg_for(prefill, decode), {"prompt": "p" * 8000, "max_tokens": 64})
    assert res["text"] == "decoded text"
    assert res["completion_tokens"] == 64
    # prefill was asked to warm the slot only (one token), decode ran the real request
    pf_req = [r for p, r in prefill.requests if p == "/completion"][0]
    assert pf_req["n_predict"] == 1 and pf_req["id_slot"] == 0
    dc_req = [r for p, r in decode.requests if p == "/completion"][0]
    assert dc_req["n_predict"] == 64 and dc_req["id_slot"] == 0
    assert dc_req["prompt"] == "p" * 8000  # same prompt; the cached prefix makes it free
    # the phases ran in order
    assert prefill.events[:2] == ["completion", "save"]
    assert "restore" in decode.events and decode.events.index("restore") < decode.events.index("completion")


def test_telemetry_eight_metrics(llama_pair):
    prefill, decode = llama_pair
    res = je.joint_generate(cfg_for(prefill, decode), {"prompt": "hello", "max_tokens": 8})
    tel = res["telemetry"]
    assert tel["token_ids_sha256"]  # from decode /tokenize
    assert tel["ttft_ms"] > 0
    assert tel["decode_tokps"] == 12.5
    assert tel["total_s"] > 0
    assert tel["kv_bytes"] == len(prefill.kv_bytes)
    assert tel["errors"] == []
    assert tel["transport"] == "loopback"
    assert tel["lan_mbps"] is None
    assert "power_watts" in tel
    assert tel["phases"]["prefill_ms"] == 900.0
    assert tel["phases"]["restore_ms"] == 40.0


def test_prefill_error_propagates(llama_pair):
    prefill, decode = llama_pair
    prefill.fail_completion = 500
    res = je.joint_generate(cfg_for(prefill, decode), {"prompt": "x", "max_tokens": 4})
    assert "error" in res
    assert decode.requests == []  # never reached decode
    assert res["telemetry"]["errors"]


def test_save_endpoint_missing_tells_about_slot_save_path(llama_pair):
    prefill, decode = llama_pair
    prefill.fail_slots = {"save": 404}
    res = je.joint_generate(cfg_for(prefill, decode), {"prompt": "x", "max_tokens": 4})
    assert "error" in res
    assert "slot-save-path" in res["error"] or "slots" in res["error"]


def test_restore_missing_file(llama_pair):
    prefill, decode = llama_pair
    # make the transport write nowhere: decode kv dir without the file
    cfg = cfg_for(prefill, decode)
    res = je.joint_generate(cfg, {"prompt": "x", "max_tokens": 4}, transport=lambda n, s, d: {"bytes": 0, "seconds": 0.001, "path": "test"})
    assert "error" in res
    assert res["telemetry"]["errors"]


def test_remote_transport_counts_lan(llama_pair, monkeypatch):
    prefill, decode = llama_pair
    # lan_mbps rounds to two decimals: a 13-byte slot file reads 0.0 whenever
    # the pull takes more than ~20 ms, which is most runs on a busy CI runner
    prefill.kv_bytes = b"K" * (2 << 20)
    pulled = {}

    def fake_pull(ip, port, name, dest, timeout=600):
        data = open(os.path.join(prefill.slot_dir, name), "rb").read()
        with open(dest, "wb") as f:
            f.write(data)
        pulled["n"] = len(data)
        return len(data), hashlib.sha256(data).hexdigest()

    monkeypatch.setattr(je, "_agent_pull", fake_pull)
    cfg = cfg_for(prefill, decode, prefill_kv=je.AgentKv("10.0.0.9", 8025))
    res = je.joint_generate(cfg, {"prompt": "x", "max_tokens": 4})
    assert "error" not in res
    assert pulled["n"] == len(prefill.kv_bytes)
    assert res["telemetry"]["transport"] == "lan"
    assert res["telemetry"]["lan_mbps"] > 0
    assert res["telemetry"]["kv_sha256"] == hashlib.sha256(prefill.kv_bytes).hexdigest()
    assert res["telemetry"]["kv_sha256_ok"] is True


def test_requests_serialized(llama_pair):
    """Two concurrent joint requests must not interleave on the shared slot file."""
    prefill, decode = llama_pair
    order = []
    lock = threading.Lock()
    orig = je.transport_kv

    def watched(name, src, dst):
        with lock:
            order.append("t0")
        time.sleep(0.02)
        r = orig(name, src, dst)
        with lock:
            order.append("t1")
        return r

    cfg = cfg_for(prefill, decode)
    errs = []

    def one():
        res = je.joint_generate(cfg, {"prompt": "x", "max_tokens": 4}, transport=watched)
        if "error" in res:
            errs.append(res["error"])

    threads = [threading.Thread(target=one) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errs
    assert order == ["t0", "t1", "t0", "t1"]  # each transport completed before the next began


def test_sampling_reaches_both_servers(llama_pair):
    prefill, decode = llama_pair
    res = je.joint_generate(cfg_for(prefill, decode),
                            {"prompt": "x", "max_tokens": 4,
                             "sampling": {"temperature": 0.4, "seed": 7}})
    assert "error" not in res
    for fake in (prefill, decode):
        req = [r for p, r in fake.requests if p == "/completion"][0]
        assert req.get("seed") == 7 and req.get("temperature") == 0.4


def test_chat_messages_reach_both_servers_as_the_templated_prompt(llama_pair):
    """/v1/chat/completions sends messages and no prompt: both servers must evaluate the
    chat-templated conversation, not an empty prompt."""
    prefill, decode = llama_pair
    res = je.joint_generate(cfg_for(prefill, decode),
                            {"prompt": None, "messages": [{"role": "user", "content": "hi"}],
                             "max_tokens": 4})
    assert "error" not in res
    for fake in (prefill, decode):
        req = [r for p, r in fake.requests if p == "/completion"][0]
        assert req["prompt"] == "<user>hi<assistant>"


def test_a_kv_dir_shared_by_both_servers_keeps_the_slot_file(tmp_path):
    """Both servers on one host with one --slot-save-path: the hop is a no-op, and the
    saved slot file must still be there for restore."""
    kv = je.LocalKv(str(tmp_path))
    (tmp_path / "joint-kv.bin").write_bytes(b"KV" * 10)
    tr = je.transport_kv("joint-kv.bin", kv, je.LocalKv(str(tmp_path)))
    assert (tmp_path / "joint-kv.bin").read_bytes() == b"KV" * 10
    assert tr["bytes"] == 20 and tr["path"] == "loopback"
    assert tr["sha256"] == hashlib.sha256(b"KV" * 10).hexdigest()
    assert tr["sha_verified"] is True


class _SlotResponse(io.BytesIO):
    def __init__(self, body, length):
        super().__init__(body)
        self.length = length


def test_a_two_agent_hop_reports_a_verified_digest(monkeypatch, llama_pair):
    """The cross-node shape: the prefill node's agent publishes the slot, the
    decode node's agent stores it in the dir its llama-server restores from.
    The engine hashes what it sends, the decode agent answers with what it
    stored, and the hop reports a verified digest."""
    prefill, decode = llama_pair
    source = prefill.kv_bytes
    stored = {}

    class _Resp:
        def __init__(self, body):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, size=-1):
            data, self.body = self.body, b""
            return data

    def fake_urlopen(req, timeout, pin=None):
        query = urllib.parse.parse_qs(urllib.parse.urlparse(req.full_url).query)
        name = query.get("name", [""])[0]
        if req.get_method() == "POST":
            body = b"".join(map(bytes, req.data))  # consume each reused view as urllib does
            stored[name] = body
            with open(os.path.join(decode.slot_dir, name), "wb") as f:
                f.write(body)  # the decode agent's kv dir IS the decode server's slot dir
            return _Resp(json.dumps({"bytes": len(body),
                                     "sha256": hashlib.sha256(body).hexdigest()}).encode())
        if name:
            return _SlotResponse(source, len(source))  # the prefill agent serves its slot
        rows = [{"name": n, "bytes": len(b), "mtime_s": 1.0} for n, b in stored.items()]
        return _Resp(json.dumps({"kv": rows}).encode())

    monkeypatch.setattr(je.client, "urlopen", fake_urlopen)
    monkeypatch.setattr(je.client, "_headers", lambda extra=None, token=None: {})
    cfg = cfg_for(prefill, decode, prefill_kv=je.AgentKv("10.0.0.9", 8025),
                  decode_kv=je.AgentKv("10.0.0.10", 8025))
    res = je.joint_generate(cfg, {"prompt": "x", "max_tokens": 4})
    assert "error" not in res
    assert res["telemetry"]["kv_sha256"] == hashlib.sha256(source).hexdigest()
    assert res["telemetry"]["kv_sha256_ok"] is True
    assert res["telemetry"]["kv_visible"]["checked"] is True
    with open(os.path.join(decode.slot_dir, "joint-kv.bin"), "rb") as restored:
        assert restored.read() == source


def test_a_two_agent_hop_fails_on_a_digest_mismatch(monkeypatch, llama_pair):
    """A decode agent that stores different bytes than the engine sent stops
    the hop instead of restoring the wrong state."""
    prefill, decode = llama_pair
    source = prefill.kv_bytes

    class _Resp:
        def __init__(self, body):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, size=-1):
            data, self.body = self.body, b""
            return data

    def fake_urlopen(req, timeout, pin=None):
        query = urllib.parse.parse_qs(urllib.parse.urlparse(req.full_url).query)
        name = query.get("name", [""])[0]
        if req.get_method() == "POST":
            body = b"".join(map(bytes, req.data))
            return _Resp(json.dumps({"bytes": len(body), "sha256": "wrong"}).encode())
        if name:
            return _SlotResponse(source, len(source))
        return _Resp(json.dumps({"kv": []}).encode())

    monkeypatch.setattr(je.client, "urlopen", fake_urlopen)
    monkeypatch.setattr(je.client, "_headers", lambda extra=None, token=None: {})
    cfg = cfg_for(prefill, decode, prefill_kv=je.AgentKv("10.0.0.9", 8025),
                  decode_kv=je.AgentKv("10.0.0.10", 8025))
    res = je.joint_generate(cfg, {"prompt": "x", "max_tokens": 4})
    assert "hashing to wrong" in res["error"]


@pytest.mark.parametrize("framed", [True, False], ids=["streamed", "lengthless-source"])
def test_agent_relay_preserves_a_multichunk_slot(monkeypatch, framed):
    block = 1024
    data = bytes(range(256)) * 3 + b"A" * 256 + b"B" * block + b"\x00\xfftail"
    source = _SlotResponse(data, len(data) if framed else None)
    hops = []

    def open_slot(req, timeout):
        hops.append(req.get_method())
        if req.get_method() == "GET":
            return source
        assert req.get_header("Content-length") == str(len(data))
        if framed:
            assert source.tell() == 0  # the POST opens without staging the GET
            chunks = [bytes(chunk) for chunk in req.data]
            assert list(map(len, chunks)) == [block, block, 6]
            actual = b"".join(chunks)
        else:
            actual = req.data.read()  # fixed-length POST after spooling one GET
        assert actual == data
        return io.BytesIO(json.dumps({
            "bytes": len(actual), "sha256": hashlib.sha256(actual).hexdigest(),
        }).encode())

    monkeypatch.setattr(je, "_CHUNK", block)
    monkeypatch.setattr(je.client, "urlopen", open_slot)
    monkeypatch.setattr(je.client, "_headers", lambda extra=None: extra or {})
    src, dst = (je.AgentKv("127.0.0.1", port) for port in (8025, 8026))
    result = je.transport_kv("slot.bin", src, dst)
    assert hops == ["GET", "POST"]
    assert result["path"] == "lan"
    assert result["bytes"] == len(data)
    assert result["sha256"] == hashlib.sha256(data).hexdigest()
    assert result["sha_verified"] is True


def test_agent_relay_aborts_instead_of_finishing_a_truncated_post(monkeypatch):
    source = _SlotResponse(b"abcde", 8)
    sent = []

    def open_slot(req, timeout):
        if req.get_method() == "GET":
            return source
        for chunk in req.data:
            sent.append(bytes(chunk))
        pytest.fail("POST completed despite a short GET")

    monkeypatch.setattr(je, "_CHUNK", 4)
    monkeypatch.setattr(je.client, "urlopen", open_slot)
    monkeypatch.setattr(je.client, "_headers", lambda extra=None: extra or {})
    src, dst = (je.AgentKv("127.0.0.1", port) for port in (8025, 8026))
    with pytest.raises(je.JointError, match="source slot ended at 5 of 8 bytes"):
        je.transport_kv("slot.bin", src, dst)
    assert sent == [b"abcd"]


def test_a_copied_loopback_transport_carries_the_source_digest(tmp_path):
    """Two slot dirs on one host: the copy the decode side restores is the bytes
    the transport hashed, so the handoff descriptor is the source file's digest."""
    src_dir, dst_dir = tmp_path / "src", tmp_path / "dst"
    src_dir.mkdir(), dst_dir.mkdir()
    body = b"KV-BYTES-" + os.urandom(4096)
    (src_dir / "slot.bin").write_bytes(body)
    tr = je.transport_kv("slot.bin", je.LocalKv(str(src_dir)), je.LocalKv(str(dst_dir)))
    assert (dst_dir / "slot.bin").read_bytes() == body
    assert tr["sha256"] == hashlib.sha256(body).hexdigest()
    assert tr["sha_verified"] is True


def test_telemetry_records_the_kv_digest(llama_pair):
    """Every joint request carries the digest of the KV that crossed the hop,
    and whether the destination confirmed it."""
    prefill, decode = llama_pair
    res = je.joint_generate(cfg_for(prefill, decode), {"prompt": "x", "max_tokens": 4})
    assert "error" not in res
    assert res["telemetry"]["kv_sha256"] == hashlib.sha256(prefill.kv_bytes).hexdigest()
    assert res["telemetry"]["kv_sha256_ok"] is True


def test_health_checks_both(llama_pair):
    prefill, decode = llama_pair
    assert je.healthy(cfg_for(prefill, decode)) is True
    decode.url = "http://127.0.0.1:1"  # dead
    assert je.healthy(cfg_for(prefill, decode)) is False


def test_serve_joint_spawns_decode_then_engine(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from omarchy_cluster import cli
    kv_dir = str(tmp_path / "kv")
    spawned = []
    monkeypatch.setattr(lce, "gguf_info", lambda p: {"n_layer": 4, "total_bytes": 4 * 10 ** 9})
    monkeypatch.setattr(lce, "wait_http", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_write_state", lambda s: None)
    monkeypatch.setattr(cli, "_start_gateway", lambda *a: spawned.append(("gateway", a[2])))
    monkeypatch.setattr(cli, "_spawn",
                        lambda cmd, log_name, env=None: spawned.append((log_name, cmd))
                        or (SimpleNamespace(pid=1), log_name))

    class _Props:
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def read(self):
            return json.dumps({"model_path": "/x/model.gguf"}).encode()
    monkeypatch.setattr(cli.urllib.request, "urlopen", lambda *a, **k: _Props())
    import omarchy_cluster.facts as facts_mod
    monkeypatch.setattr(facts_mod, "perf_cores", lambda: 4)

    args = SimpleNamespace(model=str(tmp_path / "model.gguf"), engine="joint",
                           prefill_url="http://prefill:8090", prefill_kv="10.0.0.9:8025",
                           kv_dir=kv_dir, joint_slot=0, joint_kv_name="joint-kv.bin",
                           llama_server="llama-server", llama_arg=[], ctx=4096,
                           engine_port=8031, port=8020, max_concurrent=4)
    cli._serve_joint(args)
    kinds = [s[0] for s in spawned]
    assert kinds == ["joint-decode-llama.log", "joint-engine.log", "gateway"]
    decode_cmd = spawned[0][1]
    assert decode_cmd[0] == "llama-server" and "--slot-save-path" in decode_cmd
    assert decode_cmd[decode_cmd.index("--slot-save-path") + 1] == kv_dir
    assert "--port" in decode_cmd and decode_cmd[decode_cmd.index("--port") + 1] == "8032"
    joint_cmd = spawned[1][1]
    assert "omarchy_cluster.joint_engine" in joint_cmd
    assert "--prefill-url" in joint_cmd and "http://prefill:8090" in joint_cmd
    assert "--prefill-kv" in joint_cmd and "10.0.0.9:8025" in joint_cmd
    assert spawned[2][1] == "http://127.0.0.1:8031"


@pytest.mark.parametrize("missing", ["prefill_url", "prefill_kv"])
def test_serve_joint_requires_prefill_args(missing, monkeypatch, tmp_path):
    from types import SimpleNamespace
    from omarchy_cluster import cli
    args = SimpleNamespace(model=str(tmp_path / "m.gguf"), prefill_url="http://p:1",
                           prefill_kv="10.0.0.9:8025")
    setattr(args, missing, None)
    with pytest.raises(SystemExit):
        cli._serve_joint(args)


def test_kv_inventory_lists_local_and_agent_sides(tmp_path, monkeypatch):
    pre = tmp_path / "pre"
    dec = tmp_path / "dec"
    pre.mkdir()
    dec.mkdir()
    (pre / "joint-kv.bin").write_bytes(b"x" * 5)
    monkeypatch.setattr(je, "_agent_kv_list",
                        lambda ip, port, timeout=10: [{"name": "remote.bin", "bytes": 9, "mtime_s": 1.0}])
    inv = je.kv_inventory({"prefill_kv": je.LocalKv(str(pre)),
                           "decode_kv": je.AgentKv("10.0.0.9", 8025)})
    assert [r["name"] for r in inv["prefill"]["kv"]] == ["joint-kv.bin"]
    assert [r["name"] for r in inv["decode"]["kv"]] == ["remote.bin"]


def test_kv_inventory_reports_an_unreachable_side_not_hiding_the_other(tmp_path, monkeypatch):
    pre = tmp_path / "pre"
    pre.mkdir()
    (pre / "a.bin").write_bytes(b"a")

    def boom(ip, port, timeout=10):
        raise OSError("no route")

    monkeypatch.setattr(je, "_agent_kv_list", boom)
    inv = je.kv_inventory({"prefill_kv": je.LocalKv(str(pre)),
                           "decode_kv": je.AgentKv("10.0.0.9", 8025)})
    assert inv["prefill"]["kv"][0]["name"] == "a.bin"
    assert "no route" in inv["decode"]["error"]


def test_joint_handler_get_kv_reports_the_inventory(tmp_path):
    """GET /kv on the joint engine shows the non-coherent slot files each side holds."""
    from http.server import ThreadingHTTPServer
    pre = tmp_path / "pre"
    pre.mkdir()
    (pre / "joint-kv.bin").write_bytes(b"x" * 3)
    je.JointHandler.cfg = {"prefill_kv": je.LocalKv(str(pre)),
                           "decode_kv": je.LocalKv(str(tmp_path / "dec"))}
    srv = ThreadingHTTPServer(("127.0.0.1", 0), je.JointHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/kv" % srv.server_port,
                                    timeout=10) as r:
            inv = json.loads(r.read())
    finally:
        srv.shutdown()
        srv.server_close()
        je.JointHandler.cfg = None
    assert [r["name"] for r in inv["prefill"]["kv"]] == ["joint-kv.bin"]
    assert inv["decode"]["kv"] == []


def test_visible_slot_file_is_recorded_before_restore(llama_pair):
    prefill, decode = llama_pair
    res = je.joint_generate(cfg_for(prefill, decode), {"prompt": "x", "max_tokens": 4})
    assert "error" not in res
    vis = res["telemetry"]["kv_visible"]
    assert vis == {"checked": True, "bytes": len(prefill.kv_bytes), "saved_bytes_match": True}
    assert res["telemetry"]["phases"]["visible_ms"] >= 0


def test_a_slot_file_the_decode_side_does_not_list_stops_before_restore(llama_pair):
    prefill, decode = llama_pair
    res = je.joint_generate(
        cfg_for(prefill, decode), {"prompt": "x", "max_tokens": 4},
        transport=lambda n, s, d, timeout=600: {"bytes": 11, "seconds": 0.001, "path": "test"})
    assert res["telemetry"]["errors"][0]["phase"] == "visibility"
    assert "does not list joint-kv.bin" in res["error"]
    assert "restore" not in decode.events and "completion" not in decode.events


def test_a_slot_file_of_another_size_stops_before_restore(llama_pair):
    prefill, decode = llama_pair

    def short_copy(name, src, dst, timeout=600):
        os.makedirs(dst.path, exist_ok=True)
        with open(os.path.join(dst.path, name), "wb") as f:
            f.write(b"K" * 3)
        return {"bytes": 8, "seconds": 0.001, "path": "test"}

    res = je.joint_generate(cfg_for(prefill, decode), {"prompt": "x", "max_tokens": 4},
                            transport=short_copy)
    assert res["telemetry"]["errors"][0]["phase"] == "visibility"
    assert "lists joint-kv.bin at 3 bytes; the transport wrote 8" in res["error"]
    assert "restore" not in decode.events


def test_an_unlistable_decode_agent_leaves_the_handoff_unchecked_not_failed(llama_pair, monkeypatch):
    prefill, decode = llama_pair
    seen = {}

    def push(ip, port, name, src, timeout=600):
        seen["pushed"] = True
        os.makedirs(decode.slot_dir, exist_ok=True)
        data = open(src, "rb").read()
        with open(os.path.join(decode.slot_dir, name), "wb") as f:
            f.write(data)
        return len(data), hashlib.sha256(data).hexdigest(), None

    def old_agent(ip, port, timeout=10):
        raise OSError("400 bad kv name ''")  # an agent from before GET /v1/kv listed files

    monkeypatch.setattr(je, "_agent_push", push)
    monkeypatch.setattr(je, "_agent_kv_list", old_agent)
    cfg = cfg_for(prefill, decode, decode_kv=je.AgentKv("10.0.0.9", 8025))
    res = je.joint_generate(cfg, {"prompt": "x", "max_tokens": 4})
    assert seen["pushed"] and "error" not in res
    assert res["telemetry"]["errors"] == []
    assert res["telemetry"]["kv_visible"]["checked"] is False
    assert res["telemetry"]["kv_sha256_ok"] is None
    assert "bad kv name" in res["telemetry"]["kv_visible"]["reason"]


def test_a_decode_agent_that_lists_a_different_size_fails_the_remote_handoff(llama_pair, monkeypatch):
    prefill, decode = llama_pair
    monkeypatch.setattr(je, "_agent_push", lambda ip, port, name, src, timeout=600: (8, "d", None))
    monkeypatch.setattr(je, "_agent_kv_list",
                        lambda ip, port, timeout=10: [{"name": "joint-kv.bin", "bytes": 5, "mtime_s": 1.0}])
    cfg = cfg_for(prefill, decode, decode_kv=je.AgentKv("10.0.0.9", 8025))
    res = je.joint_generate(cfg, {"prompt": "x", "max_tokens": 4})
    assert res["telemetry"]["errors"][0]["phase"] == "visibility"
    assert "lists joint-kv.bin at 5 bytes; the transport wrote 8" in res["error"]


def test_prefill_before_decode_held_when_the_restore_serves_the_prompt(llama_pair):
    prefill, decode = llama_pair
    res = je.joint_generate(cfg_for(prefill, decode), {"prompt": "p" * 800, "max_tokens": 8})
    assert "error" not in res
    # prefill evaluated the whole prompt; decode only the boundary token
    assert res["telemetry"]["phases"]["prefill_eval_n"] == 8192
    assert res["telemetry"]["phases"]["decode_prompt_n"] == 1
    assert res["telemetry"]["prefill_before_decode"] == "held"


def test_prefill_before_decode_violated_when_decode_reprefilled(llama_pair):
    prefill, decode = llama_pair
    decode.prompt_n = 4000  # half the prompt re-evaluated: the restore did not hold
    res = je.joint_generate(cfg_for(prefill, decode), {"prompt": "p" * 800, "max_tokens": 8})
    assert "error" not in res  # llama.cpp re-prefilled internally; the reply stays correct
    assert res["telemetry"]["prefill_before_decode"] == "violated"


def test_prefill_before_decode_unchecked_without_timings(llama_pair):
    prefill, decode = llama_pair

    def no_timings(url, payload, timeout=600):
        out = original(url, payload, timeout)
        if url == decode.url + "/completion":
            out["timings"] = {}
        return out

    original = je._post
    monkey = je
    try:
        je._post = no_timings
        res = je.joint_generate(cfg_for(prefill, decode), {"prompt": "x", "max_tokens": 4})
    finally:
        je._post = original
    assert "error" not in res
    assert res["telemetry"]["prefill_before_decode"] == "unchecked"


def test_a_decode_reload_mid_request_replays_prefill_before_decode(llama_pair):
    """Zero-drop: a connection-level drop on the decode /completion (the reload
    signature) waits for /health and replays the whole chain — prefill first."""
    prefill, decode = llama_pair
    decode.drop = {"completion": 1}
    res = je.joint_generate(cfg_for(prefill, decode, reload_wait_s=5),
                            {"prompt": "p" * 400, "max_tokens": 8})
    assert "error" not in res
    assert res["text"] == "decoded text"
    # attempt 1 died at decode; attempt 2 re-ran prefill -> save -> restore -> decode
    assert prefill.events == ["completion", "save", "completion", "save"]
    # the dropped call logged no event: two restores, one completion, decode last
    assert decode.events == ["restore", "restored:%d" % len(prefill.kv_bytes),
                             "restore", "restored:%d" % len(prefill.kv_bytes),
                             "completion", "tokenize"]
    tel = res["telemetry"]
    assert tel["reload_replay"]["attempt"] == 1
    assert tel["reload_replay"]["waited_on"] == decode.url
    assert any(e.get("down") for e in tel["errors"])  # the first attempt's drop is recorded


def test_a_prefill_reload_mid_request_replays_the_chain(llama_pair):
    prefill, decode = llama_pair
    prefill.drop = {"completion": 1}
    res = je.joint_generate(cfg_for(prefill, decode, reload_wait_s=5),
                            {"prompt": "p" * 400, "max_tokens": 8})
    assert "error" not in res
    assert prefill.events == ["completion", "save"]  # only the replay's phases logged
    assert decode.events.index("restore") < decode.events.index("completion")
    assert res["telemetry"]["reload_replay"]["waited_on"] == prefill.url


def test_a_reload_that_never_recovers_fails_bounded(llama_pair):
    prefill, decode = llama_pair
    decode.drop = {"completion": 1, "health": 1000}  # server drops the request and stays gone
    t0 = time.monotonic()
    res = je.joint_generate(cfg_for(prefill, decode, reload_wait_s=2),
                            {"prompt": "p" * 400, "max_tokens": 8})
    assert time.monotonic() - t0 < 30  # bounded: the wait gave up, no hang
    assert "error" in res
    assert res["telemetry"]["errors"][-1]["phase"] == "reload-wait"


def test_an_http_refusal_is_not_a_reload_and_does_not_replay(llama_pair):
    prefill, decode = llama_pair
    decode.fail_completion = 500  # the server answered: a live refusal, not a reload
    res = je.joint_generate(cfg_for(prefill, decode, reload_wait_s=5),
                            {"prompt": "x", "max_tokens": 4})
    assert "error" in res
    assert "reload_replay" not in res["telemetry"]
    assert prefill.events == ["completion", "save"]  # one attempt only
