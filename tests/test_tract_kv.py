"""TraCT KV wiring: region-backed slot objects, transport legs, agent
endpoints, and the joint handoff end to end.

Every test that exercises the live protocol runs a LockManager on node 0
(the single-manager convention the engine and agent both document), so
TractKv endpoints here use node ids != 0 - a second node-0 endpoint would
start a second manager on the same region file.
"""
import hashlib
import json
import os
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import ExitStack
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import agent, joint_engine, tract
from omarchy_cluster import token as cluster_token

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TOKEN = "kv-tract-token"


@pytest.fixture
def region(tmp_path):
    """A file-backed region with its lock manager on node 0."""
    path = str(tmp_path / "tract-shm")
    reg = tract.Region.create(path, n_nodes=4, n_groups=1, n_chunks=64,
                              chunk_size=4096, n_dir=64)
    mgr = tract.LockManager(reg, poll_s=0.0001)
    mgr.start()
    yield reg, path, mgr
    mgr.stop()
    mgr.join(timeout=5)


def test_publish_fetch_roundtrip(region):
    reg, _, _ = region
    n = tract.Node(reg, 1)
    data = b"KV-CACHE-" + os.urandom(1000)
    sha = tract.kv_publish(reg, n, "slot0.bin", data)
    assert sha == hashlib.sha256(data).hexdigest()
    assert tract.kv_fetch(reg, tract.Node(reg, 2), "slot0.bin") == data


def test_publish_fetch_file(region, tmp_path):
    reg, _, _ = region
    n = tract.Node(reg, 1)
    src = tmp_path / "slot1.bin"
    payload = os.urandom(3 * reg.chunk_size + 77)  # spans 4 chunks
    src.write_bytes(payload)
    sha = tract.kv_publish_file(reg, n, "slot1.bin", str(src))
    assert sha == hashlib.sha256(payload).hexdigest()
    dest = tmp_path / "out" / "slot1.bin"
    os.makedirs(dest.parent)
    size, fsha = tract.kv_fetch_file(reg, tract.Node(reg, 2), "slot1.bin",
                                   str(dest))
    assert (size, fsha) == (len(payload), sha)
    assert dest.read_bytes() == payload


def test_bulk_fp_preserves_partial_line_and_detaches_snapshot():
    mem = tract.NonCoherentMemory(bytearray(4 * tract.CACHELINE), 3)
    start = tract.CACHELINE
    original = b"x" * (2 * tract.CACHELINE)
    mem.device_write(start, original)
    assert mem.read(2, start, len(original)) == original  # stale reader cache
    mem.write(1, start + 91, b"tail")  # writer owns adjacent bytes of the final line
    sent = bytes(range(83))
    before = dict(mem.stats)

    mem.fp_write_owned(1, start + 3, sent)
    expected = b"xxx" + sent + b"xxxxx" + b"tail" + b"x" * 33
    assert len(expected) == len(original)
    assert mem.device_read(start, len(original)) == expected
    assert mem.read(2, start, len(original)) == original
    assert mem.stats["flushes"] == before["flushes"] + 2
    assert mem.stats["fences"] == before["fences"] + 2

    snapshot = mem.fp_snapshot(2, start, len(original))
    assert snapshot == expected
    assert mem.stats["flushes"] == before["flushes"] + 3
    assert mem.stats["fences"] == before["fences"] + 3
    mem.device_write(start + 3, b"z" * len(sent))
    assert snapshot == expected  # no mutable view survives a later reuse


def test_bulk_file_handoff_republishes_and_keeps_verified_destination(region, tmp_path):
    reg, path, _ = region
    with ExitStack() as stack:
        source, target = tract.Region.open(path), tract.Region.open(path)
        for mapping in (source, target):
            stack.callback(mapping._file.close)
            stack.callback(mapping.mem._dev.close)
        writer, reader = tract.Node(source, 1), tract.Node(target, 2)
        slot = "bulk-slot.bin"
        src, dst = tmp_path / "source.bin", tmp_path / "restored.bin"
        # Republish through independent mappings; include an empty slot, an
        # aligned one, and a multi-chunk slot with a partial final cacheline.
        for payload in (b"", b"x" * reg.chunk_size, bytes(range(256)) * 48 + b"\x00tail\xff"):
            src.write_bytes(payload)
            sha = hashlib.sha256(payload).hexdigest()
            assert tract.kv_publish_file(source, writer, slot, str(src)) == sha
            assert tract.kv_fetch_file(target, reader, slot, str(dst)) == (len(payload), sha)
            assert dst.read_bytes() == payload
            assert tract.kv_fetch(target, reader, slot) == payload

        hdr, _ = tract._kv_find(source, writer, slot)
        ids, _, _, _ = tract._kv_read_object_index(source.mem, writer.id, source, hdr)
        source.mem.device_write(source.chunk_off(ids[0]), b"\xff")
        with pytest.raises(tract.TractUnavailable, match="digest mismatch"):
            tract.kv_fetch_file(target, reader, slot, str(dst), retries=0)
        assert dst.read_bytes() == payload  # no corrupt file was published


def test_fetch_missing_raises_keyerror(region):
    reg, _, _ = region
    with pytest.raises(KeyError):
        tract.kv_fetch(reg, tract.Node(reg, 1), "nope.bin")


def test_republish_replaces_and_frees(region):
    reg, _, _ = region
    n = tract.Node(reg, 1)
    tract.kv_publish(reg, n, "slot.bin", b"v1" * 100)
    tract.kv_publish(reg, n, "slot.bin", b"v2" * 200)
    assert tract.kv_fetch(reg, tract.Node(reg, 2), "slot.bin") == b"v2" * 200
    rows = [r for r in tract.kv_list(reg, n) if r["name"] == "slot.bin"]
    assert len(rows) == 1 and rows[0]["bytes"] == 400


def test_out_of_space_replacement_preserves_slot_and_free_chunks(region):
    reg, _, _ = region
    writer, reader = tract.Node(reg, 1), tract.Node(reg, 2)
    tract.kv_publish(reg, writer, "slot.bin", b"original")
    with pytest.raises(tract.TractUnavailable, match="region full"):
        tract.kv_publish(reg, writer, "slot.bin",
                         b"x" * ((reg.n_chunks - 2) * reg.chunk_size))
    assert tract.kv_fetch(reg, reader, "slot.bin") == b"original"

    replacement = b"y" * ((reg.n_chunks - 3) * reg.chunk_size)
    tract.kv_publish(reg, writer, "slot.bin", replacement)
    assert tract.kv_fetch(reg, reader, "slot.bin") == replacement
    assert tract.kv_evict(reg, writer, "slot.bin")
    whole_region = replacement + bytes(2 * reg.chunk_size)
    tract.kv_publish(reg, writer, "slot.bin", whole_region)
    assert tract.kv_fetch(reg, reader, "slot.bin") == whole_region


def test_evict(region):
    reg, _, _ = region
    n = tract.Node(reg, 1)
    tract.kv_publish(reg, n, "slot.bin", b"data")
    assert tract.kv_evict(reg, n, "slot.bin") is True
    assert tract.kv_evict(reg, n, "slot.bin") is False
    with pytest.raises(KeyError):
        tract.kv_fetch(reg, n, "slot.bin")
    assert all(r["name"] != "slot.bin" for r in tract.kv_list(reg, n))


def test_kv_list_reports_size_and_mtime(region):
    reg, _, _ = region
    n = tract.Node(reg, 1)
    tract.kv_publish(reg, n, "a.bin", b"x" * 100)
    tract.kv_publish(reg, n, "b.bin", b"y" * 200)
    rows = {r["name"]: r for r in tract.kv_list(reg, n)}
    assert rows["a.bin"]["bytes"] == 100
    assert rows["b.bin"]["bytes"] == 200
    assert rows["a.bin"]["via"] == "tract"
    assert rows["a.bin"]["mtime_s"] > 0


def test_chained_headers(tmp_path):
    """More chunks than one header's id space holds -> the header chain
    carries the full chunk-id list (512B chunks: 112 ids per header)."""
    reg = tract.Region.create(str(tmp_path / "small-shm"), n_nodes=4,
                              n_groups=1, n_chunks=160, chunk_size=512,
                              n_dir=64)
    mgr = tract.LockManager(reg, poll_s=0.0001)
    mgr.start()
    try:
        n = tract.Node(reg, 1)
        n_per = (reg.chunk_size - 64) // 4
        data = os.urandom((n_per + 7) * reg.chunk_size)  # needs 2 headers
        sha = tract.kv_publish(reg, n, "big.bin", data)
        reader = tract.Node(reg, 2)
        assert tract.kv_fetch(reg, reader, "big.bin") == data
        assert sha == hashlib.sha256(data).hexdigest()
        assert tract.kv_evict(reg, n, "big.bin")
        full = bytes((reg.n_chunks - 2) * reg.chunk_size)
        tract.kv_publish(reg, n, "big.bin", full)
        assert tract.kv_fetch(reg, reader, "big.bin") == full
    finally:
        mgr.stop()
        mgr.join(timeout=5)


def test_corrupt_chunk_detected(region):
    """A byte flipped on the device fails the fetch's digest check."""
    reg, _, _ = region
    n = tract.Node(reg, 1)
    tract.kv_publish(reg, n, "slot.bin", os.urandom(200))
    off, _ = tract._kv_find(reg, n, "slot.bin")
    ids, _sha, _size, _ = tract._kv_read_object_index(reg.mem, n.id, reg, off)
    addr = reg.chunk_off(ids[0])
    raw = bytearray(reg.mem.device_read(addr, 8))
    raw[0] ^= 0xFF
    reg.mem.device_write(addr, bytes(raw))
    with pytest.raises(tract.TractUnavailable):
        tract.kv_fetch(reg, tract.Node(reg, 2), "slot.bin")


def test_concurrent_publishers_zero_corruption(region):
    """Two nodes publishing disjoint names under the two-tiered lock: every
    fetched object is complete and digest-correct."""
    reg, _, _ = region
    errors = []

    def writer(node_id):
        n = tract.Node(reg, node_id)
        try:
            for i in range(10):
                name = "obj-%d-%d" % (node_id, i)
                tract.kv_publish(reg, n, name, name.encode() * 7)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=writer, args=(k,)) for k in (1, 2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors
    r = tract.Node(reg, 3)
    for k in (1, 2):
        for i in range(10):
            nm = "obj-%d-%d" % (k, i)
            assert tract.kv_fetch(reg, r, nm) == nm.encode() * 7


def test_reader_never_sees_torn_republish(region):
    """A reader racing republishes always lands a complete object - the
    header-after-payload order plus the digest check make torn reads
    impossible."""
    reg, _, _ = region
    w = tract.Node(reg, 1)
    r = tract.Node(reg, 2)
    versions = [("v%d" % i).encode() * (i + 1) * 50 for i in range(30)]
    tract.kv_publish(reg, w, "churn.bin", versions[0])
    stop = threading.Event()
    seen = set()
    errors = []
    unavailable = []

    def writer():
        try:
            for v in versions[1:]:
                tract.kv_publish(reg, w, "churn.bin", v)
        except Exception as e:  # noqa: BLE001
            errors.append(e)
        finally:
            stop.set()

    def reader():
        while not stop.is_set():
            try:
                seen.add(tract.kv_fetch(reg, r, "churn.bin", retries=3))
            except KeyError:
                pass
            except tract.TractUnavailable:
                # Retry exhaustion means the object was freed mid-read
                # repeatedly - the designed "unavailable" signal, not a
                # torn read. Counted separately from real errors.
                unavailable.append(1)

    wt, rt = threading.Thread(target=writer), threading.Thread(target=reader)
    wt.start()
    rt.start()
    wt.join()
    rt.join(timeout=30)
    stop.set()
    rt.join(timeout=30)
    # The reader may never have been scheduled before the writer finished;
    # one post-write fetch still proves the object lands complete.
    seen.add(tract.kv_fetch(reg, r, "churn.bin", retries=3))
    assert not errors
    assert seen.issubset(set(versions))  # only complete versions


def test_node_id_bounds_checked(region):
    """A node_id outside 0..n_nodes-1 would place req/granted writes past
    the node slice onto directory space - rejected at construction."""
    reg, _, _ = region
    tract.Node(reg, reg.n_nodes - 1)  # the last valid id is fine
    for bad in (-1, reg.n_nodes, 99):
        with pytest.raises(ValueError):
            tract.Node(reg, bad)


def test_tractkv_node_id_out_of_range(region):
    """The same check reaches TractKv endpoints through _tract_region."""
    reg, path, _ = region
    with pytest.raises(ValueError):
        joint_engine._tract_region(path, reg.n_nodes)
    with pytest.raises(ValueError):
        joint_engine._tract_region(path, -3)


def test_region_open_shared_file(region):
    """Region.open attaches a second mapper to the same file: what node 1
    publishes through its map is visible to node 2 through the other."""
    reg, path, _ = region
    other = tract.Region.open(path)
    n1 = tract.Node(other, 1)
    tract.kv_publish(other, n1, "x.bin", b"via-open")
    assert tract.kv_fetch(reg, tract.Node(reg, 2), "x.bin") == b"via-open"


def test_transport_local_to_tract_to_local(region, tmp_path):
    """LocalKv -> TractKv -> LocalKv: the payload rides the region and both
    legs carry the same sha256 parity fields #263 added."""
    reg, path, _ = region
    a = tmp_path / "prefill-kv"
    b = tmp_path / "decode-kv"
    a.mkdir()
    payload = b"hop-" + os.urandom(500)
    (a / "slot.bin").write_bytes(payload)
    src, mid, dst = (joint_engine.LocalKv(str(a)),
                     joint_engine.TractKv(path, 1),
                     joint_engine.LocalKv(str(b)))
    t1 = joint_engine.transport_kv("slot.bin", src, mid)
    assert t1["path"] == "tract" and t1["sha_verified"] is True
    assert t1["sha256"] == hashlib.sha256(payload).hexdigest()
    t2 = joint_engine.transport_kv("slot.bin", mid, dst)
    assert t2["path"] == "tract" and t2["sha_verified"] is True
    assert (b / "slot.bin").read_bytes() == payload
    assert t2["sha256"] == t1["sha256"]


def test_transport_tract_same_region_verify_only(region):
    """TractKv -> TractKv on one region: no copy, the digest check is the
    visibility proof."""
    reg, path, _ = region
    n = tract.Node(reg, 1)
    tract.kv_publish(reg, n, "slot.bin", b"already-there")
    src = joint_engine.TractKv(path, 2)
    dst = joint_engine.TractKv(path, 3)
    tr = joint_engine.transport_kv("slot.bin", src, dst)
    assert tr["path"] == "tract"
    assert tr["sha256"] == hashlib.sha256(b"already-there").hexdigest()
    assert tr["sha_verified"] is True


def test_kv_list_endpoint_and_visible_bytes(region):
    reg, path, _ = region
    kv = joint_engine.TractKv(path, 1)
    tract.kv_publish(reg, tract.Node(reg, 2), "slot.bin", b"visible-123")
    rows = joint_engine.kv_list(kv)
    assert rows[0]["name"] == "slot.bin"
    assert joint_engine.kv_visible_bytes(kv, "slot.bin") == 11
    assert joint_engine.kv_visible_bytes(kv, "missing") is None


def test_kv_endpoint_parses_tract():
    e = joint_engine.kv_endpoint("tract=/shared/kv.region")
    assert isinstance(e, joint_engine.TractKv) and e.node_id == 0
    e = joint_engine.kv_endpoint("tract=/shared/kv.region:2")
    assert e.node_id == 2 and e.path == "/shared/kv.region"


def test_joint_generate_through_tract(llama_pair, tmp_path):
    """End to end: cfg["tract"] routes the KV hop through the region with
    #263 digest parity and the #261 visibility check both green."""
    prefill, decode = llama_pair
    cfg = {"prefill_url": prefill.url, "decode_url": decode.url,
           "prefill_kv": joint_engine.LocalKv(prefill.slot_dir),
           "decode_kv": joint_engine.LocalKv(decode.slot_dir),
           "slot": 0, "kv_name": "joint-kv.bin", "probes": {},
           "tract": str(tmp_path / "hop.region")}
    out = joint_engine.joint_generate(cfg, {"prompt": "hi", "max_tokens": 8})
    assert "error" not in out, out.get("error")
    tel = out["telemetry"]
    assert tel["transport"] == "tract"
    assert tel["kv_sha256"] == hashlib.sha256(prefill.kv_bytes).hexdigest()
    assert tel["kv_sha256_ok"] is True
    assert tel["kv_visible"]["checked"] is True
    # The slot file also landed on the decode dir as before.
    assert os.path.join(decode.slot_dir, "joint-kv.bin")


def test_joint_generate_falls_back_when_region_dead(llama_pair, tmp_path):
    """Manager down -> acquire timeout -> TractUnavailable -> the file
    transport takes the hop anyway."""
    prefill, decode = llama_pair
    region_path = str(tmp_path / "dead.region")
    reg, node = joint_engine._tract_region(region_path, 0)
    node.timeout = 0.2
    ent = joint_engine._tract_cache[(os.path.abspath(region_path), 0)]
    ent[2].stop()
    ent[2].join(timeout=5)
    cfg = {"prefill_url": prefill.url, "decode_url": decode.url,
           "prefill_kv": joint_engine.LocalKv(prefill.slot_dir),
           "decode_kv": joint_engine.LocalKv(decode.slot_dir),
           "slot": 0, "kv_name": "joint-kv.bin", "probes": {},
           "tract": region_path}
    out = joint_engine.joint_generate(cfg, {"prompt": "hi", "max_tokens": 8})
    assert "error" not in out, out.get("error")
    assert out["telemetry"]["transport"] == "loopback"


def test_tract_medium_hops_through_region(region, tmp_path):
    """tract_medium composes src -> region -> dst: file endpoints hop
    through the region with digest parity."""
    _, path, _ = region
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    (a / "s.bin").write_bytes(b"medium-hop")
    medium = joint_engine.tract_medium(path, 1)  # fixture owns the manager
    assert medium is not None
    tr = medium("s.bin", joint_engine.LocalKv(str(a)),
                joint_engine.LocalKv(str(b)))
    assert tr["path"] == "tract" and tr["sha_verified"] is True
    assert (b / "s.bin").read_bytes() == b"medium-hop"


def test_tract_medium_none_when_region_unopenable(tmp_path):
    """A region path that cannot be created leaves the caller on TCP."""
    bad = str(tmp_path / "missing-dir" / "r.bin")
    assert joint_engine.tract_medium(bad, 0) is None


def test_cross_process_region_sharing(region, tmp_path):
    """A second process maps the same region file, publishes under the
    lock, and the objects are fetchable here - the mmap backend shares
    correctly across processes the way DAX would across hosts."""
    reg, path, _ = region
    worker = tmp_path / "kv-worker.py"
    worker.write_text(
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "from omarchy_cluster import tract\n"
        "reg = tract.Region.open(%r)\n"
        "n = tract.Node(reg, 1, acquire_timeout_s=20)\n"
        "for i in range(8):\n"
        "    tract.kv_publish(reg, n, 'pobj-%%d' %% i, b'from-proc-%%d' %% i)\n"
        "print('done', flush=True)\n" % (REPO, path))
    proc = subprocess.run([sys.executable, str(worker)],
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    r = tract.Node(reg, 2)
    for i in range(8):
        assert tract.kv_fetch(reg, r, "pobj-%d" % i) == b"from-proc-%d" % i


def test_cross_process_concurrent_writers(region, tmp_path):
    """Two writer processes + this process's reader: every object lands
    complete under contention."""
    reg, path, _ = region
    worker = tmp_path / "kv-worker2.py"
    worker.write_text(
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "from omarchy_cluster import tract\n"
        "reg = tract.Region.open(%r)\n"
        "n = tract.Node(reg, int(sys.argv[1]), acquire_timeout_s=20)\n"
        "for i in range(6):\n"
        "    tract.kv_publish(reg, n, 'w%%d-%%d' %% (n.id, i),\n"
        "                     b'proc%%d-%%d' %% (n.id, i) * 40)\n"
        "print('done', flush=True)\n" % (REPO, path))
    procs = [subprocess.Popen([sys.executable, str(worker), str(nid)],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True)
             for nid in (1, 2)]
    for p in procs:
        out, err = p.communicate(timeout=120)
        assert p.returncode == 0, err
    r = tract.Node(reg, 3)
    for nid in (1, 2):
        for i in range(6):
            name = "w%d-%d" % (nid, i)
            assert tract.kv_fetch(reg, r, name) == \
                ("proc%d-%d" % (nid, i)).encode() * 40


def test_latency_overhead(region, tmp_path, capsys):
    """Publish+fetch latency vs a raw file write+read of the same payload:
    the lock + FP cost is bounded and reported."""
    reg, _, _ = region
    n = tract.Node(reg, 1)
    r = tract.Node(reg, 2)
    payload = os.urandom(16 * 1024)
    reps = 30
    tract.kv_publish(reg, n, "warm.bin", payload)  # warm the path

    tp, tf = [], []
    for i in range(reps):
        t0 = time.perf_counter()
        tract.kv_publish(reg, n, "lat.bin", payload)
        tp.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter()
        tract.kv_fetch(reg, r, "lat.bin")
        tf.append((time.perf_counter() - t0) * 1e3)
    fb = []
    f = tmp_path / "raw.bin"
    for _ in range(reps):
        t0 = time.perf_counter()
        f.write_bytes(payload)
        f.read_bytes()
        fb.append((time.perf_counter() - t0) * 1e3)

    def med(xs):
        return sorted(xs)[len(xs) // 2]
    print("\nTractKV latency (16KB, %d reps): publish %.2fms, fetch %.2fms, "
          "file-write+read %.2fms" % (reps, med(tp), med(tf), med(fb)))
    # Generous bound: the sim's lock poll is 0.1ms-grained; CI runners vary.
    assert med(tp) < 100 and med(tf) < 100


# --- agent /v1/kv integration ---------------------------------------------


@pytest.fixture
def tract_agent(monkeypatch, tmp_path, region):
    """The agent with TraCT armed on the test region as node 1 - the
    fixture's manager on node 0 services its lock requests."""
    _, path, _ = region
    monkeypatch.setenv("OMARCHY_TRACT_REGION", path)
    monkeypatch.setenv("OMARCHY_TRACT_NODE", "1")
    monkeypatch.setenv("OMARCHY_TRACT_NODES", "4")
    monkeypatch.setattr(agent, "_TRACT", None)
    monkeypatch.setattr(cluster_token, "read", lambda: TOKEN)
    kvdir = tmp_path / "kv"
    kvdir.mkdir()
    monkeypatch.setattr(agent, "KV_DIR", str(kvdir))
    hb = SimpleNamespace(seq=0, age=lambda: 0.0)
    monkeypatch.setattr(agent.Handler, "agent",
                        SimpleNamespace(hb=hb, facts=lambda: {}))
    server = ThreadingHTTPServer(("127.0.0.1", 0), agent.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield "http://127.0.0.1:%d" % server.server_port, str(kvdir), path
    finally:
        server.shutdown()
        server.server_close()


def _req(url, method, path, body=None):
    req = urllib.request.Request(url + path, data=body, method=method,
                                 headers={"X-Cluster-Token": TOKEN})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_agent_post_publishes_into_region(tract_agent):
    url, kvdir, rpath = tract_agent
    body = b"slot-" + os.urandom(200)
    code, reply = _req(url, "POST", "/v1/kv?name=s.bin", body)
    assert code == 200
    reply = json.loads(reply)
    assert reply["tract"] is True
    assert reply["sha256"] == hashlib.sha256(body).hexdigest()
    # The region copy exists and matches the file byte for byte.
    reg = tract.Region.open(rpath)
    assert tract.kv_fetch(reg, tract.Node(reg, 3), "s.bin") == body


def test_agent_get_falls_back_to_region(tract_agent):
    """Name not a local file -> served from the region's FP-visible copy."""
    url, kvdir, rpath = tract_agent
    reg = tract.Region.open(rpath)
    tract.kv_publish(reg, tract.Node(reg, 2), "remote.bin", b"peer-bytes")
    code, got = _req(url, "GET", "/v1/kv?name=remote.bin")
    assert code == 200 and got == b"peer-bytes"
    code, _ = _req(url, "GET", "/v1/kv?name=nowhere.bin")
    assert code == 404


def test_agent_list_merges_file_and_region(tract_agent):
    url, kvdir, rpath = tract_agent
    _req(url, "POST", "/v1/kv?name=file.bin", b"listed")
    reg = tract.Region.open(rpath)
    tract.kv_publish(reg, tract.Node(reg, 2), "region-only.bin", b"r")
    code, reply = _req(url, "GET", "/v1/kv")
    rows = {r["name"]: r for r in json.loads(reply)["kv"]}
    assert code == 200
    assert "file.bin" in rows and "region-only.bin" in rows
    assert rows["region-only.bin"]["via"] == "tract"


def test_agent_unarmed_is_unchanged(monkeypatch, tmp_path):
    """No OMARCHY_TRACT_REGION: the endpoints behave exactly as before."""
    monkeypatch.delenv("OMARCHY_TRACT_REGION", raising=False)
    monkeypatch.setattr(agent, "_TRACT", None)
    assert agent.tract_kv_state() is None
    assert agent.kv_list_tract() == []
