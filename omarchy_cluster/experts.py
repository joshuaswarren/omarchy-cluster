"""Routed experts read from the checkpoint file when the router picks them.

A mixture-of-experts stage whose routed experts do not fit its memory (Amazon Ergo: 573 GB of MXFP4 experts) keeps the
dense part of its layers resident and replaces each quantized expert projection with `StreamedSwitchLinear`: the
experts stay in the safetensors file, the router's picks are read on one io_uring with O_DIRECT where liburing is
installed (else with pread, where the page cache keeps what the node has room for) and the most recently used ones
stay as arrays, up to the layer's share of the planner's resident budget
(`planner.resident_experts`). The projection computes what `QuantizedSwitchLinear` computes, with one
`quantized_matmul` per picked expert, reading at most `chunk` experts of a call at a time (`planner.in_flight_bytes`
reserves them).
"""
import json
import os
import re
import struct
import sys
import time
from collections import OrderedDict
from threading import Lock

# Expert projections of mlx-lm's SwitchMLP (fc1, fc2) and SwitchGLU (gate_proj, up_proj, down_proj).
PROJECTIONS = ("fc1", "fc2", "gate_proj", "up_proj", "down_proj")
# Checkpoint names of the expert projections, at any prefix (as mlx-lm matches layers): the released Ergo shards, whose
# names its class (omarchy-mlx serve/mlx_omarchy_ergo) sanitizes, so a rename there must follow here; and the
# mlx_lm.convert names of SwitchMLP and SwitchGLU.
_ERGO = re.compile(r"(?:^|\.)layers\.(\d+)\.feed_forward\.(up|down)_proj(_scale)?$")
_CONVERTED = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.switch_mlp\.(%s)\.(weight|scales|biases)$" % "|".join(PROJECTIONS))


class RouteProfile:
    """Per-layer histogram of the router's expert picks, written as JSON to ``OMARCHY_ROUTE_PROFILE`` at every
    ``flush_every`` routing calls and at exit. The hit CDF it yields decides which experts are worth keeping
    resident when the checkpoint does not fit in RAM; nobody had measured real routing before 2026-12-07."""

    def __init__(self, path, flush_every=256):
        self.path = path
        self.flush_every = flush_every
        self.layers = {}  # layer -> {"tokens": n, "counts": numpy array}
        self.calls = 0

    @classmethod
    def from_env(cls, rank=None):
        """FILE from OMARCHY_ROUTE_PROFILE; a rank writes FILE.rank<N>.json so ranks sharing a host do not overwrite
        each other."""
        path = os.environ.get("OMARCHY_ROUTE_PROFILE", "").strip()
        if not path:
            return None
        if rank is not None:
            stem, ext = os.path.splitext(path)
            path = "%s.rank%d%s" % (stem, rank, ext)
        prof = cls(path)
        import atexit
        atexit.register(prof.flush)
        return prof

    def add(self, layer, picks, n_experts):
        """picks: an integer array [..., top_k] of expert ids from one routing call of `layer`. Counts are
        normalized per call (each call contributes top_k total): a wide prefill call must not outweigh the
        narrow decode calls whose picks the resident set is sized for."""
        
        import numpy as np
        picks = np.asarray(picks)
        row = self.layers.get(layer)
        if row is None:
            row = self.layers[layer] = {"tokens": 0, "counts": np.zeros(n_experts, dtype=np.float64)}
        rows = int(picks.size // (picks.shape[-1] or 1))
        row["counts"] += np.bincount(picks.reshape(-1), minlength=n_experts)[:n_experts] / max(rows, 1)
        row["tokens"] += rows
        self.calls += 1
        if self.calls % self.flush_every == 0:
            self.flush()

    def flush(self):
        data = {"calls": self.calls, "layers": {
            str(layer): {"tokens": row["tokens"], "counts": row["counts"].tolist()}
            for layer, row in sorted(self.layers.items())}}
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, self.path)


def expert_index(weight_map):
    """{(layer, projection, part): checkpoint name} of every expert tensor the streamer knows how to read."""
    out = {}
    for name in weight_map:
        m = _ERGO.search(name)
        if m:
            out[(int(m.group(1)), "fc1" if m.group(2) == "up" else "fc2", "scales" if m.group(3) else "weight")] = name
            continue
        m = _CONVERTED.search(name)
        if m:
            out[(int(m.group(1)), m.group(2), m.group(3))] = name
    return out

_NP_DTYPES = {"U8": "uint8", "I8": "int8", "F8_E4M3": "uint8", "F8_E5M2": "uint8", "F8_E8M0": "uint8",
              "U32": "uint32", "F16": "float16", "BF16": "uint16", "F32": "float32"}


def _read_tensor_extents(f):
    n = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(n))
    return {k: (v["dtype"], v["shape"], 8 + n + v["data_offsets"][0])
            for k, v in header.items() if k != "__metadata__"}


def tensor_extents(path):
    """{name: (dtype, shape, absolute byte offset)} of one safetensors file, from its header."""
    with open(path, "rb") as f:
        return _read_tensor_extents(f)


class ExpertSource:
    """One expert tensor ([experts, ...], expert axis first) in a safetensors file; reads one expert's slice.

    Every weight/scale/bias source in a shard shares its descriptor and parsed tensor index.
    The first routed layer that needs the shard opens it; later layers look up their offsets.
    """

    _shards = {}
    _shard_lock = Lock()

    @classmethod
    def _shard(cls, path):
        shard = cls._shards.get(path)
        if shard is None:
            # Reader threads can arrive at the same new shard together. Parse only once, and
            # keep a descriptor for the exact file whose header supplied the offsets.
            with cls._shard_lock:
                shard = cls._shards.get(path)
                if shard is None:
                    with open(path, "rb") as f:
                        extents = _read_tensor_extents(f)
                        shard = (os.dup(f.fileno()), extents)
                    cls._shards[path] = shard
        return shard

    def __init__(self, path, name, as_uint32=False):
        self.path, self.name, self.as_uint32 = path, name, as_uint32
        self._fd = None
        self._meta = None

    def _open(self):
        if self._fd is None:
            fd, extents = self._shard(self.path)
            dtype, shape, offset = extents[self.name]
            itemsize = {"uint8": 1, "int8": 1, "uint16": 2, "float16": 2, "uint32": 4, "float32": 4}[_NP_DTYPES[dtype]]
            per = itemsize
            for d in shape[1:]:
                per *= d
            self._meta = (dtype, shape, offset, per)
            self._fd = fd
        return self._meta

    _http_tls = None

    def _read_http(self, base_url, start, per):
        import http.client
        import threading
        import urllib.parse
        if ExpertSource._http_tls is None:
            ExpertSource._http_tls = threading.local()
        u = urllib.parse.urlparse(base_url)
        scheme = (u.scheme or "http").lower()
        default_port = 443 if scheme == "https" else 80
        key = (scheme, u.hostname, u.port or default_port)
        conns = getattr(ExpertSource._http_tls, "conns", None)
        if conns is None:
            conns = {}
            ExpertSource._http_tls.conns = conns
        prefix = u.path.rstrip("/")
        rel = "%s/%s" % (prefix, os.path.basename(self.path))
        headers = {"Range": "bytes=%d-%d" % (start, start + per - 1)}
        for attempt in range(2):
            conn = conns.get(key)
            if conn is None:
                cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
                conn = cls(key[1], key[2], timeout=60)
                conns[key] = conn
            try:
                conn.request("GET", rel, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status not in (200, 206) or len(raw) != per:
                    raise OSError("http range %d len=%d want=%d for %s" % (resp.status, len(raw), per, rel))
                return raw
            except Exception:
                try:
                    conn.close()
                except Exception:
                    pass
                conns.pop(key, None)
                if attempt == 1:
                    raise

    def _extent(self, e):
        _, shape, offset, per = self._open()
        if not 0 <= e < shape[0]:
            raise IndexError("expert %d of %d in %s" % (e, shape[0], self.name))
        return offset + e * per, per

    def read_bytes(self, e):
        """One expert's bytes; safe from any thread (pread or keep-alive HTTP Range)."""
        start, per = self._extent(e)
        http_base = os.environ.get("OMARCHY_EXPERT_HTTP_URL")
        if http_base:
            return self._read_http(http_base, start, per)
        raw = os.pread(self._fd, per, start)
        if len(raw) != per:
            raise OSError("short read of expert %d of %s in %s" % (e, self.name, self.path))
        return raw

    def to_array(self, raw):
        import mlx.core as mx
        import numpy as np
        dtype, shape, _, _ = self._open()
        if self.as_uint32:  # packed codes: the bytes as mlx lays them out, [out, in * bits / 32]
            return mx.array(np.frombuffer(raw, np.uint32).reshape(shape[1], -1))
        a = mx.array(np.frombuffer(raw, _NP_DTYPES[dtype]).reshape(shape[1:]))
        return a.view(mx.bfloat16) if dtype == "BF16" else a

    def read(self, e):
        return self.to_array(self.read_bytes(e))


# Parallel preads of one call's experts: 4 readers moved 477 -> 561 MB/s on the Spark's USB SSD and 1988 -> 2672 MB/s
# on the 13-inch's NVMe; 8 gained nothing more (pread_threads_bench.py, 17.8 MB random reads, page cache dropped).
# Where liburing is installed one io_uring replaces them: O_DIRECT reads in 1 MiB chunks, 64 in flight, moved
# 2570 -> 3003 MB/s on the 13-inch and 5234 -> 6195 on the 16-inch (receipts/2026-12-07-uring-expert-reads). The pool
# stays for HTTP Range reads and for hosts without io_uring (macOS).
READERS = 4
_pool = []
_rings = []


def _readers():
    if not _pool:
        from concurrent.futures import ThreadPoolExecutor
        _pool.append(ThreadPoolExecutor(READERS, thread_name_prefix="experts"))
    return _pool[0]


def _ring():
    """The read queue experts load through: io_uring on Linux, MTLIO on macOS, or None for the pread pool."""
    if not _rings:
        ring = None
        try:
            from . import iobatch
            if iobatch.available():
                ring = iobatch.IoRing()
        except OSError:  # io_uring disabled by the kernel (io_uring_disabled) or out of locked memory
            ring = None
        # MTLIO only edges out the pread pool on macOS (+5% on an M1 Ultra) and needs clang at first use: opt in.
        if ring is None and sys.platform == "darwin" and os.environ.get("OMARCHY_EXPERT_MTLIO") == "1":
            try:
                from . import mtlio
                if mtlio.available():
                    ring = mtlio.MtlQueue()
            except OSError:
                ring = None
        _rings.append(ring)
    return _rings[0]


def reserve_read_buffers(nbytes):
    """Let the read ring keep up to `nbytes` of read buffers registered: what `planner.in_flight_bytes` budgets for the
    experts one call reads at a time. Only the io_uring ring registers buffers; MTLIO and the pread pool ignore it."""
    ring = _ring()
    if ring is not None and hasattr(ring, "fixed_bytes"):
        ring.fixed_bytes = max(ring.fixed_bytes, int(nbytes))


def _queue(src, e):
    """One expert part's read, started now; `.result()` returns its bytes."""
    if isinstance(src, ExpertSource) and not os.environ.get("OMARCHY_EXPERT_HTTP_URL"):
        ring = _ring()
        if ring is not None:
            start, per = src._extent(e)
            return ring.read(src.path, start, per)
    return _readers().submit(src.read_bytes, e)


def _release(read):
    """An io_uring read's buffer goes back to the ring once `to_array` has copied it into an MLX array."""
    release = getattr(read, "release", None)
    if release is not None:
        release()


def expert_caches(layers):
    """The ExpertCache of every streamed projection in `layers` (None marks a layer another rank holds)."""
    out = []
    for layer in layers:
        switch = getattr(getattr(layer, "mlp", None), "switch_mlp", None)
        for p in ("fc1", "fc2", "gate_proj", "up_proj", "down_proj"):
            cache = getattr(getattr(switch, p, None), "cache", None)
            if isinstance(cache, ExpertCache):
                out.append(cache)
    return out


def read_totals(caches):
    """(seconds waited, experts read, bytes read, experts looked up) summed over `caches`."""
    return (sum(c.read_s for c in caches), sum(c.reads for c in caches), sum(c.read_bytes for c in caches),
            sum(getattr(c, "lookups", 0) for c in caches))


class ExpertCache:
    """The experts of one projection: the `capacity` most recently used as arrays, the rest read on demand. Experts
    `pin`ned from a route profile count against `capacity` but are never evicted. Used from the inference thread
    only: `_inflight` has no lock."""

    def __init__(self, sources, capacity, chunk=None):
        self.sources = sources  # {"weight": ExpertSource, "scales": ..., optional "biases": ...}
        self.capacity = capacity
        self.read_chunk = chunk  # the inference path's bound: never queue more experts' reads than a call does
        self.held = OrderedDict()
        self.pinned = set()
        self.protected = set()  # pins a repin must keep: the OMARCHY_EXPERT_PIN file contract
        self.reads = 0
        self.read_bytes = 0
        self.lookups = 0  # experts asked for, held or not: the hit rate is 1 - reads/lookups
        self.read_s = 0.0  # wall time the caller waited on reads and copies (omarchy-cluster bench reports it)
        self._inflight = {}  # (e, k) -> iobatch.Read or Future[bytes]: both answer .result()

    def _keys(self):
        return [k for k in ("weight", "scales", "biases") if k in self.sources]

    def _evict(self):
        while len(self.held) > self.capacity:
            del self.held[next(e for e in self.held if e not in self.pinned)]

    def pin(self, experts, protect=False):
        """Read `experts` (hottest first) now and hold them for good. A quarter of the slots, at least one, stays LRU:
        replaying the 2026-12-07 Ergo route profile, 32 slots hit 0.73 of picks this way, 0.78 all pinned and 0.64
        all LRU; the LRU share is kept for the locality a sampled replay cannot show. Pins already held count
        against the same budget, so `pinned` never reaches `capacity` and `_evict` always has a victim.
        `protect` marks the pins as load-time configuration that `repin` preserves."""
        want = list(dict.fromkeys(experts))
        top = [e for e in want if e not in self.pinned][:max(self.capacity - max(self.capacity // 4, 1)
                                                           - len(self.pinned), 0)]
        self.pinned.update(top)  # protect the new set before reads: a mid-batch _evict cannot drop one
        if protect:
            self.protected.update(e for e in want if e in self.pinned)
        if not top:
            return
        bound = self.read_chunk or len(top)
        for c in range(0, len(top), bound):
            self.get_many(top[c:c + bound])

    def repin(self, experts):
        """Re-derive the pinned set from live routing counts, keeping `protected` pins. Old unprotected pins are
        dropped first, so a distribution that drifted frees their slots before the new hot experts are read in;
        `pin` reads only the misses."""
        self.pinned = set(self.protected)
        self.pin(experts)

    def touch(self, experts):
        """Mark already-held experts in this chunk as recently used so earlier misses in the chunk cannot evict them."""
        for e in experts:
            if e in self.held:
                self.held.move_to_end(e)

    def drain_stale(self, keep):
        """Release completed in-flight reads of experts `keep` does not name: speculative reads a call never
        takes would otherwise sit in `_inflight` holding their buffers for the rest of the run. Reads still in
        flight stay: a later call may take them, and the prefetch cap bounds their bytes meanwhile."""
        keep = set(keep)
        for (e, k), read in list(self._inflight.items()):
            if e in keep or not getattr(read, "done", lambda: False)():
                continue
            try:
                read.result()
            except OSError:
                pass
            _release(read)
            del self._inflight[(e, k)]

    def submit(self, experts):
        """Start the reads of uncached experts without blocking the calling thread."""
        keys = self._keys()
        for k in keys:
            self.sources[k]._open()  # on this thread: the readers only pread
        for e in dict.fromkeys(experts):
            if e in self.held:
                continue
            for k in keys:
                if (e, k) not in self._inflight:
                    self._inflight[(e, k)] = _queue(self.sources[k], e)

    def take(self, e):
        """Return one expert's parts, waiting only on its own in-flight future (or submitting if absent)."""
        self.lookups += 1
        keys = self._keys()
        if e in self.held:
            for k in keys:
                self._inflight.pop((e, k), None)
            self.held.move_to_end(e)
            return self.held[e]
        t = time.perf_counter()
        self.submit([e])
        arrs = []
        for k in keys:
            read = self._inflight.pop((e, k))
            raw = read.result()
            self.read_bytes += len(raw)
            arrs.append(self.sources[k].to_array(raw))
            _release(read)
        self.read_s += time.perf_counter() - t
        parts = tuple(arrs)
        self.reads += 1
        self.held[e] = parts
        self.held.move_to_end(e)
        self._evict()
        return parts

    def get(self, e):
        return self.get_many([e])[0]

    def get_many(self, experts):
        """The parts of each expert, reading the ones not held in parallel; then the most recent `capacity` stay."""
        keys = self._keys()
        self.submit(experts)
        uniq = list(dict.fromkeys(experts))
        self.lookups += len(uniq)
        t = time.perf_counter()
        fresh = {}
        for e in uniq:
            if e in self.held:
                for k in keys:
                    self._inflight.pop((e, k), None)
                continue
            arrs = []
            for k in keys:
                read = self._inflight.pop((e, k))
                raw = read.result()
                self.read_bytes += len(raw)
                arrs.append(self.sources[k].to_array(raw))
                _release(read)
            fresh[e] = tuple(arrs)
        self.read_s += time.perf_counter() - t
        parts = {e: fresh[e] if e in fresh else self.held[e] for e in experts}
        self.reads += len(fresh)
        for e in experts:
            self.held[e] = parts[e]
            self.held.move_to_end(e)
        self._evict()
        return [parts[e] for e in experts]


def _streamed_linear_class():
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np

    class RoutePlan:
        """The pick tables of one routing call, shared by a switch's projections.

        A SwitchGLU feeds the same `indices` array to its three projections: the host sync, the sort and the
        host-to-device copies are done once per layer instead of three times. The key is the array object:
        the caller holds it through the call, so a held key cannot alias a new array."""

        __slots__ = ("key", "value", "layer", "profile", "n_experts",
                     "counts", "calls", "caches", "autopin_every", "last_picks", "next_plan")

        def __init__(self, layer=None, profile=None, n_experts=0):
            self.key = None
            self.value = None
            self.layer, self.profile, self.n_experts = layer, profile, n_experts
            self.counts = np.zeros(n_experts, dtype=np.float64) if n_experts else None
            self.calls = 0
            self.caches = ()  # the layer's ExpertCaches; stream_experts assigns them
            self.last_picks = ()
            self.next_plan = None  # the next streamed layer's plan: stream_experts links them for prefetch
            every = os.environ.get("OMARCHY_EXPERT_AUTOPIN_EVERY", "32").strip()
            self.autopin_every = int(every) if every.isdecimal() else 0

        def record(self, picks):
            """Accumulate this layer's routing counts and, every `autopin_every` calls, repin each cache's
            hottest experts so the resident set tracks the live distribution: the pinned hits stop paying
            cold reads — the bound this whole path exists to reduce (0.73 hit at 32 slots on the
            2026-12-07 profile replay, the same split pin() uses). Counts are normalized per call so a
            wide prefill call does not bury the decode calls that dominate a long run's wall time."""
            if self.profile is not None:
                self.profile.add(self.layer, picks, self.n_experts)
            if self.counts is None:
                return
            picks = np.asarray(picks)
            self.last_picks = tuple(int(e) for e in np.unique(picks))
            rows = max(1, picks.size // (picks.shape[-1] or 1))
            self.counts += np.bincount(picks.reshape(-1),
                                       minlength=self.n_experts)[:self.n_experts] / rows
            self.calls += 1
            if self.caches and self.autopin_every and self.calls % self.autopin_every == 0:
                hot = [int(e) for e in np.argsort(-self.counts) if self.counts[e] > 0]
                for cache in self.caches:
                    cache.repin(hot)

        def prefetch_next(self):
            """Start reads of the next streamed layer's likely experts while this layer computes: routing is
            step-local (the 2026-12-09 e2e legs kept ~0.74-0.82 of picks step to step), so its last call's picks
            predict most of its next misses. Speculative reads never enter `held` unless taken, and drain_stale
            frees the misses: wrong guesses cost disk bandwidth, never cache slots. Bounded by
            OMARCHY_EXPERT_PREFETCH_NEXT (default 0 = off; N enables with an N-pick cap) hottest picks by
            live routing counts. Default-off: picks-96d measures only ~0.34 of a layer's next-step picks in its
            previous set, so speculative reads waste ~2/3 of their bandwidth on a disk-bound stage — enable where
            routing is stickier or reads are cheap."""
            if self.next_plan is None or not self.next_plan.last_picks:
                return
            raw = os.environ.get("OMARCHY_EXPERT_PREFETCH_NEXT", "0").strip()
            cap = int(raw) if raw.isdecimal() else 0  # anything unparseable keeps prefetch off
            if cap <= 0:
                return
            picks = self.next_plan.last_picks
            counts = self.next_plan.counts
            if counts is not None and len(picks) > cap:
                picks = sorted(picks, key=lambda e: -counts[e])[:cap]
            for cache in self.next_plan.caches:
                cache.submit(picks)

        def of(self, indices, chunk):
            if indices is self.key:
                return self.value
            picks = np.array(indices)
            self.record(picks)
            flat = picks.reshape(-1)
            order = np.argsort(flat, kind="stable")
            by_expert = flat[order]
            uniq, starts = np.unique(by_expert, return_index=True)
            chunks = []
            for c in range(0, len(uniq), chunk):
                experts = uniq[c:c + chunk]
                lo, hi = starts[c], (starts[c + chunk] if c + chunk < len(uniq) else flat.size)
                chunks.append((experts, list(starts[c:c + len(experts)]) + [hi], mx.array(order[lo:hi])))
            inverse = np.empty_like(order)
            inverse[order] = np.arange(order.size)
            self.key = indices
            self.value = (picks, chunks, mx.array(inverse), len(uniq))
            return self.value

    class StreamedSwitchLinear(nn.Module):
        """QuantizedSwitchLinear over experts that live in the checkpoint file (see the module docstring)."""

        def __init__(self, like, cache, chunk, plan, next_cache=None):
            super().__init__()
            self.group_size, self.bits, self.mode = like.group_size, like.bits, like.mode
            self.cache = cache  # a plain object, so not a parameter: nothing here is evaluated at load
            self.chunk = chunk
            self.plan = plan  # one RoutePlan per switch, shared by its projections
            self._next_cache = next_cache

        def __call__(self, x, indices, sorted_indices=False):
            # The router's picks decide what to read, so they are evaluated here.
            picks, chunks, inverse, n_uniq = self.plan.of(indices, self.chunk)
            overlap = os.environ.get("OMARCHY_EXPERT_OVERLAP", "1") != "0"
            # With one token row and distinct picks the broadcast copies are the same row: feed x to every
            # expert instead of building and re-gathering them.
            single = x.size == x.shape[-1] * x.shape[-2] and picks.size == n_uniq
            if not single:
                # One row per (token, pick): SwitchMLP passes x as [..., 1, 1, D] against [..., k] picks,
                # or sorted [M, 1, D]
                rows = mx.broadcast_to(x, picks.shape + tuple(x.shape[-2:])).reshape(picks.size, *x.shape[-2:])
            outs = []
            for ci, (experts, ends, order_mx) in enumerate(chunks):
                eids = [int(e) for e in experts]
                # one matmul per expert over its rows (contiguous once sorted): stacking the experts for gather_qmm
                # would copy every one of them, held or not, on each call
                sel = rows[order_mx] if not single else x.reshape(1, *x.shape[-2:])
                if overlap:
                    self.cache.touch(eids)
                    self.cache.submit(eids)
                    if ci + 1 < len(chunks):
                        self.cache.submit([int(e) for e in chunks[ci + 1][0]])
                    elif self._next_cache is not None and n_uniq <= self.chunk:
                        self._next_cache.submit(eids)
                    chunk_outs = []
                    for e, s, t in zip(eids, ends[:len(eids)], ends[1:]):
                        p = self.cache.take(e)
                        y_e = mx.quantized_matmul(sel[s - ends[0]:t - ends[0]] if not single else sel,
                                                  *p, transpose=True, group_size=self.group_size,
                                                  bits=self.bits, mode=self.mode)
                        mx.async_eval(y_e)
                        chunk_outs.append(y_e)
                    outs.extend(chunk_outs)
                else:
                    parts = self.cache.get_many(eids)
                    outs.extend(mx.quantized_matmul(sel[s - ends[0]:t - ends[0]] if not single else sel,
                                                    *p, transpose=True, group_size=self.group_size,
                                                    bits=self.bits, mode=self.mode)
                                for p, s, t in zip(parts, ends[:len(eids)], ends[1:]))
                if n_uniq > self.chunk:
                    mx.eval(outs[-len(experts):])  # a prefill: free this chunk's experts before the next is read
            y = mx.concatenate(outs)[inverse]
            return y.reshape(*picks.shape, *y.shape[-2:])

    class PrefetchedShared(nn.Module):
        """Runs a layer's shared_experts asynchronously while streamed routed experts are being read."""

        def __init__(self, inner):
            super().__init__()
            self.inner = inner
            self._pending_id = None
            self._pending_out = None

        def prefetch(self, x):
            out = self.inner(x)
            mx.async_eval(out)
            self._pending_id = id(x)
            self._pending_out = out

        def __call__(self, x):
            if self._pending_out is not None and self._pending_id == id(x):
                out = self._pending_out
                self._pending_id = None
                self._pending_out = None
                return out
            self._pending_id = None
            self._pending_out = None
            return self.inner(x)

    class FusedStreamedSwitchMLP(nn.Module):
        """Streamed SwitchMLP that fuses fc1 -> activation -> fc2 per expert in decode and overlaps shared_experts."""

        def __init__(self, switch, shared_hook=None):
            super().__init__()
            self.fc1 = switch.fc1
            self.fc2 = switch.fc2
            self.activation = switch.activation
            self._shared = shared_hook

        def __call__(self, x, indices):
            fuse = (os.environ.get("OMARCHY_EXPERT_OVERLAP", "1") != "0"
                    and os.environ.get("OMARCHY_EXPERT_FUSE", "1") != "0")
            if not fuse:
                h = self.activation(self.fc1(mx.expand_dims(x, (-2, -3)), indices))
                return self.fc2(h, indices).squeeze(-2)
            picks = np.array(indices)
            flat = picks.reshape(-1)
            order = np.argsort(flat, kind="stable")
            by_expert = flat[order]
            uniq, starts = np.unique(by_expert, return_index=True)
            chunk = self.fc1.chunk
            if len(uniq) > chunk:
                # Prefill: keep the bounded-memory sequential fc1 -> fc2 chunk path (overlapping
                # multi-token shared_experts GEMM with chunked fc2 qmm regressed prefill on CPU).
                h = self.activation(self.fc1(mx.expand_dims(x, (-2, -3)), indices))
                return self.fc2(h, indices).squeeze(-2)
            # Decode (single chunk): interleave (fc1[e], fc2[e]) reads, overlap shared_experts, fuse fc1 -> act -> fc2.
            plan = self.fc1.plan  # this path never calls plan.of, so the picks are recorded here
            plan.record(picks)
            x_exp = mx.expand_dims(x, (-2, -3))
            rows = mx.broadcast_to(x_exp, picks.shape + tuple(x_exp.shape[-2:])).reshape(flat.size, *x_exp.shape[-2:])
            eids = [int(e) for e in uniq]
            ends = list(starts[1:]) + [flat.size]
            c1, c2 = self.fc1.cache, self.fc2.cache
            c1.drain_stale(eids)
            c2.drain_stale(eids)
            c1.touch(eids)
            c2.touch(eids)
            for e in eids:
                c1.submit([e])
                c2.submit([e])
            plan.prefetch_next()
            if self._shared is not None:
                self._shared.prefetch(x)
            sel = rows[mx.array(order)]
            outs = []
            for e, s, t in zip(eids, starts, ends):
                p1 = c1.take(e)
                h_e = self.activation(mx.quantized_matmul(
                    sel[s:t], *p1, transpose=True,
                    group_size=self.fc1.group_size, bits=self.fc1.bits, mode=self.fc1.mode))
                p2 = c2.take(e)
                y_e = mx.quantized_matmul(
                    h_e, *p2, transpose=True,
                    group_size=self.fc2.group_size, bits=self.fc2.bits, mode=self.fc2.mode)
                mx.async_eval(y_e)
                outs.append(y_e)
            inverse = np.empty_like(order)
            inverse[order] = np.arange(order.size)
            y = mx.concatenate(outs)[mx.array(inverse)]
            return y.reshape(*picks.shape, *y.shape[-2:]).squeeze(-2)

    return StreamedSwitchLinear, RoutePlan, PrefetchedShared, FusedStreamedSwitchMLP


def _names(index, i, projections):
    got = {p: {part: index[(i, p, part)] for part in ("weight", "scales", "biases") if (i, p, part) in index}
           for p in projections}
    return got if all("weight" in parts and "scales" in parts for parts in got.values()) else None


def stream_experts(layers, model_dir, weight_map, capacity, chunk, rank=None):
    """Replace the quantized expert projections of every held layer (None marks a layer another rank holds) by streamed
    ones reading from model_dir, each keeping `capacity` experts and reading at most `chunk` at a time. Layers without
    quantized routed experts are left as they are. Returns how many layers stream. Their resident expert arrays are
    dropped unread, so a lazy load never reads them. `rank` names this rank's route profile file.
    OMARCHY_EXPERT_PIN=FILE, a route profile from an earlier run, pins each layer's most picked experts at load.
    Those pins are protected: an autopin repin rotates the slots left over but never drops them."""
    cls, plan_cls, prefetched_shared_cls, fused_mlp_cls = _streamed_linear_class()
    profile = RouteProfile.from_env(rank)
    pin_path = os.environ.get("OMARCHY_EXPERT_PIN", "").strip()
    hot = {}
    if pin_path:
        with open(pin_path) as f:
            hot = {int(i): sorted((e for e, n in enumerate(row["counts"]) if n), key=lambda e: -row["counts"][e])
                   for i, row in json.load(f)["layers"].items()}
    index = expert_index(weight_map)
    count = 0
    plans = []
    for i, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        switch = getattr(mlp, "switch_mlp", None)
        projections = [p for p in PROJECTIONS if hasattr(getattr(switch, p, None), "scales")]
        if not projections:
            continue
        for p in projections:
            q = getattr(switch, p)
            if "bias" in q or getattr(q, "global_scale", None) is not None:
                raise ValueError("layer %d %s: expert bias or global scale is not streamed" % (i, p))
        names = _names(index, i, projections)
        if names is None:
            raise KeyError("layer %d: no quantized expert tensors under a known name in the index" % i)
        caches = {}
        for p, parts in names.items():
            sources = {part: ExpertSource(os.path.join(model_dir, weight_map[name]), name, as_uint32=part == "weight")
                       for part, name in parts.items()}
            caches[p] = ExpertCache(sources, capacity, chunk)
            if hot.get(i):
                caches[p].pin(hot[i], protect=True)
        ordered = [p for p in PROJECTIONS if p in caches]
        # the projections of this switch route the same picks: build the tables once
        plan = plan_cls(layer=i, profile=profile, n_experts=int(getattr(switch, ordered[0]).scales.shape[0]))
        plan.caches = tuple(caches[p] for p in ordered)
        for idx, p in enumerate(ordered):
            nxt = caches[ordered[idx + 1]] if idx + 1 < len(ordered) else None
            setattr(switch, p, cls(getattr(switch, p), caches[p], chunk, plan, next_cache=nxt))
        if ordered == ["fc1", "fc2"] and hasattr(switch, "activation"):
            shared = getattr(mlp, "shared_experts", None)
            hook = None
            if shared is not None and not isinstance(shared, prefetched_shared_cls):
                hook = prefetched_shared_cls(shared)
                mlp.shared_experts = hook
            mlp.switch_mlp = fused_mlp_cls(switch, shared_hook=hook)
        plans.append(plan)
        count += 1
    for prev, nxt in zip(plans, plans[1:]):
        prev.next_plan = nxt
    return count
