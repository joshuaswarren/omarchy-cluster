"""Host-path step-loop strip: out-of-process SHA-256 prompt-prefix hashing (Workbook #144).

INTELLECT-4 Appendix C.4 (2026-12-19, https://www.primeintellect.ai/papers/intellect-4.pdf):
vLLM hashes prompts and tracks cache blocks on the CPU inside the engine process - a
75k-token prompt needs about 19,000 chained SHA-256 hashes - and the engines on a node
run in lockstep, so a delay in one stalls all of them. Moving the block hashing to a
separate process cut the per-request overhead from 51 ms to 0.36 ms. The two companion
changes are chunked prefix lookups (probe block hashes in chunks instead of one block
at a time) and run-length null blocks (store a run of null block IDs as one repeated
ID).

This module ports the hashing pieces, engine-agnostic:

- ``chain_digests`` / ``prefix_digest``: chained SHA-256 over blocks of prompt bytes
  or packed token IDs. Block i's digest includes block i-1's digest (seeded from a
  constant), so equal prefixes hash equal and a longer block cannot alias a shorter
  one.
- ``PrefixHasher``: a persistent ``python -m omarchy_cluster.prefix_hash worker``
  subprocess. The prompt travels through a shared-memory slab and a one-byte doorbell
  on a pipe; ``submit`` returns a ``concurrent.futures.Future`` so the request thread
  never hashes inline. The worker is spawned lazily, restarted on death, and a
  request that cannot be served by the worker falls back to inline hashing rather
  than failing.
- ``chunked_prefix_lookup``: longest present prefix of a block-digest list by probing
  chunk boundaries (binary search) before scanning one chunk.
- ``rle_null_blocks`` / ``expand_null_blocks``: run-length encoding of the null block
  id in block-ID lists.
- ``PrefixIndex``: bounded set of seen block digests; ``observe`` returns how many
  leading blocks of a prompt were seen before (prefix reuse).
"""
from __future__ import annotations

import atexit
import hashlib
import json
import os
import select
import shutil
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import Future, InvalidStateError
from dataclasses import dataclass

BLOCK_ELEMS = 64  # default block: 64 prompt bytes, or 64 token IDs with elem_size=4
SEED = b"omarchy-cluster/prefix-hash/v1\x00"
MAX_BYTES = 1 << 20  # 1 MiB prompt slab (the largest prompt a request hashes out of process)
MAX_BLOCKS = 1 << 15  # 32,768 block digests per request (1 MiB digest area)
MAX_QUEUED_BYTES = 8 << 20  # parked prompt bytes cap; past it submit() hashes inline like the oversize path
WORKER_TIMEOUT_S = 30.0  # bounded wait on the worker's doorbell; a hung worker falls back inline
_HDR = struct.Struct("<QQIIQ")  # n_bytes, n_blocks, elem_size, block_elems, compute_ns
_HDR_SIZE = 64
_DIGEST = 32


@dataclass(frozen=True)
class PrefixDigest:
    """Chained SHA-256 block digests of one prompt. Empty input: no blocks, ``digest`` is the seed."""

    digests: tuple
    compute_ms: float = 0.0

    @property
    def blocks(self) -> int:
        return len(self.digests)

    @property
    def digest(self) -> str:
        return (self.digests[-1] if self.digests else _seed_digest()).hex()

    @property
    def digest16(self) -> str:
        return self.digest[:16]


def _seed_digest() -> bytes:
    return hashlib.sha256(SEED).digest()


_SEED_DIGEST = _seed_digest()


def chain_digests(data: bytes, elem_size: int = 1, block: int = BLOCK_ELEMS) -> list:
    """Chained SHA-256 block digests of ``data`` (one 32-byte digest per block).

    ``data`` is viewed as elements of ``elem_size`` bytes (1 for text, 4 for packed
    uint32 token ids) cut into blocks of ``block`` elements. The final block keeps its
    short length, and its byte length is part of the hash input so a short block cannot
    alias a longer one. Each digest is ``sha256(prev || len(chunk) || chunk)`` with
    ``prev`` seeded by ``SEED``."""
    if elem_size not in (1, 2, 4, 8):
        raise ValueError("elem_size must be 1, 2, 4 or 8 (got %r)" % (elem_size,))
    if block < 1:
        raise ValueError("block must be at least 1 element")
    if len(data) % elem_size:
        raise ValueError("data length %d is not a whole number of %d-byte elements"
                         % (len(data), elem_size))
    step = elem_size * block
    out = []
    prev = _seed_digest()
    for off in range(0, len(data), step):
        chunk = data[off:off + step]
        h = hashlib.sha256(prev)
        h.update(struct.pack("<I", len(chunk)))
        h.update(chunk)
        prev = h.digest()
        out.append(prev)
    return out


def prefix_digest(data: bytes, elem_size: int = 1, block: int = BLOCK_ELEMS) -> PrefixDigest:
    """Synchronous prompt-prefix digest (the inline path)."""
    t0 = time.perf_counter()
    digests = chain_digests(data, elem_size, block)
    return PrefixDigest(tuple(digests), round((time.perf_counter() - t0) * 1e3, 4))


def chunked_prefix_lookup(blocks, contains, chunk: int = 16) -> int:
    """Length of the longest prefix of ``blocks`` whose every element satisfies ``contains``.

    ``contains`` must be prefix-closed (present only if everything before it is), so
    presence at chunk boundaries is monotone: binary-search the boundaries, then scan
    only the first chunk whose boundary is missing - O(log(blocks/chunk) + chunk)
    lookups instead of one per block."""
    blocks = list(blocks)
    n = len(blocks)
    if n == 0:
        return 0
    chunk = max(1, int(chunk))
    n_chunks = (n + chunk - 1) // chunk

    def boundary(k: int) -> int:
        return min((k + 1) * chunk, n) - 1

    lo, hi = 0, n_chunks
    while lo < hi:
        mid = (lo + hi) // 2
        if contains(blocks[boundary(mid)]):
            lo = mid + 1
        else:
            hi = mid
    if lo == n_chunks:
        return n
    start = lo * chunk
    for i in range(start, min(start + chunk, n)):
        if not contains(blocks[i]):
            return i
    return min(start + chunk, n)  # pragma: no cover - the boundary probe said missing


def rle_null_blocks(ids, null_id: int = 0) -> list:
    """Run-length encode runs of ``null_id``: a run of N becomes one ``(null_id, N)``
    tuple; every other ID stays as-is, in order. Exact inverse of ``expand_null_blocks``."""
    out = []
    run = 0
    for i in ids:
        if i == null_id:
            run += 1
            continue
        if run:
            out.append((null_id, run))
            run = 0
        out.append(i)
    if run:
        out.append((null_id, run))
    return out


def expand_null_blocks(encoded, null_id: int = 0) -> list:
    """Inverse of ``rle_null_blocks``."""
    out = []
    for item in encoded:
        if isinstance(item, tuple):
            value, count = item
            if value != null_id or not isinstance(count, int) or count < 1:
                raise ValueError("bad null-block run %r" % (item,))
            out.extend([value] * count)
        else:
            out.append(item)
    return out


class PrefixIndex:
    """Bounded set of seen prompt block digests with prefix-reuse accounting.

    ``observe`` returns how many leading blocks of a prompt were already seen (chunked
    lookup), then records the prompt's blocks. Eviction is FIFO by block; when the
    digest set passes ``max_blocks`` the oldest half is dropped, and any digest left
    without its chain parent is dropped with it, so ``contains`` stays prefix-closed
    and the chunked lookup's monotonicity assumption holds."""

    def __init__(self, max_blocks: int = 1 << 16, chunk: int = 16):
        if max_blocks < 1:
            raise ValueError("max_blocks must be at least 1")
        self.max_blocks = int(max_blocks)
        self.chunk = int(chunk)
        self._seen = set()
        self._order = deque()
        self._parent = {}  # digest -> the digest it was chained from (_SEED_DIGEST at block 0)
        self._lock = threading.Lock()
        self.requests = 0
        self.blocks_total = 0
        self.reused_blocks = 0

    def observe(self, digests) -> int:
        digests = tuple(digests)
        with self._lock:
            self.requests += 1
            self.blocks_total += len(digests)
            reuse = chunked_prefix_lookup(digests, self._seen.__contains__, self.chunk)
            self.reused_blocks += reuse
            prev = _SEED_DIGEST
            for d in digests:
                if d not in self._seen:
                    self._seen.add(d)
                    self._order.append(d)
                    self._parent[d] = prev
                prev = d
            self._evict()
            return reuse

    def _evict(self):
        while len(self._order) > self.max_blocks:
            for _ in range(max(1, len(self._order) // 2)):
                old = self._order.popleft()
                self._seen.discard(old)
                self._parent.pop(old, None)
            self._repair_closure()

    def _repair_closure(self):
        # _order is parent-before-child: a digest is appended only after its chain
        # parent was already seen, so one pass drops every orphan a partial eviction
        # created and leaves contains() prefix-closed for the chunked lookup.
        kept = deque()
        kept_set = set()
        for d in self._order:
            parent = self._parent.get(d, _SEED_DIGEST)
            if parent == _SEED_DIGEST or parent in kept_set:
                kept.append(d)
                kept_set.add(d)
        self._order = kept
        self._seen = kept_set
        for d in list(self._parent):
            if d not in kept_set:
                self._parent.pop(d, None)

    def __len__(self):
        return len(self._seen)

    def snapshot(self) -> dict:
        with self._lock:
            return {"requests": self.requests, "blocks": self.blocks_total,
                    "reused_blocks": self.reused_blocks, "seen_blocks": len(self._seen)}


class InlinePrefixHasher:
    """Synchronous hasher with the same ``submit`` contract as ``PrefixHasher``."""

    mode = "inline"

    def submit(self, data: bytes, *, elem_size: int = 1, block: int = BLOCK_ELEMS) -> Future:
        fut: Future = Future()
        fut.set_result(prefix_digest(bytes(data), elem_size, block))
        return fut

    def stats(self) -> dict:
        return {"mode": self.mode, "submitted": 0, "completed": 0, "inline_fallbacks": 0,
                "restarts": 0}

    def close(self) -> None:
        pass


# -- out-of-process worker -----------------------------------------------------

def _digests_offset() -> int:
    """Digest area starts after the header plus the fixed prompt slab; both sides
    derive the same offset from the slab geometry, so no size exchange is needed."""
    return _HDR_SIZE + MAX_BYTES


def _slab_size() -> int:
    return _digests_offset() + _DIGEST * MAX_BLOCKS


def _worker_main(shm_name: str, req_fd: int, resp_fd: int) -> int:
    """Worker loop: wait for the one-byte request doorbell, read the prompt from the
    shared slab, chain the SHA-256 block digests into the digest area, stamp the
    header, ring the response doorbell. EOF on the request pipe exits."""
    from multiprocessing import shared_memory

    shm = shared_memory.SharedMemory(name=shm_name)
    tokens_off = _HDR_SIZE
    digests_off = _digests_offset()
    try:
        while True:
            sig = os.read(req_fd, 1)
            if not sig:
                return 0
            n_bytes, _n_blocks, elem_size, block_elems, _ = _HDR.unpack_from(shm.buf, 0)
            t0 = time.perf_counter_ns()
            data = bytes(shm.buf[tokens_off:tokens_off + n_bytes])
            digests = chain_digests(data, elem_size, block_elems)
            for i, d in enumerate(digests):
                shm.buf[digests_off + i * _DIGEST:digests_off + (i + 1) * _DIGEST] = d
            compute_ns = time.perf_counter_ns() - t0
            _HDR.pack_into(shm.buf, 0, n_bytes, len(digests), elem_size, block_elems, compute_ns)
            os.write(resp_fd, b"\x01")
    finally:
        shm.close()


class PrefixHasher:
    """Out-of-process chained SHA-256 hasher over a shared-memory slab.

    ``submit(data, elem_size=..., block=...)`` returns a Future; a single worker thread
    owns the slab and the pipe doorbell and talks to the worker subprocess, so the
    caller's thread never hashes inline. Requests larger than the slab (1 MiB of prompt
    bytes or 32,768 blocks), requests after a worker failure, and requests still parked
    in the queue when ``close()`` runs hash inline instead of failing or hanging."""

    mode = "proc"

    def __init__(self, *, python: str | None = None):
        self._python = python or sys.executable
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._queue: deque = deque()
        self._queued_bytes = 0  # prompt bytes parked in _queue; capped by MAX_QUEUED_BYTES
        self._shm = None
        self._proc: subprocess.Popen | None = None
        self._req_w: int | None = None
        self._resp_r: int | None = None
        self._thread: threading.Thread | None = None
        self._closed = False
        self._restarts = 0
        self.submitted = 0
        self.completed = 0
        self.inline_fallbacks = 0
        # The worker is a child process holding a shared-memory name: clean both up at exit.
        atexit.register(self.close)

    # -- public API --------------------------------------------------------
    def submit(self, data: bytes, *, elem_size: int = 1, block: int = BLOCK_ELEMS) -> Future:
        data = bytes(data)
        if len(data) % elem_size:
            raise ValueError("data length %d is not a whole number of %d-byte elements"
                             % (len(data), elem_size))
        n_blocks = (-(-len(data) // (elem_size * block))) if data else 0
        fut: Future = Future()
        if len(data) > MAX_BYTES or n_blocks > MAX_BLOCKS:
            self.inline_fallbacks += 1
            fut.set_result(prefix_digest(data, elem_size, block))
            return fut
        queued_out = False
        with self._cond:
            if self._closed:
                raise RuntimeError("hasher is closed")
            if self._queued_bytes + len(data) > MAX_QUEUED_BYTES:
                queued_out = True
            else:
                self.submitted += 1
                self._ensure_started()
                self._queue.append((data, elem_size, block, fut))
                self._queued_bytes += len(data)
                self._cond.notify_all()
        if queued_out:
            self.inline_fallbacks += 1
            fut.set_result(prefix_digest(data, elem_size, block))
        return fut

    def stats(self) -> dict:
        return {"mode": self.mode, "submitted": self.submitted, "completed": self.completed,
                "inline_fallbacks": self.inline_fallbacks, "restarts": self._restarts,
                "worker_pid": self._proc.pid if self._proc is not None else None}

    def close(self) -> None:
        with self._cond:
            self._closed = True
            # Take the parked backlog with the flag so no accepted submit is
            # left behind the worker loop's exit: once _closed is set the loop
            # breaks at its next wake, so anything still in _queue would keep a
            # pending future forever (wB review, #278).
            pending = list(self._queue)
            self._queue.clear()
            self._queued_bytes = 0
            self._cond.notify_all()
        thread, self._thread = self._thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5)
        self._stop_worker()
        # Settle the backlog inline (the same degrade path this class documents
        # for an oversize request or a dead worker) instead of dropping it or
        # raising at a caller whose submit() was already accepted. Claim each
        # future before hashing: a concurrent cancel() must not win the race
        # and strand the rest of the backlog.
        for data, elem_size, block, fut in pending:
            if fut.done():
                # A parked future cancelled by its caller is done() yet stays
                # in CANCELLED, which concurrent.futures.wait() never reports
                # finished — only FINISHED and CANCELLED_AND_NOTIFIED count.
                # These futures are exclusively ours (no executor claims
                # them), so claim them here: the False return only notifies
                # waiters and there is nothing left to hash.
                if fut.cancelled():
                    fut.set_running_or_notify_cancel()
                continue
            if not fut.set_running_or_notify_cancel():
                continue
            self.inline_fallbacks += 1
            try:
                result = prefix_digest(data, elem_size, block)
            except Exception as exc:  # noqa: BLE001 - one bad parked item must not strand the rest
                try:
                    fut.set_exception(exc)
                except InvalidStateError:
                    pass
                continue
            try:
                fut.set_result(result)
            except InvalidStateError:
                pass

    # -- worker plumbing ---------------------------------------------------
    def _ensure_started(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="prefix-hash", daemon=True)
            self._thread.start()

    def _spawn(self) -> None:
        from multiprocessing import shared_memory

        self._shm = shared_memory.SharedMemory(create=True, size=_slab_size())
        req_r, req_w = os.pipe()
        resp_r, resp_w = os.pipe()
        env = dict(os.environ)
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
        if root not in parts:
            env["PYTHONPATH"] = os.pathsep.join([root] + parts)
        try:
            self._proc = subprocess.Popen(
                [self._python, "-m", "omarchy_cluster.prefix_hash", "worker",
                 self._shm.name, str(req_r), str(resp_w)],
                pass_fds=(req_r, resp_w), env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            for fd in (req_r, req_w, resp_r, resp_w):
                os.close(fd)
            self._discard_shm()
            raise
        os.close(req_r)
        os.close(resp_w)
        self._req_w, self._resp_r = req_w, resp_r

    def _discard_shm(self) -> None:
        shm, self._shm = self._shm, None
        if shm is not None:
            try:
                shm.close()
                shm.unlink()
            except OSError:
                pass

    def _stop_worker(self) -> None:
        for fd in (self._req_w, self._resp_r):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self._req_w = self._resp_r = None
        proc, self._proc = self._proc, None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:  # noqa: BLE001 - best-effort teardown
                pass
        self._discard_shm()

    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._closed:
                    self._cond.wait()
                if self._closed:
                    break
                data, elem_size, block, fut = self._queue.popleft()
                self._queued_bytes -= len(data)
            # Same settlement rule as close(): a cancelled future must reach
            # CANCELLED_AND_NOTIFIED for wait() callers, and claiming returns
            # False there — no work to do. Once claimed the future is RUNNING
            # so a cancel() during the round trip is refused, not a race.
            if not fut.set_running_or_notify_cancel():
                continue
            try:
                result = self._round_trip(data, elem_size, block)
            except Exception:  # noqa: BLE001 - a dead or hung worker degrades to inline hashing
                self._restart_worker()
                self.inline_fallbacks += 1
                result = prefix_digest(data, elem_size, block)
            self.completed += 1
            fut.set_result(result)
        self._stop_worker()

    def _restart_worker(self) -> None:
        had_worker = self._proc is not None or self._shm is not None
        if had_worker:
            self._stop_worker()
        if self._restarts < 8:
            self._restarts += 1
            try:
                self._spawn()
            except OSError:
                self._proc = None

    def _round_trip(self, data: bytes, elem_size: int, block: int) -> PrefixDigest:
        if self._proc is None or self._shm is None or self._req_w is None or self._resp_r is None:
            self._spawn()
            if self._proc is None or self._shm is None:
                raise RuntimeError("prefix-hash worker did not start")
        shm = self._shm
        shm.buf[_HDR_SIZE:_HDR_SIZE + len(data)] = data
        _HDR.pack_into(shm.buf, 0, len(data), 0, elem_size, block, 0)
        os.write(self._req_w, b"\x01")
        ready, _, _ = select.select([self._resp_r], [], [], WORKER_TIMEOUT_S)
        if not ready:
            raise RuntimeError("prefix-hash worker timed out after %.0fs" % WORKER_TIMEOUT_S)
        sig = os.read(self._resp_r, 1)
        if sig != b"\x01":
            raise RuntimeError("prefix-hash worker exited")
        _n_bytes, n_blocks, _elem, _block, compute_ns = _HDR.unpack_from(shm.buf, 0)
        digests_off = _digests_offset()
        digests = tuple(bytes(shm.buf[digests_off + i * _DIGEST:digests_off + (i + 1) * _DIGEST])
                        for i in range(int(n_blocks)))
        return PrefixDigest(digests, round(compute_ns / 1e6, 4))


class PrefixTracker:
    """Out-of-process prompt-prefix digest plus prefix-reuse accounting, for a request path.

    ``submit(text)`` hands a prompt to the hasher without blocking; ``collect(future)``
    builds the telemetry dict once the digest is ready (returns None while pending, so a
    caller never waits on the worker)."""

    def __init__(self, *, hasher=None, index=None):
        self.hasher = hasher if hasher is not None else PrefixHasher()
        self.index = index if index is not None else PrefixIndex()

    def submit(self, text: str) -> Future:
        return self.hasher.submit(text.encode("utf-8"))

    def collect(self, fut) -> dict | None:
        if fut is None or not fut.done():
            return None
        try:
            d = fut.result()
        except Exception:  # noqa: BLE001 - telemetry only; a failed digest drops the field
            return None
        reuse = self.index.observe(d.digests)
        return {"prompt_prefix_sha256": d.digest16, "prompt_blocks": d.blocks,
                "prompt_reuse_blocks": reuse, "prompt_hash_ms": d.compute_ms}

    def stats(self) -> dict:
        return {**self.hasher.stats(), "index": self.index.snapshot()}

    def close(self) -> None:
        self.hasher.close()


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) == 4 and argv[0] == "worker":
        return _worker_main(argv[1], int(argv[2]), int(argv[3]))
    if len(argv) == 1 and argv[0] == "digest":
        data = sys.stdin.buffer.read()
        d = prefix_digest(data)
        print(json.dumps({"digest": d.digest, "blocks": d.blocks, "compute_ms": d.compute_ms}))
        return 0
    sys.stderr.write("usage: python -m omarchy_cluster.prefix_hash worker NAME REQ_FD RESP_FD\n")
    return 2


if __name__ == "__main__":
    sys.exit(main())
