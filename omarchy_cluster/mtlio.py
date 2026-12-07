"""File reads with Metal fast resource loading (MTLIO) on macOS: the iobatch interface on Apple's own I/O queue.

`MtlQueue.read` commits one MTLIO command buffer that loads a byte range of a file into a shared-storage MTLBuffer
and returns at once; `result()` waits for that load and returns the bytes as a memoryview over the buffer's
contents; `release()` hands the buffer back for the next read of its size. The loads run on a concurrent MTLIO queue,
so every read issued before a wait is in flight together. The shim (`mtlio_shim.m`) is compiled on first use with
the Command Line Tools' clang into the user cache; `available()` says whether that worked. Expert streaming uses it
with OMARCHY_EXPERT_MTLIO=1.
"""
import ctypes
import hashlib
import os
import subprocess
import sys
import threading

POOL_BYTES = 512 << 20
_ERR = 512
_lib_cache = []


class _Ctx(ctypes.Structure):
    _fields_ = [("device", ctypes.c_void_p), ("queue", ctypes.c_void_p)]


def _build():
    src = os.path.join(os.path.dirname(__file__), "mtlio_shim.m")
    with open(src, "rb") as f:
        tag = hashlib.sha256(f.read()).hexdigest()[:12]
    cache = os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/Library/Caches")), "omarchy-cluster")
    out = os.path.join(cache, "libmtlio-%s.dylib" % tag)
    if not os.path.exists(out):
        os.makedirs(cache, exist_ok=True)
        tmp = out + ".%d" % os.getpid()
        subprocess.run(["clang", "-shared", "-fobjc-arc", "-O2", "-framework", "Metal", "-framework", "Foundation",
                        "-o", tmp, src], check=True, capture_output=True)
        os.replace(tmp, out)
    return out


def _lib():
    if not _lib_cache:
        lib = None
        if sys.platform == "darwin":
            try:
                lib = ctypes.CDLL(_build())
            except (OSError, subprocess.CalledProcessError, FileNotFoundError):
                lib = None
        if lib is not None:
            p, sz, s = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p
            lib.mtlio_open.argtypes = [ctypes.POINTER(_Ctx), s, sz]
            lib.mtlio_file.argtypes = [ctypes.POINTER(_Ctx), s, s, sz]
            lib.mtlio_file.restype = p
            lib.mtlio_buffer.argtypes = [ctypes.POINTER(_Ctx), sz, ctypes.POINTER(p)]
            lib.mtlio_buffer.restype = p
            lib.mtlio_load.argtypes = [ctypes.POINTER(_Ctx), p, p, sz, sz]
            lib.mtlio_load.restype = p
            lib.mtlio_wait.argtypes = [p, s, sz]
            lib.mtlio_done.argtypes = [p]
            lib.mtlio_release.argtypes = [p]
        _lib_cache.append(lib)
    return _lib_cache[0]


def available():
    return _lib() is not None


class MtlRead:
    """One byte range of one file, loading into a shared MTLBuffer. Answers `result()`, `done()` and `release()`."""

    def __init__(self, queue, file, offset, length):
        self.queue, self.offset, self.length = queue, offset, length
        self.error = None
        self._buffer, self._contents = queue._take(length)
        self._cb = queue._lib.mtlio_load(ctypes.byref(queue._ctx), file, self._buffer, length, offset)
        self._released = False
        if not self._cb:  # the queue gave no command buffer (device lost): nothing was loaded
            self.error = "MTLIO returned no command buffer"
            self._released = True
            queue._give(self._buffer, self._contents, length)

    def done(self):
        return self._cb is None or bool(self.queue._lib.mtlio_done(self._cb))

    def _wait(self):
        if self._cb is not None:
            err = ctypes.create_string_buffer(_ERR)
            rc = self.queue._lib.mtlio_wait(self._cb, err, _ERR)
            self.queue._lib.mtlio_release(self._cb)
            self._cb = None
            if rc:
                self.error = err.value.decode(errors="replace") or "MTLIO status %d" % rc

    def result(self):
        """The range's bytes as a memoryview over the buffer; waits for this load only."""
        self._wait()
        if self.error:
            raise OSError("read of %d bytes at %d: %s" % (self.length, self.offset, self.error))
        if self._released:
            raise TypeError("read was released")
        return memoryview((ctypes.c_char * self.length).from_address(self._contents)).cast("B")

    def release(self):
        """Hand the buffer back once the load has finished; the bytes from `result()` are gone after this."""
        if self._released:
            return
        self._wait()
        self._released = True
        self.queue._give(self._buffer, self._contents, self.length)


class MtlQueue:
    """One concurrent MTLIO queue, the file handles it opened, and a pool of free buffers by size."""

    def __init__(self, pool_bytes=POOL_BYTES):
        lib = _lib()
        if lib is None:
            raise OSError("MTLIO is not available (macOS with Metal and the Command Line Tools)")
        self._lib, self.pool_bytes = lib, pool_bytes
        self._ctx = _Ctx()
        err = ctypes.create_string_buffer(_ERR)
        if lib.mtlio_open(ctypes.byref(self._ctx), err, _ERR):
            raise OSError(err.value.decode(errors="replace"))
        self._files = {}
        self._free = {}  # size -> [(buffer, contents)]
        self._free_bytes = 0
        self._lock = threading.Lock()

    def _file(self, path):
        h = self._files.get(path)
        if h is None:
            err = ctypes.create_string_buffer(_ERR)
            h = self._lib.mtlio_file(ctypes.byref(self._ctx), os.fsencode(path), err, _ERR)
            if not h:
                raise OSError("%s: %s" % (path, err.value.decode(errors="replace")))
            self._files[path] = h
        return h

    def _take(self, size):
        with self._lock:
            free = self._free.get(size)
            if free:
                self._free_bytes -= size
                return free.pop()
        contents = ctypes.c_void_p()
        buf = self._lib.mtlio_buffer(ctypes.byref(self._ctx), size, ctypes.byref(contents))
        if not buf:
            raise MemoryError("MTLBuffer of %d bytes" % size)
        return buf, contents.value

    def _give(self, buf, contents, size):
        with self._lock:
            if self._free_bytes + size <= self.pool_bytes:
                self._free.setdefault(size, []).append((buf, contents))
                self._free_bytes += size
                return
        self._lib.mtlio_release(buf)

    def read(self, path, offset, length):
        """Start one range's load; returns at once."""
        with self._lock:
            f = self._file(path)
        size = os.path.getsize(path)
        if offset < 0 or offset + length > size:
            raise OSError("range %d+%d is outside %s (%d bytes)" % (offset, length, path, size))
        return MtlRead(self, f, offset, length)

    def close(self):
        with self._lock:
            for bufs in self._free.values():
                for buf, _ in bufs:
                    self._lib.mtlio_release(buf)
            self._free.clear()
            for h in self._files.values():
                self._lib.mtlio_release(h)
            self._files.clear()
            for o in (self._ctx.queue, self._ctx.device):
                self._lib.mtlio_release(o)
            self._ctx.queue = self._ctx.device = None
