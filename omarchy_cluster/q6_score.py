"""Overlap two-rank packed activation exchange with a row-wise score head.

Q6 scales and codes are row-local, and neither the final norm nor the
vocabulary projection of the supported model mixes token rows. One network
worker owns collective order; all MLX and head work stays on the caller.
"""
import os
from concurrent.futures import ThreadPoolExecutor

from . import wire

OVERLAP_ENV = "MLX_OMARCHY_Q6_SCORE_OVERLAP"
PANEL_ROWS = 64


def requested():
    return (os.environ.get(OVERLAP_ENV) == "1"
            and os.environ.get(wire.WIRE_ENV, "").strip().lower() == "q6")


def gather_project(x, mx, exchange, consume, *, rows=PANEL_ROWS, overlap=True):
    """Exchange [1, tokens, hidden] in order; consume rank-zero panels only.

    exchange(src, dst) is a blocking raw-byte two-rank all_gather into dst.
    consume(hidden, start) runs on the caller and may return one array per
    panel (or None). Followers pass consume=None. The serial variant runs
    exactly the same work without lookahead for the matched benchmark.
    """
    import numpy as np

    packed = wire.pack(x, "q6", mx)
    count, stride = packed.shape
    flat = packed.reshape(-1)
    mx.eval(flat)
    src = memoryview(flat)
    starts = range(0, count, rows)
    slots = [bytearray(2 * min(count, rows) * stride) for _ in range(2)]
    results = []
    compute_error = None

    def transfer(i):
        start = starts[i]
        end = min(count, start + rows)
        local = src[start * stride:end * stride]
        panel = memoryview(slots[i % 2])[:2 * len(local)]
        exchange(local, panel)
        return panel

    def finish(i, panel):
        nonlocal compute_error
        if consume is None or compute_error is not None:
            return
        start = starts[i]
        n = min(count - start, rows)
        try:
            # The wire is rank-major but only rank zero is scored. Slice
            # before MLX import so the other rank costs neither an MLX copy
            # nor a decode. Evaluate before the worker can reuse the slot.
            rank_zero = panel[:n * stride]
            frame = mx.array(np.frombuffer(rank_zero, dtype=np.uint8)).reshape(n, stride)
            hidden = wire._q6_unpack(frame, (1, n, x.shape[-1]), x.dtype, mx)
            result = consume(hidden, start)
            if result is not None:
                mx.eval(result)
                results.append(result)
        except Exception as exc:
            # A failed local head must not leave the other rank inside
            # a collective. Finish the agreed panel schedule before raising.
            compute_error = exc

    if overlap:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(transfer, 0)
            for i in range(len(starts)):
                panel = pending.result()
                if i + 1 < len(starts):
                    pending = pool.submit(transfer, i + 1)
                finish(i, panel)
    else:
        for i in range(len(starts)):
            finish(i, transfer(i))
    if compute_error is not None:
        raise compute_error
    return results
