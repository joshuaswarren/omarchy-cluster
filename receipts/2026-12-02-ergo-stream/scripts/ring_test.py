"""Two-rank MLX ring between two hosts on CPU streams: rank 1 sends one decode activation (1x1x8192 float32, as an
Ergo pipeline boundary carries) to rank 0 and back, N round trips; prints the build and the round-trip time.
Usage: MLX_RANK=r python ring_test.py HOSTFILE N"""
import json, os, sys, time
import mlx.core as mx
hostfile, n = sys.argv[1], int(sys.argv[2])
os.environ["MLX_HOSTFILE"] = hostfile
g = mx.distributed.init(backend="ring", strict=True)
r = g.rank()
print("rank %d of %d, mlx %s" % (r, g.size(), mx.__version__), flush=True)
x = mx.arange(8192, dtype=mx.float32).reshape(1, 1, 8192) * (r + 1)
s = mx.eval(mx.distributed.all_sum(mx.array(1.0), stream=mx.cpu))
times = []
for i in range(n):
    t = time.perf_counter()
    if r == 1:
        mx.eval(mx.distributed.send(x, 0, stream=mx.cpu))
        y = mx.distributed.recv_like(x, 0, stream=mx.cpu)
    else:
        y = mx.distributed.recv_like(x, 1, stream=mx.cpu)
        mx.eval(y)
        y = mx.distributed.send(y * 2, 1, stream=mx.cpu)
    mx.eval(y)
    times.append(time.perf_counter() - t)
if r == 1:
    ok = mx.array_equal(y, x * 2).item()
    times.sort()
    print("round trip of %d bytes: median %.3f ms, min %.3f ms over %d; payload intact %s"
          % (x.nbytes, 1000 * times[len(times) // 2], 1000 * times[0], n, ok), flush=True)
