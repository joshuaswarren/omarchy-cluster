"""Time what a streaming rank reads per token from Amazon-FMR/Ergo MXFP4 shards: for each layer, top_k=8 random experts,
each up_proj + up_proj_scale + down_proj + down_proj_scale slice, read with os.pread (as experts.ExpertSource does).
The page cache is dropped for each file first (posix_fadvise DONTNEED), so reads hit the disk.
Usage: python3 expert_read_bench.py DIR LAYERS... """
import json, os, random, struct, sys, time
d, layers = sys.argv[1], [int(x) for x in sys.argv[2:]]
index = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
random.seed(0)
total_b = total_s = 0.0
for L in layers:
    names = ["layers.%d.feed_forward.%s" % (L, n) for n in ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale")]
    path = os.path.join(d, index[names[0]])
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    fd = os.open(path, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    experts = random.sample(range(256), 8)
    t0 = time.perf_counter(); got = 0
    for e in experts:
        for name in names:
            v = header[name]; a, b = v["data_offsets"]; per = (b - a) // v["shape"][0]
            got += len(os.pread(fd, per, 8 + n + a + e * per))
    dt = time.perf_counter() - t0
    os.close(fd)
    total_b += got; total_s += dt
    print("layer %d: %d bytes in %.3f s = %.0f MB/s" % (L, got, dt, got / dt / 1e6), flush=True)
print("all: %.0f MB/s; per MoE layer %.3f s -> 63 layers %.1f s/token if nothing is resident"
      % (total_b / total_s / 1e6, total_s / len(layers), 63 * total_s / len(layers)))
