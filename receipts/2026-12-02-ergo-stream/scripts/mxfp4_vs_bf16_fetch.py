"""Build sparse local copies of layer 1 of Amazon-FMR/Ergo (MXFP4) and Ergo-bf16 holding only expert 5 of up_proj,
then read it through omarchy_cluster.experts and compare the dequantized MXFP4 expert with the bf16 one."""
import json, os, struct, subprocess, sys, urllib.request
sys.path.insert(0, "../wt")
E = 5
def get(url, a, b):
    req = urllib.request.Request(url, headers={"Range": "bytes=%d-%d" % (a, b - 1)})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    assert len(data) == b - a, (len(data), b - a)
    return data
def sparse(repo, names):
    url = "https://huggingface.co/%s/resolve/main/model-00003-of-00065.safetensors" % repo
    n = struct.unpack("<Q", get(url, 0, 8))[0]
    header = json.loads(get(url, 8, 8 + n))
    path = repo.replace("/", "_") + ".safetensors"
    size = 8 + n + max(v["data_offsets"][1] for k, v in header.items() if k != "__metadata__")
    with open(path, "wb") as f:
        f.truncate(size)
        f.seek(0); f.write(struct.pack("<Q", n)); f.write(json.dumps(header).encode().ljust(n)[:n] if False else get(url, 8, 8 + n))
        for name in names:
            v = header[name]; a, b = v["data_offsets"]; per = (b - a) // v["shape"][0]
            f.seek(8 + n + a + E * per); f.write(get(url, 8 + n + a + E * per, 8 + n + a + (E + 1) * per))
    return path
q = sparse("Amazon-FMR/Ergo", ["layers.1.feed_forward.up_proj", "layers.1.feed_forward.up_proj_scale"])
f = sparse("Amazon-FMR/Ergo-bf16", ["layers.1.feed_forward.up_proj"])
print(q, f)
