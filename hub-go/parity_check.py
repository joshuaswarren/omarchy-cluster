#!/usr/bin/env python3
"""Send the same requests to the Python hub and the Laravel Go hub, in the same order, and fail on any
difference in status or JSON (age_s values are compared as present, not by value; error text is not compared).
Usage: parity_check.py <python-base-url> <go-base-url>   (start both with the same HOME so they read one links.json)"""
import json
import sys
import time
import urllib.error
import urllib.request

BEATS = [  # (body bytes, extra headers); from tests/test_hub.py plus the agent's real shape
    (b"[]", {}), (b"null", {}), (b"42", {}), (b'"node"', {}), (b"{", {}), (b"\xff", {}),
    (b'{"name": ["node"]}', {}), (b'{"name": {"node": 1}}', {}), (b'{"name": 12}', {}),
    (b'{"name": "node", "seq": null}', {}), (b'{"name": "node", "seq": []}', {}),
    (b'{"name": "node", "seq": 1e1000}', {}), (b'{"seq": 1}', {}),
    (b'{"name": "body-node", "seq": 7}', {}),
    (b'{"seq": "8"}', {"X-Node-Name": "header-node"}),
    (b'{"name": "body-node"}', {"X-Node-Name": "header-node"}),
    (b'{"name": 0, "seq": 3}', {"X-Node-Name": "zero-falls-back"}),
    (b'{"name": "n", "seq": 1, "facts": {"chip": "M1 Ultra", "memory_total_bytes": 64, "load1": 0.5,'
     b' "memory_free_bytes": true, "secret": "x", "os": 7}}', {}),
    (b'{"name": "n", "facts": []}', {}), (b'{"name": "n", "facts": "m1"}', {}),
    (b'{"name": "n", "facts": 3}', {}), (b'{"name": "n", "facts": null}', {}),
    (b'{"name": "n", "seq": 2, "facts": {}}', {}),
    (b'{"name": "long", "facts": {"chip": "' + "\u00e9".encode() * 130 + b'", "cpus": 9.2e18}}', {}),
    (b'{"name": "m1", "seq": 3, "t": 1.5, "facts": {"chip": "Apple M1 Ultra", "os": "macOS 26.6",'
     b' "gpu_backend": "metal", "memory_total_bytes": 137438953472, "cpus": 20,'
     b' "memory_free_bytes": 1234567890, "load1": 2.25}}', {}),
    (b"", {"X-Node-Name": "empty-body"}),
    (b'{"name": "trail"} garbage', {}), (b'{"name": "trail"}{"seq": null}', {}), (b'{"name": "ws"} \n\t ', {}),
    (b"x" * 65537, {}),
]
GETS = ["/v1/nodes", "/v1/topology", "/", "/index.html", "/nope"]


def call(base, method, path, body=None, headers=None):
    req = urllib.request.Request(base + path, data=body, method=method, headers=headers or {})
    try:
        r = urllib.request.urlopen(req, timeout=5)
    except urllib.error.HTTPError as e:
        r = e
    raw = r.read()
    ctype = r.headers.get("Content-Type", "")
    return r.status, (json.loads(raw) if "json" in ctype else raw)


def blank(v):
    """Drop what may differ: age_s values and 400 error wording."""
    if isinstance(v, dict):
        return {k: ("<age>" if k == "age_s" else blank(x)) for k, x in v.items()}
    return v


def main(py, go):
    bad, n = 0, 0
    steps = [("POST", "/v1/heartbeat", b, h) for b, h in BEATS] + [("GET", p, None, None) for p in GETS]
    steps += [("POST", "/v1/elsewhere", b"{}", None)]
    for method, path, body, headers in steps:
        a, b = call(py, method, path, body, headers), call(go, method, path, body, headers)
        if a[0] == 400 == b[0]:
            a, b = (400, "<error>"), (400, "<error>")
        same = (a[0], blank(a[1])) == (b[0], blank(b[1]))
        n += 1
        bad += not same
        label = "%s %s %s" % (method, path, (body or b"")[:50])
        print("%s %s %s" % ("ok  " if same else "DIFF", a[0], label) + ("" if same else "\n  py=%r\n  go=%r" % (str(a)[:300], str(b)[:300])))
    time.sleep(31)  # past EJECT_AFTER_S: both hubs must have dropped every node
    a, b = call(py, "GET", "/v1/nodes"), call(go, "GET", "/v1/nodes")
    n += 1
    bad += a != b
    print("%s %s GET /v1/nodes after 31 s silence: py=%r go=%r" % ("ok  " if a == b else "DIFF", a[0], a[1], b[1]))
    print("%d/%d steps identical" % (n - bad, n))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
