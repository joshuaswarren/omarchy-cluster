"""Measure a BoltLink (tb_xdma) cable against TCP between the same two nodes.

One run times echo round trips at each message size over five paths ("legs"),
taken in turns so that drift in either machine lands on all of them alike:

  tcp-raw         bare TCP on the link's own socket: no head, no checksum
  link-tcp        the checked Link, every body on the socket
  link-cable      the checked Link, every body on the cable
  cable-pingpong  SEND then RECV on the device, nothing around them
  cable-exchange  EXCHANGE on the device: both ends send and receive at once

The first two need no cable. The last two are the floor: what the module
gives two programs that stay in step and check nothing. The distance from
them to link-cable is what the Link's safety costs. link-tcp against
link-cable says from which size the cable pays, reported as a suggested
``min_cable_bytes`` for ``tbxdma_transport.Link``.

What a row means. A round trip is one message there and the same bytes back
(for cable-exchange: one message each way at once), verified byte for byte.
``gbit_s_each_way`` is size x 8 / median round trip: the bits that crossed in
each direction per second of echoing. A one-way stream can reach up to twice
that. Times include this Python process: the copy into and out of the
device's pools and the system calls. ``kernel_p50_us`` is the module's own
clock for the same transfers, without those. A gap is the client sleeping
before each round trip, to show what a link that was idle costs; the server
waits in its receive meanwhile.

A leg never reports another path's time as its own: link-cable counts every
body that fell back to TCP, and a cell with any is left out of the crossover.
A device leg that fails is reported, the cable is resynced, and the run goes
on.

  python -m omarchy_cluster.tbxdma_bench serve --addr IP:PORT      # one node
  python -m omarchy_cluster.tbxdma_bench run --addr IP:PORT        # the other
  python -m omarchy_cluster.tbxdma_bench selftest                  # no hardware: checks the harness only

Setup and how to read a report: docs/thunderbolt-boltlink.md.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import platform
import secrets
import socket
import struct
import sys
import threading
import time

from . import tbxdma_transport as tbx

SCHEMA = "omarchy-cluster/tbxdma-bench/1"
LEGS = ("tcp-raw", "link-tcp", "link-cable", "cable-pingpong", "cable-exchange")
LINK_LEGS = ("link-tcp", "link-cable")
DEVICE_LEGS = ("cable-pingpong", "cable-exchange")
DEFAULT_SIZES = (64, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216)
GAP_MAX_BYTES = 1 << 16      # idle gaps are timed for small messages only: that is where they show
MAX_BYTES = 1 << 30          # the server refuses a size above this
MAX_COUNT = 1 << 24
MIN_ITERS = 6
ECHO_WAIT = 120.0
STATUS_WAIT = 30.0
RAW_TCP_WAIT = 60.0


# What a hardware run is held to, fixed here before any hardware run exists.
# The run that counts uses exactly this configuration, and ``judge`` is its
# whole verdict. There is no speed threshold: the first run gives the first
# figures, and a figure cannot fail a criterion written without one.
PREREGISTERED = {
    "question": "Q4: does tbxdma_bench complete on the pair with the cable in use?",
    "config": {"sizes": list(DEFAULT_SIZES), "legs": list(LEGS), "iters": 200, "rounds": 3, "warmup": 5,
               "gaps_us": [0, 2000], "budget_bytes": 256 << 20},
    "floor_bytes": 1 << 16,  # every leg must have a row at every size up to this one
}


class LegFailed(Exception):
    """One leg at one size went wrong; the run goes on."""


# ---- numbers ----------------------------------------------------------------

def percentile(ordered, q):
    """Nearest-rank percentile of an ascending list."""
    if not ordered:
        raise ValueError("no samples")
    return ordered[max(0, min(len(ordered) - 1, int(math.ceil(q / 100.0 * len(ordered))) - 1))]


def summarize(samples, size):
    """Round-trip seconds to the figures of one row."""
    s = sorted(samples)
    p50 = percentile(s, 50)
    out = {"n": len(s)}
    for name, value in (("min_us", s[0]), ("p50_us", p50), ("p90_us", percentile(s, 90)),
                        ("p99_us", percentile(s, 99)), ("max_us", s[-1]), ("mean_us", sum(s) / len(s))):
        out[name] = round(value * 1e6, 2)
    out["gbit_s_each_way"] = round(size * 8 / p50 / 1e9, 4) if p50 > 0 else None
    return out


def crossover(cells):
    """From which size the cable pays: link-cable against link-tcp, by median,
    with no gap. ``cable_faster_from_bytes`` is the smallest measured size from
    which the cable won at every larger measured size too."""
    def clean(leg):
        return {c["bytes"]: c["p50_us"] for c in cells
                if c["leg"] == leg and not c["gap_us"] and not c.get("fell_back")
                and c.get("failed_in_round") is None}
    tcp, cable = clean("link-tcp"), clean("link-cable")
    both = sorted(set(tcp) & set(cable))
    out = {"compared_bytes": both, "cable_faster_from_bytes": None, "suggested_min_cable_bytes": None}
    if not both:
        out["note"] = "link-tcp and link-cable were not both measured cleanly at any size"
        return out
    first = None
    for size in reversed(both):
        if cable[size] >= tcp[size]:
            break
        first = size
    if first is None:
        out["note"] = "the cable was not faster at the largest size compared: keep bodies on TCP"
        return out
    out["cable_faster_from_bytes"] = first
    out["suggested_min_cable_bytes"] = max([s for s in both if s < first], default=0)
    return out


def judge(report, floor_bytes=PREREGISTERED["floor_bytes"]):
    """The pre-registered verdict on one report: {"passed", "criteria"}, each
    criterion with whether it was met and what was seen. A simulated report
    cannot pass: it measured no cable."""
    cells, link = report.get("cells", []), report.get("link", {})
    have = {(c["leg"], c["bytes"]) for c in cells if not c["gap_us"] and c.get("failed_in_round") is None}
    sizes = [s for s in report.get("config", {}).get("sizes", []) if s <= floor_bytes]
    missing = ["%s at %d" % (leg, s) for s in sizes for leg in LEGS if (leg, s) not in have]
    mixed = ["%d bytes: %d bodies" % (c["bytes"], c["fell_back"]) for c in cells if c.get("fell_back")]
    errors = report.get("device_errors") or {}
    quiet = all(isinstance(errors.get(side), dict) and errors[side].get("crc_errors") == 0
                and errors[side].get("overrun_errors") == 0 for side in ("client", "server"))
    criteria = [
        ("a real cable was measured, not the pretend one", not report.get("simulated"), "simulated" if
         report.get("simulated") else "not simulated"),
        ("the run finished", "aborted" not in report, report.get("aborted", "it finished")),
        ("the cable was in use at the start and at the end",
         link.get("path") == "tb_xdma" and link.get("path_at_end") == "tb_xdma",
         "start: %s (%s); end: %s (%s)" % (link.get("path"), link.get("tb_reason"), link.get("path_at_end"),
                                          link.get("tb_reason_at_end"))),
        ("every leg has a row at every size up to %d bytes" % floor_bytes, bool(sizes) and not missing,
         "missing: " + ", ".join(missing) if missing else "%d sizes x %d legs" % (len(sizes), len(LEGS))),
        ("no leg failed", not report.get("failures"),
         "; ".join("%s at %d: %s" % (f["leg"], f["bytes"], f["error"]) for f in report.get("failures", []))
         or "none failed"),
        ("no link-cable row fell back to TCP", not mixed, "; ".join(mixed) or "none fell back"),
        ("both devices counted 0 CRC errors and 0 overruns over the run", quiet, json.dumps(errors, sort_keys=True)),
    ]
    return {"passed": all(met for _, met, _ in criteria),
            "criteria": [{"criterion": c, "met": bool(met), "seen": seen} for c, met, seen in criteria]}


# ---- both ends ---------------------------------------------------------------

def environment(device=None, cpu=None):
    """What a report says about one end. No host name and no address."""
    out = {"system": platform.system(), "release": platform.release(), "machine": platform.machine(),
           "python": platform.python_version(), "pinned_cpu": cpu, "tb_xdma": tbx.detect()}
    if device is not None:
        try:
            out["device"] = device.info()
        except OSError as e:
            out["device"] = {"error": tbx._errname(e)}
    return out


def pin_cpu(cpu):
    """Keep this process on one CPU. On Apple silicon name a performance core."""
    if cpu is None:
        return None
    try:
        os.sched_setaffinity(0, {cpu})
    except (AttributeError, OSError) as e:
        raise SystemExit("--cpu %d: %s" % (cpu, e))
    return cpu


def _base(seed, side, size):
    return hashlib.shake_256(seed + b":" + side).digest(size)


def _stamp(base, i):
    """The payload of round trip i: its number in front, so one that arrives late or twice is caught."""
    return struct.pack("<Q", i) + base[8:] if len(base) >= 8 else base


def _read_into(sock, buf):
    view, got = memoryview(buf), 0
    while got < len(buf):
        k = sock.recv_into(view[got:])
        if k == 0:
            raise EOFError("the peer closed the socket")
        got += k


def _say(to, **message):
    to.send(json.dumps(message).encode(), cable=False)


def _hear(link, wait):
    """The peer's answer, which is always a JSON object. Anything else means
    the two ends do not speak the same version: LinkError, not a traceback."""
    try:
        said = json.loads(link.recv(wait))
    except ValueError:
        said = None
    if not isinstance(said, dict):
        raise tbx.LinkError("the peer's answer is not a JSON object: the two ends may run different code")
    return said


def _errors(device):
    if device is None:
        return None
    try:
        info = device.info()
    except OSError:
        return None
    return {k: info[k] for k in ("crc_errors", "overrun_errors")}


def _delta(before, after):
    if before is None or after is None:
        return None
    return {k: after[k] - before[k] for k in before}


# ---- the server ----------------------------------------------------------------

def serve_link(link, io_timeout_s=2.0, cpu=None, busy_files=(), locks=None):
    """Answer one client's commands until it says bye. Raises LinkError when
    the link ends. A command that makes no sense gets an answer saying so; it
    does not end the server. The peer holds the cluster token, and can ask
    for an echo of up to MAX_BYTES: serve only while measuring."""
    io_ms = max(1, int(io_timeout_s * 1000))
    while True:
        try:
            cmd = json.loads(link.recv(None))
        except ValueError:
            cmd = None
        if not isinstance(cmd, dict):
            _say(link, ok=False, error="a command is a JSON object")
            continue
        op, size, n = cmd.get("op"), cmd.get("size", 1), cmd.get("n", 1)
        if op == "bye":
            return
        if not (type(size) is int and type(n) is int and 0 < size <= MAX_BYTES and 0 < n <= MAX_COUNT):
            _say(link, ok=False, error="size or count out of range")
        elif op == "info":
            _say(link, env=environment(link.device, cpu), tb_ok=link.tb_ok, tb_reason=link.tb_reason,
                 chunk_bytes=link.chunk, stats=link.stats, errors=_errors(link.device))
        elif op == "echo":
            paths = collections.Counter()
            for _ in range(n):
                paths[link.send(link.recv(ECHO_WAIT), cable=bool(cmd.get("cable")))] += 1
            _say(link, ok=True, paths=dict(paths))
        elif op == "tcp-raw":
            buf = bytearray(size)
            try:
                link.sock.settimeout(RAW_TCP_WAIT)
                for _ in range(n):
                    _read_into(link.sock, buf)
                    link.sock.sendall(buf)
                link.sock.settimeout(None)
            except (OSError, EOFError) as e:
                link.close()
                raise tbx.LinkError("the tcp-raw leg lost the stream: %s" % (e,))
            _say(link, ok=True)
        elif op in DEVICE_LEGS:
            _say(link, **_serve_device_leg(link, op, size, n, cmd.get("seed"), io_ms))
        elif op == "preflight":  # this end's own checks and its view of the link, for tbxdma_preflight
            from . import tbxdma_preflight
            _say(link, ok=True, local=tbxdma_preflight.local_checks(busy_files, locks),
                 link=tbxdma_preflight.link_facts(link))
        elif op == "capture":
            from . import tbxdma_preflight
            _say(link, ok=True, capture=tbxdma_preflight.capture())
        else:
            _say(link, ok=False, error="unknown op %r" % (op,))


def _serve_device_leg(link, op, size, n, seed, io_ms):
    dev, err, i = link.device, None, 0
    if dev is None or not link.tb_ok:
        return {"ok": False, "error": "the cable is not in use here: %s" % link.tb_reason}
    if size > tbx.BUF_SIZE:
        return {"ok": False, "error": "over the module's pool"}
    try:
        seed = bytes.fromhex(seed)
    except (ValueError, TypeError):
        return {"ok": False, "error": "the seed is not hex"}
    try:
        mine, theirs = _base(seed, b"server", size), _base(seed, b"client", size)
        for i in range(n):
            if op == "cable-pingpong":
                dev.send(dev.recv(size, io_ms), io_ms)
            elif dev.exchange(_stamp(mine, i), io_ms) != _stamp(theirs, i):
                err = "round trip %d arrived wrong" % i
                break
    except OSError as e:
        err = "%s at round trip %d" % (tbx._errname(e), i)
    if err:
        link.cable_failed("bench %s: %s" % (op, err))
    return {"ok": err is None, "error": err}


# ---- the client ----------------------------------------------------------------

def _unusable(link, leg, size):
    """Why this leg cannot run at this size now, or None."""
    if leg in LINK_LEGS[1:] + DEVICE_LEGS:
        if not link.tb_ok:
            return "the cable is not in use: %s" % link.tb_reason
        if leg == "cable-pingpong" and size > link.chunk:
            return "over the %d bytes a bare SEND may burst" % link.chunk
        if leg == "cable-exchange" and size > tbx.BUF_SIZE:
            return "over the module's %d-byte pool" % tbx.BUF_SIZE
    return None


def _visit(link, leg, size, n, warmup, gap_s, seed, io_ms):
    """warmup + n round trips of one leg. Returns (seconds per timed round
    trip, kernel nanoseconds per timed round trip, paths the bodies took)."""
    total, samples, kernel, paths, bad = warmup + n, [], [], collections.Counter(), 0
    base = _base(seed, b"client", size)
    if leg in LINK_LEGS:
        cable = leg == "link-cable"
        _say(link, op="echo", n=total, cable=cable)
        for i in range(total):
            payload = _stamp(base, i)
            if gap_s:
                time.sleep(gap_s)
            t0 = time.perf_counter()
            path = link.send(payload, cable=cable)
            back = link.recv(ECHO_WAIT)
            dt = time.perf_counter() - t0
            bad += back != payload
            paths["sent:" + path] += 1
            if i >= warmup:
                samples.append(dt)
        status = _hear(link, STATUS_WAIT)
        for path, k in (status.get("paths") or {}).items():
            paths["echoed:" + path] += k
    elif leg == "tcp-raw":
        _say(link, op="tcp-raw", size=size, n=total)
        sock, buf = link.sock, bytearray(size)
        try:
            sock.settimeout(RAW_TCP_WAIT)
            for i in range(total):
                payload = _stamp(base, i)
                if gap_s:
                    time.sleep(gap_s)
                t0 = time.perf_counter()
                sock.sendall(payload)
                _read_into(sock, buf)
                dt = time.perf_counter() - t0
                bad += buf != payload
                if i >= warmup:
                    samples.append(dt)
            sock.settimeout(None)
        except (OSError, EOFError) as e:
            link.close()
            raise tbx.LinkError("the tcp-raw leg lost the stream: %s" % (e,))
        status = _hear(link, STATUS_WAIT)
    else:
        dev, fault, i = link.device, None, 0
        peer_base = _base(seed, b"server", size)
        _say(link, op=leg, size=size, n=total, seed=seed.hex())
        try:
            for i in range(total):
                payload = _stamp(base, i)
                want = payload if leg == "cable-pingpong" else _stamp(peer_base, i)
                if gap_s:
                    time.sleep(gap_s)
                t0 = time.perf_counter()
                if leg == "cable-pingpong":
                    dev.send(payload, io_ms)
                    ns = dev.kernel_ns
                    back = dev.recv(size, io_ms)
                else:
                    ns = 0
                    back = dev.exchange(payload, io_ms)
                dt = time.perf_counter() - t0
                if back != want:
                    fault = "round trip %d came back wrong" % i
                    break
                if i >= warmup:
                    samples.append(dt)
                    kernel.append(ns + dev.kernel_ns)
        except OSError as e:
            fault = "%s at round trip %d" % (tbx._errname(e), i)
        if fault:
            link.cable_failed("bench %s: %s" % (leg, fault))
        # The peer may sit out a whole device wait before it can say how its side went.
        status = _hear(link, 2 * io_ms / 1000.0 + STATUS_WAIT)
        said = [fault] if fault else []
        if not status.get("ok"):
            said.append("the peer: %s" % status.get("error"))
        if said:
            link.resync()
            raise LegFailed("; ".join(said))
    if not status.get("ok"):
        raise LegFailed("the peer: %s" % status.get("error"))
    if bad:
        raise LegFailed("%d of %d echoes differed from what was sent" % (bad, total))
    return samples, kernel, paths


def run_bench(link, sizes=DEFAULT_SIZES, legs=LEGS, iters=200, rounds=3, warmup=5, gaps_us=(0,),
              budget_bytes=256 << 20, io_timeout_s=2.0, label=None, simulated=False, cpu=None, progress=None,
              bye=True):
    """Drive a serving peer through the legs and return the report (a dict
    that json.dumps takes). ``link`` is a handshaken Link, made with
    ``min_cable_bytes=0`` so that link-cable measures the cable at every size.
    ``bye=False`` leaves the peer serving, for a caller with more to ask."""
    legs, sizes, gaps_us = tuple(legs), tuple(sizes), tuple(gaps_us)
    # a zero size divides at the iters budget (budget_bytes // size) and a
    # negative one allocates a negative buffer: refuse both by name at the
    # door, before a link is opened or a budget is planned
    bad = [s for s in sizes if s < 1]
    if bad:
        raise ValueError("message sizes must be at least 1 byte (got %s)"
                         % ", ".join(str(s) for s in bad))
    if any(g < 0 for g in gaps_us):
        raise ValueError("inter-message gaps must not be negative (got %s)"
                         % ", ".join(str(g) for g in gaps_us if g < 0))
    for leg in legs:
        if leg not in LEGS:
            raise ValueError("unknown leg %r; the legs are %s" % (leg, ", ".join(LEGS)))
    if not legs or not sizes or not gaps_us or min(sizes) < 1 or max(sizes) > MAX_BYTES:
        raise ValueError("give at least one leg, one gap and sizes of 1 to %d bytes" % MAX_BYTES)
    if min(gaps_us) < 0 or max(gaps_us) / 1e6 > io_timeout_s / 2:
        raise ValueError("a gap is 0 to %d microseconds: the peer waits out each one inside a device wait of %g s"
                         % (io_timeout_s / 2 * 1e6, io_timeout_s))
    rounds, io_ms = max(1, rounds), max(1, int(io_timeout_s * 1000))
    seed, t0 = secrets.token_bytes(16), time.monotonic()
    report = {"schema": SCHEMA, "simulated": bool(simulated), "label": label,
              "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "config": {"sizes": list(sizes), "legs": list(legs), "iters": iters, "rounds": rounds,
                         "warmup": warmup, "gaps_us": list(gaps_us), "budget_bytes": budget_bytes,
                         "io_timeout_s": io_timeout_s},
              "env": {"client": environment(link.device, cpu)}}
    cells, skipped, failures, closed = collections.OrderedDict(), [], [], set()
    before, peer_before, peer_after = _errors(link.device), None, None
    try:
        _say(link, op="info")
        first = _hear(link, STATUS_WAIT)
        report["env"]["server"], peer_before = first.get("env"), first.get("errors")
        report["link"] = {"path": link.path(), "tb_reason": link.tb_reason, "chunk_bytes": link.chunk}
        for size in sizes:
            wanted = max(MIN_ITERS, min(iters, budget_bytes // size))
            for r in range(rounds):
                n = wanted // rounds + (1 if r < wanted % rounds else 0)
                if not n:
                    continue
                if progress:
                    progress("%d bytes: round %d of %d" % (size, r + 1, rounds))
                order = legs[r % len(legs):] + legs[:r % len(legs)]  # each leg takes each place in turn
                for gap in gaps_us:
                    if gap and size > GAP_MAX_BYTES:
                        continue
                    for leg in order:
                        key = (leg, size, gap)
                        if key in closed:
                            continue
                        why = _unusable(link, leg, size)
                        if why:
                            closed.add(key)
                            if key in cells:
                                cells[key]["failed_in_round"] = r
                                failures.append({"leg": leg, "bytes": size, "gap_us": gap, "round": r, "error": why})
                            else:
                                skipped.append({"leg": leg, "bytes": size, "gap_us": gap, "reason": why})
                            continue
                        cell = cells.setdefault(key, {"samples": [], "kernel": [], "paths": collections.Counter(),
                                                      "failed_in_round": None})
                        try:
                            samples, kernel, paths = _visit(link, leg, size, n, 1 if size >= 1 << 20 else warmup,
                                                            gap / 1e6, seed, io_ms)
                        except LegFailed as e:
                            closed.add(key)
                            cell["failed_in_round"] = r
                            failures.append({"leg": leg, "bytes": size, "gap_us": gap, "round": r, "error": str(e)})
                            continue
                        cell["samples"] += samples
                        cell["kernel"] += kernel
                        cell["paths"].update(paths)
        _say(link, op="info")
        last = _hear(link, STATUS_WAIT)
        peer_after, report["link"]["peer_stats"] = last.get("errors"), last.get("stats")
        if bye:
            _say(link, op="bye")
    except tbx.LinkError as e:
        report["aborted"] = "%s: %s" % (type(e).__name__, e)
    report.setdefault("link", {})["stats"] = dict(link.stats)
    report["link"]["path_at_end"], report["link"]["tb_reason_at_end"] = link.path(), link.tb_reason
    rows = []
    for (leg, size, gap), cell in cells.items():
        if not cell["samples"]:
            continue
        row = {"leg": leg, "bytes": size, "gap_us": gap}
        row.update(summarize(cell["samples"], size))
        if any(cell["kernel"]):
            row["kernel_p50_us"] = round(percentile(sorted(cell["kernel"]), 50) / 1e3, 2)
        if leg in LINK_LEGS:
            row["paths"] = dict(cell["paths"])
        if leg == "link-cable":
            row["fell_back"] = cell["paths"]["sent:tcp"] + cell["paths"]["echoed:tcp"]
        row["failed_in_round"] = cell["failed_in_round"]
        rows.append(row)
    order = {leg: i for i, leg in enumerate(LEGS)}
    rows.sort(key=lambda c: (c["bytes"], c["gap_us"], order[c["leg"]]))
    advice = crossover(rows)
    if simulated:  # a pretend cable has no speed: no advice may come out of one
        advice = {"compared_bytes": advice["compared_bytes"], "cable_faster_from_bytes": None,
                  "suggested_min_cable_bytes": None, "note": "simulated cable: no crossover can be read from it"}
    report.update(cells=rows, skipped=skipped, failures=failures, crossover=advice,
                  device_errors={"client": _delta(before, _errors(link.device)),
                                 "server": _delta(peer_before, peer_after)},
                  seconds=round(time.monotonic() - t0, 3))
    return report


def format_table(report):
    """The report as text for a person; the JSON is the record."""
    lines = []
    if report.get("simulated"):
        lines.append("SIMULATED CABLE: these times say nothing about a real one.")
    link = report.get("link", {})
    lines.append("link: %s (%s), chunk %s bytes" % (link.get("path"), link.get("tb_reason"), link.get("chunk_bytes")))
    lines.append("%-15s %10s %7s %6s %10s %10s %10s %10s %9s" % (
        "leg", "bytes", "gap_us", "n", "min_us", "p50_us", "p90_us", "p99_us", "Gbit/s"))
    for c in report.get("cells", []):
        note = ""
        if c.get("fell_back"):
            note += "  MIXED: %d bodies fell back to TCP" % c["fell_back"]
        if c.get("failed_in_round") is not None:
            note += "  INCOMPLETE: failed in round %d" % (c["failed_in_round"] + 1)
        lines.append("%-15s %10d %7d %6d %10.1f %10.1f %10.1f %10.1f %9s%s" % (
            c["leg"], c["bytes"], c["gap_us"], c["n"], c["min_us"], c["p50_us"], c["p90_us"], c["p99_us"],
            "%.3f" % c["gbit_s_each_way"] if c["gbit_s_each_way"] is not None else "-", note))
    lines.append("Gbit/s: size x 8 / median round trip, in each direction while echoing.")
    reasons = collections.OrderedDict()
    for s in report.get("skipped", []):
        reasons.setdefault((s["leg"], s["reason"]), []).append(s["bytes"])
    for (leg, reason), sizes in reasons.items():
        lines.append("skipped %s at %s bytes: %s" % (leg, ", ".join(str(b) for b in sorted(set(sizes))), reason))
    for f in report.get("failures", []):
        lines.append("FAILED %s at %d bytes, round %d: %s" % (f["leg"], f["bytes"], f["round"] + 1, f["error"]))
    x = report.get("crossover") or {}
    if x.get("cable_faster_from_bytes") is not None:
        lines.append("the cable is faster than TCP through the Link from %d bytes; suggested min_cable_bytes: %d"
                     % (x["cable_faster_from_bytes"], x["suggested_min_cable_bytes"]))
    elif x.get("note"):
        lines.append("crossover: %s" % x["note"])
    for side, d in sorted((report.get("device_errors") or {}).items()):
        if d is not None:
            lines.append("%s device during the run: %d CRC errors, %d overruns"
                         % (side, d["crc_errors"], d["overrun_errors"]))
    if report.get("aborted"):
        lines.append("ABORTED: %s" % report["aborted"])
    return "\n".join(lines)


# ---- command line ----------------------------------------------------------------

def selftest(progress=None):
    """Both ends in this process, over a socket pair and the pretend cable:
    proves the harness runs here. Returns (report, problems)."""
    from . import tbxdma_sim
    sa, sb = socket.socketpair()
    da, db = tbxdma_sim.sim_cable()
    kw = dict(io_timeout_s=2.0, sync_timeout_s=5.0, min_cable_bytes=0)
    a, b = tbx.Link(sa, da, initiator=True, **kw), tbx.Link(sb, db, initiator=False, **kw)
    crash = []

    def peer():
        try:
            b.handshake()
            serve_link(b)
        except Exception as e:  # noqa: BLE001 - reported as a problem below
            crash.append("%s: %s" % (type(e).__name__, e))

    t = threading.Thread(target=peer, daemon=True)
    t.start()
    try:
        a.handshake()
        report = run_bench(a, sizes=(64, 4096, 65536, 300000), iters=12, rounds=2, warmup=1, gaps_us=(0, 200),
                           simulated=True, label="selftest", progress=progress)
    finally:
        a.close()
        t.join(10)
        b.close()
    problems = list(crash)
    if report.get("aborted"):
        problems.append("aborted: %s" % report["aborted"])
    problems += ["%s at %d bytes: %s" % (f["leg"], f["bytes"], f["error"]) for f in report["failures"]]
    missing = set(LEGS) - {c["leg"] for c in report["cells"]}
    if missing:
        problems.append("no rows for %s" % ", ".join(sorted(missing)))
    if any(c.get("fell_back") for c in report["cells"]):
        problems.append("link-cable fell back to TCP")
    for side, d in report["device_errors"].items():
        if d and any(d.values()):
            problems.append("%s device counted errors: %s" % (side, d))
    return report, problems


def _numbers(text):
    return tuple(int(x, 0) for x in text.split(",") if x.strip())


def main(argv=None):
    from . import token
    p = argparse.ArgumentParser(prog="python -m omarchy_cluster.tbxdma_bench", description=(
        "Measure a BoltLink (tb_xdma) cable against TCP between two nodes. serve on one, run on the other; "
        "selftest checks the harness alone, with no hardware."))
    p.add_argument("mode", choices=("serve", "run", "selftest"))
    p.add_argument("--addr", help="IP:PORT to listen on (serve) or connect to (run)")
    p.add_argument("--device", help="/dev/tb_xdmaN; default: the first usable one")
    p.add_argument("--tcp", action="store_true", help="leave the cable out: only the TCP legs run")
    p.add_argument("--cpu", type=int, help="pin this process to one CPU (on Apple silicon, a performance core)")
    p.add_argument("--chunk-kib", type=int, default=tbx.CHUNK_BYTES >> 10,
                   help="cable burst in KiB, a multiple of 4 up to %d; the smaller of the two ends is used "
                        "(default %d, the size upstream's soak uses)" % (tbx.MAX_CHUNK >> 10, tbx.CHUNK_BYTES >> 10))
    p.add_argument("--once", action="store_true", help="serve: stop after one client")
    p.add_argument("--busy-file", action="append", default=[],
                   help="serve: a path whose existence means another job owns this machine; a preflight from "
                        "the peer then reports this end as not ready. Repeatable.")
    p.add_argument("--lock-file", action="append", default=[],
                   help="serve: a flock-style lock of this machine (its GPU or run lock). It is taken without "
                        "waiting and held while serving; when another job holds it a preflight from the peer "
                        "reports this end as not ready. Repeatable.")
    p.add_argument("--sizes", type=_numbers, default=DEFAULT_SIZES, help="message sizes in bytes, comma separated")
    p.add_argument("--legs", default=",".join(LEGS), help="comma separated, from: %s" % ", ".join(LEGS))
    p.add_argument("--iters", type=int, default=200, help="timed round trips per leg and size, at most")
    p.add_argument("--budget-mib", type=int, default=256, help="bytes each way per leg and size, at most")
    p.add_argument("--rounds", type=int, default=3, help="turns the legs take at each size")
    p.add_argument("--warmup", type=int, default=5, help="untimed round trips before each turn")
    p.add_argument("--gaps-us", type=_numbers, default=(0,),
                   help="idle microseconds before each round trip, comma separated; sizes up to 64 KiB only")
    p.add_argument("--io-timeout", type=float, default=2.0, help="seconds a device wait may take")
    p.add_argument("--label", help="free text stored in the report")
    p.add_argument("--out", help="run: also write the JSON report to this file")
    p.add_argument("--json", action="store_true", help="print the JSON report instead of the table")
    o = p.parse_args(argv)

    def progress(text):
        print(text, file=sys.stderr, flush=True)

    if o.mode == "selftest":
        report, problems = selftest(progress)
        print(json.dumps(report, indent=2) if o.json else format_table(report))
        for problem in problems:
            print("selftest: %s" % problem, file=sys.stderr)
        print("selftest: %s" % ("FAILED" if problems else "the harness works here (no cable was measured)"),
              file=sys.stderr)
        return 1 if problems else 0
    if not o.addr:
        p.error("--addr is required")
    try:
        ep = tbx._endpoint(o.addr)
    except ValueError as e:
        p.error(str(e))
    chunk = o.chunk_kib << 10
    if chunk % tbx.FRAME_SIZE or not 0 < chunk <= tbx.MAX_CHUNK:
        p.error("--chunk-kib is a multiple of 4 from 4 to %d" % (tbx.MAX_CHUNK >> 10))
    if any(s < 1 for s in o.sizes):
        p.error("--sizes must be positive byte counts (got %s)"
                % ",".join(str(s) for s in o.sizes if s < 1))
    if any(g < 0 for g in o.gaps_us):
        p.error("--gaps-us must not be negative (got %s)"
                % ",".join(str(g) for g in o.gaps_us if g < 0))
    key, cpu = token.read(), pin_cpu(o.cpu)
    if not key:
        raise SystemExit("no cluster token in ~/.config/omarchy-cluster/token: both nodes need the same one")
    kw = dict(chunk_bytes=chunk, min_cable_bytes=0, io_timeout_s=o.io_timeout)

    def open_link(sock, initiator):
        return tbx.connect_link(sock, key, initiator, o.device, use_cable=not o.tcp, **kw)

    if o.mode == "serve":
        from . import tbxdma_preflight
        locks = tbxdma_preflight.take_locks(o.lock_file)
        for path, state in sorted(locks.items()):
            progress("lock %s: %s" % (path, state))
        with socket.create_server(ep) as srv:
            while True:
                sock, peer = srv.accept()
                link = None
                try:
                    link, why = open_link(sock, False)
                    progress("peer %s: path %s (%s; %s)" % (peer[0], link.path(), link.tb_reason, why))
                    serve_link(link, o.io_timeout, cpu, o.busy_file, locks)
                    progress("peer %s: done" % peer[0])
                except tbx.LinkError as e:
                    progress("peer %s: link ended: %s" % (peer[0], e))
                finally:
                    if link is not None:
                        link.close()
                if o.once:
                    return 0
    try:
        sock = socket.create_connection(ep, timeout=10)
    except OSError as e:
        raise SystemExit("cannot connect to %s: %s" % (o.addr, e))
    sock.settimeout(None)
    try:
        link, why = open_link(sock, True)
    except tbx.LinkError as e:
        raise SystemExit("no link to %s: %s" % (o.addr, e))
    progress("path %s (%s; %s)" % (link.path(), link.tb_reason, why))
    try:
        report = run_bench(link, sizes=o.sizes, legs=tuple(x.strip() for x in o.legs.split(",") if x.strip()),
                           iters=o.iters, rounds=o.rounds, warmup=o.warmup, gaps_us=o.gaps_us,
                           budget_bytes=o.budget_mib << 20, io_timeout_s=o.io_timeout, label=o.label, cpu=cpu,
                           progress=progress)
    except ValueError as e:
        raise SystemExit(str(e))
    finally:
        link.close()
    if o.out:
        with open(o.out, "w") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    print(json.dumps(report, indent=2) if o.json else format_table(report))
    return 1 if report.get("aborted") or report["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
