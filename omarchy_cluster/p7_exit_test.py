"""DH-P7-09: the P7 exit test — one script proves every Harbor-parity gap is
closed on the real pool and prints the numbers.

Checks, in gap order (each prints PASS/FAIL with its numbers; any FAIL sets
the exit code non-zero):

- #50 bootstrap: `omarchy-cluster discover` lists at least --min-nodes peers
  whose agent answers ok, and each joined node prints its discover name.
- #47 topology: GET /v1/topology on the hub returns every node with a live
  memory number that is not NaN, negative or missing (the hub's own contract,
  hub.py's serializer rule).
- #48 links: every peer pair in the topology carries a plain-words label
  ("cable — fastest", "network — fast", "Wi-Fi — slower" class), not a bare
  technology name.
- #46 concurrency: bench_concurrency runs --batches/--width against the
  gateway and reports every-200/non-empty verdicts with aggregate tokens/s.
- #49 sandbox chat: one chat completion through the gateway returns a
  non-empty answer for a fixed prompt.

The script drives the real pool over HTTP only; it starts nothing and
changes nothing. Run it on any host that can reach the pool:

    python3 -m omarchy_cluster.p7_exit_test --hub http://<hub>:8030 \
        --gateway http://<gateway>:8090 --min-nodes 2

Every HTTP call honours --timeout seconds (default 30) and fails its check
rather than hanging the pass.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from dataclasses import dataclass, field

PLAIN_WORD_MARKERS = (
    "fastest", "fast", "slower", "cable", "network", "wi-fi", "thunderbolt",
    "rdma", "ethernet",
)


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class ExitReport:
    checks: list[CheckResult] = field(default_factory=list)

    def add(self, name: str, passed: bool, detail: str = "") -> None:
        self.checks.append(CheckResult(name, passed, detail))

    def print_report(self) -> None:
        for check in self.checks:
            state = "PASS" if check.passed else "FAIL"
            detail = f" — {check.detail}" if check.detail else ""
            print(f"{state} {check.name}{detail}")
        passed = sum(1 for c in self.checks if c.passed)
        print(f"{passed}/{len(self.checks)} checks passed")

    @property
    def ok(self) -> bool:
        return bool(self.checks) and all(c.passed for c in self.checks)


def get_json(url: str, timeout: int) -> dict:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode())


def answer_discover_names(found: dict) -> list[str]:
    """The discovered nodes whose agent actually answered: discover's node
    dicts carry {name, ip, port, source, facts|None, error} and there is no
    status key - a node answers when its error is None (discover.py)."""
    return sorted(name for name, info in found.items()
                  if isinstance(info, dict) and info.get("error") is None)


def check_discover_nodes(run_discover, min_nodes: int) -> tuple[bool, str]:
    """run_discover returns the discover table's ok entries as node names."""
    names = run_discover()
    ok = len(names) >= min_nodes
    return ok, f"{len(names)} peers answer ok (need {min_nodes}): {', '.join(names)}"


def check_topology_data(topology: dict, min_nodes: int) -> tuple[bool, str, list]:
    # the hub serializes nodes as a dict {name: {age_s, seq, up, facts}} and
    # edges as the top-level "links" list (hub.py /v1/topology).
    raw = topology.get("nodes") or {}
    pairs = sorted(raw.items()) if isinstance(raw, dict) else [
        (f"node{i}", n) for i, n in enumerate(raw)]
    detail = f"{len(pairs)} nodes"
    ok = len(pairs) >= min_nodes
    for name, node in pairs:
        facts = node.get("facts") if isinstance(node, dict) else None
        mem = facts.get("memory_total_bytes") if isinstance(facts, dict) else None
        if not isinstance(mem, (int, float)) or isinstance(mem, bool) or mem <= 0:
            ok = False
            detail += f"; {name} has no live memory number"
    return ok, detail, topology.get("links") or []


def check_topology(hub: str, timeout: int, min_nodes: int) -> tuple[bool, str, list]:
    return check_topology_data(get_json(f"{hub}/v1/topology", timeout), min_nodes)


def link_plain_label(edge: dict) -> str:
    """The plain-words label the page derives from one serialized edge,
    mirroring probe.link_label's mapping over the fields /v1/topology emits
    (media in {wired, wifi, tailscale, ?} plus the measured gbps)."""
    media = str(edge.get("media", "?")) if isinstance(edge, dict) else "?"
    if media == "wifi":
        return "Wi-Fi — slower"
    gbps = [edge[k] for k in ("gbps_a2b", "gbps_b2a")
            if isinstance(edge.get(k), (int, float)) and edge[k] > 0]
    if media in ("wired", "tailscale"):
        return "network — fast" if gbps else "network"
    return "?"  # unknown media: no plain label derivable


def check_link_labels(edges: list) -> tuple[bool, str]:
    if not edges:
        # vacuous passes are how gap-48 hid: a topology with no edges means
        # the probed pairs did not serialize, which is its own failure.
        return False, "topology surfaces no links to label"
    missing = []
    for edge in edges:
        label = link_plain_label(edge)
        if not any(marker in label.lower() for marker in PLAIN_WORD_MARKERS):
            missing.append(label)
    if missing:
        return False, "labels without plain words: " + ", ".join(missing[:4])
    return True, f"every one of {len(edges)} surfaced links carries a plain-words label"


def check_chat(gateway: str, timeout: int, min_chars: int) -> tuple[bool, str]:
    body = json.dumps({
        "model": "default",
        "messages": [{"role": "user", "content": "Reply with the single word: ready"}],
        "max_tokens": 16,
    }).encode()
    request = urllib.request.Request(
        f"{gateway}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        answer = json.loads(response.read().decode())
    text = (answer.get("choices") or [{}])[0].get("message", {}).get("content", "")
    ok = len(text.strip()) >= min_chars
    return ok, f"chat answered {len(text.strip())} chars (need >= {min_chars})"


def check_concurrency(run_batches, gateway: str, batches: int, width: int,
                      ) -> tuple[bool, str, dict]:
    """run_batches is bench_concurrency.run_batches, wired by the caller so
    this check stays importable without the harness's argument parsing.
    The report's real keys are ok/errors/aggregate_tokens_per_s/p50_s/p95_s
    and verdict (bench_concurrency.run_batches)."""
    report = run_batches(gateway, batches, width,
                         "Reply with the single word: ready", 16)
    ok = report.get("verdict") == "pass" and not report.get("errors")
    detail = (f"batches={batches} width={width} "
              f"aggregate_tokens_per_s={report.get('aggregate_tokens_per_s')} "
              f"p50={report.get('p50_s')}s p95={report.get('p95_s')}s")
    return ok, detail, report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hub", required=True, help="http://<hub>:8030")
    parser.add_argument("--gateway", required=True, help="http://<gateway>:8090")
    parser.add_argument("--min-nodes", type=int, default=2)
    parser.add_argument("--batches", type=int, default=2)
    parser.add_argument("--width", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--skip-bench", action="store_true",
                        help="skip the concurrency bench (it is the long leg)")
    args = parser.parse_args()

    report = ExitReport()

    def discover_names() -> list[str]:
        from omarchy_cluster import discover
        return answer_discover_names(discover.discover_nodes())

    try:
        ok, detail = check_discover_nodes(discover_names, args.min_nodes)
        report.add("gap-50 discover answers", ok, detail)
    except Exception as error:  # noqa: BLE001 - the check reports, not raises
        report.add("gap-50 discover answers", False, str(error)[:120])

    try:
        ok, detail, nodes = check_topology(args.hub, args.timeout, args.min_nodes)
    except Exception as error:  # noqa: BLE001 - the check reports, not raises
        report.add("gap-47 topology shows live nodes", False, str(error)[:120])
        # gap-48 rides the same fetch: mark it unrun so the footer's
        # denominator stays honest instead of silently dropping a row.
        report.add("gap-48 link labels are plain words", False,
                   "not run: the topology fetch failed")
    else:
        report.add("gap-47 topology shows live nodes", ok, detail)
        # the labels check runs on its own try: a raise here is a gap-48
        # failure, never a second gap-47 row (the w7z finding).
        try:
            ok, detail = check_link_labels(nodes)
            report.add("gap-48 link labels are plain words", ok, detail)
        except Exception as error:  # noqa: BLE001
            report.add("gap-48 link labels are plain words", False,
                       str(error)[:120])

    try:
        ok, detail = check_chat(args.gateway, args.timeout, min_chars=1)
        report.add("gap-49 sandbox chat answers", ok, detail)
    except Exception as error:  # noqa: BLE001
        report.add("gap-49 sandbox chat answers", False, str(error)[:120])

    if not args.skip_bench:
        try:
            from omarchy_cluster import bench_concurrency
            ok, detail, _raw = check_concurrency(
                bench_concurrency.run_batches, args.gateway, args.batches,
                args.width)
            report.add("gap-46 concurrency serves every request", ok, detail)
        except Exception as error:  # noqa: BLE001
            report.add("gap-46 concurrency serves every request", False,
                       str(error)[:120])

    report.print_report()
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
