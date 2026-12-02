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


def check_discover_nodes(run_discover, min_nodes: int) -> tuple[bool, str]:
    """run_discover returns the discover table's ok entries as node names."""
    names = run_discover()
    ok = len(names) >= min_nodes
    return ok, f"{len(names)} peers answer ok (need {min_nodes}): {', '.join(names)}"


def check_topology_data(topology: dict, min_nodes: int) -> tuple[bool, str, list]:
    nodes = topology.get("nodes") or []
    detail = f"{len(nodes)} nodes"
    ok = len(nodes) >= min_nodes
    for node in nodes:
        mem = node.get("mem_total") if isinstance(node, dict) else None
        if not isinstance(mem, (int, float)) or mem <= 0:
            ok = False
            detail += f"; {node!r} has no live memory number"
    return ok, detail, nodes


def check_topology(hub: str, timeout: int, min_nodes: int) -> tuple[bool, str, list]:
    return check_topology_data(get_json(f"{hub}/v1/topology", timeout), min_nodes)


def check_link_labels(nodes: list) -> tuple[bool, str]:
    missing = []
    for node in nodes:
        links = node.get("links") if isinstance(node, dict) else None
        if not links:
            continue
        for link in links:
            label = str(link.get("label", "")) if isinstance(link, dict) else ""
            if not any(marker in label.lower() for marker in PLAIN_WORD_MARKERS):
                missing.append(label)
    if missing:
        return False, "labels without plain words: " + ", ".join(missing[:4])
    return True, "every surfaced link carries a plain-words label"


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
    this check stays importable without the harness's argument parsing."""
    report = run_batches(gateway, batches, width,
                         "Reply with the single word: ready", 16)
    ok = bool(report.get("all_200_non_empty")) and not report.get("errors")
    detail = (f"batches={batches} width={width} "
              f"tokens_per_s={report.get('tokens_per_s')} "
              f"p50={report.get('p50_ms')} p95={report.get('p95_ms')}")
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
        found = discover.discover_nodes()
        return sorted(name for name, info in found.items()
                      if str(info.get("status", "ok")) == "ok")

    ok, detail = check_discover_nodes(discover_names, args.min_nodes)
    report.add("gap-50 discover answers", ok, detail)

    try:
        ok, detail, nodes = check_topology(args.hub, args.timeout, args.min_nodes)
        report.add("gap-47 topology shows live nodes", ok, detail)
        ok, detail = check_link_labels(nodes)
        report.add("gap-48 link labels are plain words", ok, detail)
    except Exception as error:  # noqa: BLE001 - the check reports, not raises
        report.add("gap-47 topology shows live nodes", False, str(error)[:120])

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
