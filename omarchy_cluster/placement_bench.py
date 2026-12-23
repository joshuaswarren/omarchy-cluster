"""Placement on pretend mixed clusters: what gets chosen, how far that is from
the best choice, and how long choosing takes.

Nothing here runs a model or a link. A cluster is node facts and a links table
in the shapes the planner reads, drawn from a seed: machines of 16 to 192 GB,
joined by a shared network (1, 2.5 or 10 GbE), by direct cables (RoCE with a
path MTU of 1024 or 4096 and a latency in microseconds, or Thunderbolt), by
Wi-Fi, or not joined at all. Every figure it prints is the planner's own
arithmetic on made-up facts. None of it is a measurement of a machine.

It asks two questions.

1. Pipeline placement, ``planner.plan_placement``. Does it find a plan when
   some set of nodes can run one, with no more stages than needed, and how
   does the weakest hop of its ring compare with the best ring of that size?
   The answer it is held against comes from looking at every set of nodes.

2. Tensor-parallel placement: which two nodes. ``rank.py`` runs tensor
   parallelism on two ranks only, and the planner has no placement for it, so
   this is a model, stated here and nowhere validated against a run:

   - each rank holds half the weights and half the KV, within the planner's
     90 % of free memory (``tensor_fit``);
   - a decoded token costs two exchanges of its hidden state per layer, one
     after attention and one after the MLP, as mlx-lm's ``shard()`` lays a
     block out; an exchange costs what the planner charges a pipeline hop
     over the same route (its bytes at the measured Gb/s plus the hop's
     latency);
   - how fast either node computes is not in the model.

   Three ways of picking the pair are compared with the cheapest pair by that
   model: the two stages the pipeline planner would pick, the pair with the
   fastest link, and the cheapest pair over pinned routes only. A pair's
   pinned route is its fastest in Gb/s, which on a pair that has both a
   10 GbE network path and a slower-but-microsecond RoCE cable is the wrong
   one for traffic this small.

Run ``python3 -m omarchy_cluster.placement_bench`` for the table, ``--json``
for every scenario. Without ``--time`` the output is the same on every run and
every machine.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import statistics
import sys
import time

from . import planner, probe

GB = 10 ** 9
FAMILIES = ("lan", "cabled", "flapped", "busy", "sparse")
MEMORY_GB = (16, 32, 64, 96, 128, 192)
MODELS = (
    {"ref": "bench/40g-48l", "layers": 48, "hidden": 4096, "kv_heads": 8, "head_dim": 128, "weights_bytes": 40 * GB},
    {"ref": "bench/100g-64l", "layers": 64, "hidden": 5120, "kv_heads": 8, "head_dim": 128, "weights_bytes": 100 * GB},
    {"ref": "bench/220g-80l", "layers": 80, "hidden": 8192, "kv_heads": 8, "head_dim": 128, "weights_bytes": 220 * GB},
)
CTX_TOKENS = planner.DEFAULT_CTX_TOKENS
EXCHANGES_PER_LAYER = 2
POLICIES = ("planner's two stages", "fastest link", "cheapest, pinned routes", "cheapest, any route")


# ---- pretend clusters ----

class _Draw:
    """Seeded draws built on ``random()`` alone: the one method Python promises to keep giving the same
    sequence for the same seed from version to version, so a seed names the same cluster on every Python."""

    def __init__(self, seed):
        self._random = random.Random(seed).random

    def below(self, n):
        return int(self._random() * n)

    def chance(self, p):
        return self._random() < p

    def choice(self, seq):
        return seq[self.below(len(seq))]

    def uniform(self, lo, hi):
        return lo + (hi - lo) * self._random()

    def sample(self, seq, k):
        pool = list(seq)
        return [pool.pop(self.below(len(pool))) for _ in range(min(k, len(pool)))]


_LAN = {"lan10": (9.4, 0.15, 0.4), "lan2": (2.35, 0.25, 0.6), "lan1": (0.94, 0.3, 0.9)}  # Gb/s, RTT range in ms


def _route(a, b, index, kind, rng):
    """One measured route between a and b of the given kind, in the shape probe.py stores."""
    route = {"a_node": a, "b_node": b, "a_iface": "%s%d" % (kind, index), "a_ip": "10.%d.%d.1" % (index // 200, index % 200),
             "b_iface": "%s%d" % (kind, index), "b_ip": "10.%d.%d.2" % (index // 200, index % 200), "media": "wired",
             "eligible_for_decode": True, "thunderbolt": False, "rdma_capable": False, "rtt_tcp_ms": None,
             "rtt_udp_ms": None, "gbps_a2b": None, "gbps_b2a": None, "latency_us": None, "path_mtu": None}
    if kind == "roce":
        mtu = rng.choice((1024, 4096))
        gbps = 9.4 if mtu == 1024 else rng.choice((23.0, 46.0, 88.0))
        route.update(rdma_capable=True, latency_us=round(rng.uniform(5.0, 15.0), 2), path_mtu=mtu,
                     rtt_tcp_ms=round(rng.uniform(0.25, 0.4), 3))
    elif kind == "tb":
        gbps = rng.choice((9.0, 14.0, 18.0))
        route.update(thunderbolt=True, rtt_tcp_ms=round(rng.uniform(0.12, 0.3), 3))
    elif kind == "wifi":
        gbps = round(rng.uniform(0.2, 0.6), 3)
        route.update(media="wifi", eligible_for_decode=False, rtt_tcp_ms=round(rng.uniform(2.0, 8.0), 3))
    else:
        gbps, low, high = _LAN[kind]
        route["rtt_tcp_ms"] = round(rng.uniform(low, high), 3)
    route["gbps_a2b"], route["gbps_b2a"] = gbps, round(gbps * rng.uniform(0.9, 1.0), 3)
    route["link_class"] = probe.link_class(route)
    return route


def cluster(seed, family):
    """The pretend cluster of a seed and a family: ``{"nodes", "links", "info", "seed", "family"}``.

    - ``lan``: every pair on one shared network.
    - ``cabled``: the network, and one to three direct cables (RoCE or Thunderbolt) between pairs.
    - ``flapped``: ``cabled``, then the pinned route between the two largest nodes lost one direction after
      it was pinned; half the time every other route of that pair lost one too.
    - ``busy``: ``cabled``, then one of the two largest nodes is nearly full of something else.
    - ``sparse``: no shared network: a tree of cables and network segments and a few links more, so many
      pairs have no route at all.
    """
    if family not in FAMILIES:
        raise ValueError("unknown family %r (one of %s)" % (family, ", ".join(FAMILIES)))
    rng = _Draw(seed * len(FAMILIES) + FAMILIES.index(family))
    n = 3 + rng.below(5)
    names = ["n%d" % i for i in range(n)]
    nodes = {}
    for name in names:
        total = rng.choice(MEMORY_GB) * GB
        nodes[name] = {"unified_memory": True, "memory_total_bytes": total,
                       "memory_free_bytes": int(total * rng.uniform(0.6, 0.95))}
    routes, counter = {}, itertools.count()

    def join(a, b, kind):
        routes.setdefault(tuple(sorted((a, b))), []).append(_route(a, b, next(counter), kind, rng))

    pairs = list(itertools.combinations(names, 2))
    if family == "sparse":
        order = rng.sample(names, n)
        for i in range(1, n):  # a tree: every node reaches the rest through someone
            join(order[rng.below(i)], order[i], rng.choice(("roce", "tb", "lan10", "lan2", "lan1")))
        for a, b in rng.sample(pairs, rng.below(n)):
            join(a, b, rng.choice(("roce", "tb", "lan2", "wifi")))
    else:
        net = rng.choice(("lan1", "lan2", "lan10"))
        for a, b in pairs:
            join(a, b, net)
        if family != "lan":
            for a, b in rng.sample(pairs, 1 + rng.below(3)):
                join(a, b, rng.choice(("roce", "roce", "tb")))
    links = {"pairs": [{"a": a, "b": b, "routes": found, "pinned": probe.pin_pair(found)}
                       for (a, b), found in sorted(routes.items())]}
    by_size = sorted(names, key=lambda x: (-nodes[x]["memory_total_bytes"], x))
    if family == "flapped":  # after the pin was stored: the stored pin is stale, as it is on a real cluster
        hit = routes.get(tuple(sorted(by_size[:2])), [])
        pinned, every = probe.pin_pair(hit), rng.chance(0.5)
        for route in hit:
            if every or route is pinned:
                route["gbps_b2a"] = None
    if family == "busy":
        victim = nodes[by_size[rng.below(2)]]
        victim["memory_free_bytes"] = int(victim["memory_total_bytes"] * rng.uniform(0.01, 0.03))
    free = sum(f["memory_free_bytes"] for f in nodes.values())
    fits = [m for m in MODELS if m["weights_bytes"] <= 0.7 * free]
    info = dict(fits[-1] if fits and rng.chance(0.5) else rng.choice(MODELS))
    return {"seed": seed, "family": family, "nodes": nodes, "links": links, "info": info}


# ---- pipeline placement ----

def _weights(links, names):
    """Measured Gb/s of every pair's pinned route, 0.0 where there is none."""
    return {frozenset((a, b)): planner.pair_weight(links, a, b)[0] for a, b in itertools.combinations(names, 2)}


def best_pipeline(nodes, links, info, ctx_tokens=CTX_TOKENS):
    """The fewest stages any set of nodes can run, and the highest weakest hop a ring of that many stages
    can have, by looking at every set and every order. None when no set can run the model. This is the
    answer ``plan_placement`` is held against; it has no budget and is meant for a handful of nodes.

    It goes by free memory and routes alone. It does not know a node's model volume or ``no_decode``, so on
    facts that carry either it can call a plan possible that the planner rightly refuses; the benchmark's
    clusters carry neither."""
    caps = {n: planner.max_layers(f["memory_free_bytes"], info, ctx_tokens)
            for n, f in nodes.items() if f.get("unified_memory", True)}
    names, layers = sorted(n for n in caps if caps[n] >= 1), info["layers"]
    if any(caps[n] >= layers for n in names):
        return {"stages": 1, "gbps": None}
    weight = _weights(links, names)
    for k in range(2, len(names) + 1):
        best = 0.0
        for combo in itertools.combinations(names, k):
            if sum(caps[n] for n in combo) < layers:
                continue
            for rest in itertools.permutations(combo[1:]):  # a ring is the same ring from any node
                order = (combo[0],) + rest
                best = max(best, min(weight[frozenset((order[i], order[(i + 1) % k]))] for i in range(k)))
        if best > 0:
            return {"stages": k, "gbps": best}
    return None


def judge_pipeline(nodes, links, info, ctx_tokens=CTX_TOKENS):
    """``plan_placement`` on one cluster, against ``best_pipeline``. ``verdict`` is one of

    - ``"best"``: a plan with the fewest stages any set could run (``"none"`` where no set can run it);
    - ``"more stages"``: a plan, with more stages than some other set needed;
    - ``"missed"``: no plan, where some set of nodes could have run one.
    """
    plan = planner.plan_placement(nodes, links, info, ctx_tokens)
    best = best_pipeline(nodes, links, info, ctx_tokens)
    order = [s["node"] for s in plan.get("stages", [])]
    out = {"mode": plan["mode"], "stages": order, "reason": plan.get("reason"),
           "gbps": planner.ring_bottleneck(links, order) if len(order) > 1 else None,
           "path_mtu": [b["path_mtu"] for b in plan.get("boundaries", [])],
           "fewest_stages": best and best["stages"], "best_gbps": best and best["gbps"]}
    if best is None:
        out["verdict"] = "none" if not order else "plan where none should fit"
    elif not order:
        out["verdict"] = "missed"
    else:
        out["verdict"] = "best" if len(order) == best["stages"] else "more stages"
    return out


# ---- tensor-parallel placement ----

def tensor_fit(free_bytes, info, ctx_tokens=CTX_TOKENS):
    """Whether one of two tensor-parallel ranks fits a node with this much free memory: half the weights
    and half the KV for ctx_tokens, within the planner's 90 % of free memory."""
    return (info["weights_bytes"] + planner.kv_bytes_per_token(info) * ctx_tokens) / 2 <= free_bytes * 0.9


def exchange_ms(route, info):
    """What one exchange of one token's hidden state costs over this route, as the planner charges a
    pipeline hop: the bytes at the measured Gb/s plus the hop's latency. None for a route that did not
    carry traffic both ways."""
    if not route or probe.measured_gbps(route) <= 0:
        return None
    pair = {"pairs": [{"a": "a", "b": "b", "pinned": route}]}
    return planner._boundaries(pair, ["a", "b"], info)[0]["per_token_ms"]


def tensor_pairs(nodes, links, info, ctx_tokens=CTX_TOKENS, any_route=True):
    """Every pair of nodes as the home of two tensor-parallel ranks, the cheapest usable pair first.

    A pair is usable when both nodes hold their half and a route carried traffic both ways. With
    ``any_route`` the pair is charged its cheapest stored route; without, its pinned route, which is its
    fastest in Gb/s and not always its cheapest for traffic this small. Each entry: ``pair``, ``fits``,
    ``gbps`` and ``latency_us`` of the route charged, ``exchange_ms``, and ``per_token_ms`` (layers times
    two exchanges)."""
    out = []
    for a, b in itertools.combinations(sorted(n for n, f in nodes.items() if f.get("unified_memory", True)), 2):
        stored = next((p for p in links.get("pairs", []) if {p.get("a"), p.get("b")} == {a, b}), {})
        pinned = planner.pinned_route(links, a, b)
        cost = route = None
        for candidate in [pinned] + (list(stored.get("routes") or []) if any_route else []):
            ms = exchange_ms(candidate, info)
            if ms is not None and (cost is None or ms < cost):
                cost, route = ms, candidate
        out.append({
            "pair": [a, b],
            "fits": all(tensor_fit(nodes[n]["memory_free_bytes"], info, ctx_tokens) for n in (a, b)),
            "gbps": probe.measured_gbps(route) if route else 0.0,
            "latency_us": route.get("latency_us") if route else None,
            "rdma": bool(route and route.get("rdma_capable")),
            "exchange_ms": cost,
            "per_token_ms": None if cost is None else round(info["layers"] * EXCHANGES_PER_LAYER * cost, 3),
        })
    out.sort(key=lambda p: (not (p["fits"] and p["exchange_ms"] is not None),
                            p["per_token_ms"] if p["per_token_ms"] is not None else float("inf"), p["pair"]))
    return out


def usable(pair):
    return bool(pair and pair["fits"] and pair["exchange_ms"] is not None)


def pick_tensor_pair(policy, nodes, links, info, ctx_tokens=CTX_TOKENS):
    """The pair a policy puts the two ranks on (an entry of ``tensor_pairs``), or None when it has none.
    The pair may be unusable: that is the policy's miss."""
    pinned = tensor_pairs(nodes, links, info, ctx_tokens, any_route=False)
    if policy == "cheapest, any route":
        return next(iter(tensor_pairs(nodes, links, info, ctx_tokens)), None)
    if policy == "cheapest, pinned routes":
        return next(iter(pinned), None)
    if policy == "fastest link":
        return next(iter(sorted((p for p in pinned if usable(p)), key=lambda p: (-p["gbps"], p["pair"]))), None)
    if policy == "planner's two stages":
        plan = planner.plan_placement(nodes, links, info, ctx_tokens, max_stages=2)
        chosen = sorted(s["node"] for s in plan.get("stages", []))
        return next((p for p in pinned if p["pair"] == chosen), None) if len(chosen) == 2 else None
    raise ValueError("unknown policy %r" % (policy,))


def judge_tensor(nodes, links, info, ctx_tokens=CTX_TOKENS):
    """Every policy's pair on one cluster: ``{policy: {"pair", "usable", "per_token_ms", "rdma"}}``."""
    out = {}
    for policy in POLICIES:
        pair = pick_tensor_pair(policy, nodes, links, info, ctx_tokens)
        out[policy] = {"pair": pair and pair["pair"], "usable": usable(pair),
                       "per_token_ms": pair["per_token_ms"] if usable(pair) else None,
                       "rdma": bool(pair and pair["rdma"]) and usable(pair)}
    return out


# ---- the benchmark ----

def _time_ms(fn, repeats):
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return round(statistics.median(samples), 3)


def run(seeds=40, families=FAMILIES, timed=False, repeats=5):
    """Every family over ``seeds`` seeds. Returns ``{"scenarios": [...], "pipeline": {...}, "tensor": {...}}``;
    with ``timed`` each scenario also carries the median wall time of ``plan_placement`` in ms."""
    scenarios = []
    for family in families:
        for seed in range(seeds):
            c = cluster(seed, family)
            nodes, links, info = c["nodes"], c["links"], c["info"]
            row = {"family": family, "seed": seed, "nodes": len(nodes), "model": info["ref"],
                   "pipeline": judge_pipeline(nodes, links, info), "tensor": judge_tensor(nodes, links, info)}
            if timed:
                row["plan_ms"] = _time_ms(lambda: planner.plan_placement(nodes, links, info, CTX_TOKENS), repeats)
            scenarios.append(row)
    return {"seeds": seeds, "families": list(families), "ctx_tokens": CTX_TOKENS, "scenarios": scenarios,
            "pipeline": _pipeline_summary(scenarios, families), "tensor": _tensor_summary(scenarios, families)}


def _pipeline_summary(scenarios, families):
    out = {}
    for family in list(families) + ["all"]:
        rows = [s for s in scenarios if family in (s["family"], "all")]
        verdicts = [s["pipeline"]["verdict"] for s in rows]
        rings = [s["pipeline"]["gbps"] / s["pipeline"]["best_gbps"] for s in rows
                 if s["pipeline"]["verdict"] == "best" and s["pipeline"]["best_gbps"]]
        entry = {"scenarios": len(rows), "feasible": sum(v != "none" for v in verdicts),
                 "best": verdicts.count("best"), "more_stages": verdicts.count("more stages"),
                 "missed": verdicts.count("missed"),
                 "ring_at_best": sum(r >= 0.999 for r in rings), "rings": len(rings),
                 "ring_share_median": round(statistics.median(rings), 3) if rings else None,
                 "ring_share_min": round(min(rings), 3) if rings else None}
        timed = [s["plan_ms"] for s in rows if "plan_ms" in s]
        if timed:
            entry["plan_ms_median"], entry["plan_ms_max"] = round(statistics.median(timed), 3), max(timed)
        out[family] = entry
    return out


def _tensor_summary(scenarios, families):
    out = {}
    for family in list(families) + ["all"]:
        rows = [s["tensor"] for s in scenarios if family in (s["family"], "all")]
        placeable = [t for t in rows if t["cheapest, any route"]["usable"]]
        entry = {"scenarios": len(rows), "placeable": len(placeable), "policies": {}}
        for policy in POLICIES:
            got = [t[policy] for t in placeable]
            ratios = [t[policy]["per_token_ms"] / t["cheapest, any route"]["per_token_ms"]
                      for t in placeable if t[policy]["usable"]]
            entry["policies"][policy] = {
                "usable": sum(g["usable"] for g in got), "on_rdma": sum(g["rdma"] for g in got),
                "cost_median": round(statistics.median(g["per_token_ms"] for g in got if g["usable"]), 3)
                if ratios else None,
                "ratio_median": round(statistics.median(ratios), 2) if ratios else None,
                "ratio_max": round(max(ratios), 2) if ratios else None}
        out[family] = entry
    return out


def format_table(report):
    lines = ["Placement on pretend clusters: %d seeds per family, %d scenarios. The planner's arithmetic on made-up"
             % (report["seeds"], len(report["scenarios"])),
             "facts; no machine and no link was measured.", "",
             "Pipeline placement (plan_placement against every set of nodes)",
             "%-9s %9s %9s %6s %12s %7s  %s" % ("family", "scenarios", "feasible", "best", "more stages", "missed",
                                                "weakest hop vs best ring (at best / median / min)")]
    for family, e in report["pipeline"].items():
        ring = "%d of %d / %s / %s" % (e["ring_at_best"], e["rings"], e["ring_share_median"], e["ring_share_min"])
        line = "%-9s %9d %9d %6d %12d %7d  %s" % (family, e["scenarios"], e["feasible"], e["best"], e["more_stages"],
                                                  e["missed"], ring)
        if "plan_ms_median" in e:
            line += "   plan %.3f ms median, %.3f max" % (e["plan_ms_median"], e["plan_ms_max"])
        lines.append(line)
    lines += ["", "Tensor-parallel pair (model: half the weights and KV per rank, %d exchanges a layer; see the module)"
              % EXCHANGES_PER_LAYER,
              "%-9s %9s  %-24s %6s %8s %14s %12s %10s" % ("family", "placeable", "policy", "usable", "on RDMA",
                                                          "ms/token median", "x cheapest", "worst x")]
    for family, e in report["tensor"].items():
        for policy, p in e["policies"].items():
            lines.append("%-9s %9d  %-24s %6d %8d %14s %12s %10s"
                         % (family, e["placeable"], policy, p["usable"], p["on_rdma"], p["cost_median"],
                            p["ratio_median"], p["ratio_max"]))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -m omarchy_cluster.placement_bench", description=__doc__.split("\n\n")[0])
    ap.add_argument("--seeds", type=int, default=40, help="seeds per family (default 40)")
    ap.add_argument("--family", action="append", choices=FAMILIES, help="only this family (may repeat)")
    ap.add_argument("--time", action="store_true", help="also time plan_placement (the output then differs run to run)")
    ap.add_argument("--json", action="store_true", help="every scenario, as JSON")
    args = ap.parse_args(argv)
    report = run(args.seeds, tuple(args.family or FAMILIES), timed=args.time)
    print(json.dumps(report, indent=1, sort_keys=True) if args.json else format_table(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
