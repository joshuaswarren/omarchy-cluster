"""Registration-pool microbenchmark: the deliverable is the registration
count the pool eliminates per hop, measured over the shim's own call log
(exact on FakeShim; the same counter is wall-clock on a real device).

The one-shot path pays `ibv_reg_mr` per link arm; the pooled path pays it
once per slab rung at prime time and every subsequent arm is a bookkeeping
hit. Run it to get the PR's headline number for your device."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster.roce_pool import (ConnectionPool, MrSlab,
                                       pooled_registration_savings)
from omarchy_cluster.roce_transport import FakeShim


def _record(shim):
    return {"gid": shim.gid(), "qp": shim.qp_num(), "psn": shim.psn(),
            "rkey": shim.rkey(), "vaddr": shim.vaddr()}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    hops = int(argv[0]) if argv else 100

    # one-shot: a fresh shim (and registration) per hop
    one_shot = 0
    for _ in range(hops):
        shim = FakeShim()
        shim.open()
        shim.register(1 << 20)
        one_shot += 1

    # pooled: one slab ladder primed once, every hop a lease hit
    shim = FakeShim()
    shim.open()
    pool_shim = MrSlab(shim, per_rung=2).prime()
    pool = ConnectionPool(lambda: pool_shim)
    saved = pooled_registration_savings(pool, hops)

    return {"hops": hops,
            "one_shot_registrations": one_shot,
            "pooled_registrations": pool_shim.stats["registrations"],
            "registrations_saved": saved,
            "saved_per_hop": saved / hops}


if __name__ == "__main__":
    print(main())
