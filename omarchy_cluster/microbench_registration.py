"""Compare registration counts on one-shot and pooled FakeShim hops."""
import os
import sys
from contextlib import closing

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster.roce_pool import ConnectionPool, MrSlab
from omarchy_cluster.roce_transport import FakeShim, RoceLink

BUF_LEN = 1 << 20


def _open_shim(peer=None):
    shim = FakeShim()
    shim.open()
    shim.peer = peer
    return shim


def _record(shim):
    return {"gid": shim.gid(index=1), "qp_num": shim.qp_num(), "psn": shim.psn(),
            "rkey": shim.rkey(), "vaddr": shim.vaddr(), "buf_len": shim.buf_len()}


def _write_hop(link):
    link.shim.write_local(0, b"x")
    link.shim.post_write(0, 1)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    hops = int(argv[0]) if argv else 100
    if hops <= 0:
        raise ValueError("hops must be positive")

    one_shot = 0
    with closing(_open_shim()) as peer:
        peer.register(BUF_LEN)
        record = _record(peer)
        for _ in range(hops):
            with closing(_open_shim(peer)) as shim:
                link = RoceLink(shim, "sender", buf_len=BUF_LEN)
                link.connect(record)
                _write_hop(link)
                one_shot += shim.calls.count("register")

        with closing(_open_shim(peer)) as backing:
            slab = MrSlab(backing, per_rung=2).prime()
            pooled_shims = [backing]
            # Each leased QP resolves its WRITE target here — the model's
            # stand-in for the RTR transition arming a QP with its peer.
            slab.peer_table[(record["gid"], int(record["qp_num"]))] = peer

            def open_fallback():
                shim = _open_shim(peer)
                pooled_shims.append(shim)
                return shim

            pool = ConnectionPool(open_fallback, slab=slab)
            try:
                for _ in range(hops):
                    link = pool.acquire(record, role="sender", buf_len=BUF_LEN)
                    try:
                        _write_hop(link)
                    finally:
                        pool.release(link, record)
            finally:
                pool.drop_stale([])
            pooled = sum(shim.calls.count("register") for shim in pooled_shims)

    saved = one_shot - pooled
    return {"hops": hops,
            "one_shot_registrations": one_shot,
            "pooled_registrations": pooled,
            "registrations_saved": saved,
            "saved_per_hop": saved / hops,
            "fresh_links": pool.stats["fresh"],
            "reused_links": pool.stats["reuses"],
            "slab_register_hits": slab.stats["register_hits"]}


if __name__ == "__main__":
    print(main())
