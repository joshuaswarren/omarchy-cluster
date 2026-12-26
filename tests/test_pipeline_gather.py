"""Pipeline assembly uses caller-owned output across the real hop code."""
import array
from concurrent.futures import ThreadPoolExecutor

import pytest

from faultnet import Cable, Net


@pytest.mark.parametrize(("links", "pipelined"), [
    ((), False),  # TCP chunk + ACK mode
    ((), True),  # Unchunked, ACK-free TCP
    (((0, 1), (2, 3)), True),  # RoCE/TCP/RoCE
    (((0, 1), (1, 2), (2, 3)), True),  # Every hop uses registered slots
])
def test_gather_assembles_without_hop_staging(links, pipelined):
    world = 4
    net = Net(world, cables={link: Cable() for link in links},
              max_bytes=[256] * world, pipelined=[pipelined] * world)
    chain = net.chain(range(world), timeout_s=5)
    sizes = (0, 31, 256, 257, 769, 257)

    def input_tag(rank, turn):
        return rank + turn * world

    def rank_worker(rank):
        group = chain.groups[rank]
        answers = []
        for turn, size in enumerate(sizes):
            tag = input_tag(rank, turn)
            # Also preserve bytes(mv) semantics for a strided byte view.
            payload = memoryview(bytes((tag, 255)) * size)[::2]
            answers.append(group.all_gather(payload))
        total = group.all_sum(array.array("f", [rank + 1, -rank, 0.5]))
        return answers, total

    try:
        for hop in range(world - 1):
            if chain.transports[hop] == "tcp":
                for side in (0, 1):
                    chain.wire(hop, side).settimeout(5)
        with ThreadPoolExecutor(max_workers=world) as pool:
            results = list(pool.map(rank_worker, range(world)))
        for answers, total in results:
            for turn, (size, answer) in enumerate(zip(sizes, answers)):
                assert isinstance(answer, bytearray)
                assert answer == b"".join(bytes((input_tag(r, turn),)) * size for r in range(world))
            reduced = array.array("f")
            reduced.frombytes(total)
            assert reduced.tolist() == [10.0, -6.0, 2.0]

        traffic_per_rank = sum(sizes) + 3 * array.array("f").itemsize
        for hop in range(world - 1):
            up = (world - 1 - hop) * traffic_per_rank
            down = world * traffic_per_rank
            for side, (sent, received) in enumerate(((down, up), (up, down))):
                link = chain.hop(hop, side)
                assert not link._rx_pool
                assert link.stats.bytes_sent == sent
                assert link.stats.bytes_recv == received
                assert link.stats.sends == link.stats.recvs == len(sizes) + 1
    finally:
        chain.close()
    assert net.leaks() == ([], [])
