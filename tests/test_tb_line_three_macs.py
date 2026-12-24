"""Three Macs in a line on two BoltLink cables, M5 - M2 - M1: the middle one
holds both cables, so it has two tb_xdma devices and must keep each for the
neighbour it ends at while cables go and come back under other numbers.

Each machine's sysfs is modelled as a table (which /dev/tb_xdmaN there is and
whose router id its cable ends at); a new device takes the lowest free number,
so a cable that comes back can take the number the machine's other cable had.
Each link gets its device as ``connect_link`` gets it one: ``choose_device``
first, ``device_again`` after a pull, both the real functions, read from that
machine's table. The kernel's rule of one opener per device is kept: a second
open answers EBUSY.

The cables and devices are tbxdma_sim's, as in test_link_flap_stress. No
hardware is involved, and nothing here says what a real cable does."""
import errno
import itertools
import os
import random
import socket

import pytest

from hetero import Cable
from omarchy_cluster import tbxdma_transport as tbx
from test_link_flap_stress import SIZES, carry, in_step
from test_tbxdma_transport import Bg

BIG = 70000  # a body that rides the cable when there is one
PAIRS = (("m5", "m2"), ("m2", "m1"))
# Router ids shaped like the ones Apple Silicon reports under Linux, one for each Thunderbolt domain. Made up.
IDS = {"m5": ["01aaaaaa-0000-0000-ffff-ffffffffffff"],
       "m2": ["20bbbbbb-0000-ac05-ffff-ffffffffffff", "21bbbbbb-0000-ac05-ffff-ffffffffffff",
              "22bbbbbb-0000-ac05-ffff-ffffffffffff"],
       "m1": ["10cccccc-0000-ac05-ffff-ffffffffffff", "11cccccc-0000-ac05-ffff-ffffffffffff"]}
# The id each end's device ends at: (what the first machine's sysfs says, what the second's says). The port a
# cable is in decides which of the far machine's ids that is.
ENDS = {("m5", "m2"): (IDS["m2"][2], IDS["m5"][0]), ("m2", "m1"): (IDS["m1"][0], IDS["m2"][0])}


class Mac:
    """One machine's tb_xdma devices as its sysfs shows them."""

    def __init__(self, name):
        self.name, self.uids, self.devs, self.held = name, IDS[name], {}, set()

    def plug(self, device, far_uid):
        n = next(i for i in itertools.count() if "/dev/tb_xdma%d" % i not in self.devs)
        self.devs["/dev/tb_xdma%d" % n] = (device, far_uid)
        return "/dev/tb_xdma%d" % n

    def unplug(self, device):
        gone = [path for path, (dev, _) in self.devs.items() if dev is device]
        for path in gone:
            del self.devs[path]
            self.held.discard(path)

    def found(self):
        """What ``tbx.detect`` reports here."""
        paths = sorted(self.devs)
        if not paths:
            return {"available": False, "reason": "module loaded, no Thunderbolt peer running it", "devices": []}
        return {"available": True, "reason": "module loaded, %d link(s)" % len(paths), "devices": paths}

    def peers(self):
        """What ``tbx.device_peers`` reports here."""
        return {path: far for path, (_, far) in self.devs.items()}

    def open(self, path, log):
        """The device at ``path``, as ``tbx.open_device`` hands it over. One opener, as the kernel has it."""
        if path in self.held:
            raise OSError(errno.EBUSY, "Device or resource busy: %s" % path)
        self.held.add(path)
        log.append((path, self.devs[path][1]))
        return self.devs[path][0]


class Line:
    """M5 - M2 - M1 with a handshaken link on each end of each cable. ``links[here, there]`` is the link the
    machine ``here`` holds to ``there``; ``opened[here, there]`` is every device it opened, with the id sysfs
    gave for that device's far end."""

    def __init__(self, **kw):
        kw.setdefault("io_timeout_s", 2.0)  # long enough that only an injected fault runs a device wait out
        kw.setdefault("sync_timeout_s", 5.0)
        kw.setdefault("cooloff_s", 0)
        kw.setdefault("max_resyncs", 10 ** 6)
        self.macs = {name: Mac(name) for name in IDS}
        self.cables, self.links, self.opened, self.returns = {}, {}, {}, 0
        for pair in PAIRS:
            self.plug(*pair)
        for a, b in PAIRS:
            sa, sb = socket.socketpair()
            first, second = self._link(a, b, sa, True, kw), self._link(b, a, sb, False, kw)
            answering = Bg(second.handshake, 60)
            assert first.handshake(60) and answering.result(120)

    def _link(self, here, there, sock, initiator, kw):
        mac, far = self.macs[here], self.macs[there]
        log = self.opened[here, there] = []
        # as connect_link does it: the peer's ids choose the device, and the id that device ends at is kept
        path, _ = tbx.choose_device(far.uids, found=mac.found(), peers=mac.peers())
        device, was = mac.open(path, log), mac.peers().get(path)

        def reopen():
            again = tbx.device_again(far.uids, was=was, found=mac.found(), peers=mac.peers())
            return mac.open(again, log) if again else None

        link = self.links[here, there] = tbx.Link(sock, device, initiator=initiator, reopen=reopen, **kw)
        return link

    def plug(self, a, b):
        """A cable between ``a`` and ``b``: a new device on each, ending at the other's id for that port."""
        cable = self.cables[a, b] = Cable()
        self.macs[a].plug(cable.ends[0], ENDS[a, b][0])
        self.macs[b].plug(cable.ends[1], ENDS[a, b][1])

    def pull(self, a, b):
        cable = self.cables.pop((a, b))
        cable.pull()
        self.macs[a].unplug(cable.ends[0])
        self.macs[b].unplug(cable.ends[1])

    def back(self, a, b):
        self.plug(a, b)
        self.returns += 1

    def carry(self, src, dst, size=BIG):
        """One body from ``src`` to ``dst``, arrived intact; the path it took."""
        return carry(self.links[src, dst], self.links[dst, src], os.urandom(size))

    def check(self):
        """No link ever opened a device that sysfs places at another machine, and both pairs are in step."""
        for (here, there), log in self.opened.items():
            assert all(far in IDS[there] for _, far in log), "%s's link to %s opened %r" % (here, there, log)
        for a, b in PAIRS:
            assert in_step(self.links[a, b], self.links[b, a]), (a, b)

    def close(self):
        for link in self.links.values():
            link.close()


@pytest.fixture
def line():
    built = Line()
    yield built
    built.close()


def both_ways(pair):
    return (pair, pair[::-1])


def test_both_cables_carry_and_the_middle_mac_has_one_device_for_each_neighbour(line):
    assert line.macs["m2"].peers() == {"/dev/tb_xdma0": IDS["m5"][0], "/dev/tb_xdma1": IDS["m1"][0]}
    assert line.opened["m2", "m5"] == [("/dev/tb_xdma0", IDS["m5"][0])]
    assert line.opened["m2", "m1"] == [("/dev/tb_xdma1", IDS["m1"][0])]
    for pair in PAIRS:
        for src, dst in both_ways(pair):
            assert line.carry(src, dst) == "tb_xdma"
            assert line.carry(src, dst, 100) == "tcp"  # a body of one frame or less rides the socket
    line.check()


def test_a_cable_back_under_the_other_cables_number_is_taken_by_the_link_it_ends_at(line):
    """Both cables go. M1's comes back first and takes the number M5's device had on the middle Mac; then M5's
    comes back and takes the number M1's had. Each link ends on the device that ends at its own neighbour."""
    m2 = line.macs["m2"]
    line.pull("m2", "m1")
    # M1's cable is out and the M5's device is the only one on the middle Mac: the link to M1 leaves it alone
    for _ in range(3):
        assert line.carry("m2", "m1") == line.carry("m1", "m2") == "tcp"
        assert line.carry("m5", "m2") == line.carry("m2", "m5") == "tb_xdma"
    assert line.opened["m2", "m1"] == [("/dev/tb_xdma1", IDS["m1"][0])]
    for link in (line.links["m5", "m2"], line.links["m2", "m5"]):  # the other pair's fault cost this pair nothing
        assert link.stats["tb_failures"] == link.stats["resyncs"] == link.stats["reopens"] == 0

    line.pull("m5", "m2")
    assert line.carry("m5", "m2") == line.carry("m2", "m5") == "tcp" and not m2.devs
    line.back("m2", "m1")
    assert m2.peers() == {"/dev/tb_xdma0": IDS["m1"][0]}  # M1's cable, under the number M5's device had
    for _ in range(3):  # the link to M5 looks for its device on every send and must not take this one
        assert line.carry("m5", "m2") == line.carry("m2", "m5") == "tcp"
    assert [line.carry(*way) for way in both_ways(("m2", "m1")) for _ in range(2)][1::2] == ["tb_xdma"] * 2
    assert line.opened["m2", "m5"] == [("/dev/tb_xdma0", IDS["m5"][0])]
    assert line.opened["m2", "m1"][-1] == ("/dev/tb_xdma0", IDS["m1"][0])

    line.back("m5", "m2")
    assert m2.peers() == {"/dev/tb_xdma0": IDS["m1"][0], "/dev/tb_xdma1": IDS["m5"][0]}  # the numbers have swapped
    assert [line.carry(*way) for way in both_ways(("m5", "m2")) for _ in range(2)][1::2] == ["tb_xdma"] * 2
    assert line.opened["m2", "m5"][-1] == ("/dev/tb_xdma1", IDS["m5"][0])
    for pair in PAIRS:
        for src, dst in both_ways(pair):
            assert line.carry(src, dst) == "tb_xdma"
    for a, b in PAIRS:  # one new device and one SYNC on each end for the one time each cable came back
        assert line.links[a, b].stats["reopens"] == line.links[b, a].stats["reopens"] == 1
        assert line.links[a, b].stats["resyncs"] + line.links[b, a].stats["resyncs"] == 1
    line.check()


@pytest.mark.parametrize("flapping", PAIRS)
def test_one_cable_flapping_costs_the_other_pair_nothing(line, flapping):
    steady = next(pair for pair in PAIRS if pair != flapping)
    for i in range(12):
        line.pull(*flapping)
        for src, dst in both_ways(flapping) + both_ways(steady):
            assert line.carry(src, dst) == ("tcp" if (src, dst) in both_ways(flapping) else "tb_xdma"), i
        line.back(*flapping)
        for src, dst in both_ways(steady):
            assert line.carry(src, dst) == "tb_xdma", i
        assert [line.carry(*way) for way in both_ways(flapping) for _ in range(2)][1::2] == ["tb_xdma"] * 2, i
    for src, dst in both_ways(steady):
        stats = line.links[src, dst].stats
        assert stats["tb_failures"] == stats["resyncs"] == stats["reopens"] == stats["tcp_messages"] == 0
        assert len(line.opened[src, dst]) == 1
    for src, dst in both_ways(flapping):
        assert line.links[src, dst].stats["reopens"] == 12 and len(line.opened[src, dst]) == 13
    line.check()


@pytest.mark.parametrize("seed", range(4))
def test_both_cables_pulled_and_put_back_at_random_never_cross_on_the_middle_mac(line, seed):
    """160 bodies at random over both pairs while both cables come and go at random. Every body arrives intact
    (``carry`` holds that), none rides a cable that is out, and no link opens a device that ends elsewhere."""
    rng, pulls = random.Random(seed), 0
    for i in range(160):
        if rng.random() < 0.15:
            pair = rng.choice(PAIRS)
            if pair in line.cables:
                line.pull(*pair)
                pulls += 1
            else:
                line.back(*pair)
        pair = rng.choice(PAIRS)
        src, dst = pair if rng.random() < 0.5 else pair[::-1]
        size = rng.choice(SIZES)
        path = line.carry(src, dst, size)
        if pair not in line.cables or size <= tbx.FRAME_SIZE:
            assert path == "tcp", "body %d" % i
        line.check()
    for pair in PAIRS:
        if pair not in line.cables:
            line.back(*pair)
    for pair in PAIRS:  # with both cables in for good, a body of each end crosses its own within two sends
        assert [line.carry(*way) for way in both_ways(pair) for _ in range(2)][1::2] == ["tb_xdma"] * 2
    assert pulls >= 6 and line.returns >= 6
    assert line.macs["m2"].held == set(line.macs["m2"].devs) and len(line.macs["m2"].devs) == 2
    line.check()
