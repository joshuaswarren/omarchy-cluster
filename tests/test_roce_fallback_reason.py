"""What the two ranks of a hop say when RoCEv2 does not come up: which end it was, and why.

With ``auto`` the hop then runs over TCP, slower and otherwise the same, so a line in each rank's log is all there is
to see. With ``roce`` the same words are in the error. Real: the negotiation. Pretend: the card (``faultnet.Port``)
and the network (loopback sockets).
"""
import itertools
import re

import pytest

import faultnet
from faultnet import Cable, Net
from omarchy_cluster import roce_transport as rt

LINE = re.compile(r"^this hop runs over TCP, not RoCEv2 \(local=(.*), peer=(.*)\)$", re.M)
ERROR = re.compile(r"^RoCEv2 setup failed \(local=(.*), peer=(.*)\)$")


def fail(text):
    def call(*_args, **_kw):
        raise rt.RoceUnavailable(text)
    return call


class Hop(Net):
    """Two ranks and one cable. ``faults`` is {end: what is wrong there}; end 0 is the upper rank."""

    def __init__(self, faults, transport="auto", monkeypatch=None):
        cable = Cable()
        super().__init__(2, cables={(0, 1): cable}, transport=transport)
        cable.refuse = {end for end, fault in faults.items() if fault == "the port is not active"}
        real = faultnet.Port.register
        broken = {end: fault for end, fault in faults.items() if end not in cable.refuse}

        def register(port, size):
            if port.side in broken:
                raise broken[port.side] if isinstance(broken[port.side], Exception) else rt.RoceUnavailable(
                    broken[port.side])
            return real(port, size)
        monkeypatch.setattr(faultnet.Port, "register", register)


CAUSES = ("shim register failed: -1", "the port is not active")  # seen by one end alone; seen when the two connect


def told(faults, end):
    """(local, peer) as this end must say it."""
    return faults.get(end, "ready"), faults.get(1 - end, "ready")


@pytest.mark.parametrize("cause", CAUSES)
@pytest.mark.parametrize("ends", [(0,), (1,), (0, 1)], ids=["upper", "lower", "both"])
def test_auto_runs_over_tcp_and_each_end_says_which_end_it_was_and_why(monkeypatch, capsys, cause, ends):
    faults = dict.fromkeys(ends, cause)
    net = Hop(faults, monkeypatch=monkeypatch)
    chain = net.chain([0, 1])
    assert chain.transports == ["tcp"]
    assert sorted(LINE.findall(capsys.readouterr().out)) == sorted(told(faults, end) for end in (0, 1))
    chain.close()
    assert net.leaks() == ([], [])


@pytest.mark.parametrize("cause", CAUSES)
@pytest.mark.parametrize("ends", [(0,), (1,), (0, 1)], ids=["upper", "lower", "both"])
def test_roce_ends_both_ranks_and_the_error_blames_the_right_end(monkeypatch, capsys, cause, ends):
    """The upper rank's error is the one ``Net`` raises. An end whose own card was fine used to give the other end's
    failure to connect as its own."""
    faults = dict.fromkeys(ends, cause)
    net = Hop(faults, "roce", monkeypatch)
    with pytest.raises(rt.RoceUnavailable) as error:
        net.chain([0, 1])
    assert ERROR.match(str(error.value)).groups() == told(faults, 0)
    assert capsys.readouterr().out == ""
    assert net.leaks() == ([], [])


@pytest.mark.parametrize("transport", ["auto", "roce", "tcp"])
def test_a_hop_that_got_what_was_asked_for_says_nothing(monkeypatch, capsys, transport):
    chain = Hop({}, transport, monkeypatch).chain([0, 1])
    assert chain.transports == ["tcp" if transport == "tcp" else "rocev2"]
    assert capsys.readouterr().out == ""
    chain.close()


def test_a_machine_without_the_library_says_so(capsys):
    net = Net(2)  # no cable: neither end has a shim
    net.chain([0, 1]).close()
    assert LINE.findall(capsys.readouterr().out) == [("no RoCE shim available",) * 2] * 2


def test_an_error_without_a_text_is_not_reported_as_ready(monkeypatch, capsys):
    Hop({1: OSError()}, monkeypatch=monkeypatch).chain([0, 1]).close()
    assert sorted(LINE.findall(capsys.readouterr().out)) == [("OSError()", "ready"), ("ready", "OSError()")]


@pytest.mark.parametrize("out", list(itertools.product((False, True), repeat=2)))
def test_in_a_pipeline_only_the_two_ranks_of_the_hop_that_lost_its_cable_say_so(capsys, out):
    cables = {(0, 1): Cable(), (1, 2): Cable()}
    for cable, pulled in zip(cables.values(), out):
        cable.up = not pulled
    chain = Net(3, cables=cables).chain([0, 1, 2])
    assert chain.transports == ["tcp" if pulled else "rocev2" for pulled in out]
    assert LINE.findall(capsys.readouterr().out) == [("the port is not active",) * 2] * (2 * sum(out))
    chain.close()
