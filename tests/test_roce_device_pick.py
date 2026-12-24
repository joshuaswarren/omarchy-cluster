"""Which RDMA device load_shim() opens when the caller names none.

A dual-port card is two RDMA devices in an order the OS picks. On the Mac
Studio's ConnectX-5 Ex the port without a cable came first on one boot and
second on another; opened as "device 0" it accepted open() and then failed
every register(). These tests pin the choice to the port that is ACTIVE."""
import pytest

from omarchy_cluster import roce_transport

ACTIVE, DOWN = 4, 1


class _Fn:
    """A ctypes-function stand-in: callable, and restype/argtypes can be set."""

    def __init__(self, impl):
        self._impl = impl
        self.calls = []

    def __call__(self, *args):
        self.calls.append(args)
        return self._impl(*args)


class _Lib:
    """A shim library with `states[i]` as the port state of device i."""

    def __init__(self, states, with_port_state=True):
        self.states = list(states)
        self.roce_shim_open = _Fn(
            lambda index: index if 0 <= index < len(self.states) else -1)
        if with_port_state:
            self.roce_shim_port_state = _Fn(
                lambda index, port:
                self.states[index] if 0 <= index < len(self.states) else -1)


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv("OMARCHY_ROCE_DEVICE", raising=False)


def test_first_active_port_wins_over_device_zero():
    lib = _Lib([DOWN, ACTIVE])
    assert roce_transport.pick_device_index(lib) == 1


def test_device_zero_when_it_is_the_active_one():
    lib = _Lib([ACTIVE, DOWN, ACTIVE])
    assert roce_transport.pick_device_index(lib) == 0
    # the scan stops at the first ACTIVE port; later devices are not opened
    assert lib.roce_shim_port_state.calls == [(0, 1)]


def test_no_active_port_keeps_device_zero():
    lib = _Lib([DOWN, DOWN])
    assert roce_transport.pick_device_index(lib) == 0


def test_a_port_query_error_is_skipped_not_taken_as_the_end():
    lib = _Lib([-2, ACTIVE])
    assert roce_transport.pick_device_index(lib) == 1


def test_no_devices_at_all_keeps_device_zero():
    lib = _Lib([])
    assert roce_transport.pick_device_index(lib) == 0


def test_shim_built_before_port_state_keeps_device_zero():
    lib = _Lib([DOWN, ACTIVE], with_port_state=False)
    assert roce_transport.pick_device_index(lib) == 0


def test_env_names_the_device_and_no_port_is_queried(monkeypatch):
    lib = _Lib([ACTIVE, DOWN])
    monkeypatch.setenv("OMARCHY_ROCE_DEVICE", "1")
    assert roce_transport.pick_device_index(lib) == 1
    assert lib.roce_shim_port_state.calls == []


@pytest.mark.parametrize("bad", ["", "  ", "eth0", "-1"])
def test_unusable_env_falls_back_to_the_port_scan(monkeypatch, bad):
    lib = _Lib([DOWN, ACTIVE])
    monkeypatch.setenv("OMARCHY_ROCE_DEVICE", bad)
    assert roce_transport.pick_device_index(lib) == 1


def test_load_shim_opens_the_active_device(monkeypatch):
    lib = _Lib([DOWN, ACTIVE])
    monkeypatch.setattr(roce_transport, "load_shim_lib", lambda: lib)
    shim = roce_transport.load_shim()
    assert shim is not None
    assert lib.roce_shim_open.calls == [(1,)]


def test_load_shim_explicit_index_is_not_second_guessed(monkeypatch):
    lib = _Lib([DOWN, ACTIVE])
    monkeypatch.setattr(roce_transport, "load_shim_lib", lambda: lib)
    shim = roce_transport.load_shim(device_index=0)
    assert shim is not None
    assert lib.roce_shim_open.calls == [(0,)]
    assert lib.roce_shim_port_state.calls == []
