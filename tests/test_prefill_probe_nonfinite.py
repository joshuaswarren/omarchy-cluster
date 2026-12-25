"""The probe's intake refuses an engine timing that is not a finite positive
number: `nan <= 0` is False, so a NaN prefill_ms once passed `_ask`'s guard
and reached the receipt as a bare NaN literal (json.dumps writes NaN and
json.loads reads it straight back), and a bool is an int, so a `true`
prefill_ms became 0.001 s. Proven against a real loopback gateway fronting a
stub engine — no model, no GPU, no network."""

import json

import pytest

from omarchy_cluster import prefill_probe
from test_prefill_probe import Ring, serve_ring


@pytest.fixture
def loopback():
    closers = []

    def start(ring):
        url, close = serve_ring(ring)
        closers.append(close)
        return url

    yield start
    for close in closers:
        close()


def test_a_nan_prefill_ms_is_refused(loopback):
    ring = Ring(None)
    ring.mode = "nan-prefill"
    url = loopback(ring)
    with pytest.raises(prefill_probe.ProbeError, match="no prefill wall"):
        prefill_probe.measure(url, 1021, runs=1, warmup=0)


def test_a_bool_prefill_ms_is_refused(loopback):
    ring = Ring(None)
    ring.mode = "bool-prefill"
    url = loopback(ring)
    with pytest.raises(prefill_probe.ProbeError, match="no prefill wall"):
        prefill_probe.measure(url, 1021, runs=1, warmup=0)


def test_a_real_wall_still_measures(loopback):
    url = loopback(Ring(None))
    receipt = prefill_probe.measure(url, 1021, runs=2, warmup=0)
    assert receipt["prompt_tokens"] == 1024
    assert receipt["prefill_s"] > 0


def test_the_nan_literal_never_reaches_a_measure_output(loopback):
    ring = Ring(None)
    ring.mode = "nan-prefill"
    url = loopback(ring)
    with pytest.raises(prefill_probe.ProbeError, match="no prefill wall"):
        prefill_probe.measure(url, 1021, runs=1, warmup=0)


def test_the_stub_writes_the_bare_literal_the_guard_now_blocks():
    # the poisoning vector itself: json.dumps writes NaN and json.loads
    # reads it straight back — this is what _ask now refuses at the intake
    assert "NaN" in json.dumps({"prefill_ms": float("nan")})
    assert json.loads('{"prefill_ms": NaN}')["prefill_ms"] != json.loads('{"prefill_ms": NaN}')["prefill_ms"]
