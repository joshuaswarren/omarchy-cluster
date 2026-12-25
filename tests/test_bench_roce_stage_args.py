"""bench_roce_stage boundary refusals and the report math, on the tool
module imported by path (the tool drives real RoCE shims in its legs; the
refusals and the report are pure, so they are testable without hardware)."""
import importlib.util
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

_tool = os.path.join(os.path.dirname(__file__), "..", "tools", "bench_roce_stage.py")
_spec = importlib.util.spec_from_file_location("bench_roce_stage", _tool)
brs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(brs)


def test_a_src_gap_below_the_chunk_size_is_refused(capsys):
    # w71: chunks stacked at one offset is not a probe - every chunk shares
    # one source offset, the last fill wins, and the peer verify fails while
    # the sender waits. 0, 100 and -5 all overlap a 4096-byte chunk.
    for bad in ("0", "100", "-5"):
        with pytest.raises(SystemExit) as e:
            brs.main(["send", "--src-gap", bad])
        assert e.value.code == 2
        assert "--src-gap" in capsys.readouterr().err


def test_default_gap_is_chunk_size_times_two():
    assert brs.round_chunks(2, 4096, None) == [(0, 4096), (8192, 4096)]


def test_argparse_refuses_nonpositive_counts(capsys):
    # ap.error exits 2 and writes the words to stderr, not the exception text
    for opt in ("--chunks", "--chunk-size", "--rounds", "--batch"):
        with pytest.raises(SystemExit) as e:
            brs.main(["send", opt, "0"])
        assert e.value.code == 2
        assert "at least 1" in capsys.readouterr().err


def test_warmup_refuses_negative(capsys):
    with pytest.raises(SystemExit) as e:
        brs.main(["send", "--warmup", "-1"])
    assert e.value.code == 2
    assert "not be negative" in capsys.readouterr().err


def test_report_refuses_a_leg_that_measured_no_time():
    # a shim that does not advance the clock: zero elapsed medians used to
    # divide straight into GB/s (ZeroDivisionError, or an infinite rate)
    with pytest.raises(SystemExit, match="no elapsed time"):
        brs.report([0.0, 0.0, 0.0], [0.001, 0.001], 256, 65536, 16, 16)


def test_report_refuses_a_leg_with_no_rounds_left():
    # --warmup larger than the rounds recorded: median([]) was a raw
    # StatisticsError
    with pytest.raises(SystemExit, match="no rounds"):
        brs.report([], [0.001], 256, 65536, 16, 16)


def test_report_lines_match_the_old_format():
    lines = brs.report([0.001, 0.002], [0.0005, 0.0005], 256, 65536, 16, 16)
    assert lines[0].startswith("scatter-gather: median 1.500 ms")
    assert lines[1].startswith("staged(B=16):     median 0.500 ms")
    assert "3.00x" in lines[2]
