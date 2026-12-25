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


def test_explicit_zero_src_gap_is_honored_not_eaten_by_or():
    # chunks stacked at one offset is a legal locality worst-case probe;
    # `args.src_gap or chunk * 2` silently turned it into the default stride
    assert brs.round_chunks(3, 4096, 0) == [(0, 4096), (0, 4096), (0, 4096)]


def test_default_gap_is_chunk_size_times_two():
    assert brs.round_chunks(2, 4096, None) == [(0, 4096), (8192, 4096)]


def test_argparse_refuses_nonpositive_counts():
    for opt in ("--chunks", "--chunk-size", "--rounds", "--batch"):
        with pytest.raises(SystemExit, match="at least 1"):
            brs.main(["send", opt, "0"])


def test_warmup_refuses_negative():
    with pytest.raises(SystemExit, match="not be negative"):
        brs.main(["send", "--warmup", "-1"])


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
