"""tbxdma_bench: the figures it derives, whole runs against the pretend cable
(tbxdma_sim), what it does when a leg or the cable fails, and the command line
over loopback TCP. Nothing here times a real cable."""
import copy
import inspect
import json
import platform
import socket
import threading
import time

import pytest

from omarchy_cluster import tbxdma_bench as bench
from omarchy_cluster import tbxdma_sim
from omarchy_cluster import tbxdma_transport as tbx


class Served:
    """A client Link whose peer answers bench commands in a thread."""

    def __init__(self, dev_a=None, dev_b=None, **kw):
        sa, sb = socket.socketpair()
        kw.setdefault("io_timeout_s", 0.3)
        kw.setdefault("sync_timeout_s", 1.0)
        kw.setdefault("min_cable_bytes", 0)
        self.link = tbx.Link(sa, dev_a, initiator=True, **kw)
        self.peer = tbx.Link(sb, dev_b, initiator=False, **kw)
        self.err = None
        self.t = threading.Thread(target=self._serve, daemon=True)
        self.t.start()
        self.link.handshake()

    def _serve(self):
        try:
            self.peer.handshake()
            bench.serve_link(self.peer, io_timeout_s=0.3)
        except BaseException as e:  # noqa: BLE001 - handed to the test thread
            self.err = e

    def done(self):
        self.link.close()
        self.t.join(10)
        assert not self.t.is_alive(), "the serving thread hung"
        return self.err


def run(served, **kw):
    kw.setdefault("io_timeout_s", 0.3)
    kw.setdefault("simulated", True)
    return bench.run_bench(served.link, **kw)


def rows(report, leg):
    return {c["bytes"]: c for c in report["cells"] if c["leg"] == leg and not c["gap_us"]}


# ---- figures ----

def test_percentiles_are_nearest_rank_and_a_row_is_built_from_them():
    assert [bench.percentile([1, 2, 3, 4], q) for q in (1, 50, 90, 100)] == [1, 2, 4, 4]
    assert bench.percentile([5], 99) == 5
    with pytest.raises(ValueError):
        bench.percentile([], 50)
    row = bench.summarize([0.001, 0.003, 0.002], 1000)
    assert row == {"n": 3, "min_us": 1000.0, "p50_us": 2000.0, "p90_us": 3000.0, "p99_us": 3000.0,
                   "max_us": 3000.0, "mean_us": 2000.0, "gbit_s_each_way": 0.004}
    assert bench.summarize([0.0], 64)["gbit_s_each_way"] is None  # a clock too coarse to time it


def cells_for(tcp, cable, **extra):
    out = [{"leg": "link-tcp", "bytes": b, "gap_us": 0, "p50_us": v, "failed_in_round": None} for b, v in tcp.items()]
    out += [{"leg": "link-cable", "bytes": b, "gap_us": 0, "p50_us": v, "fell_back": 0, "failed_in_round": None}
            for b, v in cable.items()]
    for c in out:
        c.update(extra.get("%s:%d" % (c["leg"], c["bytes"]), {}))
    return out


def test_the_crossover_is_the_size_from_which_the_cable_won_at_every_larger_size():
    x = bench.crossover(cells_for({64: 10, 4096: 12, 65536: 100, 1 << 20: 1500},
                                  {64: 30, 4096: 28, 65536: 60, 1 << 20: 400}))
    assert (x["cable_faster_from_bytes"], x["suggested_min_cable_bytes"]) == (65536, 4096)
    assert x["compared_bytes"] == [64, 4096, 65536, 1 << 20]
    # a win at a small size does not count when a larger size lost
    x = bench.crossover(cells_for({64: 50, 4096: 10, 65536: 100}, {64: 40, 4096: 20, 65536: 60}))
    assert (x["cable_faster_from_bytes"], x["suggested_min_cable_bytes"]) == (65536, 4096)
    x = bench.crossover(cells_for({64: 50, 4096: 60}, {64: 40, 4096: 20}))
    assert (x["cable_faster_from_bytes"], x["suggested_min_cable_bytes"]) == (64, 0)
    x = bench.crossover(cells_for({64: 5, 4096: 6}, {64: 40, 4096: 6}))
    assert x["cable_faster_from_bytes"] is None and x["suggested_min_cable_bytes"] is None
    assert "keep bodies on TCP" in x["note"]


def test_the_crossover_ignores_cells_that_are_not_a_clean_cable_measurement():
    cells = cells_for({4096: 100, 65536: 100}, {4096: 10, 65536: 10},
                      **{"link-cable:65536": {"fell_back": 2}, "link-cable:4096": {"failed_in_round": 1}})
    x = bench.crossover(cells)
    assert x["compared_bytes"] == [] and "not both measured cleanly" in x["note"]
    gapped = cells_for({4096: 100}, {4096: 10})
    for c in gapped:
        c["gap_us"] = 2000
    assert bench.crossover(gapped)["compared_bytes"] == []


# ---- whole runs over the pretend cable ----

def test_a_run_fills_every_leg_and_never_puts_one_paths_time_under_anothers_name():
    da, db = tbxdma_sim.sim_cable()
    s = Served(da, db)
    report = run(s, sizes=(64, 5000, 70000), iters=9, rounds=3, warmup=1, label="unit")
    assert s.done() is None
    assert report["schema"] == bench.SCHEMA and report["simulated"] is True and report["label"] == "unit"
    assert "aborted" not in report and report["failures"] == []
    assert report["link"]["path"] == "tb_xdma" and report["link"]["chunk_bytes"] == tbx.CHUNK_BYTES
    for leg in ("tcp-raw", "link-tcp", "link-cable", "cable-exchange"):
        assert sorted(rows(report, leg)) == [64, 5000, 70000], leg
    # a bare SEND may not burst more than a chunk, so the 70000-byte pingpong is left out and says why
    assert sorted(rows(report, "cable-pingpong")) == [64, 5000]
    assert report["skipped"] == [{"leg": "cable-pingpong", "bytes": 70000, "gap_us": 0,
                                  "reason": "over the 65536 bytes a bare SEND may burst"}]
    assert all(c["n"] == 9 and c["failed_in_round"] is None for c in report["cells"])
    for c in rows(report, "link-cable").values():  # three turns of one warm-up and three timed round trips
        assert c["fell_back"] == 0 and c["paths"] == {"sent:tb_xdma": 12, "echoed:tb_xdma": 12}
    for c in rows(report, "link-tcp").values():
        assert c["paths"] == {"sent:tcp": 12, "echoed:tcp": 12}
    quiet = {"crc_errors": 0, "overrun_errors": 0}
    assert report["device_errors"] == {"client": quiet, "server": quiet}
    # both link legs were measured at every size, and a pretend cable still yields no advice
    assert report["crossover"] == {"compared_bytes": [64, 5000, 70000], "cable_faster_from_bytes": None,
                                   "suggested_min_cable_bytes": None,
                                   "note": "simulated cable: no crossover can be read from it"}
    assert report["env"]["server"]["system"] == platform.system() and "device" in report["env"]["client"]
    text = json.dumps(report)
    if len(platform.node()) > 3:
        assert platform.node() not in text  # a report names no host
    table = bench.format_table(report)
    assert table.startswith("SIMULATED CABLE") and "cable-exchange" in table
    assert "crossover: simulated cable: no crossover can be read from it" in table and "suggested" not in table
    assert "skipped cable-pingpong at 70000 bytes: over the 65536 bytes a bare SEND may burst" in table


def test_the_legs_take_turns_and_an_idle_gap_is_timed_for_small_messages_only():
    s = Served(*tbxdma_sim.sim_cable())
    report = run(s, sizes=(64, 1 << 17), legs=("link-tcp", "cable-exchange"), iters=6, rounds=2, warmup=0,
                 gaps_us=(0, 50000))
    assert s.done() is None and report["failures"] == []
    got = sorted((c["bytes"], c["gap_us"], c["leg"], c["n"]) for c in report["cells"])
    assert got == [(64, 0, "cable-exchange", 6), (64, 0, "link-tcp", 6), (64, 50000, "cable-exchange", 6),
                   (64, 50000, "link-tcp", 6), (1 << 17, 0, "cable-exchange", 6), (1 << 17, 0, "link-tcp", 6)]
    gapped = [c for c in report["cells"] if c["gap_us"]]
    assert all(c["p50_us"] < 50000 for c in gapped)  # the gap is before the clock starts, not inside it


def test_without_a_cable_the_tcp_legs_run_and_the_others_say_why():
    s = Served()
    report = run(s, sizes=(64, 3000), iters=6, rounds=2, warmup=1, simulated=False)
    assert s.done() is None
    assert {c["leg"] for c in report["cells"]} == {"tcp-raw", "link-tcp"} and report["failures"] == []
    assert {(x["leg"], x["reason"]) for x in report["skipped"]} == {
        (leg, "the cable is not in use: no local tb_xdma device")
        for leg in ("link-cable", "cable-pingpong", "cable-exchange")}
    assert report["device_errors"] == {"client": None, "server": None}
    assert report["link"]["path"] == "tcp" and "not both measured" in report["crossover"]["note"]
    table = bench.format_table(report)
    assert not table.startswith("SIMULATED") and "skipped link-cable at 64, 3000 bytes" in table


# ---- when something goes wrong ----

def test_a_device_leg_that_fails_is_reported_and_the_cable_is_resynced_for_the_rest():
    da, db = tbxdma_sim.sim_cable()
    s = Served(da, db)
    db.drop = 1  # the server's first echo on the bare device never arrives
    report = run(s, sizes=(4096,), legs=("cable-pingpong", "link-cable"), iters=6, rounds=2, warmup=0)
    assert s.done() is None and "aborted" not in report
    assert report["failures"] == [{"leg": "cable-pingpong", "bytes": 4096, "gap_us": 0, "round": 0,
                                   "error": "ETIMEDOUT at round trip 0; the peer: ETIMEDOUT at round trip 1"}]
    assert rows(report, "cable-pingpong") == {}  # nothing was timed, so there is no row to mistake for a result
    cable = rows(report, "link-cable")[4096]
    assert cable["n"] == 6 and cable["fell_back"] == 0 and cable["failed_in_round"] is None
    assert report["link"]["stats"]["resyncs"] == 1 and report["link"]["path_at_end"] == "tb_xdma"
    assert "FAILED cable-pingpong at 4096 bytes, round 1: ETIMEDOUT at round trip 0" in bench.format_table(report)
    assert da.overrun_errors == db.overrun_errors == 0


def test_a_wrong_answer_on_the_bare_device_is_a_failure_not_a_sample():
    da, db = tbxdma_sim.sim_cable()
    s = Served(da, db)
    da.corrupt = 1  # the client's first exchange payload is damaged on the way
    report = run(s, sizes=(4096,), legs=("cable-exchange",), iters=6, rounds=1, warmup=0)
    assert s.done() is None and report["cells"] == []
    # the server saw the damage and stopped; the client's next exchange then ran out its wait
    assert [f["error"] for f in report["failures"]] == [
        "ETIMEDOUT at round trip 1; the peer: round trip 0 arrived wrong"]


def test_a_link_cable_cell_that_fell_back_is_marked_and_left_out_of_the_crossover():
    da, db = tbxdma_sim.sim_cable()
    s = Served(da, db, cooloff_s=1000)
    da.corrupt = 1  # the first body on the cable is damaged: the Link delivers it on TCP and stays there
    report = run(s, sizes=(5000,), legs=("link-tcp", "link-cable"), iters=6, rounds=2, warmup=0)
    assert s.done() is None and "aborted" not in report
    cell = rows(report, "link-cable")[5000]
    assert cell["fell_back"] == 6 and cell["paths"] == {"sent:tcp": 3, "echoed:tcp": 3}
    # the second turn finds the cable out of use: the cell is closed with what it has, and says so
    assert cell["failed_in_round"] == 1 and cell["n"] == 3
    assert [(f["leg"], f["round"]) for f in report["failures"]] == [("link-cable", 1)]
    assert report["failures"][0]["error"].startswith("the cable is not in use: failed: ")
    assert report["crossover"]["compared_bytes"] == [] and rows(report, "link-tcp")[5000]["n"] == 6
    table = bench.format_table(report)
    assert "MIXED: 6 bodies fell back to TCP" in table and "INCOMPLETE: failed in round 2" in table


def test_a_peer_that_goes_away_ends_the_run_with_what_it_has():
    s = Served()
    bench._say(s.link, op="bye")
    s.t.join(10)
    s.peer.close()
    report = run(s, sizes=(64,), iters=6, rounds=1)
    assert report["aborted"].startswith("LinkError") and report["cells"] == []
    assert "ABORTED: LinkError" in bench.format_table(report)
    s.link.close()


def test_the_server_refuses_what_it_cannot_run():
    s = Served()
    for cmd, error in ((dict(op="tcp-raw", size=bench.MAX_BYTES + 1, n=1), "size or count out of range"),
                       (dict(op="echo", n=0), "size or count out of range"),
                       (dict(op="echo", n=True), "size or count out of range"),
                       (dict(op="tcp-raw", size=4.0, n=1), "size or count out of range"),
                       (dict(op="nonsense"), "unknown op 'nonsense'"),
                       (dict(op="cable-exchange", size=64, n=1, seed="00"),
                        "the cable is not in use here: no local tb_xdma device")):
        bench._say(s.link, **cmd)
        assert bench._hear(s.link, 5) == {"ok": False, "error": error}
    for raw in (b"[1, 2]", b'"bye"', b"not json", b"\xff\xfe"):  # none of these ends the server
        s.link.send(raw, cable=False)
        assert bench._hear(s.link, 5) == {"ok": False, "error": "a command is a JSON object"}
    bench._say(s.link, op="bye")
    assert s.done() is None


def test_a_seed_that_is_not_hex_is_refused_without_touching_the_cable():
    da, db = tbxdma_sim.sim_cable()
    s = Served(da, db)
    used = db.sent
    for seed in ("xyz", 5, None, ["00"]):
        bench._say(s.link, op="cable-exchange", size=64, n=1, seed=seed)
        assert bench._hear(s.link, 5) == {"ok": False, "error": "the seed is not hex"}
    assert db.sent == used and s.peer.tb_ok
    bench._say(s.link, op="bye")
    assert s.done() is None


def test_an_answer_that_is_not_a_json_object_is_a_link_error_not_a_traceback():
    s = Served()
    bench._say(s.link, op="bye")
    s.t.join(10)
    for raw in (b"[1, 2]", b"not json", b'"ok"'):  # what a peer on other code might send
        t = threading.Thread(target=s.peer.send, args=(raw,), kwargs={"cable": False}, daemon=True)
        t.start()
        with pytest.raises(tbx.LinkError, match="not a JSON object"):
            bench._hear(s.link, 5)
        t.join(5)
    s.peer.close()
    s.link.close()


def test_arguments_that_cannot_be_honoured_are_refused_before_anything_is_sent():
    s = Served()
    for kw, words in ((dict(legs=("link-tcp", "warp")), "unknown leg 'warp'"), (dict(sizes=()), "at least one"),
                      (dict(sizes=(0,)), "sizes of 1 to"), (dict(gaps_us=(200000,)), "a gap is 0 to 150000")):
        with pytest.raises(ValueError, match=words):
            run(s, **kw)
    assert s.link.tx_seq == 0
    bench._say(s.link, op="bye")
    assert s.done() is None


# ---- the verdict fixed before any hardware run ----

def clean_report():
    s = Served(*tbxdma_sim.sim_cable())
    report = run(s, sizes=(64, 4096, 65536), iters=6, rounds=2, warmup=0, simulated=False)
    assert s.done() is None
    return report


def met(verdict):
    return [c["met"] for c in verdict["criteria"]]


def test_the_preregistered_run_is_one_run_bench_call_and_a_clean_report_meets_all_seven_criteria():
    config = bench.PREREGISTERED["config"]
    assert set(config) <= set(inspect.signature(bench.run_bench).parameters)
    assert config["sizes"] == list(bench.DEFAULT_SIZES) and config["legs"] == list(bench.LEGS)
    assert (config["gaps_us"], config["iters"], config["rounds"]) == ([0, 2000], 200, 3)
    verdict = bench.judge(clean_report())
    assert verdict["passed"] and met(verdict) == [True] * 7
    assert verdict["criteria"][3] == {"criterion": "every leg has a row at every size up to 65536 bytes",
                                      "met": True, "seen": "3 sizes x 5 legs"}


def test_each_way_a_run_can_fall_short_fails_its_own_criterion():
    base = clean_report()

    def judged(**changes):
        report = copy.deepcopy(base)
        report.update(changes)
        verdict = bench.judge(report)
        assert not verdict["passed"]
        return verdict

    def cells(change):
        out = copy.deepcopy(base["cells"])
        for c in out:
            change(c)
        return out

    assert met(judged(simulated=True)) == [False] + [True] * 6  # the pretend cable can never pass
    assert met(judged(aborted="LinkError: the peer closed the link"))[1] is False
    v = judged(link=dict(base["link"], path_at_end="tcp", tb_reason_at_end="failed: send: ETIMEDOUT"))
    assert met(v)[2] is False and v["criteria"][2]["seen"].endswith("end: tcp (failed: send: ETIMEDOUT)")
    v = judged(cells=[c for c in base["cells"] if (c["leg"], c["bytes"]) != ("cable-exchange", 4096)])
    assert met(v)[3] is False and v["criteria"][3]["seen"] == "missing: cable-exchange at 4096"
    # a row that was cut short is not a row
    v = judged(cells=cells(lambda c: c.update(failed_in_round=1) if (c["leg"], c["bytes"]) == ("tcp-raw", 64) else 0))
    assert v["criteria"][3]["seen"] == "missing: tcp-raw at 64"
    v = judged(failures=[{"leg": "cable-pingpong", "bytes": 64, "gap_us": 0, "round": 0, "error": "EIO"}])
    assert met(v)[4] is False and v["criteria"][4]["seen"] == "cable-pingpong at 64: EIO"
    v = judged(cells=cells(lambda c: c.update(fell_back=3) if (c["leg"], c["bytes"]) == ("link-cable", 64) else 0))
    assert met(v)[5] is False and v["criteria"][5]["seen"] == "64 bytes: 3 bodies"
    quiet = {"crc_errors": 0, "overrun_errors": 0}
    assert met(judged(device_errors={"client": dict(quiet, overrun_errors=1), "server": quiet}))[6] is False
    assert met(judged(device_errors={"client": quiet, "server": None}))[6] is False  # unread is not zero
    assert met(judged(device_errors={"client": quiet, "server": {}}))[6] is False  # nor is a counter not reported
    # sizes above the floor are measured but not required; asking for nothing shows nothing
    bigger = copy.deepcopy(base)
    bigger["config"]["sizes"] = [64, 4096, 65536, 1 << 20]
    assert bench.judge(bigger)["passed"]
    assert met(judged(config=dict(base["config"], sizes=[])))[3] is False


# ---- command line ----

def test_selftest_runs_every_leg_and_says_no_cable_was_measured(capsys):
    assert bench.main(["selftest"]) == 0
    out, err = capsys.readouterr()
    assert out.startswith("SIMULATED CABLE") and all(leg in out for leg in bench.LEGS)
    assert "selftest: the harness works here (no cable was measured)" in err


def test_serve_and_run_over_loopback_tcp_write_a_report(tmp_path, monkeypatch, capsys):
    from omarchy_cluster import token
    monkeypatch.setattr(token, "read", lambda: "a cluster token")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        addr = "127.0.0.1:%d" % probe.getsockname()[1]
    served = []
    t = threading.Thread(target=lambda: served.append(bench.main(["serve", "--addr", addr, "--tcp", "--once"])),
                         daemon=True)
    t.start()
    out = tmp_path / "report.json"
    argv = ["run", "--addr", addr, "--tcp", "--sizes", "64,3000", "--iters", "6", "--rounds", "2",
            "--label", "loopback", "--out", str(out)]
    for attempt in range(50):
        try:
            code = bench.main(argv)
            break
        except SystemExit as e:  # the serving thread has not bound yet
            assert str(e).startswith("cannot connect to " + addr)
            time.sleep(0.1)
    t.join(10)
    assert code == 0 and served == [0]
    report = json.loads(out.read_text())
    assert report["simulated"] is False and report["label"] == "loopback" and report["failures"] == []
    assert {c["leg"] for c in report["cells"]} == {"tcp-raw", "link-tcp"}
    assert {x["reason"] for x in report["skipped"]} == {"the cable is not in use: no local tb_xdma device"}
    assert "link: tcp (no local tb_xdma device)" in capsys.readouterr().out


def test_a_zero_or_negative_size_is_refused_before_the_budget_math():
    # sizes ride the shared _numbers parser (int(x, 0)), so "--sizes 0" and
    # negative counts parse fine and used to crash later: budget_bytes // 0
    # at the iters plan, bytearray(negative) in the leg. The door now names
    # them before a link is opened or a budget is planned.
    da, db = tbxdma_sim.sim_cable()
    served = Served(da, db)
    with pytest.raises(ValueError, match="at least 1 byte"):
        bench.run_bench(served.link, sizes=(64, 0), iters=4, rounds=2, warmup=1)
    with pytest.raises(ValueError, match="at least 1 byte"):
        bench.run_bench(served.link, sizes=(64, -4096), iters=4, rounds=2, warmup=1)
    with pytest.raises(ValueError, match="must not be negative"):
        bench.run_bench(served.link, sizes=(64,), gaps_us=(0, -5), iters=4, rounds=2, warmup=1)
