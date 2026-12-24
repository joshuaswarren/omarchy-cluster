"""The commands that `melon_pair check` sends to the two ends, run for real: by a shell, with this Python and this checkout. No
machine and no cable is involved.

test_melon_pair.py answers each command from a table, so a command that no machine could run would pass there. Here the "ssh" is
/bin/sh on this machine. Real: the quoting, the environment, `python -m omarchy_cluster.melon_pair here`, its parser and its exit
code. Pretend: `ip` and `systemextensionsctl`, which are scripts that note their arguments and print an answer, and the RDMA card,
which a sitecustomize.py in the "checkout" puts in place of the shim library.
"""

import copy
import json
import os
import pathlib
import shlex
import subprocess
import sys

import pytest

from omarchy_cluster import cli, melon_pair
from test_melon_pair import EXTENSIONS, PAIR, address, neighbour

ROOT = pathlib.Path(__file__).resolve().parents[1]
ADDRESS = address()
# In each end's Python before melon_pair is there. On the Mac the driver's library learns its address from the environment.
CARD = '''
import json, os, pathlib, signal, time
from omarchy_cluster import roce_transport
here = pathlib.Path(__file__).parent
card = json.loads((here / "card.json").read_text())

class Card(roce_transport.FakeShim):
    def register(self, size):
        if card.get("raises"):
            raise {"OSError": OSError, "ValueError": ValueError}[card["raises"]]("the card says no")
        if card.get("hangs"):
            time.sleep(60)
        return super().register(size)

class Channel(roce_transport.RoceTensorChannel):
    def __init__(self, *args, **options):
        note(channel={name: options[name] for name in ("max_bytes", "path_mtu", "local_ip")})
        super().__init__(*args, **options)

def note(**what):
    with open(here / "notes.jsonl", "a") as f:
        f.write(json.dumps(what) + "\\n")

def load_shim():
    note(environ={name: value for name, value in os.environ.items() if name.startswith(("MELONDMA_", "OMARCHY_", "DYLD_"))})
    shim = Card(local_ip=os.environ.get("MELONDMA_LOCAL_IP", "169.254.0.2"))
    shim.open()
    return shim

alarm = signal.alarm
def limit(seconds):  # only a card that hangs gets one second: on a busy machine a healthy one can need more
    note(alarm=seconds)
    return alarm(1 if seconds and card.get("hangs") else seconds)

roce_transport.load_shim, roce_transport.RoceTensorChannel, signal.alarm = load_shim, Channel, limit
'''


class Ends:
    """The two ends as directories. An instance is the `ssh` of melon_pair.check."""

    def __init__(self, tmp_path, **card):
        self.root, self.raw = tmp_path, copy.deepcopy(PAIR)
        for side in ("mac", "linux"):
            src = tmp_path / side / "a checkout"  # with a space: a path that is not quoted falls apart
            src.mkdir(parents=True)
            (src / "omarchy_cluster").symlink_to(ROOT / "omarchy_cluster")
            (src / "sitecustomize.py").write_text(CARD)
            (src / "card.json").write_text(json.dumps(card.get(side, {})))
            self.raw[side].update(src=str(src), python=sys.executable, shim=str(tmp_path / side / "the shim.so"))
        self.raw["mac"]["melondma_lib"] = str(tmp_path / "mac" / "driver build")
        self.answer("mac", "systemextensionsctl", EXTENSIONS)
        self.answer("linux", "ip", {"addr": ADDRESS, "neigh": neighbour()})

    def answer(self, side, tool, text):
        """A script of this name at this end. It prints `text`, or the text for its second argument, and notes how it was called."""
        folder = self.root / side / "bin"
        folder.mkdir(exist_ok=True)
        texts = text if isinstance(text, dict) else {None: text}
        for key, value in texts.items():
            (folder / ("%s.%s.txt" % (tool, key))).write_text(value)
        name = "None" if None in texts else "$2"
        (folder / tool).write_text('#!/bin/sh\necho "$0" "$@" >> "%s/calls.txt"\ncat "%s/%s.%s.txt"\n' % (folder, folder, tool, name))
        (folder / tool).chmod(0o755)

    def __call__(self, target, command, stdin=None):
        side = {"me@studio": "mac", "me@spark": "linux"}[target]
        path = "%s:%s" % (self.root / side / "bin", os.environ.get("PATH", "/usr/bin:/bin"))
        done = subprocess.run(["/bin/sh", "-c", command], cwd=str(self.root), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120,
                              env={"PATH": path, "HOME": str(self.root), "PYTHONDONTWRITEBYTECODE": "1"})
        return done.returncode if done.returncode >= 0 else 128 - done.returncode, done.stdout, done.stderr

    def pair(self, **changes):
        return melon_pair.validate(dict(self.raw, **changes))

    def calls(self, side):
        text = (self.root / side / "bin" / "calls.txt").read_text()
        return [line.split("/bin/", 1)[1] for line in text.splitlines()]

    def notes(self, side):
        """{what: [each time it was noted]}"""
        out = {}
        for line in (self.root / side / "a checkout" / "notes.jsonl").read_text().splitlines():
            for what, value in json.loads(line).items():
                out.setdefault(what, []).append(value)
        return out


def failed(rows):
    return {"%s %s" % (row["side"], row["name"]): row["detail"] for row in rows if row["status"] == melon_pair.FAIL}


def test_each_end_can_run_what_the_check_sends(tmp_path):
    ends = Ends(tmp_path)
    rows = melon_pair.check(ends.pair(path_mtu=4096), ends)
    assert failed(rows) == {}
    assert [(row["side"], row["name"]) for row in rows] == [
        ("mac", "driver"), ("linux", "address"), ("linux", "neighbour"), ("mac", "register"), ("linux", "register")]
    assert ends.calls("mac") == ["systemextensionsctl list"]
    assert ends.calls("linux") == ["ip -j addr show dev enp1s0f0np0", "ip -j neigh show 169.254.0.1 dev enp1s0f0np0"]
    # each card was opened with its own end of the pair file, and asked for what a rank asks for
    mac, linux = ends.notes("mac"), ends.notes("linux")
    assert mac["environ"] == [{
        "MELONDMA_LOCAL_IP": "169.254.0.1", "MELONDMA_LOCAL_MAC": "02:00:00:00:00:0a", "MELONDMA_REMOTE_MAC": "02:00:00:00:00:0b",
        "DYLD_LIBRARY_PATH": str(tmp_path / "mac" / "driver build"), "OMARCHY_ROCE_SHIM": str(tmp_path / "mac" / "the shim.so")}]
    assert linux["environ"] == [{"OMARCHY_ROCE_SHIM": str(tmp_path / "linux" / "the shim.so")}]
    assert mac["channel"] == [{"max_bytes": 16 << 20, "path_mtu": 4096, "local_ip": "169.254.0.1"}]
    assert linux["channel"] == [{"max_bytes": 16 << 20, "path_mtu": 4096, "local_ip": "169.254.0.2"}]
    assert mac["alarm"] == linux["alarm"] == [melon_pair.REGISTER_TIMEOUT_S, 0]  # a limit, taken off at the end


@pytest.mark.parametrize("side", ["mac", "linux"])
@pytest.mark.parametrize("card, says", [
    ({"raises": "OSError"}, "gave no registered buffer: the card says no"),
    ({"raises": "ValueError"}, "gave no registered buffer: the card says no"),
    ({"hangs": True}, "with output that cannot be read")])
def test_a_card_that_will_not_is_named_with_its_end(tmp_path, side, card, says):
    """One that never answers too: `here` gives up by itself, so the check ends."""
    ends = Ends(tmp_path, **{side: card})
    found = failed(melon_pair.check(ends.pair(), ends))
    assert list(found) == ["%s register" % side] and says in found["%s register" % side]


def test_the_ranks_get_the_library_that_the_check_opened(tmp_path, monkeypatch):
    ends, got = Ends(tmp_path), []
    pair = ends.pair()
    monkeypatch.setattr(cli, "cmd_serve", got.append)
    argv = melon_pair.serve_argv(pair, "m", "1,1")
    cli.main(argv[argv.index("serve"):])
    melon_pair.check(pair, ends)
    for rank, side in enumerate(("mac", "linux")):
        env = cli._rank_env(got[0], rank)
        assert env["OMARCHY_ROCE_SHIM"] == str(tmp_path / side / "the shim.so")
        (checked,) = ends.notes(side)["environ"]
        assert {name: env.get(name) for name in checked} == checked


# -- answers that are JSON and not the answer -------------------------------------------------------------------------------

@pytest.mark.parametrize("answer", ["null", "[1]", "3", '"up"', "{}", "", "Cannot open netlink socket"])
def test_an_answer_of_another_shape_is_a_fault_and_no_traceback(answer):
    def ssh(target, command):
        return 0, EXTENSIONS if command.startswith("systemextensionsctl") else answer, ""
    assert set(failed(melon_pair.check(melon_pair.validate(PAIR), ssh))) == {
        "linux address", "linux neighbour", "mac register", "linux register"}


def test_what_a_login_prints_before_the_answer_does_not_count(tmp_path):
    ends = Ends(tmp_path)

    def ssh(target, command):
        code, out, err = ends(target, command)
        return code, "Welcome to spark\n" + out if "melon_pair here" in command else out, err
    assert failed(melon_pair.check(ends.pair(), ssh)) == {}


# -- the pair file and the command line -------------------------------------------------------------------------------------

@pytest.mark.parametrize("change, message", [
    ({"mac": None}, "mac: missing"), ({"linux": "spark"}, "linux: missing"), ({"linux": ["spark"]}, "linux: missing")])
def test_an_end_that_is_no_object_is_missing(change, message):
    with pytest.raises(ValueError) as e:
        melon_pair.validate(dict(PAIR, **change))
    assert str(e.value) == message


@pytest.mark.parametrize("side, field", [("mac", "src"), ("linux", "src"), ("mac", "melondma_lib"), ("mac", "shim"), ("linux", "shim")])
def test_every_path_must_be_a_full_one(side, field):
    raw = copy.deepcopy(PAIR)
    raw[side][field] = "~/x"
    with pytest.raises(ValueError) as e:
        melon_pair.validate(raw)
    assert str(e.value) == "%s.%s: '~/x' must be a full path" % (side, field)


@pytest.mark.parametrize("field", ["lan_ip", "roce_mac"])
def test_the_two_ends_cannot_share_an_address(field):
    raw = copy.deepcopy(PAIR)
    raw["linux"][field] = raw["mac"][field].lower()
    with pytest.raises(ValueError) as e:
        melon_pair.validate(raw)
    assert str(e.value) == "%s is %r on both ends" % (field, raw["linux"][field])


@pytest.mark.parametrize("side", ["mac", "linux"])
@pytest.mark.parametrize("cable_end", ["mac", "linux"])
def test_no_lan_address_is_an_end_of_the_cable(side, cable_end):
    raw = copy.deepcopy(PAIR)
    raw[side]["lan_ip"] = raw[cable_end]["roce_ip"]
    with pytest.raises(ValueError) as e:
        melon_pair.validate(raw)
    assert str(e.value).startswith("%s.lan_ip: %r is on the RoCE cable" % (side, raw[cable_end]["roce_ip"]))


@pytest.fixture
def pair_file(tmp_path):
    path = tmp_path / "pair.json"
    path.write_text(json.dumps(PAIR))
    return str(path)


def refused(argv, capsys):
    with pytest.raises(SystemExit) as e:
        melon_pair.main(argv, ssh=None, call=None)  # neither may be reached
    assert e.value.code == 2
    return capsys.readouterr().err


@pytest.mark.parametrize("command", ["plan", "serve"])
@pytest.mark.parametrize("split", ["3", "3,1,1", "3,0", "0,2", "3,-1", "3,no", "3,"])
def test_invalid_pair_split_is_refused_before_probing_or_launching(command, split, pair_file, capsys):
    assert "two positive layer counts" in refused(
        [command, pair_file, "--model", "m", "--split", split], capsys)


def test_what_the_command_line_refuses(pair_file, tmp_path, capsys):
    assert "check takes no arguments after --" in refused(["check", pair_file, "--", "--port", "9000"], capsys)
    assert "No such file" in refused(["check", str(tmp_path / "none.json")], capsys)
    for command in ("plan", "serve"):
        assert "--split" in refused([command, pair_file, "--model", "m"], capsys)
        assert "--model" in refused([command, pair_file, "--split", "1,1"], capsys)
        assert "--transport" in refused([command, pair_file, "--model", "m", "--split", "1,1", "--transport", "tcp"], capsys)
    refused([], capsys)
    (tmp_path / "list.json").write_text("[]")
    assert "the pair file wants" in refused(["check", str(tmp_path / "list.json")], capsys)


@pytest.mark.parametrize("words, transport", [([], "roce"), (["--transport", "auto"], "auto"), (["--transport", "roce"], "roce")])
def test_serve_starts_the_transport_that_was_asked_for(tmp_path, words, transport):
    ends, started = Ends(tmp_path), []
    path = tmp_path / "pair.json"
    path.write_text(json.dumps(ends.raw))
    argv = ["serve", str(path), "--model", "m", "--split", "3,1", *words, "--", "--port", "9000"]
    assert melon_pair.main(argv, ssh=ends, call=lambda command: started.append(command) or 7) == 7
    (command,) = started
    assert "OMARCHY_RANK_TRANSPORT=%s" % transport in command and command[-2:] == ["--port", "9000"]


def test_plan_prints_the_command_that_serve_would_start(tmp_path, capsys):
    ends, started = Ends(tmp_path), []
    path = tmp_path / "pair.json"
    path.write_text(json.dumps(ends.raw))
    words = [str(path), "--model", "org/a model", "--split", "3,1", "--transport", "auto", "--", "--port", "9000"]
    assert melon_pair.main(["plan", *words], ssh=None, call=None) == 0
    printed = capsys.readouterr().out.splitlines()[-1]
    assert melon_pair.main(["serve", *words], ssh=ends, call=lambda command: started.append(command) or 0) == 0
    assert [shlex.split(printed)] == started


def test_here_prints_its_result_and_exit_codes_by_ok(monkeypatch, capsys):
    monkeypatch.setattr(melon_pair, "here",
                        lambda local_ip, path_mtu: {"ok": True, "mtu": path_mtu})
    assert melon_pair.main(["here", "--local-ip", "169.254.0.1", "--path-mtu", "2048"]) == 0
    assert json.loads(capsys.readouterr().out) == {"ok": True, "mtu": 2048}
    monkeypatch.setattr(melon_pair, "here", lambda local_ip, path_mtu: {"ok": False})
    assert melon_pair.main(["here", "--local-ip", "169.254.0.1"]) == 1
    assert json.loads(capsys.readouterr().out) == {"ok": False}


def test_check_takes_no_arguments_after_the_separator():
    with pytest.raises(SystemExit):
        melon_pair.main(["check", "pair.json", "--", "stray"])


def test_plan_appends_separator_arguments_to_the_serve_command(tmp_path, capsys):
    pair_file = tmp_path / "pair.json"
    pair_file.write_text(json.dumps(PAIR))
    assert melon_pair.main(["plan", str(pair_file), "--model", "m", "--split", "1,1", "--", "stray"]) == 0
    out = capsys.readouterr().out
    assert out.rstrip().endswith("stray"), out
