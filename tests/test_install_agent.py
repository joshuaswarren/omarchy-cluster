"""install-agent: running it through the installed wrapper can never upgrade the
package (the wrapper's PYTHONPATH makes the source dir resolve to the installed
copy). The command must say so and point at `bootstrap`, not quietly restart a
stale agent (2026-12-04: m5max served agent 0.3.4 plain-HTTP for weeks this way)."""
from __future__ import annotations

import argparse
import subprocess

from omarchy_cluster import cli


def _run_install(monkeypatch, tmp_path, agent_src):
    home = tmp_path / "home"
    pkg_dst = home / ".local/share/omarchy-cluster/src/omarchy_cluster"
    pkg_dst.mkdir(parents=True)
    (pkg_dst / "__init__.py").write_text("")
    calls = []
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(cli.platform, "system", lambda: "Linux")
    monkeypatch.setattr(cli.subprocess, "run",
                        lambda *a, **k: calls.append((a, k)) or subprocess.CompletedProcess(a, 0, "", ""))
    monkeypatch.setattr(cli, "_agent_src_dir", lambda: str(agent_src))
    cli.cmd_install_agent(argparse.Namespace(port=8025, token_file=None))
    return pkg_dst, calls


def test_install_agent_warns_when_run_from_the_installed_copy(monkeypatch, tmp_path, capsys):
    agent_src = tmp_path / "home/.local/share/omarchy-cluster/src"  # wrapper PYTHONPATH
    pkg_dst, _ = _run_install(monkeypatch, tmp_path, agent_src)
    out = capsys.readouterr().out
    assert "already is the installed copy" in out
    assert "bootstrap" in out
    assert not (pkg_dst / "cli.py").exists()  # nothing copied


def test_install_agent_copies_package_from_a_real_checkout(monkeypatch, tmp_path, capsys):
    agent_src = tmp_path / "checkout"
    (agent_src / "omarchy_cluster").mkdir(parents=True)
    (agent_src / "omarchy_cluster" / "cli.py").write_text("# fresh checkout\n")
    pkg_dst, _ = _run_install(monkeypatch, tmp_path, agent_src)
    assert (pkg_dst / "cli.py").read_text() == "# fresh checkout\n"
    assert "already is the installed copy" not in capsys.readouterr().out


def test_service_templates_raise_fd_limit():
    """macOS launchd defaults to ulimit -n 256; the agent spawns rank
    processes that hold shards, expert streams and ring sockets open."""
    assert "LimitNOFILE=8192" in cli._UNIT_LINUX
    assert "SoftResourceLimits" in cli._PLIST
    assert "<key>NumberOfFiles</key><integer>8192</integer>" in cli._PLIST
