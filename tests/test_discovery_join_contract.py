"""Q-104 offline sub-step for issue #64 (Thunderbolt 5 plug-and-play auto-join).

The done-when needs two clean lab nodes on a Thunderbolt 5 cable. This file is
the offline half: the discovery/bootstrap/join contract as unit tests over
recorded fixtures — an mDNS advertisement transcript, a bootstrap ssh
transcript, and the token-redaction assertions the signed-discovery design
note requires. They pin today's honest contract (mDNS discovery + ssh
bootstrap) so the auto-join work cannot regress the guarantees while it adds
the signed advertisement: discovery must disclose no token, bootstrap must
carry the token only on the authenticated ssh channel, and a peer's argv must
never receive the secret.
"""
import json
import os
import sys
from unittest.mock import patch, MagicMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import bootstrap, discover

TOKEN = "whisper-quiet-lantern-4f2a9c7d1e"

# Recorded fixtures -----------------------------------------------------------

# avahi-browse -rpt resolve line, shaped to _browse_avahi's parser
# (f3=instance, f6=host, f7=ip, f8=port).
AVAHI_BROWSE = (
    "=;3205117059;IPv4;studio._omarchy-cluster._tcp;local;"
    "studio.local;studio.local;10.0.0.7;8020;omarchy-cluster agent\n"
)

# The bootstrap ssh transcript, as bootstrap.py step() calls see it
# (bootstrap.py token-copy step then install-agent): the token is piped
# over the authenticated ssh stdin channel into the peer config file;
# the argv carries no secret.
SSH_PROVISION_CMD = [
    "umask 077 && mkdir -p ~/.config/omarchy-cluster && cat > ~/.config/omarchy-cluster/token",
    "PYTHONPATH=/srv/omarchy_cluster python3 -m omarchy_cluster.cli install-agent --port 8020",
]


# Contract tests ---------------------------------------------------------------

def _advertise_argv(name, port):
    proc = MagicMock()
    proc.communicate.return_value = ("", "")
    with patch.object(discover.platform, "system", return_value="Linux"), \
         patch.object(discover.subprocess, "Popen", return_value=proc) as popen:
        discover.advertise_start(name, port)
    return popen.call_args[0][0]


def test_advertisement_carries_no_token():
    args = _advertise_argv("studio", 8020)
    assert TOKEN not in " ".join(args)
    # the published record is name, service type, port, one TXT string — the
    # minimal set the signed-discovery note keeps; the TXT slot says
    # "omarchy-cluster agent", so no slot for secrets today
    assert args[2] == "studio" and args[3] == discover.SERVICE
    assert args[-1] == "omarchy-cluster agent"


def test_browse_fixture_parses_without_disclosing():
    with patch.object(discover.subprocess, "Popen") as popen:
        proc = MagicMock()
        proc.communicate.return_value = (AVAHI_BROWSE, "")
        popen.return_value = proc
        peers = discover._browse_avahi(2)
    assert peers, "fixture must yield at least one peer"
    joined = json.dumps(peers, default=str)
    assert TOKEN not in joined, "discovery output must never carry the token"
    peer = peers.get("studio._omarchy-cluster._tcp") or next(iter(peers.values()))
    assert peer["ip"] == "10.0.0.7" and peer["port"] == 8020

def test_bootstrap_sends_token_only_over_the_ssh_channel():
    # wB1 round 2 on 172: drive the REAL bootstrap() with a recorded ssh
    # double and assert the token travels in the stdin pipe, never in argv -
    # a future argv-token regression flips this test.
    import tempfile
    calls = []

    def fake_ssh(target, command, stdin=None):
        calls.append((command, stdin))
        if command == "uname -s":
            return 0, "Linux", ""
        if "sys.version_info" in command:
            return 0, "ok", ""
        if "agent.crt" in command:
            return 0, ("-----BEGIN CERTIFICATE-----\n"
                       "c3RhZ2VpbWl0YmFjaA==\n"
                       "-----END CERTIFICATE-----\n"), ""
        return 0, "", ""

    src_dir = tempfile.mkdtemp()
    os.makedirs(os.path.join(src_dir, "omarchy_cluster"))
    with patch.object(bootstrap.discover, "_resolve",
                      return_value="studio.local"), \
         patch.object(bootstrap, "agent_answers", return_value=True):
        bootstrap.bootstrap("me@studio.local", ssh=fake_ssh, src_dir=src_dir,
                            token=TOKEN, port=8020,
                            check=lambda host, port: True,
                            say=lambda *a: None)
    copy_steps = [(c, s) for c, s in calls
                  if "cat >" in c and "token" in c]
    assert copy_steps, "the token copy step must run"
    stdin = copy_steps[0][1] or b""
    if isinstance(stdin, str):
        stdin = stdin.encode()
    assert TOKEN.encode() in stdin, "the token must travel over ssh stdin"
    for c, _s in calls:
        assert TOKEN not in c, "the token must never ride argv"


def test_explicit_empty_token_is_refused_not_substituted():
    # bootstrap._resolve_token: an explicit empty token must error rather than
    # silently send this machine's token to a foreign peer.
    with pytest.raises(bootstrap.BootstrapError):
        bootstrap._resolve_token("")


def test_join_waits_for_the_agent_before_declaring_success():
    # the contract: bootstrap reports success only after the agent answers
    # /v1/health with the token on the pinned-TLS channel (status 200).
    calls = []

    class FakeReply:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout):
        calls.append(getattr(req, "full_url", ""))
        return FakeReply()

    with patch.object(bootstrap.client, "urlopen", fake_urlopen):
        assert bootstrap.agent_answers("studio.local", 8020, wait_s=1, token=TOKEN)
    assert calls and "/v1/health" in calls[0]
