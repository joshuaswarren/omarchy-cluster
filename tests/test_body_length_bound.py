import os
import sys
from unittest.mock import Mock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import gateway, hub, joint_engine, llamacpp_engine, rank, sushi_engine


def request(module, cls, path, length):
    handler = object.__new__(cls)
    handler.path = path
    handler.headers = {"Content-Length": length}
    handler.rfile = Mock()
    handler._json = Mock()
    if module is gateway:
        handler._authorized = lambda: True
    return handler


CASES = [
    (gateway, gateway.Gateway, "/models/pull"),
    (gateway, gateway.Gateway, "/v1/chat/completions"),
    (sushi_engine, sushi_engine.EngineHandler, "/generate"),
    (llamacpp_engine, llamacpp_engine.EngineHandler, "/generate"),
    (joint_engine, joint_engine.JointHandler, "/generate"),
    (rank, rank.EngineHandler, "/generate"),
]


@pytest.mark.parametrize("module,cls,path", CASES)
@pytest.mark.parametrize("length", ["-1", "-4294967296", "33554433", "99999999999"])
def test_declared_length_outside_the_bound_is_refused_before_reading(module, cls, path, length):
    handler = request(module, cls, path, length)
    handler.do_POST()
    assert handler._json.call_args.args[0] == 400
    handler.rfile.read.assert_not_called()


@pytest.mark.parametrize("path", ["/v1/roce-listen", "/v1/roce-recv"])
@pytest.mark.parametrize("length", ["-1", "-4294967296", "33554433", "99999999999"])
def test_agent_body_reads_keep_the_same_bound(path, length):
    from omarchy_cluster import agent
    handler = object.__new__(agent.Handler)
    handler.path = path
    handler.headers = {"Content-Length": length, "X-Cluster-Token": "t"}
    handler.rfile = Mock()
    handler._json = Mock()
    handler._authed = lambda: True
    handler.do_POST()
    assert handler._json.call_args.args[0] == 400
    handler.rfile.read.assert_not_called()


def test_hub_heartbeat_keeps_its_own_tighter_bound():
    handler = hub.Handler.__new__(hub.Handler)
    handler.path = "/v1/heartbeat"
    handler.headers = {"Content-Length": "65537"}
    handler.rfile = Mock()
    handler._json = Mock()
    handler.do_POST()
    assert handler._json.call_args.args[0] == 400
    handler.rfile.read.assert_not_called()
