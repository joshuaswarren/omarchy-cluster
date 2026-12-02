"""Amazon Ergo chat end to end on CPU: a tiny random Ergo checkpoint in the release layout (MXFP4 experts, one shard per
layer) and a word-level tokenizer with Ergo's chat format and stop tokens, served by the rank engine behind the gateway.

Needs MLX and an omarchy-mlx checkout that carries serve/mlx_omarchy_ergo: OMARCHY_MLX_SERVE=<checkout>/serve.
"""
import json
import os
import sys
import urllib.request
from pathlib import Path

import pytest

SERVE = os.environ.get("OMARCHY_MLX_SERVE")
FIXTURES = Path(SERVE).parent / "tests" / "fixtures" / "ergo" if SERVE else None
if not (FIXTURES and (FIXTURES / "weights.py").is_file() and (Path(SERVE) / "mlx_omarchy_ergo").is_dir()):
    pytest.skip("needs OMARCHY_MLX_SERVE=<omarchy-mlx checkout>/serve with mlx_omarchy_ergo", allow_module_level=True)
pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
sys.path.insert(0, str(FIXTURES))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import weights  # noqa: E402

from omarchy_cluster import client, rank  # noqa: E402
from omarchy_cluster.gateway import Gateway  # noqa: E402

TURN = [{"role": "user", "content": "t15 t19"}]


@pytest.fixture(scope="module")
def cluster(tmp_path_factory, http_server_module):
    path = tmp_path_factory.mktemp("ergo")
    weights.write_tokenizer(weights.write_checkpoint(path, weights.make_weights()[1], "mxfp4"))
    engine = rank.Engine(str(path), 1)
    engine.wait_ready()
    served = http_server_module(type("ErgoEngine", (rank.EngineHandler,), {"engine": engine}))
    gateway = http_server_module(type("ErgoGateway", (Gateway,),
                                      {"engine": "http://127.0.0.1:%d" % served.server_port}))
    return engine, "http://127.0.0.1:%d" % gateway.server_port


@pytest.fixture(scope="module")
def http_server_module():
    import threading
    from http.server import ThreadingHTTPServer
    started = []

    def start(handler):
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        started.append(server)
        return server

    yield start
    for server in started:
        server.shutdown()
        server.server_close()


def complete(url, **body):
    request = urllib.request.Request(url + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"messages": TURN, "max_tokens": 8, **body}).encode())
    with urllib.request.urlopen(request, timeout=120) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def test_a_chat_turn_streams_through_the_gateway_in_ergo_chat_format(cluster):
    engine, url = cluster
    info = {}
    pieces = list(client.chat_stream(url, TURN, max_tokens=6, on_finish=info.update))
    assert "".join(pieces)
    prompt = engine._pending["prompt"]  # the token ids rank 0 ran and published to the other ranks
    assert engine.tok.convert_ids_to_tokens(prompt) == ["User", "<ctrl0>", "t15", "t19", "<ctrl100>",
                                                        "Assistant", "<ctrl0>", "<ctrl1>"]  # reasoning left open
    assert info["usage"]["prompt_tokens"] == len(prompt)
    assert 1 <= info["usage"]["completion_tokens"] <= 6


def test_a_request_without_temperature_samples_as_the_model_card_says(cluster, monkeypatch):
    _, url = cluster
    card = complete(url, temperature=1.0, top_p=0.99, seed=7)
    assert complete(url, seed=7) == card
    assert complete(url, temperature=0) != card
    assert complete(url, top_p=0.5, seed=7) == complete(url, temperature=1.0, top_p=0.5, seed=7)
    monkeypatch.setattr(rank.secrets, "randbits", lambda bits: 7)  # the seed rank 0 draws when the request names none
    assert complete(url) == card


def test_a_node_that_cannot_hold_ergo_streams_its_experts_and_answers_the_same(cluster, monkeypatch):
    engine, _ = cluster
    from omarchy_cluster import facts
    monkeypatch.setattr(facts, "memory_free_bytes", lambda: 3_400_000)  # holds the dense parts, not every expert
    streamed = rank.Engine(engine.model_ref, 1)
    streamed.wait_ready()
    kinds = {type(layer.mlp.switch_mlp.fc1).__name__ for layer in streamed.model.model.layers[1:]}
    assert kinds == {"StreamedSwitchLinear"}
    assert streamed.generate(TURN, max_tokens=8)["text"] == engine.generate(TURN, max_tokens=8)["text"]


def test_a_node_too_small_even_to_stream_fails_its_boot_instead_of_hanging(cluster, monkeypatch):
    engine, _ = cluster
    from omarchy_cluster import facts
    monkeypatch.setattr(facts, "memory_free_bytes", lambda: 50_000)
    with pytest.raises(RuntimeError, match="do not fit this rank's free memory even with their experts streamed"):
        rank.Engine(engine.model_ref, 1).wait_ready()
