import json
import os
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import rank


def _fake_pp_mtp_model(pipeline_rank=0, pipeline_size=2, supports_pipeline=True,
                       has_mtp=True, sharded=False):
    inner = SimpleNamespace(
        pipeline_rank=pipeline_rank,
        pipeline_size=pipeline_size,
        hyper_connection_mixer=object(),
        embed_tokens=object(),
        sharding_group=object() if sharded else None,
        layers=[object()],
        start_idx=0,
        end_idx=1,
    )
    draft = (SimpleNamespace(supports_pipeline=supports_pipeline)
             if has_mtp else None)
    model = SimpleNamespace(
        model=inner,
        mtp=object() if (has_mtp and pipeline_rank == 0) else None,
        mtp_draft=draft,
        sharding_group=None,
    )
    if draft is not None:
        draft._mtp_target = model
    return model


def test_mtp_draft_tokens_default_and_overrides(monkeypatch):
    monkeypatch.delenv("OMARCHY_MTP_DRAFT_TOKENS", raising=False)
    assert rank._mtp_draft_tokens() == rank.DEFAULT_MTP_DRAFT_TOKENS
    assert rank._mtp_draft_tokens(0) == 0
    assert rank._mtp_draft_tokens(3) == 3
    assert rank._mtp_draft_tokens(-2) == 0

    monkeypatch.setenv("OMARCHY_MTP_DRAFT_TOKENS", "0")
    assert rank._mtp_draft_tokens() == 0
    assert rank._mtp_draft_tokens(2) == 2

    monkeypatch.setenv("OMARCHY_MTP_DRAFT_TOKENS", "3")
    assert rank._mtp_draft_tokens() == 3


def test_resolve_mtp_draft_gates_pipeline_and_tp(monkeypatch):
    monkeypatch.delenv("OMARCHY_MTP_DRAFT_TOKENS", raising=False)
    assert rank._resolve_mtp_draft(object()) == (None, 0)

    old_pp = _fake_pp_mtp_model(supports_pipeline=False)
    assert rank._resolve_mtp_draft(old_pp) == (None, 0)

    new_pp = _fake_pp_mtp_model(supports_pipeline=True)
    draft, nd = rank._resolve_mtp_draft(new_pp)
    assert draft is new_pp.mtp_draft
    assert nd == 2
    assert rank._resolve_mtp_draft(new_pp, 0) == (None, 0)
    assert rank._resolve_mtp_draft(new_pp, 3) == (new_pp.mtp_draft, 3)

    tp_model = _fake_pp_mtp_model(supports_pipeline=True, sharded=True)
    assert rank._resolve_mtp_draft(tp_model) == (None, 0)

    # Disk-streamed MoE experts auto-disable default MTP on both model and inner,
    # while explicit per-request num_draft_tokens still overrides when requested.
    streamed_model = _fake_pp_mtp_model(supports_pipeline=True)
    streamed_model.omarchy_streamed_layers = 34
    assert rank._resolve_mtp_draft(streamed_model) == (None, 0)
    assert rank._resolve_mtp_draft(streamed_model, 2) == (streamed_model.mtp_draft, 2)

    streamed_inner = _fake_pp_mtp_model(supports_pipeline=True)
    streamed_inner.model.omarchy_streamed_layers = 8
    assert rank._resolve_mtp_draft(streamed_inner) == (None, 0)
    assert rank._resolve_mtp_draft(streamed_inner, 3) == (streamed_inner.mtp_draft, 3)


def test_stream_routes_pp_mtp_draft_and_local_sampler(monkeypatch):
    seen = {}

    class FakeDist:
        recv_like = staticmethod(lambda x, *a, **k: x)
        send = staticmethod(lambda x, *a, **k: x)
        all_gather = staticmethod(lambda x, *a, **k: x)

    fake_mx = SimpleNamespace(distributed=FakeDist, eval=lambda *a, **k: None)

    def fake_stream_generate(model, tokenizer, prompt, **kw):
        seen.clear()
        seen.update(kw)
        yield SimpleNamespace(
            text="ok", prompt_tokens=2, prompt_tps=1.0,
            generation_tokens=1, generation_tps=1.0, peak_memory=0.0,
            from_draft=True,
        )

    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=fake_mx))
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(stream_generate=fake_stream_generate))

    share_called = []
    r0 = _fake_pp_mtp_model(pipeline_rank=0, pipeline_size=2)
    r0.omarchy_share = lambda y: (share_called.append(y), y)[1]
    list(rank._stream(r0, None, [1, 2], 4, num_draft_tokens=2))
    assert seen["draft_model"] is r0.mtp_draft
    assert seen["num_draft_tokens"] == 2
    # Local greedy sampler (None) — never invokes omarchy_share inside MTP draft loop.
    assert seen["sampler"] is None
    assert share_called == []

    # Follower stage passes draft_model + num_draft_tokens with sampler=None.
    r1 = _fake_pp_mtp_model(pipeline_rank=1, pipeline_size=2)
    r1.omarchy_follow = True
    r1.omarchy_follow_sampler = lambda lp: (_ for _ in ()).throw(AssertionError("should not run"))
    list(rank._stream(r1, None, [1, 2], 4, num_draft_tokens=2))
    assert seen["draft_model"] is r1.mtp_draft
    assert seen["num_draft_tokens"] == 2
    assert seen["sampler"] is None

    # Disabling MTP (num_draft_tokens=0) falls back to standard _share_token sampler.
    list(rank._stream(r1, None, [1, 2], 4, num_draft_tokens=0))
    assert "draft_model" not in seen
    assert seen["sampler"] is r1.omarchy_follow_sampler


def test_engine_publishes_num_draft_tokens_and_reports_acceptance(monkeypatch):
    monkeypatch.delenv("OMARCHY_MTP_DRAFT_TOKENS", raising=False)
    monkeypatch.setattr(rank.Engine, "_boot", lambda self: None)
    engine = rank.Engine("model", 2)
    engine.tok = SimpleNamespace(encode=lambda text, add_special_tokens=False: [1, 2])
    engine.model = _fake_pp_mtp_model(pipeline_rank=0, pipeline_size=2)
    seen = {}

    def fake_stream(model, tok, prompt, max_tokens, marks=None, **kw):
        seen["nd"] = kw.get("num_draft_tokens")
        for i, fd in enumerate((False, True, True, False), start=1):
            yield SimpleNamespace(
                text="t", prompt_tokens=2, prompt_tps=10.0,
                generation_tokens=i, generation_tps=50.0, peak_memory=4.4,
                from_draft=fd,
            )

    monkeypatch.setattr(rank, "_stream", fake_stream)
    res = engine._generate("hi", 4, num_draft_tokens=3)
    assert seen["nd"] == 3
    assert engine._pending["num_draft_tokens"] == 3
    assert res["num_draft_tokens"] == 3
    assert res["draft_accepted"] == 2
    assert res["draft_token_fraction"] == 0.5

    # Per-request override to 0 disables MTP cleanly and omits draft stats.
    res0 = engine._generate("hi", 4, num_draft_tokens=0)
    assert seen["nd"] == 0
    assert engine._pending["num_draft_tokens"] == 0
    assert "draft_accepted" not in res0

    # Disk-streamed experts auto-disable default MTP and propagate 0 to rank 1.
    engine.model.omarchy_streamed_layers = 34
    res_streamed = engine._generate("hi", 4)
    assert seen["nd"] == 0
    assert engine._pending["num_draft_tokens"] == 0
    assert "draft_accepted" not in res_streamed


def test_http_generate_forwards_num_draft_tokens_only_when_specified():
    seen = {}

    def generate(messages, max_tokens=64, timing=False, sampling=None, **kw):
        seen.clear()
        seen.update(kw)
        return {"text": "ok"}

    rank.EngineHandler.engine = SimpleNamespace(generate=generate)
    server = ThreadingHTTPServer(("127.0.0.1", 0), rank.EngineHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = "http://127.0.0.1:%d/generate" % server.server_port
        req1 = urllib.request.Request(url, data=json.dumps({"prompt": "hi"}).encode())
        assert json.load(urllib.request.urlopen(req1, timeout=2)) == {"text": "ok"}
        assert seen == {}

        req2 = urllib.request.Request(
            url, data=json.dumps({"prompt": "hi", "num_draft_tokens": 3}).encode())
        assert json.load(urllib.request.urlopen(req2, timeout=2)) == {"text": "ok"}
        assert seen == {"num_draft_tokens": 3}
    finally:
        server.shutdown()
        server.server_close()
