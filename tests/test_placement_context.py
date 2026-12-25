"""A nonpositive context must not become free or negative KV memory."""

import pytest

from omarchy_cluster import cli, planner


GB = 10**9
INFO = {
    "ref": "fixture/model",
    "layers": 40,
    "kv_heads": 8,
    "head_dim": 128,
    "weights_bytes": 100 * GB,
}
# Can hold the weights and one token under the 90% budget, but not 2048 tokens.
FACTS = {
    "unified_memory": True,
    "memory_total_bytes": 128 * GB,
    "memory_free_bytes": 111_200_000_000,
}


def test_no_weight_only_or_negative_capacity_credit():
    nodes = {"mac": FACTS}
    links = {"pairs": []}
    assert planner.plan_placement(nodes, links, INFO, ctx_tokens=1)["mode"] == "replica"
    assert planner.plan_placement(nodes, links, INFO, ctx_tokens=2048)["mode"] == "none"
    for invalid in (0, -2048):
        plan = planner.plan_placement(nodes, links, INFO, ctx_tokens=invalid)
        assert plan["mode"] == "none" and "positive integer" in plan["reason"]


@pytest.mark.parametrize("ctx", [0, -1, True, 1.5, "2048", float("nan"), float("inf"), None])
def test_planner_rejects_invalid_context_before_reading_inputs(ctx):
    # Deliberately omit model/facts: validation precedes resident and MoE
    # arithmetic, including the recursive disk-only diagnosis.
    for plan in (planner.plan_placement, planner.plan_stream):
        result = plan({"mac": {}}, {}, {}, ctx_tokens=ctx)
        assert result == {"mode": "none", "reason": "context length must be a positive integer"}


@pytest.mark.parametrize("hybrid", [False, True], ids=["uniform-kv", "hybrid-kv"])
@pytest.mark.parametrize("ctx", [0, -2048, False, 2.0])
def test_capacity_helper_refuses_invalid_context_for_both_kv_models(hybrid, ctx):
    info = dict(INFO, kv_pattern=[True, False] * 20) if hybrid else INFO
    with pytest.raises(ValueError, match="context length must be a positive integer"):
        planner.max_layers(FACTS["memory_free_bytes"], info, ctx_tokens=ctx)


@pytest.mark.parametrize("command", ["place", "serve"])
@pytest.mark.parametrize("ctx", ["0", "-2048"])
def test_cli_rejects_invalid_context_before_dispatch(monkeypatch, capsys, command, ctx):
    def unexpected(_args):
        pytest.fail("invalid context reached a command that can discover or launch nodes")

    monkeypatch.setattr(cli, f"cmd_{command}", unexpected)
    with pytest.raises(SystemExit) as error:
        cli.main([command, "fixture/model", "--ctx", ctx])
    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert "--ctx" in stderr and "must be at least 1" in stderr


@pytest.mark.parametrize("command", ["place", "serve"])
def test_cli_passes_the_smallest_positive_context(monkeypatch, command):
    seen = []
    monkeypatch.setattr(cli, f"cmd_{command}", lambda args: seen.append(args.ctx))
    cli.main([command, "fixture/model", "--ctx", "1"])
    assert seen == [1]
