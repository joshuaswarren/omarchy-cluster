"""Streamed routed experts compute what resident ones compute; needs MLX (CPU is enough)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
import mlx.nn as nn  # noqa: E402
from mlx_lm.models.switch_layers import SwitchMLP  # noqa: E402

from omarchy_cluster import experts  # noqa: E402

E, D, H = 8, 64, 96  # experts, hidden, expert intermediate (multiples of the 32-wide MX blocks)


def relu2(x):
    return mx.square(nn.relu(x))


def quantized_switch(mode="mxfp4", bits=4):
    mx.random.seed(3)
    switch = SwitchMLP(D, H, E, activation=relu2)
    nn.quantize(switch, group_size=32, bits=bits, mode=mode)
    mx.eval(switch.parameters())
    return switch


def ergo_checkpoint(tmp_path, switch, layer=1):
    """The switch's experts as the released Ergo shards store them: uint8 codes and E8M0 scales, expert axis first."""
    names = {"fc1": "up_proj", "fc2": "down_proj"}
    tensors = {}
    for fc, stem in names.items():
        q = getattr(switch, fc)
        tensors["layers.%d.feed_forward.%s" % (layer, stem)] = q.weight.view(mx.uint8)
        tensors["layers.%d.feed_forward.%s_scale" % (layer, stem)] = q.scales
    mx.save_safetensors(str(tmp_path / "model-00003-of-00065.safetensors"), tensors)
    return {k: "model-00003-of-00065.safetensors" for k in tensors}


def routed(n_tokens, seed=0):
    mx.random.seed(seed)
    x = mx.random.normal((1, n_tokens, D)).astype(mx.bfloat16)
    inds = mx.argsort(mx.random.uniform(shape=(1, n_tokens, E)), axis=-1)[..., :2]  # top 2 distinct experts
    return x, inds


@pytest.mark.parametrize("n_tokens", [1, 3, 40])  # 40 x 2 >= 64 picks takes SwitchMLP's sorted path
def test_streamed_experts_match_resident_ones(tmp_path, n_tokens):
    switch = quantized_switch()
    x, inds = routed(n_tokens)
    want = switch(x, inds)
    weight_map = ergo_checkpoint(tmp_path, switch)
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = switch
    assert experts.stream_experts([None, layer], str(tmp_path), weight_map, capacity=3, chunk=2) == 1
    assert not hasattr(switch.fc1, "weight")  # the resident copies are gone
    got = switch(x, inds)
    assert mx.array_equal(got, want).item()
    held = switch.fc1.cache
    assert len(held.held) <= 3
    assert held.reads == len(set(inds.flatten().tolist()))  # one read per distinct expert of the call


def test_the_route_plan_is_built_once_per_call_for_a_switchs_projections(tmp_path, monkeypatch):
    """fc1 and fc2 read one pick table: the sync, the sort and the copies run once per layer, not per projection."""
    switch = quantized_switch()
    x, inds = routed(1)
    weight_map = ergo_checkpoint(tmp_path, switch)
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = switch
    experts.stream_experts([None, layer], str(tmp_path), weight_map, capacity=3, chunk=2)
    assert switch.fc1.plan is switch.fc2.plan
    plan = switch.fc1.plan
    builds = []
    of = type(plan).of

    def counted(self, indices, chunk):
        if indices is not self.key:
            builds.append(indices)
        return of(self, indices, chunk)

    monkeypatch.setattr(type(plan), "of", counted)
    switch(x, inds)
    assert len(builds) == 1  # both projections used the same build of the same picks
    x, other = routed(1, seed=9)
    switch(x, other)
    assert len(builds) == 2  # a new picks array rebuilds; the same one within a call does not


def test_the_single_token_shortcut_matches_the_general_row_path(tmp_path):
    """A decode pick of k distinct experts over one token must give the same rows the broadcast path gives."""
    switch = quantized_switch()
    x, inds = routed(1)
    want = switch(x, inds)
    weight_map = ergo_checkpoint(tmp_path, switch)
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = switch
    experts.stream_experts([None, layer], str(tmp_path), weight_map, capacity=8, chunk=4)
    got = switch(x, inds)
    assert mx.array_equal(got, want).item()
    # repeated picks still take the general path: the row counts must survive the inverse gather
    pick = mx.array([[[3, 3]]])
    assert switch(x, pick).shape == want.shape


def test_the_cache_reads_an_expert_once_while_it_stays_held(tmp_path):
    switch = quantized_switch()
    weight_map = ergo_checkpoint(tmp_path, switch)
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = switch
    experts.stream_experts([None, layer], str(tmp_path), weight_map, capacity=2, chunk=2)
    x, _ = routed(1)
    pick = mx.array([[[1, 4]]])
    for _ in range(3):
        switch(x, pick)
    assert switch.fc1.cache.reads == 2 and switch.fc2.cache.reads == 2
    switch(x, mx.array([[[5, 4]]]))  # 5 is new; 1 is the least recently used and goes
    assert switch.fc1.cache.reads == 3 and list(switch.fc1.cache.held) == [4, 5]


def test_converted_mlx_checkpoints_stream_too(tmp_path):
    switch = quantized_switch(mode="affine", bits=4)
    x, inds = routed(3)
    want = switch(x, inds)
    tensors = {"model.layers.0.mlp.switch_mlp.%s.%s" % (fc, part): getattr(getattr(switch, fc), part)
               for fc in ("fc1", "fc2") for part in ("weight", "scales", "biases")}
    mx.save_safetensors(str(tmp_path / "model.safetensors"), tensors)
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = switch
    experts.stream_experts([layer], str(tmp_path), {k: "model.safetensors" for k in tensors}, capacity=8, chunk=2)
    assert mx.array_equal(switch(x, inds), want).item()


def test_a_layer_whose_experts_the_index_does_not_name_is_refused(tmp_path):
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = quantized_switch()
    with pytest.raises(KeyError):
        experts.stream_experts([layer], str(tmp_path), {"layers.0.attention.wo.weight": "x"}, capacity=1, chunk=2)


def test_a_rank_streams_only_when_its_layers_do_not_fit(tmp_path, monkeypatch):
    from omarchy_cluster import facts, planner, rank
    switch = quantized_switch()
    weight_map = ergo_checkpoint(tmp_path, switch, layer=1)
    inner = nn.Module()
    dense, moe = nn.Module(), nn.Module()
    moe.mlp = nn.Module()
    moe.mlp.switch_mlp = switch
    inner.layers = [dense, moe]
    inner.pipeline_rank, inner.pipeline_size = 0, 2
    MB = 10 ** 6
    info = {"ref": "t/moe", "path": str(tmp_path), "layers": 2, "hidden": D, "kv_heads": 1, "head_dim": 8,
            "kv_layers": 2, "kv_pattern": [True, True], "kv_window_layers": [False, False], "kv_window": 0,
            "experts": E, "top_k": 2, "expert_bytes": 30 * MB, "moe_layers": 1, "dense_bytes_per_layer": 20 * MB,
            "weights_bytes": 40 * MB + E * 30 * MB, "weight_map": weight_map, "stream": True}
    monkeypatch.setattr(rank, "_split_info", lambda ref: info)
    monkeypatch.setattr(facts, "memory_free_bytes", lambda: 10 ** 10)
    assert rank._stream_short_layers(inner, "t/moe") == 0  # 280 MB fit in 10 GB: resident as before
    assert hasattr(switch.fc1, "weight")
    free = 300 * MB  # 270 MB usable: the dense layers (40 MB) and 3 x 2 in flight (180 MB) leave room for 1 expert
    monkeypatch.setattr(facts, "memory_free_bytes", lambda: free)
    assert planner.max_layers(free, info) < 2 <= planner.stage_cap(free, info)
    assert rank._stream_short_layers(inner, "t/moe") == 1
    assert switch.fc1.cache.capacity == 1 and switch.fc1.chunk == 2
    monkeypatch.setattr(facts, "memory_free_bytes", lambda: 100 * MB)  # 90 MB usable: 2 dense layers and 180 MB in flight do not fit
    with pytest.raises(RuntimeError, match="even with their experts streamed"):
        rank._stream_short_layers(inner, "t/moe")


def test_a_prefill_reads_its_experts_a_chunk_at_a_time_and_matches(tmp_path):
    switch = quantized_switch()
    x, inds = routed(40, seed=1)  # every one of the 8 experts is picked
    want = switch(x, inds)
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = switch
    experts.stream_experts([None, layer], str(tmp_path), ergo_checkpoint(tmp_path, switch), capacity=0, chunk=3)
    assert mx.array_equal(switch(x, inds), want).item()
    assert switch.fc1.cache.reads == E and len(switch.fc1.cache.held) == 0


def test_swiglu_experts_stream_too(tmp_path):
    from mlx_lm.models.switch_layers import SwitchGLU
    mx.random.seed(4)
    glu = SwitchGLU(D, H, E)
    nn.quantize(glu, group_size=32, bits=4)
    mx.eval(glu.parameters())
    x, inds = routed(5)
    want = glu(x, inds)
    tensors = {"model.layers.2.mlp.switch_mlp.%s.%s" % (p, part): getattr(getattr(glu, p), part)
               for p in ("gate_proj", "up_proj", "down_proj") for part in ("weight", "scales", "biases")}
    mx.save_safetensors(str(tmp_path / "m.safetensors"), tensors)
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = glu
    n = experts.stream_experts([None, None, layer], str(tmp_path), {k: "m.safetensors" for k in tensors}, 2, 2)
    assert n == 1 and mx.array_equal(glu(x, inds), want).item()


def test_expert_names_match_at_any_prefix_and_unknown_layouts_do_not_stream():
    wm = {"language_model.model.layers.3.mlp.switch_mlp.gate_proj.weight": "a",
          "language_model.model.layers.3.mlp.switch_mlp.gate_proj.scales": "a",
          "layers.1.feed_forward.up_proj_scale": "b", "layers.1.feed_forward.shared_up_proj": "b"}
    assert experts.expert_index(wm) == {(3, "gate_proj", "weight"): "language_model.model.layers.3.mlp.switch_mlp.gate_proj.weight",
                                        (3, "gate_proj", "scales"): "language_model.model.layers.3.mlp.switch_mlp.gate_proj.scales",
                                        (1, "fc1", "scales"): "layers.1.feed_forward.up_proj_scale"}
    from omarchy_cluster import planner
    muse = {"model.language_model.layers.0.mlp.experts.gate_up_proj": "x"}
    assert planner._with_map({"stream": True}, {"weight_map": muse})["stream"] is False
    assert planner._with_map({"stream": True}, {"weight_map": wm})["stream"] is True


def test_the_sources_of_one_file_share_a_descriptor(tmp_path):
    switch = quantized_switch()
    weight_map = ergo_checkpoint(tmp_path, switch)
    path = str(tmp_path / "model-00003-of-00065.safetensors")
    a = experts.ExpertSource(path, "layers.1.feed_forward.up_proj", as_uint32=True)
    b = experts.ExpertSource(path, "layers.1.feed_forward.down_proj_scale")
    a.read(0), b.read(0)
    assert a._fd == b._fd
    assert weight_map


def test_an_expert_bias_is_refused(tmp_path):
    switch = SwitchMLP(D, H, E, activation=relu2, bias=True)
    nn.quantize(switch, group_size=32, bits=4, mode="mxfp4")
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = switch
    with pytest.raises(ValueError, match="bias"):
        experts.stream_experts([layer], str(tmp_path), {}, capacity=1, chunk=2)


def test_a_held_expert_is_not_read_again_when_its_call_brings_more_than_the_cache_holds(tmp_path):
    switch = quantized_switch()
    weight_map = ergo_checkpoint(tmp_path, switch)
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = switch
    experts.stream_experts([None, layer], str(tmp_path), weight_map, capacity=1, chunk=8)
    cache = switch.fc1.cache
    cache.get_many([4])
    cache.get_many([4, 5, 6])
    assert cache.reads == 3 and list(cache.held) == [6]


def test_a_route_profile_pins_each_layer_s_hottest_experts_at_load(tmp_path, monkeypatch):
    """OMARCHY_EXPERT_PIN=FILE (a route profile): stream_experts reads each layer's most picked experts at load and
    keeps them, so decode and prefill never miss on them."""
    import json
    switch = quantized_switch()
    weight_map = ergo_checkpoint(tmp_path, switch)
    counts = [0] * 8
    counts[5], counts[2], counts[7], counts[0] = 40, 30, 20, 1
    prof = tmp_path / "route.json"
    prof.write_text(json.dumps({"calls": 1, "layers": {"1": {"tokens": 10, "counts": counts}}}))
    monkeypatch.setenv("OMARCHY_EXPERT_PIN", str(prof))
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = switch
    experts.stream_experts([None, layer], str(tmp_path), weight_map, capacity=4, chunk=2)
    assert switch.fc1.cache.pinned == {5, 2, 7} and switch.fc1.cache.reads == 3
    x, _ = routed(1)
    for pick in ([[[1, 4]]], [[[3, 6]]], [[[5, 2]]]):
        switch(x, mx.array(pick))
    assert switch.fc1.cache.reads == 7  # 1, 4, 3, 6 missed; 5 and 2 were held from load


def test_live_routing_counts_repin_the_layers_hottest_experts(tmp_path, monkeypatch):
    """Every OMARCHY_EXPERT_AUTOPIN_EVERY calls the plan repins each cache's hottest experts from its live
    counts: the pinned hits stop paying cold reads, no profile file or restart needed."""
    switch = quantized_switch()
    weight_map = ergo_checkpoint(tmp_path, switch)
    monkeypatch.setenv("OMARCHY_EXPERT_AUTOPIN_EVERY", "4")
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = switch
    experts.stream_experts([None, layer], str(tmp_path), weight_map, capacity=4, chunk=2)
    x, _ = routed(1)
    for _ in range(4):
        switch(x, mx.array([[[5, 2]]]))
    cache = switch.fc1.cache
    assert cache.pinned == {2, 5}  # only the routed experts pin: zero-count experts stay unpinned LRU slots
    assert cache.reads == 2  # experts 5 and 2 on the first call; the repin reads nothing new
    switch(x, mx.array([[[5, 2]]]))
    assert cache.reads == 2  # the pinned experts hit now


def test_a_repin_drops_the_pins_of_a_drifted_distribution(tmp_path, monkeypatch):
    """The pinned set is re-derived, not accumulated: when the live counts move, the old hot experts' slots
    free up instead of pinning both distributions."""
    switch = quantized_switch()
    weight_map = ergo_checkpoint(tmp_path, switch)
    monkeypatch.setenv("OMARCHY_EXPERT_AUTOPIN_EVERY", "4")
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = switch
    experts.stream_experts([None, layer], str(tmp_path), weight_map, capacity=4, chunk=2)
    x, _ = routed(1)
    for _ in range(4):
        switch(x, mx.array([[[5, 2]]]))
    assert switch.fc1.cache.pinned == {2, 5}
    for _ in range(4):
        switch(x, mx.array([[[7, 1]]]))
    assert switch.fc1.cache.pinned == {1, 2, 5}  # the four-way tie keeps 1, 2, 5; expert 0 is never pinned


def test_a_repin_reads_the_new_pins_in_chunk_sized_groups(tmp_path, monkeypatch):
    """A repin must not burst more outstanding reads than an inference call: when the new hot set's
    misses outnumber `chunk`, pin reads them in chunk-sized groups instead of one unbounded submit."""
    switch = quantized_switch()
    weight_map = ergo_checkpoint(tmp_path, switch)
    monkeypatch.setenv("OMARCHY_EXPERT_AUTOPIN_EVERY", "4")
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = switch
    experts.stream_experts([None, layer], str(tmp_path), weight_map, capacity=4, chunk=2)
    cache = switch.fc1.cache
    groups = []
    real_get_many = cache.get_many
    def recording(read):
        groups.append(len(read))
        return real_get_many(read)
    monkeypatch.setattr(cache, "get_many", recording)
    x, _ = routed(1)
    for pick in ([[[0, 1]]], [[[2, 3]]], [[[4, 5]]], [[[6, 7]]]):
        switch(x, mx.array(pick))
    assert groups[-2:] == [2, 1]  # the repin's three missed pins, read two at a time like a call reads its chunk
    assert cache.pinned == {0, 1, 2}
    assert cache.reads == 10  # eight routed experts + two repin reads: expert 2 was still held and protected


def test_a_repin_never_evicts_then_rereads_a_held_pin(tmp_path, monkeypatch):
    """The new pin set is marked before any group reads: an expert that is already held but lands in
    a later chunk group cannot be evicted by an earlier group's reads and read a second time."""
    switch = quantized_switch()
    weight_map = ergo_checkpoint(tmp_path, switch)
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = switch
    experts.stream_experts([None, layer], str(tmp_path), weight_map, capacity=4, chunk=2)
    x, _ = routed(1)
    for pick in ([[[2, 4]]], [[[5, 6]]]):
        switch(x, mx.array(pick))
    cache = switch.fc1.cache  # held {2, 4, 5, 6} with 2 the oldest
    before = cache.reads
    cache.repin([0, 1, 2])
    assert cache.reads - before == 2  # expert 2 stayed resident: pinned before the batch, never evicted
    assert cache.pinned == {0, 1, 2}


def test_a_repin_keeps_the_file_pins_of_a_route_profile(tmp_path, monkeypatch):
    """OMARCHY_EXPERT_PIN=FILE pins are load-time configuration: an autopin repin rotates the slots left
    over and never drops them."""
    import json
    switch = quantized_switch()
    weight_map = ergo_checkpoint(tmp_path, switch)
    counts = [0] * 8
    counts[0], counts[1] = 40, 30
    prof = tmp_path / "route.json"
    prof.write_text(json.dumps({"calls": 1, "layers": {"1": {"tokens": 10, "counts": counts}}}))
    monkeypatch.setenv("OMARCHY_EXPERT_PIN", str(prof))
    monkeypatch.setenv("OMARCHY_EXPERT_AUTOPIN_EVERY", "4")
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = switch
    experts.stream_experts([None, layer], str(tmp_path), weight_map, capacity=4, chunk=2)
    assert switch.fc1.cache.pinned == {0, 1}
    x, _ = routed(1)
    for _ in range(4):
        switch(x, mx.array([[[5, 6]]]))
    cache = switch.fc1.cache
    assert cache.pinned == {0, 1, 5}  # the file pins survived; the one leftover slot tracks the live hot set


def test_a_repin_with_no_pin_slots_is_a_noop():
    """capacity=1 leaves no pin slots and a cache without a stream chunk has no read bound: an empty
    hot set must not step a zero-size range."""
    cache = experts.ExpertCache({}, capacity=1)
    cache.pin([])
    cache.repin([0, 1, 2])
    assert cache.pinned == set() and cache.reads == 0


def test_autopin_every_zero_leaves_eviction_alone(tmp_path, monkeypatch):
    switch = quantized_switch()
    weight_map = ergo_checkpoint(tmp_path, switch)
    monkeypatch.setenv("OMARCHY_EXPERT_AUTOPIN_EVERY", "0")
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = switch
    experts.stream_experts([None, layer], str(tmp_path), weight_map, capacity=4, chunk=2)
    x, _ = routed(1)
    for _ in range(8):
        switch(x, mx.array([[[5, 2]]]))
    assert switch.fc1.cache.pinned == set()


def test_live_counts_weigh_each_routing_call_equally(tmp_path, monkeypatch):
    """record() normalizes counts per call: one 4-row call picks {0,1} four times and four 1-row calls pick
    {2,3} once each — per call the decode-side experts are the hotter set. Raw bincount would call it a
    four-way tie and keep the prefill picks."""
    switch = quantized_switch()
    weight_map = ergo_checkpoint(tmp_path, switch)
    monkeypatch.setenv("OMARCHY_EXPERT_AUTOPIN_EVERY", "5")
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = switch
    experts.stream_experts([None, layer], str(tmp_path), weight_map, capacity=4, chunk=2)
    x, _ = routed(1)
    x4, _ = routed(4)
    switch(x4, mx.array([[[0, 1]] * 4]))               # one wide call: counts {0: 2.0, 1: 2.0}
    for _ in range(4):
        switch(x, mx.array([[[2, 3]]]))                # four narrow calls: counts {2: 2.0, 3: 2.0} per call
    assert switch.fc1.cache.pinned == {0, 2, 3}        # 2 and 3 lead on 4.0; the {0,1} tie breaks to 0
