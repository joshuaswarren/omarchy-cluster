# Placement: how layers are spread

How `place` and `serve` decide which node runs which layers, for the MLX engine and
the llama.cpp engine.

## Ling-3.3-flash TP/PP estimate

```sh
omarchy-cluster place inclusionAI/Ling-3.3-flash --tp 2 --stages 3 --ctx 131072 --json
```

This estimates text-decoder placement from checkpoint metadata and discovered node/link facts;
it does not run the model. The example asks for three contiguous pipeline stages, each with
two TP ranks, if the inventory fits. Apple Silicon and DGX Spark can be in different pipeline
stages. Each TP group must share a reported GPU backend and have measured links between its
members; the stage leaders need a measured pipeline ring. The search tries fewer stages
first unless `--stages` is given. Weights and disk bytes are estimates based on checkpoint
size, with separate dense and FP8 MoE layer costs and unsharded source weights on each
rank's model volume. The output is not a throughput estimate or a launch recipe.

The [pinned release config](https://huggingface.co/inclusionAI/Ling-3.3-flash/blob/dc830a57e4d00d675978946b7a48f33115a6af6c/config.json)
places CSA at zero-based layers 7, 15, …, 71 of the 72-layer decoder. The remaining 63 layers
use KDA. The model card reports about 560B total and 25B active parameters; memory is priced
from the stored checkpoint, not from the number of parameters active for one token.

- **KDA:** A fixed FP32 recurrent matrix and three BF16 short-convolution histories per
  local attention head and resident sequence. TP shards these states by head. Use
  `--prefix-snapshots N` to budget for N extra complete recurrent-state snapshots per
  sequence on the same rank. Each such snapshot is independent of context length.
- **CSA:** A full-context BF16 MLA latent and rotary channels, replicated within each TP group.
  The default `--csa-index-cache reference` adds the raw indexer feature row from the
  [reference implementation](https://huggingface.co/inclusionAI/Ling-3.3-flash/blob/dc830a57e4d00d675978946b7a48f33115a6af6c/modeling_bailing_moe_v3_3.py).
  `--csa-index-cache pooled` models the [packed index](https://github.com/sgl-project/sglang/blob/0ba1f097cecca3af66e8764554bf53c53b0cca4c/python/sglang/srt/mem_cache/ling_csa_cache.py):
  one key plus a scale word per complete compression block and a raw pending block per
  sequence. Compression and top-k selection do not reduce the MLA history itself.

`--sequences` multiplies the logical cache charges, and `--ctx` is the number of tokens the
decoder actually sees per sequence, after any upstream visual-token processing (for example,
a RePAC pipeline). The estimate does not invent a RePAC compression ratio or implement its
runtime. Page rounding, engine workspaces and vision-encoder peak memory are not modeled.
`omarchy-cluster serve` cannot launch this placement.

## MLX engine

### Automatic placement

`place MODEL` / `serve MODEL` (no `--nodes`) run the planner in
`omarchy_cluster/planner.py`:

1. Every unified-memory node is a candidate rank; only the final rank must be
   decode-eligible (`--no-decode` excludes a node from the tail). "Unified
   memory" here is one node's own UMA; the cluster never pools memory across
   nodes; the cluster never pools memory across machines.
2. The planner tries one stage first (the whole model on the one node with the
   most memory), then more stages, and stops at the first feasible plan; `place`
   prints "whole on NODE" or "split across N nodes" on its first line. `--stages N`
   forces N. A node holds the model whole only when its weights plus the KV cache for the
   planned context fit in 90 percent of its free memory: the headroom is 10 percent. On two lab
   laptops, whole on the faster one decoded 1.6 times faster than a split for a model that fits
   one machine ([receipt](../receipts/2026-11-13-whole-vs-split)). Feasible means: every stage holds at least one layer in
   90 percent of its free memory (`max_layers`), all stages together hold every
   layer, and every boundary has a measured pinned route from `probe`.
   For each stage count the planner starts with the largest nodes, the largest
   decode-eligible one as the tail. When that set cannot run (a pair of it has no
   measured route, a link flapped, or together they lack the memory) it goes on to
   the other sets of the same size before it adds a stage, in the order that gives
   up the fewest large nodes (`planner.stage_sets`). A node with no room for one
   layer is left out of every set. It used to try the largest set only: three
   nodes any two of which could hold a model got "no feasible plan" when the link
   between the two largest flapped, and a busy large node blocked every split. The
   search is bounded per stage count: at most 20000 sets are looked at (every set
   of a cluster of up to 16 nodes), and of those that hold the model only the
   first few get their ring ordered: 840 sets of four stages, 7 of seven, and
   from eight stages up the one set the planner always tried.
3. Boundary cost is the bf16 activation (2 bytes x hidden x 2) over the pinned
   route's measured Gb/s plus its TCP RTT, printed as ms/token.
4. `serve` without an explicit `--nodes`/`--split` launches the planned stages:
   two ranks on a two-node plan. If the plan has more than two stages,
   `serve` without `--nodes` and `--split` stops with an error. For three or
   more ranks, give both options. With `--nodes N1,...` and `--split N0,N1,...`
   the ranks are exactly what you listed, any number; rank 0 samples and runs
   the last layers (`--nodes studio,m2,m1max --split 25,21,16` puts layers
   37-61 on `studio`, 16-36 on `m2`, 0-15 on `m1max`). More than two ranks has
   been run: the Muse Spark Open full-62 run used five MLX ranks on four
   machines ([receipt](../receipts/2026-10-16-muse-spark-mlx-full62)).
5. A node must hold its layers in its free memory or `serve` stops before it
   starts any rank. `--no-fit-check` skips that check (the full-62 run needed
   it: the Studio share was above the 90 percent rule).

### The split chooser

At rank start, each rank times one-token decode steps through 1 and 4 of the
model's layers in a child process and keeps the fastest ms per layer it has seen
on that node (`~/.local/state/omarchy-cluster/layer-ms.json`). Every rank runs the
same chooser in `planner.choose_split`: one layer per rank, the rest on the
cheapest ranks up to their memory caps. A stored measurement is only ever replaced
by a faster one, so a burst of other GPU work cannot steal the split. Delete
`layer-ms.json` after a real slowdown (a driver change, a config change).

### KV reservations

A layer's share is its weights plus its KV cache for the planned context.

- Plain models: every layer is charged `kv_bytes_per_token x ctx`.
- Hybrid models (Qwen3.5, Qwen3.8, Qwen3-Next): only full-attention layers grow a
  per-token cache, so the planner reserves KV for those layers only: 16 of 64
  layers on Qwen3.8-27B, 64 KiB per token instead of 256 KiB. Measured planner
  math: [receipts/2026-10-15-hybrid-kv-reservation](../receipts/2026-10-15-hybrid-kv-reservation).
- Sliding-window models (Muse Spark Open: 46 of 62 layers): the planner charges a
  window layer `min(context, window + 2047)` tokens, because mlx-lm's rotating
  cache peaks at window + one prefill chunk (2048) - 1.

### Streamed experts (a MoE larger than the cluster)

When no set of nodes holds a quantized mixture-of-experts model in free memory,
`place` returns a `STREAM` plan instead of none. It needs at least two nodes;
every unified-memory node is a rank, in descending memory, rank 0 first. Each rank
keeps the dense part of its layers (attention, router, shared expert), their KV
and as many routed experts as fit; the rest stay in the checkpoint files on its
own model volume and are read when the router picks them.

- Sizes come from the config: experts, top-k, the expert matrices and the
  quantization (MXFP4 is 4.25 bits a weight: one 8-bit scale per 32). Amazon Ergo:
  35,651,584 bytes an expert, 256 experts in each of 63 MoE layers.
- With `MLX_OMARCHY_PIPELINE_PRUNE=1` rank 0 alone holds the head and the last rank
  alone the embedding (Ergo's is float32: 8.6 GB), so the last rank is the
  smallest node that holds the embedding and one layer.
- A rank's layers are capped by its free memory and by its model volume, which
  must hold the files of its layers.
- The split minimises the expert bytes each rank reads per token, at its
  `model_volume_read_bps` (2 GB/s when its facts do not say), assuming uniform
  routing. That is an upper bound: skewed routing reads less.
- Serve it with the printed `--rank-env MLX_OMARCHY_PIPELINE_PRUNE=1 --nodes ...
  --split ...`; `serve` refuses a stream plan without them. A rank whose layers do
  not fit its free memory streams their routed experts itself (`experts.py`),
  reading at most top-k experts of a call at a time; a rank whose layers fit loads
  them as before. A streaming node runs one rank.

### Multi-rank on one node

A node may appear more than once in `--nodes`: each of its ranks is its own
process on its own ring port (52100, 52101, ...), and all the node's layers must
fit its free memory together. Use this for a laptop with more memory than one
Vulkan process can map (about 60 GiB). The full-62 run ran two rank processes on
the 14-inch M2 Max this way.

### Placement benchmark (pretend clusters)

`python3 -m omarchy_cluster.placement_bench` runs the planner over made-up mixed
clusters and says how far its choice is from the best one. It measures no
machine and no link: a cluster is node facts and a links table drawn from a
seed (3 to 7 machines of 16 to 192 GB; a shared 1, 2.5 or 10 GbE network; RoCE
cables at path MTU 1024 or 4096 (a link above 1024 needs MelonDMA 0.606 or later on the Mac end — `melon_pair check` refuses a larger MTU on an older driver); Thunderbolt cables; Wi-Fi; pairs with no route),
and every figure is the planner's own arithmetic on those facts. Without `--time`
the output is the same on every run and every machine. Five families: `lan`,
`cabled`, `flapped` (the pinned route between the two largest nodes lost a
direction after it was pinned), `busy` (a large node nearly full) and `sparse`
(no shared network).

Pipeline placement, 40 seeds per family, held against a search of every set of
nodes (`python3 -m omarchy_cluster.placement_bench`):

| Family | Scenarios | Some set can run it | Planner: fewest stages | More stages than needed | No plan found |
|---|---|---|---|---|---|
| lan | 40 | 39 | 39 | 0 | 0 |
| cabled | 40 | 38 | 38 | 0 | 0 |
| flapped | 40 | 37 | 37 | 0 | 0 |
| busy | 40 | 32 | 32 | 0 | 0 |
| sparse | 40 | 29 | 29 | 0 | 0 |
| all | 200 | 175 | 175 | 0 | 0 |

The planner before `stage_sets` scored 151, 17 and 7 in the last three columns
of the `all` row on the same clusters (`tests/test_planner_stage_sets.py` keeps
that planner as a reference and checks the three numbers). The planner puts
memory first, so its ring is not always the best-linked ring of its size: in 56
of the 86 multi-stage plans its weakest hop equals the best ring's, and in the
worst case it is 0.011 of it (a 0.94 Gb/s network hop where another pair of
nodes had an 88 Gb/s cable).

Tensor-parallel placement: which two nodes. `rank.py` runs tensor parallelism on
two ranks, and the planner has no placement for it, so this part is a model that
no run has validated: each rank holds half the weights and half the KV, and a
token costs two exchanges of its hidden state per layer, each charged what the
planner charges a pipeline hop over the same route. How fast a node computes is
not in it. Of the 200 clusters, 101 have a pair that can hold the model:

| How the pair is picked | Usable pick | On an RDMA route | Median cost vs cheapest | Worst |
|---|---|---|---|---|
| the planner's two stages | 89 | 9 | 1.0 | 209.21 |
| the fastest link (Gb/s) | 101 | 21 | 1.0 | 10.0 |
| cheapest, pinned routes only | 101 | 25 | 1.0 | 5.92 |
| cheapest, any stored route | 101 | 26 | 1.0 | 1.0 |

What it shows: for traffic this small a hop's latency decides the cost, not its
Gb/s. A pair's pinned route is its fastest in Gb/s, and on a pair with both a
10 GbE path and a microsecond RoCE cable held to path MTU 1024 that is the
network path: for a 4096-wide hidden state at 9.4 Gb/s, 0.314 ms an exchange
against 0.021 ms, 15 times dearer. A pipeline's two stages need one layer each;
a tensor-parallel pair needs half the model each, so the planner's pair is
unusable for it in 12 of the 101.

### When a cable is pulled or a machine stops answering

The planner keeps nothing from one call to the next. It is given the machines
that answer and the links table of the last `probe`, so what a cluster does
after a fault is what the planner makes of the table written after it: run
`probe` again, then `place` or `serve`. What follows is pinned by tests on
pretend clusters (`tests/test_placement_failover.py`,
`tests/test_pipeline_replug.py`, `tests/test_hetero_placement.py`); none of it
has been tried by pulling a real cable.

- **A cable pulled.** The pair's route over the cable answers nothing and the
  pair is pinned to what is left, usually the network. While the machines of
  the plan can still reach each other, each keeps the stage it had; the hop
  moves and its latency and path MTU go from the plan's boundary. A ring of
  four or more may turn so that no hop needs the pair at all. A cable that no
  hop rode changes nothing.
- **Between two probes** the table still pins the pulled cable. The planner
  does not ride a pinned route that has lost a direction: it ranks the pair's
  stored routes again, and the plan is the one a fresh table gives.
- **A machine that stops answering** holds no stage. The model moves to the
  fewest machines that can still hold it, or there is no plan. The reason then
  is a missing link when some set of the machines left has the memory and its
  ring cannot close, and memory when no set has it. A machine that held no
  stage leaves the plan as it was.
- **Plugged back in, or back up, and probed:** the plan is the plan as built.
  The order faults came and went in leaves nothing behind.
- **The same table gives the same ring on every machine.** Rings that ride the
  same hops in another order are equal, and the first in the planner's list
  order is taken. Before this was pinned the choice between them fell to how
  a float sum rounds, which differs between Python 3.11 and 3.13, so `place`
  run on two machines could name two ring orders for one table.
- **`--stages N` is exact.** With a machine gone the model may need one more
  machine than was asked for; the plan is then "none", and the plan with no
  count asked for finds the larger ring.
- **A machine that answers but was not there at the last probe** has no
  measured link, so it gets no stage of a multi-machine plan until `probe` has
  run. (A model that fits one machine needs no link, and may land on it.)
- **Memory before links, still.** Losing a machine can leave a faster ring than
  before, because the planner takes the larger machines first (see the
  benchmark above).
- **A hop's transport is settled when the hop comes up.** A pipeline brought up
  while a RoCE cable was out has that hop on TCP for as long as it runs, also
  after the cable returns; the next bring-up takes the cable back. A plan made
  before a cable went still comes up, with the promised RDMA hop on TCP.

### Ring addressing

Each rank has one ring address in the hostfile. It listens there, and one neighbour
dials it. For any number of ranks `serve` takes that address from the route table
`probe` wrote: the node's end of the pinned route between it and the node of the
rank that dials it. Which rank that is depends on the transport:

| Transport | Rank r dials | So rank r's address is its end of the route to |
|---|---|---|
| `mlx-ring` (the default, upstream MLX ring) | rank r+1, and the last rank dials rank 0 | rank r-1 (rank 0: the last rank) |
| `auto`, `tcp`, `roce` with three ranks or more (`PipelineGroup`, `OMARCHY_RANK_TRANSPORT`) | rank r-1 | rank r+1 (the last rank: rank r-1; nothing dials it) |

With two ranks each is the other's only neighbour. When the dialling rank runs on the
same node, the route to the other neighbour's node is used.

So three machines cabled in a row, in rank order along the cables, get the cables'
addresses with no flag. The MLX ring also has a hop from the last rank to rank 0, and
the two ends of a row share no cable: that hop is on the pinned route between them,
which is the network. `PipelineGroup` has no such hop.

Every rank after rank 0 polls rank 0's engine, and the gateway calls it. Rank 0's ring
address is its end of one route, which a machine further along cannot always reach, so
each of them is given rank 0's end of its own pinned route to rank 0's node. One with
no measured route to it (a node added since the probe) is given rank 0's first address
that answers from the machine running `serve`.

A pair the table does not hold (no `probe` yet, a node added since) falls back to the
node's first address that answers, as before. A pair it holds with no route that
carried traffic both ways stops `serve` before any rank starts: run `probe` again, or
give the address. With `--links PATH` the file must hold the pair.

`--ring-ip NAME=IP` sets a node's address by hand and wins over the table (a Wi-Fi
address for a laptop with no Ethernet, for example). An address given by hand for rank
0's node is also where the other ranks and the gateway reach its engine.
The ring carries one 16 KB activation per token per hop, so a slow link costs
milliseconds, not seconds.

Which rank dials which was read from the two backends' sources: upstream MLX
`mlx/distributed/ring/ring.cpp` at the pinned commit (`connect_to = (rank + 1) % size`)
and `roce_distributed.connect_pipeline_group` here (`hosts[rank - 1]`).
`tests/test_serve_ring_links.py` holds the addresses `serve` picks against those two
rules and a route table, for every order of three machines in a row, and
`tests/test_ring_failover.py` for a closed ring of three. No machine has run a ring with
addresses picked this way.

### Wire format

`--rank-env MLX_OMARCHY_WIRE_DTYPE=<fp32|bf16|int8>` negotiates one codec for
every activation the ring moves - each pipeline boundary's `send`/`recv_like`
and the hidden-state `all_gather` (`omarchy_cluster/wire.py`). Every rank gets
the same `--rank-env` line from `serve`, so they always speak one format; a
rank refuses an unknown value before it loads its layers. The default `fp32`
is today's unmodified exchange. `bf16` halves the bytes to 8 KB a hop and sits
in the same rounding class the MTP tap path already puts on the wire. `int8`
is labelled lossy: per-32-element affine (one fp16 scale per group, the MXFP
family's granularity) at 34 bytes a group - 8.5 KB a hop for an 8192-wide
hidden state - with a group error bounded by half a scale step plus fp16 scale
rounding. The shared-token gather is bound before the codec installs, so token
ids always cross the ring as float32.

### Chunked prefill

A prompt crosses the ring one forward at a time: each stage waits for the one
before it, so with N stages a stage is busy 1/N of the prefill. Cutting the
prompt into chunks overlaps the stages: stage s works on chunk c while stage
s+1 works on chunk c-1. With N equal stages and K chunks the prefill falls from N
stage-times to (N + K - 1) / K of one.

`--rank-env MLX_OMARCHY_PREFILL_CHUNK=<on|N|off>` sets it for every rank
(`omarchy_cluster/prefill_schedule.py`): `on` is 32 tokens, `N` a token count,
and the default is off, which leaves mlx-lm's own prefill step alone. A rank
refuses an unreadable value before it loads its layers, since every rank has to
forward the same number of tokens at a time. Pass it in the shared `NAME=VALUE`
form: a per-rank `RANK:NAME=VALUE` that differs between ranks misaligns the
ring's collectives, and nothing checks for it. It is opt-in because a chunk
changes the order of the prefill's accumulations, so greedy ids can differ from
a one-pass prefill, and because each chunk pays its own synchronisation: on a
part whose fence cap is already high, a small chunk can cost more than the overlap
returns. Choose the number from measured stages, not by default:

    omarchy-cluster bench --combine R0.json R1.json ... --hop-ms 1 --chunk 32 --chunk-overhead-ms 50

adds a `chunked` object (`prefill_s`, `bubble`, `speedup` against one pass) to the
combined report. The estimate treats a hop as a latency and a chunk's overhead as
a constant per stage, so it is a model of the schedule, not a measurement of the
fleet; `python -m omarchy_cluster.prefill_schedule` prints the sweep on fixed
synthetic stages.

The overhead is the one number the stage reports cannot give. Measure it instead of
guessing it: run the ring once with `MLX_OMARCHY_PREFILL_CHUNK=N` (any N below the
prompt) and give the prefill wall you measured, in seconds, to the same command:

    omarchy-cluster bench --combine R0.json R1.json ... --hop-ms 1 --observe 32=1.84

`--observe` (repeatable) adds an `autotune` object: `fit` is what every forward pays
whatever its size (`chunk_overhead_s`, with `spread_s` when you gave several walls,
and `clamped` when a wall was outside what the model can express), and `best` is the
chunk size with the shortest modelled prefill among 8, 16, 32 ... and the whole
prompt, with its `speedup` over the one-pass prefill. A stage report is one forward
and already holds that fixed cost once, so the fit takes it out of the stage time
before it scales a chunk (`--chunk-overhead-ms` does not: it adds the cost on top).
The answer is the one-pass prefill, `chunked` false, unless chunking is at least 5%
faster, because a chunk changes the accumulation order. A one-pass wall is refused:
it is the sum of the stage reports whatever the overhead is. The wall must be the
ring's prefill to the first token on the same prompt length the stage reports used;
a hop left out of `--hop-ms` is booked as overhead.

Carry the answer to serve instead of copying a number between commands:

    omarchy-cluster bench --combine R0.json R1.json ... --observe 32=1.84 --save-chunk tune.json
    omarchy-cluster serve --nodes A,B,C,D --split 10,10,10,10 --prefill-chunk-from tune.json

`--save-chunk` writes the split and prompt the walls came from and the chunk `best`
picked (null when chunking does not pay). `serve --prefill-chunk-from` reads it
and passes `MLX_OMARCHY_PREFILL_CHUNK` to every rank itself, so no two ranks can
read different values: the chunk, or `off` when the record says not to chunk. It
refuses, before it stops a running serve or starts a rank, a record measured on a
different `--split` (the chunk was fitted to that ring's stage times), one it cannot
read, a serve without `--split`, an engine other than `mlx`, and a
`MLX_OMARCHY_PREFILL_CHUNK` also given through `--rank-env`. Without the flag nothing
changes: chunked prefill stays off. It stays opt-in even with a record because the
record is a model fitted to one measured wall, and a chunk changes the accumulation
order; compare greedy ids with it off and on once before relying on it.

To get the walls from a running ring, `omarchy_cluster.prefill_probe` times the
prefill through the gateway. The chunk is set when the ring starts, so each arm is
a start of the ring:

    python3 -m omarchy_cluster.prefill_probe measure --gateway http://NODE:8090 --words 1021 --chunk off --out off.json
    # restart the ring with --rank-env MLX_OMARCHY_PREFILL_CHUNK=32
    python3 -m omarchy_cluster.prefill_probe measure --gateway http://NODE:8090 --words 1021 --chunk 32 --out on.json
    python3 -m omarchy_cluster.prefill_probe compare off.json on.json

`measure` sends one-token requests and reads the engine's own prefill wall
(`timings.prefill_ms`) and the prompt length it counted (`usage.prompt_tokens`),
the median of `--runs` after `--warmup` discarded requests (the first one pays
kernel compilation). `--chunk` is how you started the ring; `--verify` (run where
`serve` ran) checks the claim against the launch record of the exact pids
`serve` wrote to `serve.json` — the gateway must be that serve's own (loopback
at its `gateway_port`, so `--verify` needs `--gateway http://127.0.0.1:PORT`), each
stage's agent is asked at its recorded port (`GET /v1/rank/status`, written by
`rank_start` from `rank<N>.launch.json`), and a dead rank, a stale record or
another ring's launches refuse rather than contaminate — a receipt's chunk is
then the ring's own statement, not the caller's. The chunked receipt carries `observe`, the `CHUNK=SECONDS` pair for
`bench --combine --observe`; a one-pass receipt carries none, since the fit refuses
a one-pass wall. `compare` reports the measured `speedup` and `saved_s`, and
refuses receipts of different prompts, a first receipt that is not one pass and a
second that is not chunked. The prompt length the engine counts includes the chat
template, so give the stage reports (`bench --prompt`) that token count, not the
word count. The receipt never names the gateway.

### Model families

The MLX engine needs a model mlx-lm can pipeline: the `deepseek_v2`/`v3`,
`glm4_moe`, `glm4_moe_lite` and `ministral3` families (mlx-lm 0.31.3's
PipelineMixin). `qwen2`/`qwen3` are not pipeline models upstream; run those on
one node (`--stages 1`).

Muse Spark Open checkpoints declare `model_type` `muse_spark`, which mlx-lm main
does not load. omarchy-mlx carries a loader in its `serve/mlx_omarchy_muse`
package (the class of mlx-lm pull request 1975, plain `mx` operations, so it runs
on Metal and Vulkan alike). Point every rank at it with
`OMARCHY_MLX_SERVE=<omarchy-mlx checkout>/serve` in the agent's environment; each
rank registers the adapter before it loads the model. Nothing changes when the
variable is unset or the package is absent.

Amazon Ergo (`model_type` `ergo`) loads the same way, through omarchy-mlx's
`serve/mlx_omarchy_ergo`. It reads the released shards as they are: the MXFP4
and MXFP8 routed experts stay packed. A rank loads only its own layers and, as
rank 0 samples for the whole split, drops what it never reads: every rank but
the first stage skips the 8.6 GB embedding and every rank but 0 skips the 4.3 GB
output head. The full MXFP4 release is 626 GB: about 9.7 GB per MoE layer (9.1 GB of it routed experts), and
every 4th layer keeps a full-context KV cache while the rest keep 512 tokens.

## llama.cpp engine

`serve --engine llamacpp` (see `omarchy_cluster/llamacpp_engine.py`):

1. It starts or reaches every rpc-server first and asks each one over llama.cpp's
   RPC protocol how much memory it has (`GET_DEVICE_MEMORY`), the heap llama.cpp
   will allocate from. `=GB` after a node overrides that budget by hand.
2. A Vulkan node's agent measures how much one process can really allocate
   (`/v1/gpu-cap`, `omarchy_cluster/vkprobe.py`): 1 GiB blocks until the driver
   refuses. Cached per boot; a heap that reports 80 GiB may stop at 63 GiB
   ([receipt](../receipts/2026-10-07-measured-placement)).
3. `place` picks the node order and how many layers stay on the gateway machine so
   the fewest layers are read from disk, then uses as few nodes as it can. Whole
   layers go in order after the first `--host-layers` (or fit-chosen) host layers;
   the last count includes llama.cpp's output-layer slot, and lm_head itself is
   pinned to the host with `-ot "^output\.weight=CPU"`.
4. The split becomes `--rpc` endpoints, `--tensor-split` weights and `-ngl`.

KV sizing charges each GGUF layer its context; a sliding-window layer (GGUF
`sliding_window_pattern`) is charged `window x 4 server slots + n_ubatch (512)`
instead, because llama-server auto mode runs 4 slots on one unified KV cache and
`serve` passes no `--parallel`. On Muse Spark Open that is 3.79 GB of KV at 32768
tokens instead of 8.32 GB
([receipt](../receipts/2026-10-15-swa-kv-reservation)).

Only the gateway machine needs the GGUF file; each RPC server receives its layers
over the network at load (`--rpc-cache` keeps them on its disk for the next
load).
