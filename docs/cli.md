# Command reference

All commands are `omarchy-cluster COMMAND` (the package installs one entry point,
`omarchy_cluster.cli:main`). The control plane is Python stdlib only; MLX is needed
only on nodes that run layers. Run `omarchy-cluster --help` for the same list.

Files the tools read and write:

| Path | Purpose |
|---|---|
| `~/.config/omarchy-cluster/token` | the cluster token agents require (HMAC-compared on every request) and remote gateway callers send as a bearer token |
| `~/.config/omarchy-cluster/hosts` | manual node list `discover` reads alongside mDNS: `name=host` or `name=host:port` lines |
| `~/.local/share/omarchy-cluster/` | `agent.log`, `gateway.log`, `rankN.log`, the installed source copy |
| `~/.local/state/omarchy-cluster/links.json` | probe's measured routes (override with `--links` / `--out`) |
| `~/.local/state/omarchy-cluster/pins` | the pinned TLS key per node (`address:port sha256`): the only endpoints the token is ever sent to |
| `~/.local/state/omarchy-cluster/serve.json` | the running serve's stage map; `stop` and `guard` read it |
| `~/.local/state/omarchy-cluster/ring-hostfile.json` | the ring addresses `serve` resolved for the running ranks |
| `~/.local/state/omarchy-cluster/rank<N>.launch.json` | one per rank the agent started: model, layers, pid, and the env the rank got (non-secret keys); `GET /v1/rank/status` serves it with liveness |
| `~/.local/state/omarchy-cluster/gpu-cap.json` | a Vulkan node's measured per-process allocation cap, cached per boot |
| `~/.local/state/omarchy-cluster/kv/` | the joint engine's slot-save dir and the agent `/v1/kv` root |
| `~/.local/state/omarchy-cluster/layer-ms.json` | fastest decode ms/layer seen per node |
| `~/.local/state/omarchy-cluster/live-env` | default `OMARCHY_LIVE_ENV` file |
| `~/.local/state/omarchy-cluster/join.log` | join's appended record: one line per joined peer with the clock time |
| `~/.local/state/omarchy-cluster/joined` | one line per node `bootstrap` installed: its name and the `address:port` endpoints this machine trusts for it |
| `~/.local/state/omarchy-cluster/left` | the `user@host` of each finished `leave`; a repeat `leave NAME` finds its target here |
| `~/.local/state/omarchy-cluster/chat.log` | one clock-stamped line per `chat` session |

## Node commands

### `install-agent [--port 8025] [--token-file PATH]`
Installs and starts the node agent as a boot-persistent daemon. Refuses a venv under
`/tmp` (it would break after a reboot). Writes the token next to the agent config.

### `bootstrap user@host [user@host ...] [--port 8025] [--token-file PATH]`
Sets up new nodes over ssh (keys only, `BatchMode`). Per node, in order: detect the OS
(Linux or macOS), check `python3` is 3.9 or newer, install Avahi on Linux when missing
(`sudo -n`; without passwordless sudo it prints the command to run), copy this package
to `~/.local/share/omarchy-cluster/src`, copy the cluster token (this machine's, or
`--token-file`), run `install-agent`, wait for `/v1/health`, and print the node's
`discover` name. A failing node is reported and the rest still run; the exit status is 1
if any failed. It overwrites the node's token file with the token it sends. It installs
no MLX.

### `join CANDIDATE [--user NAME] [--port 8025] [--token-file PATH] [--auth approved-key|one-time-code]`
The zero-setup front door (one command; `CANDIDATE` is a name from `discover`, or `user@host`).
It resolves the candidate from discover (mDNS lists the peers first; a Thunderbolt-bridged
link is just another network interface), refuses any peer that is not Omarchy Linux (its os-release names Omarchy, or `omarchy-version` runs) and names
why, then runs the same steps as `bootstrap`. The peer approves the join through `--auth`:
`approved-key` (default) means this machine's ssh key was approved once on the peer
(`ssh-copy-id`); `one-time-code` (a code typed on the peer) is not built yet and is tracked in
issue 64. Every completed join appends one line to `~/.local/state/omarchy-cluster/join.log`
with the clock time; the peer then shows up in `discover` and `status` with its memory and
pinned-route line. It writes no configuration file by hand. An empty `--token-file` is an error; the join never falls back to this machine's token when you gave a file.

### `leave CANDIDATE [--user NAME]`
Undoes a join on the peer (`CANDIDATE` as for `join`). It refuses a peer that is not Omarchy
Linux, stops and disables the peer's agent unit, removes the peer's copy of the cluster token,
drops this machine's trust record for the peer (its `joined` line, named by the peer's `hostname -s`, so `discover` stops sending it the
token), and appends one line to `~/.local/state/omarchy-cluster/join.log`. If the agent is stopped but
cannot be disabled, or its state, token or hostname cannot be read (ssh or user-bus failure), it
exits 1 and leaves the token and the trust record. Run twice, the second run changes nothing and the journal line
says `agent already stopped and disabled, token already gone`; a peer with no agent unit says
`agent not installed`. A stopped agent no longer advertises, so a successful `leave NAME` also writes the peer's
`user@host` to `~/.local/state/omarchy-cluster/left`; a repeat `leave NAME` finds its target there. The left record
is never trust: `discover` does not read it, it only names a peer that was left on purpose, and a name that was
never joined is still refused. A later `join` of the peer clears its left line. The token on this machine is the
pool's token and stays. A discovered node with no ip or host is refused by name; pass `user@host` instead.

### `agent [--port 8025] [--name NAME] [--hub URL]`
Run the agent in the foreground. Serves facts, rank start/stop and probe helpers on
its port; every request needs the cluster token. With `--hub`, POSTs a 1 s heartbeat
to the hub. The agent starts ranks with its own node's MLX Python:
`$OMARCHY_CLUSTER_PYTHON` if set, else the omarchy-mlx venv if present, else the
Python the agent runs in.

### `discover [--mdns-timeout 4.0]`
Lists nodes found over mDNS (`_omarchy-cluster._tcp`, Avahi on Linux, dns-sd on
macOS) plus any plain-text hosts-file override (`name=host` or `name=host:port`). The cluster
token goes only to trusted endpoints: this machine (loopback, port 8025; its own mDNS
advertisement is ignored), hosts-file entries (their port, 8025 if none), and nodes
`bootstrap` installed (recorded in `joined` with the address and port used then, plus the
addresses the node reported). The port in an mDNS advertisement is never used. Any other
advertiser is listed with the error `not joined` and gets no request at all, because anyone
on the network can advertise the service under any name. The client does not follow HTTP
redirects on token-bearing requests. A node whose address changed shows `not joined` until
`bootstrap` runs on it again. Pools set up before this rule need that one run per node, or a
hosts-file line. Limit: a recorded pin stays trusted until removed. Token-bearing
requests go over TLS to the key pinned for the address (recorded in `pins`), never
over plain HTTP, so a machine that takes over a recorded address (DHCP reuse) gets a
refused handshake and no token; whoever still holds the pinned key is still trusted.

### `probe [--seconds 3.0] [--out PATH]`
Measures RTT and bandwidth for every node pair and every interface route, writes
`links.json`, and pins the fastest decode-eligible route per pair. Wi-Fi and overlay
routes (Tailscale CGNAT range) are probed but never used for decode. Records for each
pair whether MCDMA (RDMA) could carry its traffic; routes stay TCP until MCDMA is
measured. A software verbs device (Soft-RoCE `rxe`, `siw`) is flagged
`soft_transport: true`; numbers over that device measure the kernel network stack.

Each route also records `thunderbolt` (both ends are Thunderbolt interfaces: a
`thunderbolt-net` device on the Thunderbolt bus on Linux, a "Thunderbolt" hardware port
on macOS) and `rdma_capable` (both ends sit on an active hardware RDMA port: a netdev
behind an ACTIVE non-`rxe`/`siw` port in `/sys/class/infiniband` on Linux, an
`rdma_en*` interface with `rdma_ctl` enabled on macOS). These two flags only label the
route. The pinned route is still the fastest measured decode-eligible one.

A Linux node also reports, for each Thunderbolt interface, the bus device it sits on
(`tb_peer`, for example `2-1`: the entry of the machine at the other end of that cable).
A machine with two cables has two such interfaces, and by default both get an address in
`169.254.0.0/16`, so the addresses do not say which interface reaches which machine.
Where the facts do, `thunderbolt` is set only on the interfaces of the cable that joins
the pair. An address pair through an interface that sits on a cable to some other machine
is recorded with `other_cable: true`: it is not decode-eligible, gets no bandwidth test
and is never pinned, even when something answers on it (with `arp_ignore` 0, the default,
the kernel carries it over another interface). A node that does not report `tb_peer`
(macOS, an older agent) is treated as before.

An address pair of one node's cable and the other node's network is recorded with
`two_links: true` when that other node is on the cable's network too: it goes out over the
cable and comes back over the network. The probe binds its source address and can get an
answer there where an engine, which binds none, gets no connection, so such a pair is not
decode-eligible, gets no bandwidth test and is never pinned or used as a control route.

An `rdma_capable` route is then proved by one small transfer each way through the two
agents (`roce_verify`), and only a verified route gets a `latency_us`; hops use the route
when that is 50 us or less. The sending agent reports two times. `write_us` is one RDMA
WRITE from its post to its completion (the shortest, when a transfer has several). The
queue pair is reliable-connected, so the completion comes once the far adapter has
acknowledged the WRITE: the link, with no software of the other host in it. `hop_us` is
the wait for the receiving agent's process to consume the chunk and write its ack back;
that process is started 0.3 s ahead and sleeps 1 ms between polls by then, so this is
mostly its sleep and how busy its host is. When both agents report `write_us`,
`latency_us` is the larger of the two directions' and `roce_ack_us` keeps the larger
`hop_us` beside it. For a direction whose sending agent does not report `write_us` its
`hop_us` is used as before, so a pair with one such agent still reads as it did:
`latency_us` in the hundreds, hops on TCP, a warning from `check-links`. The write time
has been checked against a scripted adapter only, not on the 100GbE pair.

Each pair's `tb_xdma` entry also records `cabled`: whether the two nodes are cabled to
each other, by the Thunderbolt ids both report from sysfs (`true`, `false`, or `null`
when an end reports no bus: macOS, no Thunderbolt domain, or an older agent), and the
`tb_xdma` device on each end that sysfs places at the other. Eligibility is each node's
own state; with three Macs that each hold a device, `cabled` says which two a cable joins.

### `check-links [--links PATH] [--baseline PATH] [--json] [--strict]`
Holds the links the nodes report against `links.json`. `probe` pins the fastest route
that carried traffic; when a 100GbE link or a Thunderbolt cable is down the pair is
pinned to the LAN and keeps working, and `probe` does not say that a link is missing.
This does. It reads the nodes' facts and the stored table, sends no traffic and changes
nothing. One line per check (`ok`, `warn`, `fail`, `skip`), then one line per pair saying
what its hops and its bulk transfers can ride, then `LINKS AS DISCOVERED` or
`NOT AS DISCOVERED` with the checks that failed. Exit code 0, or 2 when a check failed;
`--strict` counts a warning as a failure, and the report's `ready` says the same as the
exit code. A `--baseline` that cannot be read as a links table is a usage error (exit 1).

| Check | What it says |
|---|---|
| `facts` | Fails when a node's agent did not answer. |
| `thunderbolt-lanes` | Warns when a Thunderbolt cable to another host runs on one lane or unevenly. |
| `thunderbolt-guest` | A host on a node's Thunderbolt bus is no node that reports that id. Ok when a node that reports no ids (macOS) has a Thunderbolt route there that carried traffic; otherwise a warning. Such a node accounts for one host: with more unknown hosts on the bus than nodes that could be them, a warning names them all. |
| `addresses` | Warns when two Thunderbolt interfaces of one Linux node have an address in the same network. The node then sends what is for that network out of one of them only, and a machine on the other cable is not reached there: see [one network per cable](thunderbolt-boltlink.md#a-machine-with-two-cables-one-network-per-cable). |
| `probed` | Fails when a pair is not in `links.json` or its probe failed. |
| `route` | Fails when no route of the pair carried traffic both ways. Warns when the pinned route is Wi-Fi or an overlay. |
| `direct-link` | A link the two nodes hold between them carried traffic: both ends on the Thunderbolt bus, or both on an active RDMA port, with addresses in one subnet, or both in a `/30` or `/31`. Fails when it did not, and says so when an end has that interface in one network with another of its cables. Warns when it is not the pinned route or its ends report different speeds. |
| `rdma` | An RDMA route was verified by a transfer each way, its hop is inside the 50 us bound and it is the pinned route. A warning otherwise, with the reason: the pair's hops stay on TCP. |
| `boltlink` | A Thunderbolt cable joins the pair and `tb_xdma` can use it. Warns when the cable is there and the module, its parameters or the device are not, or when only one end sees the other. |
| `control-channel` | A pair `tb_xdma` can carry has a route off the Thunderbolt bus that answered, for the link's TCP channel. Warns when the cable is the pair's only link, or when the only route off it is Wi-Fi or an overlay. |
| `drift` | `links.json` still describes the nodes. Fails when a pinned route's address is gone from its node; warns when the cable or the RDMA port it was measured over is no longer reported. Run `probe` again. |
| `baseline` | With `--baseline`: every Thunderbolt or RDMA route that carried traffic in that table, and every pinned route, carries traffic now, and `tb_xdma` can carry the pairs it could. Fails when a link carries nothing; warns under half the speed or when a verified RoCE path is no longer one. A cable that came back under other addresses is matched by its kind and reported as carrying, with the new route named. |
| `stale` | Warns when `links.json` names a node that was not found now. |
| `connected` | Fails when the pinned routes leave the nodes in more than one group. Skipped when fewer than two nodes answered. |
| `ring` | With three or more nodes: names an order of all of them that closes a ring and its weakest hop. Warns when none closes. |

A link that dies can take with it the facts that showed it: an unplugged port is no
longer an active RDMA port, an unplugged cable leaves no host on the bus. After the next
`probe`, nothing in the facts or the table says the link was there. Save a table when
the cluster is as built and hold later ones to it:

```sh
omarchy-cluster probe --out ~/.config/omarchy-cluster/links.as-built.json
omarchy-cluster probe && omarchy-cluster check-links --baseline ~/.config/omarchy-cluster/links.as-built.json
```

Limits: a direct link is told from addresses, so cabled ports with no address, or with
addresses in different subnets, are not seen. In `169.254.0.0/16` a Thunderbolt route
counts only when sysfs names a cable between the two nodes, and any other route only
when it answered. Thunderbolt ids come from Linux sysfs and are a hint, as in
[BoltLink over Thunderbolt](thunderbolt-boltlink.md): the handshake's nonce probe is
what proves a cable.

### `status [--links PATH] [--hub URL]`
Node table: OS, chip, memory, backend, up-state, IP, pinned routes, with hub
liveness when `--hub` is given. Routes that carry the flags print `TB` and `RDMA` tags,
and each pair says whether RDMA is available and why
not (for example `rdma_ctl status: disabled`). A `ranks:` section follows when any
node's agent reports a launch record: `GET /v1/rank/status` lists each rank's
model slice, pid, liveness, and the env the rank process actually got — the keys
`--rank-env` declared plus the `MLX_`/`HK_`/`BRL_`/`HF_`/`OMARCHY_`/`GGML_`/`PYTHONPATH`
knobs it inherited or had overridden (chunk size, expert counts) — so a receipt's
launch claim is checkable on the node that runs it. Keys that look like
credentials (`TOKEN`, `SECRET`, `PASSW…`, `CREDENTIAL`, `KEY` as a word in the
name) are never recorded; keep real secrets out of `--rank-env` regardless. The record itself is
`rank<N>.launch.json` in the state dir, written at start and removed when `stop`
kills the rank; a rank that exits on its own leaves a `DEAD` row until `stop`
runs or a new launch of the same rank number overwrites it.

### `hub [--port 8030]`
The 1 Hz heartbeat hub agents POST to; answers node liveness. Open `http://HUB:8030/` in
a browser for the cluster view: one card per node (chip, memory used, load, up or out)
and the pinned route of each probed pair as a labelled edge with its measured Gb/s. The
page polls `GET /v1/topology` once a second; that JSON holds the heartbeat nodes, each
with the `facts` its agent sent (chip, OS, memory, load, cores), and the pinned links
from the hub machine's `links.json`. Like `/v1/nodes`, it needs no token. A node
appears when its agent runs with `--hub`, shows out after three missed beats, and is
ejected from the view after thirty; a beat that arrives later rejoins it.

### `stop`
Stops the gateway and every rank it started (locally and through each agent) and
sweeps the ports.

### `guard [--interval 10.0]`
Watches every node of a running serve through its agent and stops the run when a
Linux node drops under 2 GB available, a Mac's memory pressure falls under 15 percent
free or its Data volume under 20 GB, or a node stops answering. Run it on the gateway
machine. See [troubleshooting.md](troubleshooting.md#logs-and-stopping).

### `drill --node IP[:PORT] [options]`
Runs the node-loss and restart drill against a running RPC cluster (also runnable as
`python3 -m omarchy_cluster.drill`). Sends a greedy baseline completion to `--gateway`
(default `http://127.0.0.1:8020`, with `Authorization: Bearer <cluster token>`), starts a
second request and SIGKILLs the worker on `--node` (agent default port `8025`) via
`POST /v1/rpc/stop` after `--kill-after` seconds, requires the in-flight request and a
dead-worker probe to fail within `--error-deadline` seconds (not hang or return a bogus
200), restarts the worker via `POST /v1/rpc/start` (body from `--rpc-body`, default
`{"port": rpc-port}`), waits for the RPC TCP port and gateway `/health` (running
`--restart-gateway-cmd` in between when the gateway/engine must reload RPC layers), and
replays the prompt requiring matching deterministic output (ignoring per-request `id`,
`created` and `timings`). Pass `--no-restart` to verify only the clean error path, and
`--out PATH` to also save the receipt JSON. Prints the receipt JSON and exits 1 unless
every step passes.

## Model commands

### `models list`
Lists every model in the local Hugging Face cache that `place` and `serve` can load:
repo id, downloaded size, weight-file count. Exits 1 when the cache is empty.

### `models pull REPO`
Downloads a Hugging Face repo (for example `mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit`)
into the cache `place` and `serve` already read, so download then serve is two commands
with nothing between. An interrupted download (cut connection) resumes on the next pull.
A snapshot counts as pulled only when `config.json` is there and the weights are: every
shard that `model.safetensors.index.json` names (each must be a weight file), or, with no
index, at least one weight file, and all `N` files of any set named `-0000i-of-0000N`. A
half-pulled repo, or one with a malformed index, is not listed and
`place` and `serve` do not resolve it. Needs `huggingface_hub` on the machine that
downloads (`pip install huggingface_hub`).

### `place MODEL [--ctx 2048] [--links PATH] [--no-decode NAME]... [--nodes N1,N2] [--stages N] [--json]`
Checks the model fits: every stage must hold at least one layer in 90 percent of its
free memory, and all stages together must hold every layer. Prints each node's layer
cap and the per-boundary route cost. Model sizing details and KV reservations:
[placement.md](placement.md).

For [Ling-3.3-flash placement](placement.md#ling-33-flash-tppp-estimate), `--tp N` sets the
ranks per stage, `--sequences N` sets the resident sequence count, `--prefix-snapshots N`
budgets extra KDA state copies per sequence, and `--csa-index-cache reference|pooled`
selects the CSA index storage model. The report is placement-only, not a `serve` plan.

### `serve MODEL [options]`
Plans, launches a pipeline rank on each node through its token-authed agent (no
node-to-node ssh), and starts the OpenAI-compatible gateway on `:8020`. Each rank
measures its decode ms per layer at start and all ranks agree on the same split.

Engine selection:

| Flag | Meaning |
|---|---|
| `--engine mlx` (default) | pipeline the MLX model across ranks |
| `--engine llamacpp` | GGUF through llama-server on the gateway, layers spread over llama.cpp RPC servers |
| `--engine sushi` | single-host Sushi-format model (`EXL3` experts); fronts a stand-alone `sushi serve` with `--sushi`, `--sushi-model`, `--sushi-url`, `--sushi-port`, `--sushi-arg` |
| `--engine joint` | phase separation: a llama-server on another host runs prefill, its slot KV hops through the node agents, and this host's llama-server runs every decode token |

#### Speculative split across provisioned adapters

`omarchy-cluster serve MODEL --engine spec-split --spec-profile PROFILE.json` runs a split
scheduler behind the local gateway. It selects one already-running verifier deployment and,
when the calibrated cost justifies it, a compatible remote draft adapter. Request greedy
decoding with `"temperature": 0`; other sampling goes to the target's normal `/generate`.
The engine returns a completed response rather than incremental tokens.

The [synthetic profile](spec-split-synthetic.json) describes 2B/9B draft choices for a
35B target and a target-state draft for a 560B target. Its timing, capacities, and addresses
are fictional. Run the offline latency simulation without contacting any model service:

```sh
python -m omarchy_cluster.speculative_split docs/spec-split-synthetic.json synthetic/35b --simulate --tokens 128
python -m omarchy_cluster.speculative_split docs/spec-split-synthetic.json synthetic/560b --simulate --tokens 128
```

For live deployment, supply real adapters implementing the contract below. This feature does
not load model weights, start a distributed verifier, implement DSpark kernels, or convert
the existing DFlash HTTP simulator into a real backend. A reported RoCEv2 path is the
**verifier's internal fabric**: candidate traffic uses HTTP/TCP and is priced only against
the probe route for the adapter URL's actual IP, not the RoCE verbs latency. Use operator-owned
endpoints on a protected network; the scheduler does not forward client credentials.

**Calibration.** Give pre-deployment per-node `budgets` and each adapter's resident bytes,
a measured `links` table in `probe` format, and an already deployed verifier ring in `nodes`
(the last node is the reachable adapter leader). `decode_ms` and `verify_ms[width]` are warm
target-only and batched verifier service times, respectively, including internal PP/TP
transport but excluding the scheduler's HTTP network legs. Match each draft's `verifier`
ID, target model, tokenizer revision and optional `state_format` exactly. Each width supplies
a `draft_ms` and `accepted_prefix_counts` histogram (entry `i` counts rounds that accepted
exactly `i` proposed tokens). Use comparable prompt lengths and workload; set `prompt_tokens`
to the calibrated upper bound and `prompt_wire_bytes` to the corresponding wire budget.
`state_wire_bytes` is the encoded verifier state size, and setup costs account for extra
adapter setup/finalization versus direct decoding. The model prices a bonus/correction token
on each ordinary round and compares against native target-only generation. Live requests
stay on one verifier session; two consecutive observed slow rounds switch the remainder
to target-only decode. Simulation reports seeded mean/p95 latency against a target-only
baseline, not measured throughput or TTFT.

**Adapter contract.** Endpoints use JSON POSTs. Treat sessions as isolated and expire abandoned
ones. Do not retry a mutation after a lost response.

| Adapter / path | Request and reply |
|---|---|
| Target `/generate` | Normal cluster engine request and reply. Provides the target-only path, including non-greedy sampling. |
| Target `/spec/start` | Receives `model`, the original gateway `request` (messages or text, greedy settings, and output budget), and nullable `state_format`. Prefills once using the same tokenizer/template as `/generate`; returns an opaque `session`, `prompt_ids`, and any requested encoded `state`. |
| Draft `/spec/draft-start` | Receives `draft`, `target`, `prompt_ids`; returns its own opaque `session`. |
| Draft `/spec/propose` | Receives `session`, `width`, the previous round's authoritative `committed` delta (empty initially), and optional verifier `state`. Roll back rejected draft KV and reconcile that delta before returning exactly `width` candidate token IDs as `tokens`. |
| Target `/spec/verify` | Receives `session` and candidate `tokens`. Run one batched greedy verification, then **commit only** the longest matching prefix (`accepted`) and one authoritative `next_token` (correction or bonus). The reply includes optional next `state` and `stop`; when stopping, the next token is optional. Use the deployed target's own EOS rules. |
| Target `/spec/finish` | Receives `session` and `remaining`. Decode that many additional tokens greedily on the **same** KV session (or stop earlier at EOS). Return target-detokenized text and standard `/generate` usage for the entire completion, including previously committed tokens. |
| Both `/spec/close` | Receives `session`; releases resources. Also expire sessions if a client disconnects or loses the open reply. |

MLX pipeline flags:

| Flag | Meaning |
|---|---|
| `--split N0,N1[,...]` | layers per rank, rank order; rank 0 samples and runs the last layers |
| `--nodes N1,N2[,...]` | with `--split`: the nodes in rank order, any number of ranks, no placement search |
| `--ring-ip NAME=IP` | address neighbours use to reach a node (repeat); for that node it replaces the address taken from the route table |
| `--links PATH` | the route table the ring addresses come from (default `links.json`): see [ring addressing](placement.md#ring-addressing) |
| `--rank-env NAME=VALUE` | environment variable for every rank (repeat) |
| `--python-mac` / `--python-linux` | rank interpreter per OS |
| `--rank-pythonpath PATH` | extra `PYTHONPATH` for ranks |
| `--stages N` | require exactly N stages for automatic placement; report no plan rather than using fewer |
| `--no-decode NAME` | never put the decode tail on this node (repeat) |
| `--no-fit-check` | skip the 90 percent free-memory fit check |
| `--gpu-turn MINUTES` | wrap Linux ranks in `~/bin/gpu-turn` (a site-specific GPU-queue wrapper, Linux nodes only) |

llama.cpp flags (`--engine llamacpp`):

| Flag | Meaning |
|---|---|
| `--llama-server PATH` | llama-server binary (default `llama-server`) |
| `--rpc-node NAME` / `NAME=GB` / `HOST:PORT` / `HOST:PORT=GB` | an RPC node started by its agent, with an optional GB budget, or one started some other way |
| `--rpc-node-port 50060` | agent-started rpc-server port per node |
| `--rpc-binary NAME=PATH` | rpc-server binary for a node |
| `--rpc-env NAME=KEY=VALUE` | environment variable for that node's RPC server |
| `--rpc-threads NAME=N` | CPU threads for that node's RPC server |
| `--rpc-cache` | RPC nodes keep received layers on disk for the next load |
| `--host-layers N` | keep exactly N layers on the gateway machine, nodes in the order given |
| `--llama-arg=ARG` | extra llama-server argument (repeat). Write the `=`: an argument starting with `-` is otherwise read as a `serve` option. Example: `--llama-arg=--no-warmup --llama-arg=-fa --llama-arg=on` |
| `--max-concurrent N` | requests the gateway passes to the engine at once (default 4); more wait up to 10 minutes, then get HTTP 503 with `Retry-After`. k above 1 runs only while the gateway's measured completion throughput (tokens per wall second) stays above the floor (154.63 tok/s, `receipts/2026-11-12-concurrent-serving`); below it the gate switches off and requests queue one at a time. llama.cpp batches them in its slots; the MLX ring runs one at a time |
| `--adaptive-concurrency` | gateway sizes concurrency by the Little's-Law queued share and throughput elasticity instead of the fixed floor (`OMARCHY_ADAPTIVE_CONCURRENCY=1`; [workbook-144-host-path-concurrency.md](workbook-144-host-path-concurrency.md)) |
| `--no-prompt-prefix-hash` | gateway keeps prompt-prefix SHA-256 hashing in-process instead of the worker process (default on; `OMARCHY_PROMPT_PREFIX_HASH=0`) |

Joint flags (`--engine joint`, phase separation):

|| Flag | Meaning |
|---|---|
| `--prefill-url URL` | base URL of the prefill llama-server (required). Start it on the prefill host with `--slot-save-path DIR`, the same model and the same `-c` |
| `--prefill-kv ENDPOINT` | where the prefill server's slot dir is reachable (required): `local[=DIR]` when both servers share this host, or `HOST:PORT` of that node's agent |
| `--kv-dir DIR` | this host's slot dir; the decode llama-server gets it as `--slot-save-path` (default `~/.local/state/omarchy-cluster/kv`) |
| `--joint-slot N` | the slot used on both servers (default 0). Keep other clients off it |
| `--joint-kv-name NAME` | the slot file name inside the kv dirs (default `joint-kv.bin`) |

A remote prefill server's `--slot-save-path` must be the node agent's kv
directory (`~/.local/state/omarchy-cluster/kv` on that node); the engine moves
the file with `GET`/`POST /v1/kv` over the agent's pinned TLS + cluster token.
`serve` starts the decode llama-server itself on `engine-port + 1`, keeps its
own GPU backend (no `-dev none`), and warns when the prefill server's `/props`
names a different model. Each `/generate` reply carries a `telemetry` object:
the SHA-256 of the decoded token ids, TTFT, decode tok/s, total time, per-node
memory facts, errors, the KV hop's throughput (`lan_mbps`, `null` on a loopback
copy), the SHA-256 of the KV that crossed the hop (`kv_sha256`) and whether the
destination confirmed that digest (`kv_sha256_ok`; `null` when the hop reports no
digest - a node agent from before the digest, or a transport that does not
report one), and power (`null` — no agent power probe exists yet). The
engine runs one joint request at a time; the slot file is shared state.

iPhone node flags: `--ios-bundle`, `--pm3`, `--phone-cap-gb`, `--rpc-layers`,
`--rpc-port`. See [ios/README.md](../ios/README.md).

Gateway flags: `--port 8020`, `--engine-port 8031`, `--ctx 2048`, `--links`,
`--no-decode`. The engine starts llama-server on port `engine-port + 1` (8032 by
default).

### `chat [--gateway URL] [--model ID] [--max-tokens 256] [--system TEXT]`

A terminal chat with a running `serve`. It sends the whole conversation to
`POST /v1/chat/completions` on the gateway (default `http://127.0.0.1:8020`)
with the cluster token if this machine has one, prints each reply, and then the
gateway's `tokens_per_s` when the engine reports it. Replies stream into the
terminal as SSE delta chunks; a gateway (or engine) that answers without
streaming prints the whole reply at once. `chat` names no `temperature`, so the
engine decides: greedy, or the model card's sampling when the model's adapter
names one (Amazon Ergo). The gateway itself accepts `temperature`, `top_p` and
`seed` (the gateway API below). `/reset` clears the history; `/exit`, `/quit`
or end of input leave. A request that fails — including a 200 reply with an
unexpected body — prints the error and leaves the conversation as it was.
It keeps no history or memory files; each session appends one clock-stamped
line to `~/.local/state/omarchy-cluster/chat.log`.

### `app`

Shows models cached on the gateway and only offers models advertised by its
`/v1/models` endpoint for chat; downloading a model does not switch a running
engine. Start `serve` with a downloaded model before using it. Requires GTK 4 and
PyGObject on the desktop; a venv launch re-enters with `/usr/bin/python3` so distro
PyGObject remains visible. Run `omarchy-cluster app --install-launcher` once to
install a desktop entry in the user's XDG applications directory.

## Gateway API

- `GET /models` lists the models this gateway can serve (the same cache `models list`
  reads): repo id, bytes and weight-file count per repo.
- `POST /models/pull` with `{"repo": "org/name"}` downloads a model into the cache
  `place` and `serve` read (the `models pull` path). A bad repo id or body answers 400;
  a failed download answers 502 and the next pull resumes it.
- `POST /v1/chat/completions` serves OpenAI chat completions; the MLX engine applies the
  model's chat template to `messages`. Add `"timing": true` for per-step ring wait
  and compute times. Sampling: The gateway accepts `temperature` (0-2), `top_p` (0-1] and an integer `seed`; 0 is greedy; absent is greedy too, except on a model whose omarchy-mlx adapter names its model card's sampling (Amazon Ergo: temperature 1.0, top_p 0.99), which the MLX ranks then use with the request's top_p and seed. The llama.cpp engine and the MLX ranks sample; Sushi answers a sampled request with an error. With a seed, the MLX ranks give the same text for the same placement; a different placement (whole or split) can give different text, because chips differ in the last bits (receipt: `receipts/2026-11-14-seeded-split/`). On the MLX ranks, rank 0 is the only rank that samples (from one seeded key, then it all_gathers its token), so a split run needs no sampling-state agreement. On the MLX ranks with `0 < top_p < 1`, the nucleus is taken within the 4096 likeliest tokens and renormalised there (the nucleus is almost always far smaller; the exact full-vocabulary sort was measured at 13x greedy in #97); probabilities outside that set are dropped, so this is not full-vocabulary nucleus sampling even when the whole nucleus would fit inside 4096. An omitted `top_p` or `top_p = 1` bypasses the cap entirely.
- `POST /v1/completions` with `"raw": true` and a `prompt` string skips the template:
  the engine tokenizes exactly that text, without adding special tokens, and both
  ranks get the same ids. The engine adds no beginning-of-text token, so a raw prompt
  must carry its own (a Muse Spark Open prompt begins with the literal text
  `<|begin_of_text|>`; to end on the answer channel, end the prompt with
  `<|start|>assistant to=user<|message|>`).
- `GET /status` reports the live split, measured ms per layer, contention events, and `running`, the requests the gateway has in flight at the engine.
- Engine errors come back as HTTP 502 with the engine's message.
- `POST /score` on the engine port (8031) runs one teacher-forced forward over the
  given text or token ids on every rank and returns rank 0's per-token negative
  log-likelihood for comparing settings on a loaded ring.

Callers on the gateway machine need no token. A client on another machine must send
`Authorization: Bearer <cluster token>` (the contents of `~/.config/omarchy-cluster/token`)
and gets HTTP 401 without it. `/health` is open to everyone.

Point an OpenAI-compatible client at the gateway and set its temperature to 0. With LiteLLM
on another machine, put the cluster token in `api_key`:

```yaml
model_list:
  - model_name: local-cluster
    litellm_params:
      model: openai/mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit
      api_base: http://gateway-node:8020/v1
      api_key: <cluster token>
```

```sh
litellm --config litellm.yaml --port 4000
curl -s http://127.0.0.1:4000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local-cluster","messages":[{"role":"user","content":"hi"}]}'
```

## Environment switches

- `OMARCHY_CLUSTER_PYTHON` selects the rank interpreter an agent uses.
- `OMARCHY_LIVE_ENV` names a file of `NAME=VALUE` lines each rank applies before every job
  (default `~/.local/state/omarchy-cluster/live-env`), to run the same prompts with a
  route flag off and on.
- `OMARCHY_MLX_SERVE` names an omarchy-mlx `serve` directory whose model adapters are
  registered before a rank loads a model (Muse Spark Open). Nothing happens when
  unset or absent.
- `MLX_OMARCHY_HANG_NO_PROGRESS_NS` sets the Vulkan watchdog budget; the agent sets it
  to 120 s for every rank unless already set (see
  [troubleshooting](troubleshooting.md#vulkan-watchdog)).
