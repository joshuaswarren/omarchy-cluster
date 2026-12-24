# Troubleshooting and limits

## Logs and stopping

- Logs live in `~/.local/share/omarchy-cluster/`: `gateway.log` on the gateway
  machine, `rank0.log` / `rank1.log` / ... on each node, `agent.log` for the agent,
  `llamacpp-engine.log` for the llama.cpp engine, `joint-engine.log` and
  `joint-decode-llama.log` for the joint engine.
- `omarchy-cluster stop` stops the gateway and every rank and sweeps the ports.
- `omarchy-cluster guard` polls memory and stops the run when a Linux node has
  under 2 GB available, a Mac has under 15 percent memory pressure-free or
  under 20 GB on its Data volume, or a node stops answering. Run it on the
  gateway. A polling guard cannot guarantee that a node will avoid an OOM.

## Vulkan watchdog

A Vulkan rank whose GPU queue waits on a long ring operation can trip the
omarchy-mlx watchdog, which throws when a timeline wait makes no progress for 10 s
by default. A 256-token prefill over 62 layers on five machines takes about 40 s,
and the first pipeline stage waits for all of it. The rank launcher therefore sets
`MLX_OMARCHY_HANG_NO_PROGRESS_NS` to 120 s for every rank unless you set it
yourself; the first wait in a process fixes the value, so it has to be in the
rank's launch environment.

## Vulkan out-of-device-memory on small nodes

`place` sizes stages from free memory only and cannot see the driver's real
allocation ceiling. On a 16 GB M1 on Omarchy, DeepSeek-Coder-V2-Lite-4bit
(8.8 GB) failed to load whole with a Vulkan out-of-device-memory error once mlx
held 8.07 GB, with 5 GB of RAM still available (2026-10-11,
[receipt](../receipts/2026-10-11-single-host-baseline)); an earlier note put the
failure at about 8.5 GB on the 2026-10-06 build. The driver reports a 16.2 GB
heap, about twice the usable size. Give such a node fewer layers with `--split`.

Related: one Honeykrisp process maps at most about 63 GiB whatever the node has.
Give a bigger laptop two rank processes (`--nodes` with the node twice) or, on the
llama.cpp engine, two rpc-servers on two ports with `=GB` budgets each
([placement](placement.md#multi-rank-on-one-node)).

On Linux the kernel can also cap one process's GPU memory below free RAM: the
driver's `gpu_memory` sysfs file (`/sys/class/drm/renderD128/device/gpu_memory`)
reports `client_limit` (the kernel's `client_mem_limit_pct`, 50% of RAM by default)
and refuses an allocation once the client holds that much, with the same
out-of-device-memory error. The rank and the measured split now budget against
`client_limit` less what the process already holds, so a node is placed layers that
fit the real ceiling; before that cap, a Linux node with plenty of free RAM could
still be placed more layers than the driver would ever admit.

## Quantization limits on the Vulkan backend

Receipts on these nodes cover 2-bit (Muse Spark Open 2-bit mixed: 2-bit experts,
4-bit attention and embedding) and 4-bit models. 5-bit and 6-bit MoE checkpoints
have failed on these nodes. If a load dies in a quantized kernel, try a different
bit width before anything else.

## GPU contention

Other GPU work on a Mac can slow that node's decode several-fold (a measured case:
about 46 to about 22 tok/s). `GET /status` reports contention events. The split
itself cannot be stolen by a burst (the chooser keeps the fastest ms/layer ever
  seen). If a driver update or a new resident app slows a machine for good,
delete `~/.local/state/omarchy-cluster/layer-ms.json` and restart `serve`.

## Ring and rank failures

- `ring connection to a peer was lost` in a rank log means another rank died or a
  node dropped; check the peer's rank log and `guard`'s stop reason. One GPU hang
  took a whole run down in the full-62 receipt (a display-session restart
  correlated with the hang; cause not proven).
- Every rank must reach its neighbours at one address. If a node's first interface
  is not the reachable one (Wi-Fi laptop, multiple NICs), set `--ring-ip NAME=IP`.
- A node may run several ranks (own ring port each: 52100, 52101, ...), but all
  its layers must fit its free memory together.

## A RoCE hop that runs over TCP

With `OMARCHY_RANK_TRANSPORT=auto` a hop that cannot bring up RoCEv2 runs over TCP. Both of its
ranks say so in their `rankN.log`:

    this hop runs over TCP, not RoCEv2 (local=ready, peer=shim register failed: -1)

`local` is the machine whose log it is and `peer` the one at the other end. `ready` is an end that
found nothing wrong. With `roce` the ranks end instead, and the error has the same two reasons.
When only one rank of a hop was started with `roce`, the other ends too, whatever it was started
with: `the other rank requires RoCEv2, and it did not come up` for `auto`, `peer required roce
while local forced tcp` for `tcp`.

| Reason | What it means |
|---|---|
| `no RoCE shim available` | `libroce_shim.so` is not there, does not load, or could not open an RDMA device. Build it with `tools/build-roce-shim.sh`, or name another path in `OMARCHY_ROCE_SHIM`. If it is there, check the driver. |
| `shim register failed: N` | The device opened and the driver refused the buffer. MelonDMA did this on 2026-12-23 while macOS listed it as enabled ([receipt](../receipts/2026-12-23-studio-spark-roce-melondma-0606/README.md)). |
| `no RoCEv2 GID entry` | The port has no IPv4 address in its GID table. Give the Linux port its address; on the Mac set `MELONDMA_LOCAL_IP` ([guide](m1-rdma.md#2-the-dext-does-not-arp)). |
| `peer buffer A mismatches local B bytes` | The two ranks were started with different `max_bytes`. |
| `shim connect failed: N` | Both ends were ready and the queue pair did not come up. |
| `tcp requested` | The other rank was started with `tcp`. |

For a Mac with MelonDMA and a DGX Spark, `python3 -m omarchy_cluster.melon_pair check PAIR.json` tries the
first three on both ends before a model is loaded. A hop keeps its transport for as long as it runs:
after the fix, start the model again.

### What `melon_pair check` refuses, in its own words

Every probe prints one line and names its subject; these are the refusals and what to do about each
([0.606 and the path MTU](m1-rdma.md#3-path-mtu-above-1024-failed-before-0606) is the driver gate's story).

| `melon_pair check` says | What it means, what to do |
|---|---|
| `com.melondma.rdma.dext is not activated and enabled: …` | macOS lists the extension but it is not the live one (a pending uninstall, a reboot owed, a user approval owed). Reboot if one is owed, approve it, and check that only one copy is enabled. |
| `com.melondma.rdma.dext 0.554: a path MTU of 4096 needs 0.606 or later` | The live driver predates the path-MTU fix. Update MelonDMA on the Mac to 0.606 or later, or keep the pair at path MTU 1024. |
| `enp1s0f0np0 has no address 169.254.x.x` | The Linux port the pair file names does not carry the RoCE address. Add it (`ip addr add …/30 dev …`) or fix the pair file's `roce_ip`. |
| `enp1s0f0np0 has no link: the port is down, or the cable is out` | The address survived but the carrier did not. Reseat the cable; the address alone is not enough. |
| `enp1s0f0np0 reports MAC 02:…:ff; MelonDMA is configured to send to 02:…:2` | The port's hardware address differs from the pair file. Either the file is stale after a port change (re-run `probe`) or the wrong interface is cabled. |
| `enp1s0f0np0 has MTU 1500; a path MTU of 4096 needs 4192 or more` | The port MTU must cover the path MTU plus the header overhead. Raise the port MTU to the named least. |
| the Mac answers no ARP: run `sudo ip neigh replace <ip> lladdr <mac> dev <iface> nud permanent` | Linux will not resolve a GID-only peer, so the neighbour entry must be pinned. Run the printed `ip neigh replace` command. |


## macOS Local Network permission (Sequoia and Tahoe)

A `cluster-agent` launched over SSH runs in the launchd context, which has no
Local Network permission, and a daemon cannot answer the privacy prompt. Its ring
connects to LAN peers then fail with errno 65 ("No route to host") while the peer
itself is fine. Workaround: approve the agent binary once under System Settings >
Privacy & Security > Local Network (or launch it once from a GUI session and answer
the prompt there); the grant then covers the SSH-spawned launches. Linux peers that
serve ranks also need the ring ports open: `ufw allow 52100:52110/tcp`.

## Prompts and templates

- The MLX engine applies the model's chat template to `messages` and to `prompt`.
  Send `"raw": true` with a `prompt` string to `/v1/completions` to skip the
  template; the engine adds no beginning-of-text token, so the raw prompt must
  carry its own.
- Muse Spark Open reasons before it answers unless the prompt ends on the answer
  channel (`<|start|>assistant to=user<|message|>`); rendered examples live in
  [receipts/2026-10-16-muse-spark-llamacpp-rpc/prompts](../receipts/2026-10-16-muse-spark-llamacpp-rpc).
  With the reasoning channel left open, the receipt's model looped to its token
  limit. Treat long restatements as a soft loop and force the answer channel.
- llama-server warm-up reads every expert of a mixture-of-experts model; the
  receipt runs pass `--llama-arg=--no-warmup`. Remember `=` in `--llama-arg=`.

## Joint engine (`--engine joint`)

- `... needs --slot-save-path for slot save/restore`: the prefill or decode
  llama-server was started without `--slot-save-path`; `/slots/N?action=save`
  answers 400 then. On the decode side `serve` passes it itself. On the
  prefill host point it at that node's agent kv dir
  (`~/.local/state/omarchy-cluster/kv`) so `/v1/kv` can reach the file.
- A `transport` error naming the agent means the pinned-TLS fetch to
  `--prefill-kv HOST:PORT` failed — check the pin (`pin` / `bootstrap`), not
  the llama-server. A missing file answers 404.
- Both servers must load the same GGUF and `-c`; `serve` warns on a `/props`
  model-name mismatch but cannot see the remote context size.
- Requests serialize on one slot file. If decode stalls, look for another
  client on the same slot or a stale `joint-kv.bin`.

## Loading

- Each node loads only its own layers from its Hugging Face cache: download the
  model on every node first (`hf download ...`). The llama.cpp engine is the
  exception: only the gateway needs the GGUF, and `--rpc-cache` lets RPC nodes
  keep their received layers for the next load.
- Load over one slow link dominates: a 156.8 GB model over one 2.5 Gb/s link took
  about 1055 s. Plan around the slowest node's link.
- The venv must persist: the agent starts from it at every boot, and
  `install-agent` refuses a venv under `/tmp`.

## Comparing settings

Two switches help on a loaded ring (see [cli.md](cli.md#environment-switches)):
`OMARCHY_LIVE_ENV` applies `NAME=VALUE` lines to every rank before each job, and
`POST /score` on the engine port returns rank 0's per-token negative
log-likelihood for one forward, a teacher-forced check that needs no generation.

## Two-node proof kit

The two-machine split proof lives in
[receipts/two-node-proof-kit](../receipts/two-node-proof-kit); its README is the
run recipe. These are the first-run blockers an outside tester hit (2026-11-21,
#128) and how the kit now behaves:

- Verify the kit before anything else: `cd receipts/two-node-proof-kit && sha256sum -c --strict kit.sha256` prints one `OK` line for each of the four kit files, and the preflight form above exits 2 with `CHECKS <n>` on a bare host — re-run outputs are recorded in [troubleshooting-receipt-20261122.md](../receipts/two-node-proof-kit/troubleshooting-receipt-20261122.md).
- The verifier checks that the three arms agree with each other, not that they reproduce our reference token digest. An outside tester whose hardware produces different tokens still passes; `combine.json` reports `matches_reference` per arm so a run that also matches ours stays visible.
- The two hosts must run llama.cpp builds from the same upstream commit. The kit records each host's `llama-server --version` into `llama-version.txt` and the verifier fails when they differ — a mismatched pair used to fail deep inside the run.
- Run the preflight before a real arm: `./two-node-proof.sh --check mac SOURCE GGUF OUT LLAMA_SERVER TLS M2_IP RPC_SERVER SPARK_IP` prints one PASS/FAIL line per prerequisite and exits 2 with `CHECKS <n>` when items fail, 0 when clean, and creates no run directory. All arguments are positional; nothing is read from the environment except the optional `SOCAT` override.
- The Mac certificate needs both SANs, `san=DNS:cluster-m2-rpc,IP:$M2_ADDR`: a cert with only the IP SAN stops the first arm at hostname mismatch ([secure RPC](secure-rpc.md)).
- Both hosts need socat with OpenSSL: `socat -V | grep WITH_OPENSSL`. A missing socat used to exit the preflight silently.
- macOS has no GNU `realpath -m`; the script resolves paths in Bash, so plain `realpath` calls must not come back.
- The model is the exact `Qwen3-1.7B-Q4_K_M.gguf` (1.3 GB, keep 2 GB free); the Mac's `/tmp` is a tmpfs, so the model there costs RAM. Reserve ports 24820, 24831-24832 and 24860-24864.

## Trust model

The agent control plane (:8025) is TLS with pinned keys, guarded by one shared
cluster token. The gateway (:8020), the engine and the rank ring are plain HTTP
on your LAN: a homelab trust model with no per-user auth. A node slowed by other
GPU work is detected and reported, not preempted. The MLX ring engine runs one request at a time and queues the rest. The
llama.cpp engine serves concurrent requests in llama-server's slots (see the README).
When all `--max-concurrent` gateway slots stay busy for 10 minutes, a request gets
HTTP 503 with `Retry-After`: retry it.
