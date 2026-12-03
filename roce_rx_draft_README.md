# RoCEv2 RDMA RX steering draft — MelonDMA dext

**Status: DRAFT for review by the melondma crew (w9S). NOT applied. Nothing in
`Sources/` is touched by this file set — apply by hand after review.**

## Symptom this fixes

Spark (mlx5_core, ConnectX-7) initiator RDMA WRITEs to the Studio MelonDMA
responder QP hang in hardware retry; the Studio NIC rx counter stays flat
(frames dropped before QP matching). Source check: `MlxRegs.hpp` defines the
whole ingress machinery — `CREATE_TIR 0x900`, `CREATE_TIS 0x912`,
`SET_FLOW_TABLE_ROOT 0x92f`, `CREATE_FLOW_TABLE 0x930`,
`CREATE_FLOW_GROUP 0x933`, `SET_FLOW_TABLE_ENTRY 0x936` — with **zero call
sites** in `Sources/`. The dext never arms an ingress flow table, so inbound
RoCEv2 frames have no rule steering them into a QP.

(Internal loopback passes because self-paired loopback does not traverse the
ingress flow path. A Studio-as-initiator run passes because its only ingress
traffic is responder ACK demux.)

## What mlx5_core does on Linux (the shape to mirror)

At RoCEv2 QP creation: allocate a transport domain → create an RDMA RX flow
table on the port's `nic_rx` root → create a match rule on (UDP destination
port 4791, DQPN — optionally the GID) → attach a TIR of type `TRANSPORT` bound
to the QP → `SET_FTE` with `flow_source = RDMA_RX`.

## Draft sequence (all via `MlxCmd::Exec`, opcodes already in `MlxRegs.hpp`)

Once per device (after `MlxEnableVportRoce`, before the first QP):

1. `SET_FLOW_TABLE_ROOT` — root FT for `nic_rx` (table type 0), `sw_owner = 1`.
2. `CREATE_FLOW_TABLE` — level 0, log size 1 (one rule per responder QP; grow
   as needed).
3. `CREATE_TIR` — type `TRANSPORT`, minimal TIR (no inline, no RSS: one QP per
   rule). **Open question OD-1:** whether this dext's HCA init already exposes
   a transport domain handle; mlx5 needs one in `TRANSPORT_DOMAIN` inside the
   TIR. If not, add the alloc-transport-domain opcode to `MlxRegs.hpp` first.
4. Per responder QP at RTR (hook: end of the `INIT2RTR` branch in
   `MlxQP.cpp`, after `mlxEncodeRocePrimaryPath` succeeds):
   a. `CREATE_FLOW_GROUP` on the FT matching `outer_headers.udp_dport == 4791`
      **and** the RDMA destination QP number carried in the misc parameters.
   b. `SET_FLOW_TABLE_ENTRY` — `flow_source = RDMA_RX`, destination type `TIR`
      with the TIR number from (3). One FTE per responder QP; store the FTE id
      on the shim ctx so `close` issues `DELETE_FLOW_TABLE_ENTRY`.

## Integration points

| hook | file | what |
|---|---|---|
| device init | `Sources/MlxPCIDriver.cpp` after `MlxEnableVportRoce` | steps 1–3 once |
| responder QP RTR | `Sources/ib/MlxQP.cpp` `INIT2RTR` success path | step 4a/4b per QP |
| QP destroy / shim close | `roce_shim_close` / QP destroy path | `DELETE_FLOW_TABLE_ENTRY` |

## Open questions for the crew

- **OD-1** transport-domain opcode/handle (mlx5 `ALLOC_TRANS_DOMAIN` class).
- **OD-2** exact `flow_source` constant for the RDMA_RX domain — verify against
  the kernel `mlx5_ifc` header rather than trusting this draft.
- **OD-3** whether the TIR must also appear in the demux level mlx5_core builds
  (DQPN rule inside the *RoCEv2 demux* FT) or whether a `nic_rx` root FT with
  the dport+DQPN rule is sufficient on this firmware (T8152 module 1134,
  is_no_peer).
- **OD-4** fallback: if `CREATE_TIR` is refused, try a `SET_FTE` with
  `action = FORWARD_TO_VPORT` into the kernel-managed demux as an interim
  (requires the port to have a kernel netdev — it does not here, en24 detaches
  when the dext takes the port).

## Cheaper interim (no dext change)

Until this lands, a Spark-initiated hop can run with the STUDIO as initiator
(the shim is symmetric; the Spark QP reached RTR→RTS, so it accepts remote
writes into its registered buffer). The Studio→Spark direction ACKs fine —
verified live with mlx_lat on this exact pair today (2026-12-03).

## Also fixed en route to this draft

The first cross-vendor write attempt failed one level earlier: the Spark's
static ARP pinned the shim's programmed local MAC
(`02:11:5b:00:00:01`) instead of the port's hardware MAC
(`b8:59:9f:01:22:15`), so frames dropped at L2 (Studio rx flat during the
retry storm). The neighbour must be
`169.254.162.115 lladdr b8:59:9f:01:22:15` on `enp1s0f0np0` before the
steering question can even be tested.
