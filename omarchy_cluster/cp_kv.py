"""CP-KV send-side helpers (arXiv:2612.26616v2): contiguous send-buffer
staging batches and head-group consistent-hash peer routing.

Two concerns the RoCEv2 KV hop has on the wire:

- KV chunks scattered across the sender's registered buffer cost one
  ibv_post_send and one completion poll PER CHUNK. `stage_batches` packs
  the chunks (in list order) into staged batches of at most `batch`
  payloads, so one post and one poll carry a whole batch (the C shim's
  roce_shim_stage_fill / roce_shim_stage_write_to carry the bytes);
- which peer receives a head group's KV must be stable as the peer set
  changes (a peer joining must not reshuffle every group) and should
  prefer low-latency links. `route_head_group` is weighted rendezvous
  hashing: the peer with the highest hash(group, peer) / latency wins, so
  the map is stable and lower-latency peers win more keys without any
  shared ring state to maintain.
"""

import hashlib
import math

STAGE_BATCH = 16
NEUTRAL_LATENCY_US = 250.0


def stage_batches(chunks, batch=STAGE_BATCH, stage_len=None):
    """Split [(src_off, n), ...] into staged batches.

    Returns [{"chunks": [(src_off, n), ...], "total": int}, ...] where each
    batch's chunks pack contiguously into the staging MR in list order and
    post as one RDMA_WRITE to dst_base + (sum of earlier batch totals).

    batch caps the chunk count per staged write; stage_len (bytes) splits a
    batch early so no batch overflows the registered staging buffer. A chunk
    larger than stage_len raises ValueError (the caller must raise its stage
    allocation first).
    """
    if batch <= 0:
        raise ValueError("batch must be positive")
    batches = []
    cur = []
    cur_total = 0
    for src_off, n in chunks:
        if src_off < 0:
            raise ValueError(f"negative chunk offset {src_off}: a staged read "
                             "starts at the source base or later")
        if n < 0:
            raise ValueError("negative chunk length")
        if stage_len is not None and n > stage_len:
            raise ValueError(f"chunk {n} exceeds stage_len {stage_len}")
        if len(cur) >= batch or (
                stage_len is not None and cur and cur_total + n > stage_len):
            batches.append({"chunks": cur, "total": cur_total})
            cur = []
            cur_total = 0
        cur.append((src_off, n))
        cur_total += n
    if cur:
        batches.append({"chunks": cur, "total": cur_total})
    return batches


def _weight(key, peer):
    digest = hashlib.sha1(f"{key}\x00{peer}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def route_head_group(head_group, peers, latencies):
    """Weighted rendezvous hashing over the peer set for one head group.

    head_group: hashable group key (e.g. "hg-3" or (layer, head_index)).
    peers: list of hashable peer ids.
    latencies: {peer: latency_us}; a peer missing from latencies counts at
    NEUTRAL_LATENCY_US (new and unmeasured, not preferred).

    score = weight(head_group, peer) / max(latency_us, 1.0): rendezvous
    hashing gives a stable pseudo-random [0, 1) weight per (group, peer)
    pair — stable when peers join or leave — and dividing by the measured
    latency makes a 2x-faster link win roughly three times as often: the
    score ratio is 2:1 and for uniform rendezvous weights that splits
    ~75/25 (measured 2.93:1 on the #266 bench). Returns the winning peer
    id, or None when peers is empty.
    """
    if not peers:
        return None
    best = None
    best_score = -1.0
    for peer in peers:
        try:
            us = float(latencies.get(peer))
        except (TypeError, ValueError):
            us = float("nan")
        # A peer that is missing, unmeasured (None) or holding a bogus
        # (non-finite or negative) latency routes at the neutral weight:
        # bad data must not crash the pick or win every group.
        score = _weight(head_group, peer) / (
            max(us, 1.0)
            if math.isfinite(us) and us >= 0 else NEUTRAL_LATENCY_US)
        if score > best_score:
            best_score = score
            best = peer
    return best
