/* roce_shim.c - a flat C ABI over libibverbs for the RoCEv2 activation hop.
 *
 * Compiled against <infiniband/verbs.h> (see tools/build-roce-shim.sh); the
 * Python side of omarchy_cluster.roce_transport loads this shared object and
 * calls only these flat functions, so no struct offsets are guessed anywhere.
 * Every function returns 0 on success, a negative number on local failure, or
 * a positive ibv_wc status on a completion error (e.g. IBV_WC_RETRY_EXC_ERR
 * = 12 when the peer's path MTU cannot carry the frames).
 *
 * Contexts are per-handle (roce_shim_open returns one), so two Shims - e.g.
 * the agent's armed sender and a concurrent bench link - never share state.
 */
#include <infiniband/verbs.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <pthread.h>
#include <time.h>
#include <unistd.h>

#define ROCE_SHIM_MAX_CTX 16
#define ROCE_SHIM_SPIN_US 2000ULL
#define ROCE_SHIM_BACKOFF_US 15U
#define ROCE_SHIM_PIPE_THRESHOLD (512u * 1024u)
#define ROCE_SHIM_PIPE_CHUNK (1024u * 1024u)
#define ROCE_SHIM_PIPE_MAX_CHUNKS 16u

static uint64_t monotonic_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

static inline void cpu_relax(void)
{
#if defined(__aarch64__) || defined(__arm64__)
    __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__)
    __asm__ volatile("pause" ::: "memory");
#endif
}

struct shim_ctx {
    int in_use;
    struct ibv_context *ctx;
    struct ibv_pd *pd;
    struct ibv_cq *cq;
    struct ibv_qp *qp;
    struct ibv_mr *mr;
    void *buf;
    size_t len;
    uint64_t peer_vaddr;
    uint32_t peer_rkey;
    uint32_t self_psn;
    void *stage_buf;
    struct ibv_mr *stage_mr;
    size_t stage_len;
};

static struct shim_ctx ctxs[ROCE_SHIM_MAX_CTX];
/* the GIL drops across ctypes FFI calls, so two threads can race the
 * handle-table claim in open() and the release in close() */
static pthread_mutex_t ctx_lock = PTHREAD_MUTEX_INITIALIZER;

/* ctx_of is only valid while ctx_lock is held (open/close hold it; every
 * other entry point takes it for its whole body via ctx_take). */
static struct shim_ctx *ctx_of(int32_t h)
{
    if (h < 0 || h >= ROCE_SHIM_MAX_CTX || !ctxs[h].in_use)
        return NULL;
    return &ctxs[h];
}

/* Take the handle under ctx_lock. Every entry point that touches ctx state
 * holds the lock for its whole body: the GIL drops across ctypes FFI calls,
 * so close() can run on another thread while a write is mid-poll. The Studio
 * exit-139 crash (2026-12-03, Python-roce .ips) was exactly that -
 * rdma_destroy_cq on one thread unmapped the CQ ring under
 * rdma_poll_cq_direct on the polling thread. Holding the lock makes close()
 * join an in-flight operation instead of tearing it down; post_write_to's
 * poll always terminates (hardware retry counter: timeout 14, retry_cnt 3). */
static struct shim_ctx *ctx_take(int32_t h)
{
    pthread_mutex_lock(&ctx_lock);
    struct shim_ctx *g = ctx_of(h);
    if (!g)
        pthread_mutex_unlock(&ctx_lock);
    return g;
}

static void ctx_put(void)
{
    pthread_mutex_unlock(&ctx_lock);
}

int32_t roce_shim_open(int32_t index)
{
    int32_t h;
    pthread_mutex_lock(&ctx_lock);
    for (h = 0; h < ROCE_SHIM_MAX_CTX; h++)
        if (!ctxs[h].in_use)
            break;
    if (h == ROCE_SHIM_MAX_CTX) {
        pthread_mutex_unlock(&ctx_lock);
        return -3; /* no free handle */
    }
    /* claim the slot first so a racing thread cannot take it */
    memset(&ctxs[h], 0, sizeof ctxs[h]);
    ctxs[h].in_use = 1;
    pthread_mutex_unlock(&ctx_lock);
    int n = 0;
    struct ibv_device **list = ibv_get_device_list(&n);
    if (!list || index < 0 || index >= n) {
        if (list)
            ibv_free_device_list(list);
        pthread_mutex_lock(&ctx_lock);
        ctxs[h].in_use = 0;
        pthread_mutex_unlock(&ctx_lock);
        return -1;
    }
    struct ibv_device *dev = list[index];
    ibv_free_device_list(list);
    struct ibv_context *ctx = ibv_open_device(dev);
    if (!ctx) {
        pthread_mutex_lock(&ctx_lock);
        ctxs[h].in_use = 0;
        pthread_mutex_unlock(&ctx_lock);
        return -1;
    }
    struct ibv_pd *pd = ibv_alloc_pd(ctx);
    if (!pd) {
        ibv_close_device(ctx);
        pthread_mutex_lock(&ctx_lock);
        ctxs[h].in_use = 0;
        pthread_mutex_unlock(&ctx_lock);
        return -2;
    }
    ctxs[h].ctx = ctx;
    ctxs[h].pd = pd;
    return h;
}

/* Port state of RDMA device `index` without claiming a handle: the
 * ibv_port_state value (IBV_PORT_ACTIVE = 4), -1 when there is no such
 * device or it does not open, -2 when the port query fails. A dual-port
 * card is two devices and only the cabled one is ACTIVE, so the Python
 * side asks this before it opens "device 0". */
int32_t roce_shim_port_state(int32_t index, int32_t port)
{
    int n = 0;
    struct ibv_device **list = ibv_get_device_list(&n);
    if (!list || index < 0 || index >= n) {
        if (list)
            ibv_free_device_list(list);
        return -1;
    }
    struct ibv_device *dev = list[index];
    ibv_free_device_list(list);
    struct ibv_context *ctx = ibv_open_device(dev);
    if (!ctx)
        return -1;
    struct ibv_port_attr attr;
    memset(&attr, 0, sizeof(attr));
    int rc = ibv_query_port(ctx, (uint8_t)port, &attr);
    ibv_close_device(ctx);
    if (rc)
        return -2;
    return (int32_t)attr.state;
}

int32_t roce_shim_gid(int32_t h, int32_t port, int32_t index, char out[33])
{
    struct shim_ctx *g = ctx_take(h);
    if (!g)
        return -4;
    union ibv_gid gid;
    if (ibv_query_gid(g->ctx, (uint8_t)port, (uint8_t)index, &gid)) {
        ctx_put();
        return -1;
    }
    for (int i = 0; i < 16; i++)
        sprintf(out + 2 * i, "%02x", gid.raw[i]);
    out[32] = 0;
    ctx_put();
    return 0;
}

int32_t roce_shim_register(int32_t h, size_t len)
{
    struct shim_ctx *g = ctx_take(h);
    if (!g)
        return -4;
    if (posix_memalign(&g->buf, 4096, len)) {
        ctx_put();
        return -1;
    }
    memset(g->buf, 0, len);
    g->len = len;
    g->mr = ibv_reg_mr(g->pd, g->buf, len,
                       IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                       IBV_ACCESS_REMOTE_READ);
    if (!g->mr) {
        ctx_put();
        return -1;
    }
    g->cq = ibv_create_cq(g->ctx, 64, NULL, NULL, 0);
    if (!g->cq) {
        ibv_dereg_mr(g->mr);
        g->mr = NULL;
        ctx_put();
        return -1;
    }
    struct ibv_qp_init_attr ia;
    memset(&ia, 0, sizeof ia);
    ia.send_cq = g->cq;
    ia.recv_cq = g->cq;
    ia.cap.max_send_wr = 64;
    ia.cap.max_recv_wr = 1;
    ia.cap.max_send_sge = 1;
    ia.cap.max_recv_sge = 1;
    ia.qp_type = IBV_QPT_RC;
    g->qp = ibv_create_qp(g->pd, &ia);
    if (!g->qp) {
        ibv_destroy_cq(g->cq);
        g->cq = NULL;
        ibv_dereg_mr(g->mr);
        g->mr = NULL;
        ctx_put();
        return -1;
    }
    ctx_put();
    return 0;
}

uint32_t roce_shim_qp_num(int32_t h)
{
    struct shim_ctx *g = ctx_take(h);
    uint32_t v = g && g->qp ? g->qp->qp_num : 0;
    if (!g)
        return v; /* ctx_take already released the lock */
    ctx_put();
    return v;
}

uint32_t roce_shim_psn(int32_t h)
{
    struct shim_ctx *g = ctx_take(h);
    if (!g)
        return 0; /* ctx_take already released the lock */
    (void)g;
    ctx_put();
    return 0;
}

size_t roce_shim_buf_len(int32_t h)
{
    struct shim_ctx *g = ctx_take(h);
    size_t v = g ? g->len : 0;
    if (!g)
        return v; /* ctx_take already released the lock */
    ctx_put();
    return v;
}

void *roce_shim_buf(int32_t h)
{
    struct shim_ctx *g = ctx_take(h);
    void *v = g ? g->buf : NULL;
    if (!g)
        return v; /* ctx_take already released the lock */
    ctx_put();
    return v;
}

uint32_t roce_shim_rkey(int32_t h)
{
    struct shim_ctx *g = ctx_take(h);
    uint32_t v = g && g->mr ? g->mr->rkey : 0;
    if (!g)
        return v; /* ctx_take already released the lock */
    ctx_put();
    return v;
}

uint64_t roce_shim_vaddr(int32_t h)
{
    struct shim_ctx *g = ctx_take(h);
    uint64_t v = g && g->buf ? (uint64_t)(uintptr_t)g->buf : 0;
    if (!g)
        return v; /* ctx_take already released the lock */
    ctx_put();
    return v;
}

int32_t roce_shim_connect(int32_t h, const char *peer_gid_hex, uint32_t peer_qp,
                          uint32_t peer_psn, int32_t mtu_enum,
                          uint32_t peer_rkey, uint64_t peer_vaddr,
                          uint32_t self_psn, int32_t sgid_index)
{
    struct shim_ctx *g = ctx_take(h);
    if (!g)
        return -4; /* ctx_take already released the lock */
    if (!g->qp) {
        ctx_put();
        return -4;
    }
    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof attr);
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = 1;
    attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    if (ibv_modify_qp(g->qp, &attr,
                      IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT |
                      IBV_QP_ACCESS_FLAGS)) {
        ctx_put();
        return -10; /* INIT */
    }

    memset(&attr, 0, sizeof attr);
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = (enum ibv_mtu)mtu_enum;
    attr.dest_qp_num = peer_qp;
    attr.rq_psn = peer_psn;
    /* mlx5 refuses RTR without a valid atomic-response depth and RNR timer */
    attr.max_dest_rd_atomic = 4;
    attr.min_rnr_timer = 12;
    attr.ah_attr.is_global = 1;
    attr.ah_attr.port_num = 1;
    attr.ah_attr.grh.hop_limit = 64;
    attr.ah_attr.grh.sgid_index = (uint8_t)sgid_index;
    for (int i = 0; i < 16; i++) {
        unsigned b;
        if (sscanf(peer_gid_hex + 2 * i, "%2x", &b) != 1) {
            ctx_put();
            return -2;
        }
        attr.ah_attr.grh.dgid.raw[i] = (uint8_t)b;
    }
    if (ibv_modify_qp(g->qp, &attr,
                      IBV_QP_STATE | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                      IBV_QP_RQ_PSN | IBV_QP_AV |
                      IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER)) {
        fprintf(stderr, "RTR modify_qp errno=%d\n", errno);
        ctx_put();
        return -11; /* RTR */
    }

    memset(&attr, 0, sizeof attr);
    attr.qp_state = IBV_QPS_RTS;
    attr.sq_psn = self_psn;
    attr.timeout = 14;
    attr.retry_cnt = 7;
    attr.rnr_retry = 7;
    attr.max_rd_atomic = 4;
    if (ibv_modify_qp(g->qp, &attr,
                      IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                      IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                      IBV_QP_MAX_QP_RD_ATOMIC)) {
        ctx_put();
        return -12; /* RTS */
    }

    g->peer_rkey = peer_rkey;
    g->peer_vaddr = peer_vaddr;
    g->self_psn = self_psn;
    ctx_put();
    return 0;
}

/* WRITE src[off..off+n) of our registered buffer to the peer's registered
 * buffer at dst_off (same size buffers, symmetric offsets), completed and
 * status-checked. Used for data (dst_off = off) and for the ack word
 * (dst_off = the peer's ack slot, src_off = our ack slot).
 *
 * Holds ctx_lock across the poll: close() joins instead of unmapping the CQ
 * ring under this loop (the 2026-12-03 Studio exit-139 race). The loop
 * terminates on its own - hardware retry counters bound the wait. */
int32_t roce_shim_post_write_to(int32_t h, size_t dst_off, size_t src_off,
                                size_t n)
{
    struct shim_ctx *g = ctx_take(h);
    if (!g)
        return -4; /* ctx_take already released the lock */
    if (!g->qp || !g->mr) {
        ctx_put();
        return -4;
    }
    struct ibv_sge sge;
    memset(&sge, 0, sizeof sge);
    sge.addr = (uintptr_t)g->buf + src_off;
    sge.length = n;
    sge.lkey = g->mr->lkey;
    struct ibv_send_wr wr, *bad = NULL;
    memset(&wr, 0, sizeof wr);
    wr.wr_id = 2;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_RDMA_WRITE;
    wr.send_flags = IBV_SEND_SIGNALED;
    wr.wr.rdma.remote_addr = g->peer_vaddr + dst_off;
    wr.wr.rdma.rkey = g->peer_rkey;
    if (ibv_post_send(g->qp, &wr, &bad)) {
        ctx_put();
        return -1;
    }
    struct ibv_wc wc;
    for (;;) {
        int c = ibv_poll_cq(g->cq, 1, &wc);
        if (c < 0) {
            ctx_put();
            return -2;
        }
        if (c == 1) {
            ctx_put();
            return wc.status == IBV_WC_SUCCESS ? 0 : (int32_t)wc.status;
        }
    }
}

int32_t roce_shim_read(int32_t h, size_t off, size_t n, void *out)
{
    struct shim_ctx *g = ctx_take(h);
    if (!g)
        return -4; /* ctx_take already released the lock */
    if (!g->buf) {
        ctx_put();
        return -4;
    }
    memcpy(out, (char *)g->buf + off, n);
    ctx_put();
    return 0;
}

int32_t roce_shim_write_local(int32_t h, size_t off, const void *data,
                              size_t n)
{
    struct shim_ctx *g = ctx_take(h);
    if (!g)
        return -4; /* ctx_take already released the lock */
    if (!g->buf) {
        ctx_put();
        return -4;
    }
    memcpy((char *)g->buf + off, data, n);
    ctx_put();
    return 0;
}

/* Helper: check [off, off + n) fits inside buf_len without integer overflow. */
static int range_ok(size_t buf_len, size_t off, size_t n)
{
    return off <= buf_len && n <= buf_len - off;
}

/* Helper: post a single RDMA_WRITE (signaled or unsignaled) while caller
 * holds ctx_lock. */
static int32_t post_write_flags_locked(struct shim_ctx *g, size_t dst_off,
                                       size_t src_off, size_t n,
                                       uint64_t wr_id, int send_flags)
{
    if (!g->qp || !g->mr || !g->buf)
        return -4;
    if (!range_ok(g->len, src_off, n))
        return -6;
    struct ibv_sge sge;
    memset(&sge, 0, sizeof sge);
    sge.addr = (uintptr_t)g->buf + src_off;
    sge.length = (uint32_t)n;
    sge.lkey = g->mr->lkey;
    struct ibv_send_wr wr, *bad = NULL;
    memset(&wr, 0, sizeof wr);
    wr.wr_id = wr_id;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_RDMA_WRITE;
    wr.send_flags = send_flags;
    wr.wr.rdma.remote_addr = g->peer_vaddr + dst_off;
    wr.wr.rdma.rkey = g->peer_rkey;
    return ibv_post_send(g->qp, &wr, &bad) ? -1 : 0;
}

static int32_t post_write_locked(struct shim_ctx *g, size_t dst_off,
                                 size_t src_off, size_t n, uint64_t wr_id)
{
    return post_write_flags_locked(g, dst_off, src_off, n, wr_id,
                                   IBV_SEND_SIGNALED);
}

/* Post payload (unsignaled) + 8-byte flag (signaled) as a single linked
 * 2-WR ibv_post_send call (one MMIO doorbell) in strict RC FIFO order. */
static int32_t post_payload_and_flag_locked(struct shim_ctx *g,
                                            size_t rx_off, size_t tx_off,
                                            size_t data_off, size_t data_len,
                                            size_t flag_rel, uint64_t seq)
{
    if (!g->qp || !g->mr || !g->buf)
        return -4;
    if (!range_ok(g->len, tx_off + data_off, data_len) ||
        !range_ok(g->len, tx_off + flag_rel, sizeof(uint64_t)))
        return -6;
    if (data_len == 0) {
        return post_write_flags_locked(g, rx_off + flag_rel, tx_off + flag_rel,
                                       sizeof(uint64_t), seq,
                                       IBV_SEND_SIGNALED);
    }
    if (data_off + data_len == flag_rel) {
        return post_write_flags_locked(g, rx_off + data_off, tx_off + data_off,
                                       data_len + sizeof(uint64_t), seq,
                                       IBV_SEND_SIGNALED);
    }
    struct ibv_sge sge[2];
    struct ibv_send_wr wr[2], *bad = NULL;
    memset(sge, 0, sizeof sge);
    memset(wr, 0, sizeof wr);

    sge[0].addr = (uintptr_t)g->buf + tx_off + data_off;
    sge[0].length = (uint32_t)data_len;
    sge[0].lkey = g->mr->lkey;
    wr[0].wr_id = seq;
    wr[0].sg_list = &sge[0];
    wr[0].num_sge = 1;
    wr[0].opcode = IBV_WR_RDMA_WRITE;
    wr[0].send_flags = 0;
    wr[0].wr.rdma.remote_addr = g->peer_vaddr + rx_off + data_off;
    wr[0].wr.rdma.rkey = g->peer_rkey;
    wr[0].next = &wr[1];

    sge[1].addr = (uintptr_t)g->buf + tx_off + flag_rel;
    sge[1].length = (uint32_t)sizeof(uint64_t);
    sge[1].lkey = g->mr->lkey;
    wr[1].wr_id = seq;
    wr[1].sg_list = &sge[1];
    wr[1].num_sge = 1;
    wr[1].opcode = IBV_WR_RDMA_WRITE;
    wr[1].send_flags = IBV_SEND_SIGNALED;
    wr[1].wr.rdma.remote_addr = g->peer_vaddr + rx_off + flag_rel;
    wr[1].wr.rdma.rkey = g->peer_rkey;
    wr[1].next = NULL;

    return ibv_post_send(g->qp, &wr[0], &bad) ? -1 : 0;
}

/* Copy (optional src != NULL) into tx_off and post RDMA_WRITE(s) to peer
 * rx_off followed by the 8-byte completion seq at fixed offset flag_rel
 * (outside reusable payload storage so variable tensor sizes never alias
 * old payload bytes). For payloads > 512 KiB with external src, pipelines
 * chunk memcpy with unsignaled RDMA_WRITE WQEs (<= 16 chunks) so NIC DMA of
 * chunk 0 overlaps CPU copy of chunks 1..N-1 in strict RC FIFO order. */
static int32_t post_write_pipelined_locked(struct shim_ctx *g, size_t rx_off,
                                           size_t tx_off, const void *src,
                                           size_t payload_bytes,
                                           size_t flag_rel, uint64_t seq)
{
    char *dst_base = (char *)g->buf + tx_off;
    const char *src_base = (const char *)src;
    if (!src_base || payload_bytes <= ROCE_SHIM_PIPE_THRESHOLD) {
        if (src_base && payload_bytes > 0)
            memcpy(dst_base, src_base, payload_bytes);
        __atomic_store_n((uint64_t *)(dst_base + flag_rel), seq,
                         __ATOMIC_RELEASE);
        return post_payload_and_flag_locked(g, rx_off, tx_off, 0,
                                            payload_bytes, flag_rel, seq);
    }
    size_t chunk = ROCE_SHIM_PIPE_CHUNK;
    if (payload_bytes > chunk * ROCE_SHIM_PIPE_MAX_CHUNKS) {
        size_t min_c = (payload_bytes + ROCE_SHIM_PIPE_MAX_CHUNKS - 1u) /
                       ROCE_SHIM_PIPE_MAX_CHUNKS;
        chunk = (min_c + 4095u) & ~(size_t)4095u;
    }
    size_t off = 0;
    while (off + chunk < payload_bytes) {
        memcpy(dst_base + off, src_base + off, chunk);
        int32_t rc = post_write_flags_locked(g, rx_off + off, tx_off + off,
                                             chunk, seq, 0);
        if (rc != 0)
            return rc;
        off += chunk;
    }
    size_t rem = payload_bytes - off;
    if (rem > 0)
        memcpy(dst_base + off, src_base + off, rem);
    __atomic_store_n((uint64_t *)(dst_base + flag_rel), seq, __ATOMIC_RELEASE);
    return post_payload_and_flag_locked(g, rx_off, tx_off, off, rem,
                                        flag_rel, seq);
}

/* Wait for a little-endian uint64_t at buf+off to equal expected.
 * Tight-spins for ROCE_SHIM_SPIN_US then backs off in ROCE_SHIM_BACKOFF_US
 * slices, releasing ctx_lock during sleeps so close() cannot stall or race.
 * Returns 0 on match, -5 on timeout, -4 if closed, -6 on bad range. */
int32_t roce_shim_wait_u64(int32_t h, size_t off, uint64_t expected,
                           uint64_t timeout_us)
{
    uint64_t t0 = monotonic_us();
    for (;;) {
        struct shim_ctx *g = ctx_take(h);
        if (!g)
            return -4;
        if (!g->buf || !range_ok(g->len, off, sizeof(uint64_t))) {
            ctx_put();
            return -6;
        }
        uint64_t *ptr = (uint64_t *)((char *)g->buf + off);
        for (int burst = 0; burst < 64; burst++) {
            if (__atomic_load_n(ptr, __ATOMIC_ACQUIRE) == expected) {
                ctx_put();
                return 0;
            }
            cpu_relax();
        }
        ctx_put();
        uint64_t elapsed = monotonic_us() - t0;
        if (elapsed >= timeout_us)
            return -5;
        if (elapsed >= ROCE_SHIM_SPIN_US)
            usleep(ROCE_SHIM_BACKOFF_US);
    }
}

/* One-way in-memory tensor push: optionally copies & pipelines from external
 * `src` (NULL = caller already wrote tx_off in MR), stamps completion seq at
 * fixed offset tx_off + flag_rel (must satisfy flag_rel >= payload_bytes and
 * 8-byte alignment), posts RDMA_WRITE(s) to peer rx_off, drains SQ CQE, and
 * optionally waits for peer's consumed ack at ack_off (SIZE_MAX skips ack). */
int32_t roce_shim_send_tensor(int32_t h, size_t tx_off, size_t rx_off,
                              size_t ack_off, size_t flag_rel,
                              const void *src, size_t payload_bytes,
                              uint64_t seq, uint64_t timeout_us)
{
    if (seq == 0 || flag_rel < payload_bytes || (flag_rel & 7u) != 0)
        return -6;
    struct shim_ctx *g = ctx_take(h);
    if (!g)
        return -4;
    if (!g->buf || !g->qp || !g->mr || !g->cq ||
        !range_ok(g->len, tx_off, flag_rel + sizeof(uint64_t)) ||
        !range_ok(g->len, rx_off, flag_rel + sizeof(uint64_t)) ||
        (ack_off != (size_t)-1 && !range_ok(g->len, ack_off, sizeof(uint64_t)))) {
        ctx_put();
        return -6;
    }
    int32_t prc = post_write_pipelined_locked(g, rx_off, tx_off, src,
                                              payload_bytes, flag_rel, seq);
    if (prc != 0) {
        ctx_put();
        return prc;
    }
    uint64_t t0 = monotonic_us();
    int tx_done = 0;
    for (;;) {
        for (int burst = 0; burst < 64; burst++) {
            struct ibv_wc wc;
            int c = ibv_poll_cq(g->cq, 1, &wc);
            if (c < 0) {
                ctx_put();
                return -2;
            }
            if (c == 1) {
                if (wc.status != IBV_WC_SUCCESS) {
                    ctx_put();
                    return (int32_t)wc.status;
                }
                tx_done = 1;
                break;
            }
            cpu_relax();
        }
        ctx_put();
        if (tx_done)
            break;
        uint64_t elapsed = monotonic_us() - t0;
        if (elapsed >= timeout_us)
            return -5;
        if (elapsed >= ROCE_SHIM_SPIN_US)
            usleep(ROCE_SHIM_BACKOFF_US);
        g = ctx_take(h);
        if (!g)
            return -4;
        if (!g->cq) {
            ctx_put();
            return -4;
        }
    }
    if (ack_off == (size_t)-1)
        return 0;
    uint64_t elapsed = monotonic_us() - t0;
    uint64_t rem = (elapsed < timeout_us) ? (timeout_us - elapsed) : 0;
    return roce_shim_wait_u64(h, ack_off, seq, rem);
}

/* One-way in-memory tensor receive: waits for completion seq at fixed offset
 * rx_off + flag_rel, then optionally RDMA-WRITEs 8-byte seq ack to peer
 * ack_off (pass SIZE_MAX to skip ack). */
int32_t roce_shim_recv_tensor(int32_t h, size_t rx_off, size_t ack_off,
                              size_t flag_rel, size_t payload_bytes,
                              uint64_t seq, uint64_t timeout_us)
{
    if (seq == 0 || flag_rel < payload_bytes || (flag_rel & 7u) != 0)
        return -6;
    int32_t wrc = roce_shim_wait_u64(h, rx_off + flag_rel, seq, timeout_us);
    if (wrc != 0 || ack_off == (size_t)-1)
        return wrc;
    struct shim_ctx *g = ctx_take(h);
    if (!g)
        return -4;
    if (!g->buf || !g->qp || !g->mr || !g->cq ||
        !range_ok(g->len, ack_off, sizeof(uint64_t))) {
        ctx_put();
        return -6;
    }
    uint64_t *ack = (uint64_t *)((char *)g->buf + ack_off);
    __atomic_store_n(ack, seq, __ATOMIC_RELEASE);
    int32_t prc = post_write_locked(g, ack_off, ack_off, sizeof(uint64_t), seq);
    if (prc != 0) {
        ctx_put();
        return prc;
    }
    uint64_t t0 = monotonic_us();
    for (;;) {
        for (int burst = 0; burst < 64; burst++) {
            struct ibv_wc wc;
            int c = ibv_poll_cq(g->cq, 1, &wc);
            if (c < 0) {
                ctx_put();
                return -2;
            }
            if (c == 1) {
                ctx_put();
                return wc.status == IBV_WC_SUCCESS ? 0 : (int32_t)wc.status;
            }
            cpu_relax();
        }
        ctx_put();
        uint64_t elapsed = monotonic_us() - t0;
        if (elapsed >= timeout_us)
            return -5;
        if (elapsed >= ROCE_SHIM_SPIN_US)
            usleep(ROCE_SHIM_BACKOFF_US);
        g = ctx_take(h);
        if (!g)
            return -4;
        if (!g->cq) {
            ctx_put();
            return -4;
        }
    }
}

/* Simultaneous bidirectional RDMA tensor exchange (ring-allreduce / KV-slice
 * swap): optionally copies & pipelines from external `src` (NULL = caller
 * already wrote tx_off in MR), posts RDMA_WRITE(s) of tx_off -> peer rx_off
 * plus completion seq at fixed offset flag_rel, then concurrently polls BOTH
 * our SQ CQE and our local rx_off+flag_rel seq word until both complete. */
int32_t roce_shim_exchange_buf(int32_t h, size_t tx_off, size_t rx_off,
                               size_t flag_rel, const void *src,
                               size_t payload_bytes, uint64_t seq,
                               uint64_t timeout_us)
{
    if (seq == 0 || flag_rel < payload_bytes || (flag_rel & 7u) != 0)
        return -6;
    struct shim_ctx *g = ctx_take(h);
    if (!g)
        return -4;
    if (!g->buf || !g->qp || !g->mr || !g->cq ||
        !range_ok(g->len, tx_off, flag_rel + sizeof(uint64_t)) ||
        !range_ok(g->len, rx_off, flag_rel + sizeof(uint64_t))) {
        ctx_put();
        return -6;
    }
    int32_t prc = post_write_pipelined_locked(g, rx_off, tx_off, src,
                                              payload_bytes, flag_rel, seq);
    if (prc != 0) {
        ctx_put();
        return prc;
    }
    uint64_t t0 = monotonic_us();
    int tx_done = 0, rx_done = 0;
    for (;;) {
        uint64_t *rx_flag = (uint64_t *)((char *)g->buf + rx_off + flag_rel);
        for (int burst = 0; burst < 64; burst++) {
            if (!tx_done) {
                struct ibv_wc wc;
                int c = ibv_poll_cq(g->cq, 1, &wc);
                if (c < 0) {
                    ctx_put();
                    return -2;
                }
                if (c == 1) {
                    if (wc.status != IBV_WC_SUCCESS) {
                        ctx_put();
                        return (int32_t)wc.status;
                    }
                    tx_done = 1;
                }
            }
            if (!rx_done && __atomic_load_n(rx_flag, __ATOMIC_ACQUIRE) == seq)
                rx_done = 1;
            if (tx_done && rx_done) {
                ctx_put();
                return 0;
            }
            cpu_relax();
        }
        ctx_put();
        uint64_t elapsed = monotonic_us() - t0;
        if (elapsed >= timeout_us)
            return -5;
        if (elapsed >= ROCE_SHIM_SPIN_US)
            usleep(ROCE_SHIM_BACKOFF_US);
        g = ctx_take(h);
        if (!g)
            return -4;
        if (!g->buf || !g->cq) {
            ctx_put();
            return -4;
        }
    }
}

/* In-place float32 vector add directly inside the registered MR (zero copy
 * for ring-allreduce scatter-reduce). dst[0..count) += src[0..count). */
int32_t roce_shim_reduce_add_f32(int32_t h, size_t dst_off, size_t src_off,
                                 size_t count)
{
    struct shim_ctx *g = ctx_take(h);
    if (!g)
        return -4;
    size_t bytes = count * sizeof(float);
    if (!g->buf || (count > 0 && bytes / sizeof(float) != count) ||
        !range_ok(g->len, dst_off, bytes) ||
        !range_ok(g->len, src_off, bytes)) {
        ctx_put();
        return -6;
    }
    float *dst = (float *)((char *)g->buf + dst_off);
    const float *src = (const float *)((char *)g->buf + src_off);
    for (size_t i = 0; i < count; i++)
        dst[i] += src[i];
    ctx_put();
    return 0;
}

/* Fused single-pass float32 scatter-reduce kernel: reads keep[i] and MR
 * rx[i] once, writes sum to BOTH keep[i] (finalizing the caller's owned half)
 * and MR dst_mr[i] (ready for zero-copy step-2 allgather). */
int32_t roce_shim_reduce_copy_add_f32(int32_t h, size_t dst_off,
                                      size_t rx_off, float *keep_buf,
                                      size_t count)
{
    struct shim_ctx *g = ctx_take(h);
    if (!g)
        return -4;
    size_t bytes = count * sizeof(float);
    if (!g->buf || (!keep_buf && count > 0) ||
        (count > 0 && bytes / sizeof(float) != count) ||
        !range_ok(g->len, dst_off, bytes) ||
        !range_ok(g->len, rx_off, bytes)) {
        ctx_put();
        return -6;
    }
    float *dst = (float *)((char *)g->buf + dst_off);
    const float *rx = (const float *)((char *)g->buf + rx_off);
    for (size_t i = 0; i < count; i++) {
        float s = keep_buf[i] + rx[i];
        keep_buf[i] = s;
        dst[i] = s;
    }
    ctx_put();
    return 0;
}

/* Standalone float32 vector add for matched TCP vs RoCE allreduce A/B so both
 * transports execute the exact same SIMD reduction kernel. */
void roce_shim_add_f32_buf(float *dst, const float *src, size_t count)
{
    for (size_t i = 0; i < count; i++)
        dst[i] += src[i];
}

/* Portable IEEE-754 round-to-nearest-even bfloat16 <-> float32 helpers. */
static inline float bf16_to_f32(uint16_t b)
{
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static inline uint16_t f32_to_bf16(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u)
        return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

/* Portable IEEE-754 binary16 round-to-nearest-even float16 <-> float32 helpers. */
static inline float f16_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant ? ((mant << 13) | 0x00400000u) : 0u);
    } else {
        u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static inline uint16_t f32_to_f16(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    uint32_t sign = (u >> 16) & 0x8000u;
    uint32_t exp = (u >> 23) & 0xFFu;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp == 255u) {
        if (mant == 0)
            return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | 0x7E00u | (mant >> 13));
    }
    int32_t new_exp = (int32_t)exp - 127 + 15;
    if (new_exp >= 31)
        return (uint16_t)(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10)
            return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - new_exp);
        uint32_t round_bit = 1u << (shift - 1u);
        uint32_t sticky = mant & (round_bit - 1u);
        uint32_t res = mant >> shift;
        if ((mant & round_bit) && (sticky || (res & 1u)))
            res++;
        return (uint16_t)(sign | res);
    }
    uint32_t res = ((uint32_t)new_exp << 10) | (mant >> 13);
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u)))
        res++;
    return (uint16_t)(sign | res);
}

void roce_shim_add_bf16_buf(uint16_t *dst, const uint16_t *src, size_t count)
{
    for (size_t i = 0; i < count; i++)
        dst[i] = f32_to_bf16(bf16_to_f32(dst[i]) + bf16_to_f32(src[i]));
}

void roce_shim_add_f16_buf(uint16_t *dst, const uint16_t *src, size_t count)
{
    for (size_t i = 0; i < count; i++)
        dst[i] = f32_to_f16(f16_to_f32(dst[i]) + f16_to_f32(src[i]));
}

/* Fused single-pass bfloat16 scatter-reduce kernel: fp32 accumulate in C,
 * writing the rounded bf16 sum to BOTH keep_buf and MR dst_off. */
int32_t roce_shim_reduce_copy_add_bf16(int32_t h, size_t dst_off,
                                       size_t rx_off, uint16_t *keep_buf,
                                       size_t count)
{
    struct shim_ctx *g = ctx_take(h);
    if (!g)
        return -4;
    size_t bytes = count * sizeof(uint16_t);
    if (!g->buf || (!keep_buf && count > 0) ||
        (count > 0 && bytes / sizeof(uint16_t) != count) ||
        !range_ok(g->len, dst_off, bytes) ||
        !range_ok(g->len, rx_off, bytes)) {
        ctx_put();
        return -6;
    }
    uint16_t *dst = (uint16_t *)((char *)g->buf + dst_off);
    const uint16_t *rx = (const uint16_t *)((char *)g->buf + rx_off);
    for (size_t i = 0; i < count; i++) {
        uint16_t s = f32_to_bf16(bf16_to_f32(keep_buf[i]) + bf16_to_f32(rx[i]));
        keep_buf[i] = s;
        dst[i] = s;
    }
    ctx_put();
    return 0;
}

/* Fused single-pass float16 scatter-reduce kernel: fp32 accumulate in C,
 * writing the rounded f16 sum to BOTH keep_buf and MR dst_off. */
int32_t roce_shim_reduce_copy_add_f16(int32_t h, size_t dst_off,
                                      size_t rx_off, uint16_t *keep_buf,
                                      size_t count)
{
    struct shim_ctx *g = ctx_take(h);
    if (!g)
        return -4;
    size_t bytes = count * sizeof(uint16_t);
    if (!g->buf || (!keep_buf && count > 0) ||
        (count > 0 && bytes / sizeof(uint16_t) != count) ||
        !range_ok(g->len, dst_off, bytes) ||
        !range_ok(g->len, rx_off, bytes)) {
        ctx_put();
        return -6;
    }
    uint16_t *dst = (uint16_t *)((char *)g->buf + dst_off);
    const uint16_t *rx = (const uint16_t *)((char *)g->buf + rx_off);
    for (size_t i = 0; i < count; i++) {
        uint16_t s = f32_to_f16(f16_to_f32(keep_buf[i]) + f16_to_f32(rx[i]));
        keep_buf[i] = s;
        dst[i] = s;
    }
    ctx_put();
    return 0;
}

/* Single-RTT fused RDMA exchange + in-place reduction for latency-bound
 * tensor-parallel activations (<= 32 KiB, e.g. 5-16 KiB per decoder layer).
 * dtype_code: 0 = float32, 1 = bfloat16 (fp32 accum), 2 = float16 (fp32 accum).
 * Cuts per-layer TP collective latency in half (1 RDMA RTT instead of 2) with
 * zero extra Python FFI calls or MR view allocations. */
int32_t roce_shim_exchange_reduce(int32_t h, size_t tx_off, size_t rx_off,
                                  size_t flag_rel, void *buf, size_t count,
                                  int32_t dtype_code, uint64_t seq,
                                  uint64_t timeout_us)
{
    size_t elem_size;
    if (dtype_code == 0)
        elem_size = sizeof(float);
    else if (dtype_code == 1 || dtype_code == 2)
        elem_size = sizeof(uint16_t);
    else
        return -6;
    size_t payload_bytes = count * elem_size;
    if (seq == 0 || (!buf && count > 0) ||
        (count > 0 && payload_bytes / elem_size != count) ||
        flag_rel < payload_bytes || (flag_rel & 7u) != 0)
        return -6;

    struct shim_ctx *g = ctx_take(h);
    if (!g)
        return -4;
    if (!g->buf || !g->qp || !g->mr || !g->cq ||
        !range_ok(g->len, tx_off, flag_rel + sizeof(uint64_t)) ||
        !range_ok(g->len, rx_off, flag_rel + sizeof(uint64_t))) {
        ctx_put();
        return -6;
    }
    int32_t prc = post_write_pipelined_locked(g, rx_off, tx_off, buf,
                                              payload_bytes, flag_rel, seq);
    if (prc != 0) {
        ctx_put();
        return prc;
    }
    uint64_t t0 = monotonic_us();
    int tx_done = 0, rx_done = 0;
    for (;;) {
        uint64_t *rx_flag = (uint64_t *)((char *)g->buf + rx_off + flag_rel);
        for (int burst = 0; burst < 64; burst++) {
            if (!tx_done) {
                struct ibv_wc wc;
                int c = ibv_poll_cq(g->cq, 1, &wc);
                if (c < 0) {
                    ctx_put();
                    return -2;
                }
                if (c == 1) {
                    if (wc.status != IBV_WC_SUCCESS) {
                        ctx_put();
                        return (int32_t)wc.status;
                    }
                    tx_done = 1;
                }
            }
            if (!rx_done && __atomic_load_n(rx_flag, __ATOMIC_ACQUIRE) == seq)
                rx_done = 1;
            if (tx_done && rx_done) {
                if (dtype_code == 0) {
                    roce_shim_add_f32_buf(
                        (float *)buf,
                        (const float *)((char *)g->buf + rx_off), count);
                } else if (dtype_code == 1) {
                    roce_shim_add_bf16_buf(
                        (uint16_t *)buf,
                        (const uint16_t *)((char *)g->buf + rx_off), count);
                } else {
                    roce_shim_add_f16_buf(
                        (uint16_t *)buf,
                        (const uint16_t *)((char *)g->buf + rx_off), count);
                }
                ctx_put();
                return 0;
            }
            cpu_relax();
        }
        ctx_put();
        uint64_t elapsed = monotonic_us() - t0;
        if (elapsed >= timeout_us)
            return -5;
        if (elapsed >= ROCE_SHIM_SPIN_US)
            usleep(ROCE_SHIM_BACKOFF_US);
        g = ctx_take(h);
        if (!g)
            return -4;
        if (!g->buf || !g->cq) {
            ctx_put();
            return -4;
        }
    }
}

/* ---------- staged writes (CP-KV contiguous send-buffer staging) ----------
 *
 * The scatter-gather path posts one RDMA_WRITE per KV chunk; with chunks
 * scattered across the registered buffer that is one ibv_post_send and one
 * completion poll per chunk. Staging gathers up to a batch of chunk
 * payloads into a second registered buffer (cheap host memcpys), then
 * posts the packed batch as a single RDMA_WRITE into the peer's staged
 * window: one post and one poll carry the whole batch. The peer consumes
 * the staged window in the batch's chunk order (CP-KV staged framing;
 * arXiv:2612.26616v2). */

#define ROCE_SHIM_STAGE_MAX ((size_t)16 * 1024 * 1024)

int32_t roce_shim_stage_alloc(int32_t h, size_t n)
{
    struct shim_ctx *g = ctx_take(h);
    if (!g)
        return -4;
    if (!g->pd) {
        ctx_put();
        return -4;
    }
    if (n == 0 || n > ROCE_SHIM_STAGE_MAX) {
        ctx_put();
        return -1;
    }
    /* dereg the old MR BEFORE freeing its buf — freeing first leaves the
       MR pointing at released memory, and a dereg failure must keep both
       so the old staging stays usable (w71 on #266) */
    if (g->stage_mr) {
        if (ibv_dereg_mr(g->stage_mr)) {
            ctx_put();
            return -1;
        }
        g->stage_mr = NULL;
    }
    free(g->stage_buf);
    g->stage_buf = NULL;
    g->stage_len = 0;
    void *nb = NULL;
    if (posix_memalign(&nb, 4096, n)) {
        ctx_put();
        return -1;
    }
    g->stage_buf = nb;
    memset(g->stage_buf, 0, n);
    g->stage_len = n;
    g->stage_mr = ibv_reg_mr(g->pd, g->stage_buf, n, IBV_ACCESS_LOCAL_WRITE);
    if (!g->stage_mr) {
        free(g->stage_buf);
        g->stage_buf = NULL;
        g->stage_len = 0;
        ctx_put();
        return -1;
    }
    ctx_put();
    return 0;
}

int32_t roce_shim_stage_fill(int32_t h, size_t stage_off, size_t src_off,
                             size_t n)
{
    struct shim_ctx *g = ctx_take(h);
    if (!g)
        return -4;
    if (!g->stage_buf || !g->mr) {
        ctx_put();
        return -4;
    }
    if (!range_ok(g->stage_len, stage_off, n) ||
        !range_ok(g->len, src_off, n)) {
        ctx_put();
        return -1;
    }
    memcpy((char *)g->stage_buf + stage_off, (char *)g->buf + src_off, n);
    ctx_put();
    return 0;
}

/* RDMA_WRITE of the staged buffer's [stage_off, stage_off+n) to the peer's
 * staged window at dst_off, completed and status-checked. n carries the
 * whole packed batch: one post and one poll per up-to-B chunks. */
int32_t roce_shim_stage_write_to(int32_t h, size_t dst_off, size_t stage_off,
                                 size_t n)
{
    struct shim_ctx *g = ctx_take(h);
    if (!g)
        return -4;
    if (!g->qp || !g->stage_mr) {
        ctx_put();
        return -4;
    }
    if (!range_ok(g->stage_len, stage_off, n)) {
        ctx_put();
        return -1;
    }
    struct ibv_sge sge;
    memset(&sge, 0, sizeof sge);
    sge.addr = (uintptr_t)g->stage_buf + stage_off;
    sge.length = n;
    sge.lkey = g->stage_mr->lkey;
    struct ibv_send_wr wr, *bad = NULL;
    memset(&wr, 0, sizeof wr);
    wr.wr_id = 3;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_RDMA_WRITE;
    wr.send_flags = IBV_SEND_SIGNALED;
    wr.wr.rdma.remote_addr = g->peer_vaddr + dst_off;
    wr.wr.rdma.rkey = g->peer_rkey;
    if (ibv_post_send(g->qp, &wr, &bad)) {
        ctx_put();
        return -1;
    }
    struct ibv_wc wc;
    for (;;) {
        int c = ibv_poll_cq(g->cq, 1, &wc);
        if (c < 0) {
            ctx_put();
            return -2;
        }
        if (c == 1) {
            ctx_put();
            return wc.status == IBV_WC_SUCCESS ? 0 : (int32_t)wc.status;
        }
    }
}

int32_t roce_shim_stage_free(int32_t h)
{
    struct shim_ctx *g = ctx_take(h);
    if (!g)
        return -4;
    if (g->stage_mr && ibv_dereg_mr(g->stage_mr)) {
        g->stage_mr = NULL;
        ctx_put();
        return -1;
    }
    g->stage_mr = NULL;
    free(g->stage_buf);
    g->stage_buf = NULL;
    g->stage_len = 0;
    ctx_put();
    return 0;
}

static int32_t close_internal(int32_t h, int detach_buf, void **out_buf)
{
    struct shim_ctx *g;
    if (out_buf)
        *out_buf = NULL;
    pthread_mutex_lock(&ctx_lock);
    g = ctx_of(h);
    if (!g) {
        pthread_mutex_unlock(&ctx_lock);
        return -4;
    }
    int rc = 0;
    if (g->mr && ibv_dereg_mr(g->mr))
        rc = -1;
    if (g->stage_mr && ibv_dereg_mr(g->stage_mr))
        rc = -1;
    free(g->stage_buf);
    g->stage_buf = NULL;
    if (g->qp && ibv_destroy_qp(g->qp))
        rc = -1;
    if (g->cq && ibv_destroy_cq(g->cq))
        rc = -1;
    if (g->pd && ibv_dealloc_pd(g->pd))
        rc = -1;
    if (g->ctx && ibv_close_device(g->ctx))
        rc = -1;
    if (detach_buf && out_buf)
        *out_buf = g->buf;
    else
        free(g->buf);
    memset(g, 0, sizeof *g);
    pthread_mutex_unlock(&ctx_lock);
    return rc;
}

int32_t roce_shim_close(int32_t h)
{
    return close_internal(h, 0, NULL);
}

/* Tear down RDMA resources immediately while detaching the backing heap
 * allocation so Python can defer free() until the last derived memoryview
 * over the buffer exporter is released. */
void *roce_shim_close_detach_buf(int32_t h)
{
    void *buf = NULL;
    close_internal(h, 1, &buf);
    return buf;
}

void roce_shim_free_buf(void *buf)
{
    free(buf);
}
