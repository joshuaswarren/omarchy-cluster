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

#define ROCE_SHIM_MAX_CTX 16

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
                       IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    if (!g->mr) {
        ctx_put();
        return -1;
    }
    g->cq = ibv_create_cq(g->ctx, 16, NULL, NULL, 0);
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
    ia.cap.max_send_wr = 16;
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
    attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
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
    attr.max_dest_rd_atomic = 1;
    attr.min_rnr_timer = 12;
    attr.ah_attr.is_global = 1;
    attr.ah_attr.port_num = 1;
    attr.ah_attr.grh.hop_limit = 1;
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
    attr.retry_cnt = 3;
    attr.rnr_retry = 3;
    attr.max_rd_atomic = 1;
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

int32_t roce_shim_close(int32_t h)
{
    struct shim_ctx *g;
    pthread_mutex_lock(&ctx_lock);
    g = ctx_of(h);
    if (!g) {
        pthread_mutex_unlock(&ctx_lock);
        return -4;
    }
    int rc = 0;
    if (g->mr && ibv_dereg_mr(g->mr))
        rc = -1;
    if (g->qp && ibv_destroy_qp(g->qp))
        rc = -1;
    if (g->cq && ibv_destroy_cq(g->cq))
        rc = -1;
    if (g->pd && ibv_dealloc_pd(g->pd))
        rc = -1;
    if (g->ctx && ibv_close_device(g->ctx))
        rc = -1;
    free(g->buf);
    memset(g, 0, sizeof *g);
    pthread_mutex_unlock(&ctx_lock);
    return rc;
}
