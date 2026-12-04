/* roce_mlx_ext.cpp - Linux CUDA MLX GPU-stream native RoCEv2/TCP all_sum
 * primitive. Launches a single-block system-coherent CUDA kernel directly into
 * MLX's CUDA CommandEncoder graph (via enc.add_kernel_node_raw) that copies the
 * activation tensor into device-mapped pinned host memory, signals a pinned
 * C++ worker thread with st.release.sys, spins ld.acquire.sys for completion
 * of the RoCEv2/TCP reduction, and copies the reduced tensor to the output.
 *
 * Eliminates both the 72-sync Python floor and CUDA host-node driver dispatch
 * latency (~1.5 ms/layer), adding <10 us/layer over zero-comm identity while
 * remaining 100% cudaGraphExecUpdate-compatible.
 */
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include "mlx/allocator.h"
#include "mlx/array.h"
#include "mlx/backend/cuda/allocator.h"
#include "mlx/backend/cuda/device.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"

#include "roce_mlx_common.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace mx = mlx::core;
namespace nb = nanobind;
using namespace omarchy_roce;

namespace {

static constexpr size_t kInitialStageBytes = 65536;
static constexpr uint64_t kSpinBeforeBackoffNs = 5000000ULL; /* 5 ms */

/* Single-block (256 threads) coherent GPU<->CPU barrier + copy kernel:
 *   1. Strided u32 copy in_dev -> stage_dev (+ tail bytes on thread 0)
 *   2. bar.sync 0; membar.sys; thread 0 writes st.release.sys gpu_flag = seq
 *   3. Thread 0 spins ld.acquire.sys cpu_flag >= seq (with nanosleep 64ns)
 *   4. bar.sync 0; strided u32 copy stage_dev -> out_dev (+ tail bytes)
 */
static const char* kSysBarrierPtx = R"(
.version 7.8
.target sm_80
.address_size 64

.visible .entry roce_sys_allsum_barrier(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .u64 p_stage,
    .param .u64 p_nbytes,
    .param .u64 p_gpu_flag,
    .param .u64 p_cpu_flag,
    .param .u64 p_seq)
{
  .reg .pred %p<6>;
  .reg .b16 %rs<2>;
  .reg .b32 %r<5>;
  .reg .b64 %rd<16>;

  ld.param.u64 %rd1, [p_in];
  ld.param.u64 %rd2, [p_out];
  ld.param.u64 %rd3, [p_stage];
  ld.param.u64 %rd4, [p_nbytes];
  ld.param.u64 %rd5, [p_gpu_flag];
  ld.param.u64 %rd6, [p_cpu_flag];
  ld.param.u64 %rd7, [p_seq];

  mov.u32 %r1, %tid.x;
  mov.u32 %r2, %ntid.x;
  cvt.u64.u32 %rd8, %r1;
  cvt.u64.u32 %rd9, %r2;
  shr.u64 %rd14, %rd4, 2;        /* n4 = nbytes / 4 */
  shl.b64 %rd15, %rd14, 2;       /* tail_off = n4 * 4 */

  /* 1. Copy in -> stage (u32 strided) */
  mov.u64 %rd10, %rd8;
L_IN:
  setp.ge.u64 %p1, %rd10, %rd14;
  @%p1 bra L_IN_TAIL;
  shl.b64 %rd11, %rd10, 2;
  add.s64 %rd12, %rd1, %rd11;
  ld.global.u32 %r3, [%rd12];
  add.s64 %rd12, %rd3, %rd11;
  st.global.wt.u32 [%rd12], %r3;
  add.u64 %rd10, %rd10, %rd9;
  bra L_IN;

L_IN_TAIL:
  setp.ne.u32 %p2, %r1, 0;
  @%p2 bra L_IN_DONE;
  mov.u64 %rd10, %rd15;
L_IN_B:
  setp.ge.u64 %p4, %rd10, %rd4;
  @%p4 bra L_IN_DONE;
  add.s64 %rd12, %rd1, %rd10;
  ld.global.u8 %rs0, [%rd12];
  add.s64 %rd12, %rd3, %rd10;
  st.global.wt.u8 [%rd12], %rs0;
  add.u64 %rd10, %rd10, 1;
  bra L_IN_B;

L_IN_DONE:
  bar.sync 0;
  @%p2 bra L_WAIT_DONE;

  /* 2. System fence + signal CPU worker */
  membar.sys;
  st.release.sys.global.u64 [%rd5], %rd7;

  /* 3. Spin until CPU worker writes cpu_flag >= seq */
L_SPIN:
  ld.acquire.sys.global.u64 %rd13, [%rd6];
  setp.lt.u64 %p3, %rd13, %rd7;
  @%p3 bra L_SLEEP;
  bra L_WAIT_DONE;
L_SLEEP:
  nanosleep.u32 64;
  bra L_SPIN;

L_WAIT_DONE:
  bar.sync 0;

  /* 4. Copy stage -> out (u32 strided) */
  mov.u64 %rd10, %rd8;
L_OUT:
  setp.ge.u64 %p1, %rd10, %rd14;
  @%p1 bra L_OUT_TAIL;
  shl.b64 %rd11, %rd10, 2;
  add.s64 %rd12, %rd3, %rd11;
  ld.global.cv.u32 %r3, [%rd12];
  add.s64 %rd12, %rd2, %rd11;
  st.global.u32 [%rd12], %r3;
  add.u64 %rd10, %rd10, %rd9;
  bra L_OUT;

L_OUT_TAIL:
  @%p2 bra L_OUT_DONE;
  mov.u64 %rd10, %rd15;
L_OUT_B:
  setp.ge.u64 %p5, %rd10, %rd4;
  @%p5 bra L_OUT_DONE;
  add.s64 %rd12, %rd3, %rd10;
  ld.global.cv.u8 %rs1, [%rd12];
  add.s64 %rd12, %rd2, %rd10;
  st.global.u8 [%rd12], %rs1;
  add.u64 %rd10, %rd10, 1;
  bra L_OUT_B;

L_OUT_DONE:
  ret;
}
)";

/* Read raw GPU/unified pointer directly from MLX's CudaBuffer without calling
 * array::data() / Buffer::raw_ptr(), which would synchronously migrate a
 * pending cudaMallocAsync buffer to unified memory before the preceding CUDA
 * kernel executes. */
static inline void* cuda_arr_ptr(const mx::array& arr) {
  auto* cbuf = static_cast<mx::cu::CudaBuffer*>(arr.buffer().ptr());
  if (!cbuf || !cbuf->data) return nullptr;
  return static_cast<char*>(cbuf->data) + arr.offset();
}

struct alignas(64) CudaFlagBlock {
  std::atomic<uint64_t> gpu_flag;
  char pad[56];
  std::atomic<uint64_t> cpu_flag;
};

struct CudaWorkerTask {
  char* stage_host{nullptr};
  size_t n_bytes{0};
  int32_t dtype_code{DTYPE_F32};
  uint64_t seq{0};
};

class CudaChannelWorker {
 public:
  explicit CudaChannelWorker(std::shared_ptr<RoceMlxChannel> ch)
      : ch_(std::move(ch)), seq_dep_(uint8_t(0)) {
    mx::cu::device(0).make_current();
    CUresult rc = cuModuleLoadData(&mod_, kSysBarrierPtx);
    if (rc != CUDA_SUCCESS) {
      throw std::runtime_error(
          "cuModuleLoadData(roce_sys_allsum_barrier) failed (rc=" +
          std::to_string(static_cast<int>(rc)) + ")");
    }
    rc = cuModuleGetFunction(&fn_, mod_, "roce_sys_allsum_barrier");
    if (rc != CUDA_SUCCESS) {
      cuModuleUnload(mod_);
      mod_ = nullptr;
      throw std::runtime_error(
          "cuModuleGetFunction(roce_sys_allsum_barrier) failed (rc=" +
          std::to_string(static_cast<int>(rc)) + ")");
    }
    void* fp = nullptr;
    rc = cuMemHostAlloc(&fp, sizeof(CudaFlagBlock), CU_MEMHOSTALLOC_DEVICEMAP);
    if (rc != CUDA_SUCCESS || !fp) {
      cuModuleUnload(mod_);
      mod_ = nullptr;
      throw std::runtime_error("cuMemHostAlloc(CudaFlagBlock) failed");
    }
    std::memset(fp, 0, sizeof(CudaFlagBlock));
    flags_host_ = static_cast<CudaFlagBlock*>(fp);
    CUdeviceptr fdev = 0;
    rc = cuMemHostGetDevicePointer(&fdev, fp, 0);
    if (rc != CUDA_SUCCESS) {
      cuMemFreeHost(fp);
      flags_host_ = nullptr;
      cuModuleUnload(mod_);
      mod_ = nullptr;
      throw std::runtime_error("cuMemHostGetDevicePointer(CudaFlagBlock) failed");
    }
    gpu_flag_dev_ = fdev + offsetof(CudaFlagBlock, gpu_flag);
    cpu_flag_dev_ = fdev + offsetof(CudaFlagBlock, cpu_flag);
    ensure_stage_buf(kInitialStageBytes);
    th_ = std::thread([this]() { run(); });
  }

  ~CudaChannelWorker() { close(); }

  void close() {
    bool expected = false;
    if (stopped_.compare_exchange_strong(expected, true)) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        cv_.notify_all();
      }
      /* Unblock any in-flight GPU spin kernel before joining. */
      if (flags_host_) {
        uint64_t cur = ev_seq_.load(std::memory_order_acquire);
        flags_host_->cpu_flag.store(cur + 1024, std::memory_order_release);
      }
      if (th_.joinable()) th_.join();
    }
    if (ch_) ch_->close();
    std::lock_guard<std::mutex> lk(stage_mu_);
    if (stage_host_) {
      cuMemFreeHost(stage_host_);
      stage_host_ = nullptr;
      stage_dev_ = 0;
      stage_cap_ = 0;
    }
    for (void* p : retired_stage_bufs_) {
      if (p) cuMemFreeHost(p);
    }
    retired_stage_bufs_.clear();
    if (flags_host_) {
      cuMemFreeHost(flags_host_);
      flags_host_ = nullptr;
    }
    if (mod_) {
      cuModuleUnload(mod_);
      mod_ = nullptr;
      fn_ = nullptr;
    }
  }

  std::shared_ptr<RoceMlxChannel> ch() const { return ch_; }
  const mx::array& seq_dep() const { return seq_dep_; }

  void enqueue(
      mx::cu::CommandEncoder& enc,
      const mx::array& in,
      mx::array& out,
      int32_t dtype_code) {
    const size_t nbytes = in.nbytes();
    void* in_ptr = cuda_arr_ptr(in);
    void* out_ptr = cuda_arr_ptr(out);
    if (!in_ptr || !out_ptr) {
      throw std::runtime_error("RoceCudaAllSumPrim: null buffer pointer");
    }

    auto [stage_h, stage_d] = ensure_stage_buf(nbytes);
    const uint64_t seq = ev_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
    {
      std::lock_guard<std::mutex> lk(mu_);
      q_.push_back(CudaWorkerTask{stage_h, nbytes, dtype_code, seq});
      cv_.notify_one();
    }

    CUdeviceptr in_d = reinterpret_cast<CUdeviceptr>(in_ptr);
    CUdeviceptr out_d = reinterpret_cast<CUdeviceptr>(out_ptr);
    uint64_t nb = static_cast<uint64_t>(nbytes);
    uint64_t seq_arg = seq;
    CUdeviceptr stage_arg = stage_d;
    CUdeviceptr gflag_arg = gpu_flag_dev_;
    CUdeviceptr cflag_arg = cpu_flag_dev_;
    void* params[7] = {
        &in_d, &out_d, &stage_arg, &nb, &gflag_arg, &cflag_arg, &seq_arg};
    enc.add_kernel_node_raw(
        fn_, dim3(1, 1, 1), dim3(256, 1, 1), dim3(0, 0, 0), 0, params);
  }

 private:
  std::pair<char*, CUdeviceptr> ensure_stage_buf(size_t n_bytes) {
    std::lock_guard<std::mutex> lk(stage_mu_);
    if (n_bytes <= stage_cap_ && stage_host_ != nullptr) {
      return {static_cast<char*>(stage_host_), stage_dev_};
    }
    size_t new_cap = std::max(
        n_bytes, std::max(kInitialStageBytes, stage_cap_ * 2));
    mx::cu::device(0).make_current();
    void* new_host = nullptr;
    CUresult rc = cuMemHostAlloc(&new_host, new_cap, CU_MEMHOSTALLOC_DEVICEMAP);
    if (rc != CUDA_SUCCESS || !new_host) {
      throw std::runtime_error(
          "cuMemHostAlloc(stage) failed (rc=" +
          std::to_string(static_cast<int>(rc)) +
          ", bytes=" + std::to_string(new_cap) + ")");
    }
    CUdeviceptr new_dev = 0;
    rc = cuMemHostGetDevicePointer(&new_dev, new_host, 0);
    if (rc != CUDA_SUCCESS) {
      cuMemFreeHost(new_host);
      throw std::runtime_error("cuMemHostGetDevicePointer(stage) failed");
    }
    if (stage_host_ != nullptr) {
      retired_stage_bufs_.push_back(stage_host_);
    }
    stage_host_ = new_host;
    stage_dev_ = new_dev;
    stage_cap_ = new_cap;
    return {static_cast<char*>(stage_host_), stage_dev_};
  }

  void run() {
    while (true) {
      CudaWorkerTask t;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this]() {
          return !q_.empty() || stopped_.load(std::memory_order_acquire);
        });
        if (q_.empty() && stopped_.load(std::memory_order_acquire)) return;
        t = q_.front();
        q_.pop_front();
      }

      const uint64_t wait_t0 = now_ns();
      while (flags_host_->gpu_flag.load(std::memory_order_acquire) < t.seq) {
        if (stopped_.load(std::memory_order_acquire)) {
          flags_host_->cpu_flag.store(t.seq, std::memory_order_release);
          return;
        }
        if (now_ns() - wait_t0 >= kSpinBeforeBackoffNs) {
          ::usleep(10);
        } else {
#if defined(__aarch64__)
          __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__)
          __asm__ volatile("pause" ::: "memory");
#endif
        }
      }

      try {
        ch_->all_sum_raw(t.stage_host, t.stage_host, t.n_bytes, t.dtype_code);
      } catch (const std::exception& e) {
        ch_->record_error(e.what());
      } catch (...) {
        ch_->record_error("unknown error in CUDA RoCE worker");
      }
      /* Always release GPU spin kernel even on error to prevent GPU hang. */
      flags_host_->cpu_flag.store(t.seq, std::memory_order_release);
    }
  }

  std::shared_ptr<RoceMlxChannel> ch_;
  mx::array seq_dep_;
  CUmodule mod_{nullptr};
  CUfunction fn_{nullptr};
  CudaFlagBlock* flags_host_{nullptr};
  CUdeviceptr gpu_flag_dev_{0};
  CUdeviceptr cpu_flag_dev_{0};
  std::mutex stage_mu_;
  void* stage_host_{nullptr};
  CUdeviceptr stage_dev_{0};
  size_t stage_cap_{0};
  std::vector<void*> retired_stage_bufs_;
  std::atomic<uint64_t> ev_seq_{0};
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<CudaWorkerTask> q_;
  std::atomic<bool> stopped_{false};
  std::thread th_;
};

static int32_t mlx_dtype_to_code(mx::Dtype dt) {
  if (dt == mx::bfloat16) return DTYPE_BF16;
  if (dt == mx::float16) return DTYPE_F16;
  if (dt == mx::float32) return DTYPE_F32;
  throw std::invalid_argument("native all_sum supports bfloat16, float16, float32");
}

class RoceCudaAllSumPrim : public mx::Primitive {
 public:
  RoceCudaAllSumPrim(
      mx::Stream s,
      std::shared_ptr<CudaChannelWorker> worker,
      int32_t dtype_code)
      : mx::Primitive(s), worker_(std::move(worker)), dtype_code_(dtype_code) {}

  void eval_cpu(
      const std::vector<mx::array>& ins,
      std::vector<mx::array>& outs) override {
    auto& in = ins[0];
    auto& out = outs[0];
    if (in.is_donatable() && in.flags().row_contiguous) {
      out.copy_shared_buffer(in);
    } else {
      out.set_data(mx::allocator::malloc(out.nbytes()));
    }
    worker_->ch()->all_sum_raw(
        in.data<char>(), out.data<char>(), in.nbytes(), dtype_code_);
  }

  void eval_gpu(
      const std::vector<mx::array>& ins,
      std::vector<mx::array>& outs) override {
    auto& in = ins[0];
    auto& out = outs[0];
    auto& enc = mx::cu::get_command_encoder(stream());
    if (in.is_donatable() && in.flags().row_contiguous) {
      out.copy_shared_buffer(in);
    } else {
      out.set_data(mx::allocator::malloc(out.nbytes()));
    }
    /* Serialize all native all_sum nodes in graph order so wire seq numbers
     * and the pinned staging buffer never race across independent branches. */
    enc.set_input_array(worker_->seq_dep());
    enc.set_output_array(worker_->seq_dep());
    enc.set_input_array(in);
    enc.set_output_array(out);
    enc.add_temporary(in);
    enc.add_temporary(out);
    worker_->enqueue(enc, in, out, dtype_code_);
  }

  const char* name() const override { return "RoceCudaAllSum"; }
  bool is_equivalent(const mx::Primitive&) const override { return false; }

 private:
  std::shared_ptr<CudaChannelWorker> worker_;
  int32_t dtype_code_;
};

class NativeAllSumBackend {
 public:
  explicit NativeAllSumBackend(std::shared_ptr<RoceMlxChannel> ch)
      : worker_(std::make_shared<CudaChannelWorker>(std::move(ch))) {}

  mx::array all_sum(const mx::array& x) {
    std::string err = worker_->ch()->take_error();
    if (!err.empty()) throw std::runtime_error(err);
    int32_t dt = mlx_dtype_to_code(x.dtype());
    auto s = mx::default_stream(mx::Device::gpu);
    {
      std::lock_guard<std::mutex> lk(stream_mu_);
      last_stream_ = s;
    }
    auto cx = mx::contiguous(x, false, s);
    return mx::array(
        cx.shape(),
        cx.dtype(),
        std::make_shared<RoceCudaAllSumPrim>(s, worker_, dt),
        {cx});
  }

  void sync() {
    std::optional<mx::Stream> st;
    {
      std::lock_guard<std::mutex> lk(stream_mu_);
      st = last_stream_;
    }
    auto cur = mx::default_stream(mx::Device::gpu);
    if (st.has_value() && st->index != cur.index) {
      mx::synchronize(*st);
    }
    mx::synchronize(cur);
    check_error();
  }

  uint64_t get_seq() const { return worker_->ch()->get_seq(); }
  void set_seq(uint64_t s) { worker_->ch()->set_seq(s); }

  nb::dict stats() const {
    auto st = worker_->ch()->stats();
    nb::dict d;
    d["all_sums"] = st.all_sums;
    d["bytes_sent"] = st.bytes_sent;
    d["bytes_recv"] = st.bytes_recv;
    d["comm_us"] = static_cast<double>(st.comm_ns) / 1e3;
    return d;
  }

  void check_error() {
    std::string err = worker_->ch()->take_error();
    if (!err.empty()) throw std::runtime_error(err);
  }

  void close() {
    try {
      sync();
    } catch (...) {
    }
    worker_->close();
  }

 private:
  std::shared_ptr<CudaChannelWorker> worker_;
  std::mutex stream_mu_;
  std::optional<mx::Stream> last_stream_;
};

} // namespace

NB_MODULE(_roce_mlx, m) {
  nb::module_::import_("mlx.core");
  m.attr("BACKEND") = "cuda";

  nb::class_<NativeAllSumBackend>(m, "NativeAllSumBackend")
      .def("all_sum", &NativeAllSumBackend::all_sum)
      .def("sync", &NativeAllSumBackend::sync)
      .def("get_seq", &NativeAllSumBackend::get_seq)
      .def("set_seq", &NativeAllSumBackend::set_seq)
      .def("stats", &NativeAllSumBackend::stats)
      .def("check_error", &NativeAllSumBackend::check_error)
      .def("close", &NativeAllSumBackend::close);

  m.def(
      "make_roce_backend",
      [](const std::string& shim_path,
         int32_t shim_h,
         int rank,
         size_t tx0,
         size_t tx1,
         size_t rx0,
         size_t rx1,
         size_t flag_rel,
         size_t max_bytes,
         size_t direct_threshold,
         uint64_t timeout_us,
         uint64_t start_seq) {
        auto ch = std::make_shared<RoceMlxChannel>(
            shim_path, shim_h, rank, tx0, tx1, rx0, rx1, flag_rel,
            max_bytes, direct_threshold, timeout_us, start_seq);
        return std::make_unique<NativeAllSumBackend>(std::move(ch));
      });

  m.def(
      "make_tcp_backend",
      [](int tcp_fd,
         const std::string& shim_path,
         int rank,
         size_t max_bytes,
         size_t direct_threshold) {
        auto ch = std::make_shared<RoceMlxChannel>(
            tcp_fd, shim_path, rank, max_bytes, direct_threshold);
        return std::make_unique<NativeAllSumBackend>(std::move(ch));
      });
}
