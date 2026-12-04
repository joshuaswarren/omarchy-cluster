/* roce_mlx_ext.mm - macOS Metal MLX GPU-stream native RoCEv2/TCP all_sum
 * primitive. Encodes MTLSharedEvent signal + wait inline on MLX's active Metal
 * CommandEncoder stream and runs RoCEv2/TCP reductions on a pinned C++ worker
 * thread that busy-polls MTLSharedEvent.signaledValue in user space (eliminating
 * 72 Python mx.eval() syncs and XNU waitUntilSignaledValue kernel sleeps).
 */
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>

#include "mlx/allocator.h"
#include "mlx/array.h"
#include "mlx/event.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"

#import <Metal/Metal.h>

#include "roce_mlx_common.h"

#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace mlx::core::metal {
struct CommandEncoder {
  void signal_event(mlx::core::Event event, uint64_t value);
  void wait_event(mlx::core::Event event, uint64_t value);
};
CommandEncoder& get_command_encoder(Stream s);
} // namespace mlx::core::metal

namespace mx = mlx::core;
namespace nb = nanobind;
using namespace omarchy_roce;

namespace {

static constexpr uint64_t kSpinBeforeBackoffNs = 5000000ULL; /* 5 ms */

/* Layout matches mlx::core::metal::EventImpl (mlx/backend/metal/event.h). */
struct MtlEventImplShim {
  std::atomic<mx::Error*> error{nullptr};
  id<MTLSharedEvent> mtl_event;
  explicit MtlEventImplShim(id<MTLSharedEvent> ev) : mtl_event(ev) {}
};

/* Layout matches mlx::core::Event (mlx/event.h). */
struct EventMirror {
  mx::Stream stream;
  std::shared_ptr<void> event;
  uint64_t value;
};
static_assert(sizeof(EventMirror) == sizeof(mx::Event), "mx::Event layout changed");

static mx::Event wrap_mtl_shared_event(mx::Stream s, id<MTLSharedEvent> mtl_ev) {
  mx::Event ev;
  auto impl = std::make_shared<MtlEventImplShim>(mtl_ev);
  auto* mirror = reinterpret_cast<EventMirror*>(&ev);
  mirror->stream = s;
  mirror->event = impl;
  mirror->value = 0;
  return ev;
}

static int32_t mlx_dtype_to_code(mx::Dtype dt) {
  if (dt == mx::bfloat16) return DTYPE_BF16;
  if (dt == mx::float16) return DTYPE_F16;
  if (dt == mx::float32) return DTYPE_F32;
  throw std::invalid_argument("native all_sum supports bfloat16, float16, float32");
}

struct MtlTask {
  const char* in_ptr{nullptr};
  char* out_ptr{nullptr};
  size_t n_bytes{0};
  int32_t dtype_code{DTYPE_F32};
  uint64_t seq{0};
  mx::array keep_in{0};
  mx::array keep_out{0};
};

class MtlChannelWorker {
 public:
  explicit MtlChannelWorker(std::shared_ptr<RoceMlxChannel> ch)
      : ch_(std::move(ch)) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) throw std::runtime_error("MTLCreateSystemDefaultDevice failed");
    gpu_mtl_ = [dev newSharedEvent];
    cpu_mtl_ = [dev newSharedEvent];
    if (!gpu_mtl_ || !cpu_mtl_) {
      throw std::runtime_error("newSharedEvent failed");
    }
    th_ = std::thread([this]() { run(); });
  }

  ~MtlChannelWorker() { close(); }

  void close() {
    bool expected = false;
    if (!stopped_.compare_exchange_strong(expected, true)) return;
    {
      std::lock_guard<std::mutex> lk(mu_);
      cv_.notify_all();
    }
    if (th_.joinable()) th_.join();
    if (ch_) ch_->close();
  }

  std::shared_ptr<RoceMlxChannel> ch() const { return ch_; }

  void enqueue(
      mx::Stream st,
      const mx::array& in,
      mx::array& out,
      int32_t dtype_code) {
    const uint64_t s = ev_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
    {
      std::lock_guard<std::mutex> lk(mu_);
      q_.push_back(MtlTask{
          in.data<char>(), out.data<char>(), in.nbytes(), dtype_code, s, in, out});
      cv_.notify_one();
    }
    auto& enc = mx::metal::get_command_encoder(st);
    enc.signal_event(wrap_mtl_shared_event(st, gpu_mtl_), s);
    enc.wait_event(wrap_mtl_shared_event(st, cpu_mtl_), s);
  }

 private:
  void run() {
    while (true) {
      MtlTask t;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this]() {
          return !q_.empty() || stopped_.load(std::memory_order_acquire);
        });
        if (q_.empty() && stopped_.load(std::memory_order_acquire)) return;
        t = std::move(q_.front());
        q_.pop_front();
      }

      /* User-space MMIO busy-poll on MTLSharedEvent.signaledValue avoids XNU
       * waitUntilSignaledValue kernel sleeps during active decode, backing off
       * gently if idle >5 ms (e.g. long prefill). */
      const uint64_t wait_t0 = now_ns();
      while (gpu_mtl_.signaledValue < t.seq) {
        if (stopped_.load(std::memory_order_acquire)) {
          cpu_mtl_.signaledValue = t.seq;
          return;
        }
        if (now_ns() - wait_t0 >= kSpinBeforeBackoffNs) {
          ::usleep(10);
        } else {
          __asm__ volatile("yield" ::: "memory");
        }
      }

      try {
        ch_->all_sum_raw(t.in_ptr, t.out_ptr, t.n_bytes, t.dtype_code);
      } catch (const std::exception& e) {
        ch_->record_error(e.what());
      } catch (...) {
        ch_->record_error("unknown error in Metal RoCE worker");
      }
      /* Always signal cpu_mtl_ even on error so the GPU command buffer never
       * hits Metal's watchdog timeout. */
      cpu_mtl_.signaledValue = t.seq;
    }
  }

  std::shared_ptr<RoceMlxChannel> ch_;
  id<MTLSharedEvent> gpu_mtl_{nil};
  id<MTLSharedEvent> cpu_mtl_{nil};
  std::atomic<uint64_t> ev_seq_{0};
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<MtlTask> q_;
  std::atomic<bool> stopped_{false};
  std::thread th_;
};

class RoceMetalAllSumPrim : public mx::Primitive {
 public:
  RoceMetalAllSumPrim(
      mx::Stream s,
      std::shared_ptr<MtlChannelWorker> worker,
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
    if (in.is_donatable() && in.flags().row_contiguous) {
      out.copy_shared_buffer(in);
    } else {
      out.set_data(mx::allocator::malloc(out.nbytes()));
    }
    worker_->enqueue(stream(), in, out, dtype_code_);
  }

  const char* name() const override { return "RoceMetalAllSum"; }
  bool is_equivalent(const mx::Primitive&) const override { return false; }

 private:
  std::shared_ptr<MtlChannelWorker> worker_;
  int32_t dtype_code_;
};

class NativeAllSumBackend {
 public:
  explicit NativeAllSumBackend(std::shared_ptr<RoceMlxChannel> ch)
      : worker_(std::make_shared<MtlChannelWorker>(std::move(ch))) {}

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
        std::make_shared<RoceMetalAllSumPrim>(s, worker_, dt),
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
  std::shared_ptr<MtlChannelWorker> worker_;
  std::mutex stream_mu_;
  std::optional<mx::Stream> last_stream_;
};

} // namespace

NB_MODULE(_roce_mlx, m) {
  nb::module_::import_("mlx.core");
  m.attr("BACKEND") = "metal";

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
