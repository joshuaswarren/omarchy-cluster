/* roce_mlx_common.h - Native C++ RoCEv2 & TCP allreduce channel shared by the
 * MLX GPU-stream primitives (CUDA cuGraphAddHostNode on Linux, Metal
 * MTLSharedEvent busy-poll worker on macOS).
 *
 * Calls libroce_shim.so directly via dlopen (reusing the Python-bootstrapped
 * QP/MR handle) for RoCEv2, or a dup'd persistent TCP_NODELAY socket with the
 * identical C fp32-accumulate RNE kernels for bit-identical TCP fallback.
 */
#pragma once

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace omarchy_roce {

static constexpr int32_t DTYPE_F32 = 0;
static constexpr int32_t DTYPE_BF16 = 1;
static constexpr int32_t DTYPE_F16 = 2;

using fn_exchange_reduce_t = int32_t (*)(
    int32_t h, size_t tx_off, size_t rx_off, size_t flag_rel,
    void* buf, size_t count, int32_t dtype_code, uint64_t seq,
    uint64_t timeout_us);
using fn_exchange_buf_t = int32_t (*)(
    int32_t h, size_t tx_off, size_t rx_off, size_t flag_rel,
    const void* src, size_t payload_bytes, uint64_t seq, uint64_t timeout_us);
using fn_reduce_copy_add_t = int32_t (*)(
    int32_t h, size_t dst_off, size_t rx_off, void* keep_buf, size_t count);
using fn_buf_t = void* (*)(int32_t h);
using fn_add_buf_t = void (*)(void* dst, const void* src, size_t count);

static inline uint64_t now_ns() {
  using namespace std::chrono;
  return static_cast<uint64_t>(
      duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

/* Portable IEEE-754 RNE fallbacks matching roce_shim.c bit-for-bit when
 * libroce_shim.so is unavailable on a TCP-only host. */
static inline float bf16_to_f32_fallback(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

static inline uint16_t f32_to_bf16_fallback(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u)
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  uint32_t lsb = (u >> 16) & 1u;
  return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

static inline float f16_to_f32_fallback(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t u;
  if (exp == 0) {
    if (mant == 0) {
      u = sign;
    } else {
      int e = -14;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        e--;
      }
      mant &= 0x03FFu;
      u = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    u = sign | 0x7F800000u | (mant << 13);
    if (mant != 0) u |= 0x00400000u;
  } else {
    u = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

static inline uint16_t f32_to_f16_fallback(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
  uint32_t abs_u = u & 0x7FFFFFFFu;
  if (abs_u > 0x7F800000u) {
    uint16_t payload = static_cast<uint16_t>((abs_u >> 13) & 0x03FFu);
    return static_cast<uint16_t>(sign | 0x7E00u | payload);
  }
  if (abs_u == 0x7F800000u) return static_cast<uint16_t>(sign | 0x7C00u);
  int32_t exp = static_cast<int32_t>((abs_u >> 23) & 0xFFu) - 127;
  uint32_t mant = abs_u & 0x007FFFFFu;
  if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u);
  if (exp >= -14) {
    uint32_t h_exp = static_cast<uint32_t>(exp + 15);
    uint32_t h_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    uint16_t res = static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) res++;
    return res;
  }
  if (exp < -25) return sign;
  mant |= 0x00800000u;
  uint32_t shift = static_cast<uint32_t>(-14 - exp) + 13u;
  uint32_t h_mant = mant >> shift;
  uint32_t half = 1u << (shift - 1u);
  uint32_t rem = mant & ((1u << shift) - 1u);
  uint16_t res = static_cast<uint16_t>(sign | h_mant);
  if (rem > half || (rem == half && (h_mant & 1u))) res++;
  return res;
}

class RoceMlxChannel {
 public:
  /* RoCEv2 constructor: attaches to an already-connected libroce_shim handle. */
  RoceMlxChannel(
      const std::string& shim_path,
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
      uint64_t start_seq)
      : is_roce_(true),
        rank_(rank),
        max_bytes_(max_bytes),
        direct_threshold_(direct_threshold),
        timeout_us_(timeout_us),
        shim_h_(shim_h),
        flag_rel_(flag_rel),
        seq_(start_seq) {
    tx_slots_[0] = tx0;
    tx_slots_[1] = tx1;
    rx_slots_[0] = rx0;
    rx_slots_[1] = rx1;
    load_shim_syms(shim_path, /*required=*/true);
    mr_base_ = static_cast<char*>(fn_buf_(shim_h_));
    if (!mr_base_) {
      close();
      throw std::runtime_error("roce_shim_buf returned NULL");
    }
  }

  /* Native TCP constructor: dups the connected socket fd and optionally loads
   * libroce_shim.so for identical C fp32-accumulate RNE reduction kernels. */
  RoceMlxChannel(
      int tcp_fd,
      const std::string& shim_path,
      int rank,
      size_t max_bytes,
      size_t direct_threshold)
      : is_roce_(false),
        rank_(rank),
        max_bytes_(max_bytes),
        direct_threshold_(direct_threshold),
        timeout_us_(30000000ULL),
        shim_h_(-1),
        flag_rel_(0),
        seq_(0) {
    tcp_fd_ = ::dup(tcp_fd);
    if (tcp_fd_ < 0) {
      throw std::runtime_error("dup(tcp_fd) failed");
    }
    int one = 1;
    ::setsockopt(tcp_fd_, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    ::setsockopt(tcp_fd_, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    if (!shim_path.empty()) {
      load_shim_syms(shim_path, /*required=*/false);
    }
  }

  ~RoceMlxChannel() { close(); }

  RoceMlxChannel(const RoceMlxChannel&) = delete;
  RoceMlxChannel& operator=(const RoceMlxChannel&) = delete;

  void close() {
    bool expected = false;
    if (!closed_.compare_exchange_strong(expected, true)) return;
    if (tcp_fd_ >= 0) {
      ::shutdown(tcp_fd_, SHUT_RDWR);
      ::close(tcp_fd_);
      tcp_fd_ = -1;
    }
    if (dl_handle_) {
      ::dlclose(dl_handle_);
      dl_handle_ = nullptr;
    }
  }

  bool is_roce() const { return is_roce_; }
  int rank() const { return rank_; }
  size_t max_bytes() const { return max_bytes_; }
  size_t direct_threshold() const { return direct_threshold_; }

  uint64_t get_seq() const { return seq_.load(std::memory_order_acquire); }
  void set_seq(uint64_t s) { seq_.store(s, std::memory_order_release); }

  void record_error(const std::string& msg) {
    std::lock_guard<std::mutex> lk(err_mu_);
    if (last_err_.empty()) last_err_ = msg;
  }

  std::string take_error() {
    std::lock_guard<std::mutex> lk(err_mu_);
    std::string out;
    out.swap(last_err_);
    return out;
  }

  bool has_error() const {
    std::lock_guard<std::mutex> lk(err_mu_);
    return !last_err_.empty();
  }

  struct Stats {
    uint64_t all_sums;
    uint64_t bytes_sent;
    uint64_t bytes_recv;
    uint64_t comm_ns;
  };

  Stats stats() const {
    return Stats{
        all_sums_.load(std::memory_order_relaxed),
        bytes_sent_.load(std::memory_order_relaxed),
        bytes_recv_.load(std::memory_order_relaxed),
        comm_ns_.load(std::memory_order_relaxed),
    };
  }

  /* Execute exact in-place all_sum on unified-memory pointers [in_ptr -> out_ptr].
   * Runs on the CUDA host-node thread or Metal busy-poll worker thread. */
  void all_sum_raw(
      const char* in_ptr,
      char* out_ptr,
      size_t n_bytes,
      int32_t dtype_code) {
    if (closed_.load(std::memory_order_acquire)) {
      throw std::runtime_error("RoceMlxChannel is closed");
    }
    if (n_bytes == 0) return;
    if (in_ptr != out_ptr) {
      std::memcpy(out_ptr, in_ptr, n_bytes);
    }
    const size_t elem = (dtype_code == DTYPE_F32) ? 4u : 2u;
    const size_t min_step = 2u * elem;
    const uint64_t t0 = now_ns();

    if (n_bytes <= direct_threshold_ && n_bytes <= max_bytes_) {
      allreduce_direct(out_ptr, n_bytes, elem, dtype_code);
    } else {
      const size_t max_chunk = ((2u * max_bytes_) / min_step) * min_step;
      if (max_chunk < min_step || (n_bytes % min_step) != 0) {
        throw std::runtime_error("native all_sum requires even element count above direct_threshold");
      }
      for (size_t off = 0; off < n_bytes; off += max_chunk) {
        size_t chunk = (n_bytes - off < max_chunk) ? (n_bytes - off) : max_chunk;
        if (chunk <= direct_threshold_ && chunk <= max_bytes_) {
          allreduce_direct(out_ptr + off, chunk, elem, dtype_code);
        } else {
          allreduce_ring(out_ptr + off, chunk, elem, dtype_code);
        }
      }
    }

    const uint64_t dt = now_ns() - t0;
    comm_ns_.fetch_add(dt, std::memory_order_relaxed);
    all_sums_.fetch_add(1, std::memory_order_relaxed);
    bytes_sent_.fetch_add(n_bytes, std::memory_order_relaxed);
    bytes_recv_.fetch_add(n_bytes, std::memory_order_relaxed);
  }

 private:
  void load_shim_syms(const std::string& path, bool required) {
    dl_handle_ = ::dlopen(path.c_str(), RTLD_NOW | RTLD_NOLOAD);
    if (!dl_handle_) dl_handle_ = ::dlopen(path.c_str(), RTLD_NOW);
    if (!dl_handle_) {
      if (required) {
        throw std::runtime_error(
            std::string("dlopen failed for ") + path + ": " +
            (::dlerror() ? ::dlerror() : "unknown"));
      }
      return;
    }
    fn_exchange_reduce_ = reinterpret_cast<fn_exchange_reduce_t>(
        ::dlsym(dl_handle_, "roce_shim_exchange_reduce"));
    fn_exchange_buf_ = reinterpret_cast<fn_exchange_buf_t>(
        ::dlsym(dl_handle_, "roce_shim_exchange_buf"));
    fn_reduce_f32_ = reinterpret_cast<fn_reduce_copy_add_t>(
        ::dlsym(dl_handle_, "roce_shim_reduce_copy_add_f32"));
    fn_reduce_bf16_ = reinterpret_cast<fn_reduce_copy_add_t>(
        ::dlsym(dl_handle_, "roce_shim_reduce_copy_add_bf16"));
    fn_reduce_f16_ = reinterpret_cast<fn_reduce_copy_add_t>(
        ::dlsym(dl_handle_, "roce_shim_reduce_copy_add_f16"));
    fn_buf_ = reinterpret_cast<fn_buf_t>(::dlsym(dl_handle_, "roce_shim_buf"));
    fn_add_f32_ = reinterpret_cast<fn_add_buf_t>(
        ::dlsym(dl_handle_, "roce_shim_add_f32_buf"));
    fn_add_bf16_ = reinterpret_cast<fn_add_buf_t>(
        ::dlsym(dl_handle_, "roce_shim_add_bf16_buf"));
    fn_add_f16_ = reinterpret_cast<fn_add_buf_t>(
        ::dlsym(dl_handle_, "roce_shim_add_f16_buf"));
    if (required && (!fn_exchange_reduce_ || !fn_exchange_buf_ ||
                     !fn_reduce_f32_ || !fn_reduce_bf16_ || !fn_reduce_f16_ ||
                     !fn_buf_)) {
      close();
      throw std::runtime_error("libroce_shim.so missing required native symbols");
    }
  }

  uint64_t next_seq() { return seq_.fetch_add(1, std::memory_order_acq_rel) + 1; }

  void add_buf_inplace(void* dst, const void* src, size_t count, int32_t dt) {
    if (dt == DTYPE_F32) {
      if (fn_add_f32_) { fn_add_f32_(dst, src, count); return; }
      auto* d = static_cast<float*>(dst);
      const auto* s = static_cast<const float*>(src);
      for (size_t i = 0; i < count; ++i) d[i] += s[i];
    } else if (dt == DTYPE_BF16) {
      if (fn_add_bf16_) { fn_add_bf16_(dst, src, count); return; }
      auto* d = static_cast<uint16_t*>(dst);
      const auto* s = static_cast<const uint16_t*>(src);
      for (size_t i = 0; i < count; ++i) {
        d[i] = f32_to_bf16_fallback(
            bf16_to_f32_fallback(d[i]) + bf16_to_f32_fallback(s[i]));
      }
    } else {
      if (fn_add_f16_) { fn_add_f16_(dst, src, count); return; }
      auto* d = static_cast<uint16_t*>(dst);
      const auto* s = static_cast<const uint16_t*>(src);
      for (size_t i = 0; i < count; ++i) {
        d[i] = f32_to_f16_fallback(
            f16_to_f32_fallback(d[i]) + f16_to_f32_fallback(s[i]));
      }
    }
  }

  void send_all_tcp(const char* ptr, size_t n) {
    size_t sent = 0;
#ifdef MSG_NOSIGNAL
    const int flags = MSG_NOSIGNAL;
#else
    const int flags = 0;
#endif
    while (sent < n) {
      ssize_t rc = ::send(tcp_fd_, ptr + sent, n - sent, flags);
      if (rc < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error("TCP send failed");
      }
      if (rc == 0) throw std::runtime_error("TCP peer closed during send");
      sent += static_cast<size_t>(rc);
    }
  }

  void recv_exact_tcp(char* ptr, size_t n) {
    size_t got = 0;
    while (got < n) {
      ssize_t rc = ::recv(tcp_fd_, ptr + got, n - got, 0);
      if (rc < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error("TCP recv failed");
      }
      if (rc == 0) throw std::runtime_error("TCP peer closed during recv");
      got += static_cast<size_t>(rc);
    }
  }

  void exchange_tcp(const char* src, char* dst, size_t n) {
    if (n <= 65536u) {
      send_all_tcp(src, n);
      recv_exact_tcp(dst, n);
      return;
    }
    std::exception_ptr tx_err;
    std::exception_ptr rx_err;
    std::thread tx([&]() {
      try {
        send_all_tcp(src, n);
      } catch (...) {
        tx_err = std::current_exception();
        ::shutdown(tcp_fd_, SHUT_RDWR);
      }
    });
    try {
      recv_exact_tcp(dst, n);
    } catch (...) {
      rx_err = std::current_exception();
      ::shutdown(tcp_fd_, SHUT_RDWR);
    }
    tx.join();
    if (rx_err) std::rethrow_exception(rx_err);
    if (tx_err) std::rethrow_exception(tx_err);
  }

  void allreduce_direct(char* buf, size_t n_bytes, size_t elem, int32_t dt) {
    const size_t count = n_bytes / elem;
    if (is_roce_) {
      const uint64_t s = next_seq();
      const size_t slot = static_cast<size_t>(s & 1ULL);
      int32_t rc = fn_exchange_reduce_(
          shim_h_, tx_slots_[slot], rx_slots_[slot], flag_rel_,
          buf, count, dt, s, timeout_us_);
      if (rc != 0) {
        throw std::runtime_error(
            "roce_shim_exchange_reduce failed: " + std::to_string(rc));
      }
      return;
    }
    if (tcp_scratch_.size() < n_bytes) tcp_scratch_.resize(n_bytes);
    exchange_tcp(buf, tcp_scratch_.data(), n_bytes);
    add_buf_inplace(buf, tcp_scratch_.data(), count, dt);
  }

  void allreduce_ring(char* buf, size_t n_bytes, size_t elem, int32_t dt) {
    const size_t half = n_bytes / 2u;
    const size_t count = half / elem;
    char* send_ptr = (rank_ == 0) ? (buf + half) : buf;
    char* keep_ptr = (rank_ == 0) ? buf : (buf + half);

    if (is_roce_) {
      const uint64_t s1 = next_seq();
      const size_t slot1 = static_cast<size_t>(s1 & 1ULL);
      int32_t rc = fn_exchange_buf_(
          shim_h_, tx_slots_[slot1], rx_slots_[slot1], flag_rel_,
          send_ptr, half, s1, timeout_us_);
      if (rc != 0) {
        throw std::runtime_error(
            "roce_shim_exchange_buf step1 failed: " + std::to_string(rc));
      }
      const uint64_t s2 = next_seq();
      const size_t slot2 = static_cast<size_t>(s2 & 1ULL);
      fn_reduce_copy_add_t red = (dt == DTYPE_F32) ? fn_reduce_f32_
                               : (dt == DTYPE_BF16) ? fn_reduce_bf16_
                                                    : fn_reduce_f16_;
      rc = red(shim_h_, tx_slots_[slot2], rx_slots_[slot1], keep_ptr, count);
      if (rc != 0) {
        throw std::runtime_error(
            "roce_shim_reduce_copy_add failed: " + std::to_string(rc));
      }
      rc = fn_exchange_buf_(
          shim_h_, tx_slots_[slot2], rx_slots_[slot2], flag_rel_,
          nullptr, half, s2, timeout_us_);
      if (rc != 0) {
        throw std::runtime_error(
            "roce_shim_exchange_buf step2 failed: " + std::to_string(rc));
      }
      std::memcpy(send_ptr, mr_base_ + rx_slots_[slot2], half);
      return;
    }

    if (tcp_scratch_.size() < half) tcp_scratch_.resize(half);
    exchange_tcp(send_ptr, tcp_scratch_.data(), half);
    add_buf_inplace(keep_ptr, tcp_scratch_.data(), count, dt);
    exchange_tcp(keep_ptr, send_ptr, half);
  }

  bool is_roce_;
  int rank_;
  size_t max_bytes_;
  size_t direct_threshold_;
  uint64_t timeout_us_;

  void* dl_handle_{nullptr};
  int32_t shim_h_{-1};
  size_t tx_slots_[2]{0, 0};
  size_t rx_slots_[2]{0, 0};
  size_t flag_rel_{0};
  char* mr_base_{nullptr};
  std::atomic<uint64_t> seq_{0};

  int tcp_fd_{-1};
  std::vector<char> tcp_scratch_;

  fn_exchange_reduce_t fn_exchange_reduce_{nullptr};
  fn_exchange_buf_t fn_exchange_buf_{nullptr};
  fn_reduce_copy_add_t fn_reduce_f32_{nullptr};
  fn_reduce_copy_add_t fn_reduce_bf16_{nullptr};
  fn_reduce_copy_add_t fn_reduce_f16_{nullptr};
  fn_buf_t fn_buf_{nullptr};
  fn_add_buf_t fn_add_f32_{nullptr};
  fn_add_buf_t fn_add_bf16_{nullptr};
  fn_add_buf_t fn_add_f16_{nullptr};

  std::atomic<bool> closed_{false};
  std::atomic<uint64_t> all_sums_{0};
  std::atomic<uint64_t> bytes_sent_{0};
  std::atomic<uint64_t> bytes_recv_{0};
  std::atomic<uint64_t> comm_ns_{0};

  mutable std::mutex err_mu_;
  std::string last_err_;
};

} // namespace omarchy_roce
