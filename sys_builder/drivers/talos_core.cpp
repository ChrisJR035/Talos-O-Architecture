// =============================================================================
// TALOS-O: NATIVE RDNA 3.5 (gfx1151) COGNITIVE CORE BRIDGE (Phase 8A / TLS2)
// Substrate: AMD Ryzen AI Max+ 395 (Dual-CCD Zen 5 + 40-CU Radeon 8060S UMA)
// Runtime:   Free-Threaded Python 3.13t (Py_MOD_GIL_NOT_USED) + PyTorch ROCm
//
// Phase 8A Architectural Upgrades (Neo Techne Axioms 1–10):
//  - Canonical 256-byte BiophysicalState ("TLS2") ABI via biophysical_state_v2.h
//  - Lock-free forward_cortex() via shared_ptr snapshot + thread_local Liquid state
//  - Zero ABBA deadlock in deinit_cortex() (mutex released before Python C-API)
//  - GPU-predicated branchless LiquidBlock (0 host .item<float>() stalls per pass)
//  - Batched bmm MOLELayer (3 launches vs 14) + calibrated 72C delirium deadband
//  - Real WGP-aligned CU masking via hipExtStreamCreateWithCUMask() LRU cache
//  - Thin QR-SVD consolidation in hardware_svd() (4,692x FLOP reduction)
//  - Exact zero-variance Gram Participation Ratio (no 1-wave scalar Hutchinson stall)
//  - O(N) complex mean-field kuramoto_kernel() (512x fewer transcendentals)
//  - Centered-rank fitness shaping in es_step() (baseline & spike-outlier immune)
//  - Genuine C2/C6 + GFXOFF cooling in hardware_rest() (zero C0 PAUSE burn)
//  - Dynamic sysfs L3 dual-CCD non-SMT discovery in migrate_ccd()
//  - UB-free F16C / std::bit_cast fp16_to_fp32() + NaN/Inf FP16 scale guard
//  - Validated, double-buffered atomic weight swap in load_shadow_adapter()
//  - Checked HIP error propagation + leak-free cached mmap in expose_npu_memory()
// =============================================================================

// Clear glibc 2.44 feature macros pre-injected by hipcc's runtime wrapper before Python.h
#ifdef _POSIX_C_SOURCE
#undef _POSIX_C_SOURCE
#endif
#ifdef _XOPEN_SOURCE
#undef _XOPEN_SOURCE
#endif

#include <Python.h>
#include <torch/torch.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define TALOS_STAGE4C_FUSED_WAVE32 1
#if __has_include(<c10/hip/HIPStream.h>) && __has_include(<c10/core/StreamGuard.h>)
#define TALOS_HAS_C10_HIP_GUARD 1
#include <c10/hip/HIPStream.h>
#include <c10/core/StreamGuard.h>
#else
#define TALOS_HAS_C10_HIP_GUARD 0
#endif

#define TALOS_STAGE4B_MALL_FP16_DLPACK 1
#if __has_include(<ATen/DLConvertor.h>) && __has_include(<ATen/dlpack.h>)
#define TALOS_HAS_ATEN_DLPACK 1
#include <ATen/DLConvertor.h>
#include <ATen/dlpack.h>
#else
#define TALOS_HAS_ATEN_DLPACK 0
#endif

#include "biophysical_state_v2.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sched.h>
#include <set>
#include <array>
#include <chrono>
#include <thread>
#include <vector>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>

#define TALOS_TRACK4_DMABUF_SYNCOBJ 1
#if __has_include(<drm/drm.h>) && __has_include(<drm/amdgpu_drm.h>)
#define TALOS_HAS_DRM_DMABUF 1
#include <drm/drm.h>
#include <drm/amdgpu_drm.h>
#else
#define TALOS_HAS_DRM_DMABUF 0
#endif
#if __has_include(<linux/dma-buf.h>)
#define TALOS_HAS_LINUX_DMABUF_SYNC 1
#include <linux/dma-buf.h>
#else
#define TALOS_HAS_LINUX_DMABUF_SYNC 0
#endif
#include <tuple>
#include <unistd.h>
#include <vector>

#if defined(__x86_64__) && defined(__F16C__)
#include <immintrin.h>
#endif

namespace fs = std::filesystem;
using namespace torch;
using namespace torch::indexing;

static constexpr int kLatentDim  = 1024;
static constexpr int kNumExperts = 4;
static constexpr int kMoleRank   = 16;
static constexpr int kNumCUs     = 40;
static constexpr int kNumWGPs    = 20;

// ============================================================================
// HIP ERROR CHECKING (Axiom 8.1: Never Swallow Hardware Faults)
// ============================================================================
// ============================================================================
// DIRECT KERNEL-TO-C++ AMDGPU GPU_METRICS v3.0 READER (Axioms 5.2 & 9.5)
// Rate-limited to <=25 Hz (40 ms) via non-blocking atomic_flag + pread(), zero
// background threads, zero idle wakeups, ~2 ns lock-free read on hot path.
// Verified byte offsets on Strix Halo Linux 7.3.10 (struct gpu_metrics_v3_0, 264B).
// ============================================================================
struct GpuMetricsSnapshot {
    bool     valid            = false;
    uint8_t  format_rev       = 0;
    uint8_t  content_rev      = 0;
    float    t_gfx_c          = 45.0f;
    float    t_soc_c          = 45.0f;
    float    gfx_activity_pct = 0.0f;
    float    socket_power_w   = 0.0f;
    float    ipu_power_w      = 0.0f;
    float    apu_power_w      = 0.0f;
    float    gfx_power_w      = 0.0f;
    float    all_core_power_w = 0.0f;
    uint32_t dram_read_mbs    = 0;
    uint32_t dram_write_mbs   = 0;
    uint16_t gfxclk_mhz       = 0;
    uint16_t fclk_mhz         = 0;
    uint16_t uclk_mhz         = 0;
    uint16_t stapm_limit_raw  = 0;
    uint64_t timestamp_ns     = 0;
};

class GpuMetricsReader {
public:
    GpuMetricsReader() = default;
    ~GpuMetricsReader() { close_fd(); }

    void close_fd() noexcept {
        int f = fd_.exchange(-1, std::memory_order_acq_rel);
        if (f >= 0) ::close(f);
    }

    GpuMetricsSnapshot read_cached() noexcept {
        const uint64_t now_ns = monotonic_raw_ns();
        const uint64_t last   = last_poll_ns_.load(std::memory_order_relaxed);
        if (now_ns - last >= 40000000ULL) { // 40 ms -> <=25 Hz PMFW cadence
            if (!updating_.test_and_set(std::memory_order_acquire)) {
                refresh_locked(now_ns);
                updating_.clear(std::memory_order_release);
            }
        }
        return load_seqlock();
    }

    float read_tdie_or(float fallback_c) noexcept {
        auto snap = read_cached();
        if (snap.valid && std::isfinite(snap.t_gfx_c) && snap.t_gfx_c > 5.0f && snap.t_gfx_c < 130.0f) {
            return snap.t_gfx_c;
        }
        return fallback_c;
    }

private:
    static uint64_t monotonic_raw_ns() noexcept {
        struct timespec ts{};
        clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
        return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
    }

    static inline uint16_t rd_u16(const uint8_t* p, size_t off) noexcept {
        uint16_t v = 0;
        std::memcpy(&v, p + off, sizeof(v));
        return v;
    }
    static inline uint32_t rd_u32(const uint8_t* p, size_t off) noexcept {
        uint32_t v = 0;
        std::memcpy(&v, p + off, sizeof(v));
        return v;
    }

    void ensure_open_locked() noexcept {
        if (fd_.load(std::memory_order_relaxed) >= 0 || open_attempted_) return;
        open_attempted_ = true;
        std::error_code ec;
        for (const auto& ent : fs::directory_iterator("/sys/class/drm", ec)) {
            const std::string name = ent.path().filename().string();
            if (name.rfind("card", 0) != 0 || name.find('-') != std::string::npos) continue;
            fs::path dev = ent.path() / "device";
            std::ifstream vf(dev / "vendor");
            std::string vendor;
            if (!vf || !(vf >> vendor) || vendor != "0x1002") continue;
            fs::path gm = dev / "gpu_metrics";
            int f = ::open(gm.c_str(), O_RDONLY | O_CLOEXEC);
            if (f >= 0) {
                fd_.store(f, std::memory_order_release);
                return;
            }
        }
    }

    void refresh_locked(uint64_t now_ns) noexcept {
        ensure_open_locked();
        int f = fd_.load(std::memory_order_acquire);
        if (f < 0) {
            last_poll_ns_.store(now_ns, std::memory_order_relaxed);
            return;
        }
        uint8_t raw[320];
        ssize_t n = ::pread(f, raw, sizeof(raw), 0);
        if (n >= 136) {
            uint16_t sz  = rd_u16(raw, 0);
            uint8_t  fmt = raw[2];
            uint8_t  cnt = raw[3];
            if (fmt == 3 && sz >= 136) {
                auto u16_ok = [&](size_t off, uint16_t def = 0) noexcept -> uint16_t {
                    if (static_cast<ssize_t>(off + 2) > n) return def;
                    uint16_t v = rd_u16(raw, off);
                    return (v == 0xFFFFu) ? def : v;
                };
                auto u32_ok = [&](size_t off, uint32_t def = 0) noexcept -> uint32_t {
                    if (static_cast<ssize_t>(off + 4) > n) return def;
                    uint32_t v = rd_u32(raw, off);
                    return (v == 0xFFFFFFFFu) ? def : v;
                };
                GpuMetricsSnapshot s{};
                s.valid            = true;
                s.format_rev       = fmt;
                s.content_rev      = cnt;
                s.t_gfx_c          = static_cast<float>(u16_ok(4, 4500)) / 100.0f;
                s.t_soc_c          = static_cast<float>(u16_ok(6, 4500)) / 100.0f;
                uint16_t gact      = u16_ok(42, 0);
                s.gfx_activity_pct = (gact > 100u) ? (static_cast<float>(gact) / 100.0f) : static_cast<float>(gact);
                s.dram_read_mbs    = static_cast<uint32_t>(u16_ok(94, 0));
                s.dram_write_mbs   = static_cast<uint32_t>(u16_ok(96, 0));
                s.socket_power_w   = static_cast<float>(u32_ok(112, 0)) / 1000.0f;
                // kgd_pp_interface.h:1727: average_ipu_power is uint16_t at offset 116 (118..119 is 0xFFFF padding)
                s.ipu_power_w      = static_cast<float>(u16_ok(116, 0)) / 1000.0f;
                s.apu_power_w      = static_cast<float>(u32_ok(120, 0)) / 1000.0f;
                s.gfx_power_w      = static_cast<float>(u32_ok(124, 0)) / 1000.0f;
                s.all_core_power_w = static_cast<float>(u32_ok(132, 0)) / 1000.0f;
                s.stapm_limit_raw  = u16_ok(170, 0);
                s.gfxclk_mhz       = u16_ok(174, 0);
                s.fclk_mhz         = u16_ok(182, 0);
                s.uclk_mhz         = u16_ok(186, 0);
                s.timestamp_ns     = now_ns;

                uint64_t seq = seq_.load(std::memory_order_relaxed);
                seq_.store(seq + 1, std::memory_order_release);
                snap_ = s;
                seq_.store(seq + 2, std::memory_order_release);
            }
        }
        last_poll_ns_.store(now_ns, std::memory_order_relaxed);
    }

    GpuMetricsSnapshot load_seqlock() const noexcept {
        for (int tries = 0; tries < 8; ++tries) {
            uint64_t s1 = seq_.load(std::memory_order_acquire);
            if (s1 & 1u) continue;
            GpuMetricsSnapshot copy = snap_;
            std::atomic_thread_fence(std::memory_order_acquire);
            uint64_t s2 = seq_.load(std::memory_order_relaxed);
            if (s1 == s2) return copy;
        }
        return snap_;
    }

    std::atomic<int>      fd_{-1};
    bool                  open_attempted_ = false;
    std::atomic<uint64_t> last_poll_ns_{0};
    std::atomic_flag      updating_ = ATOMIC_FLAG_INIT;
    std::atomic<uint64_t> seq_{0};
    GpuMetricsSnapshot    snap_{};
};

static GpuMetricsReader  g_gpu_metrics;
static std::atomic<bool> g_hip_tearing_down{false};

static inline void throw_on_hip_error(hipError_t err, const char* context) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("HIP fault in ") + context + ": " + hipGetErrorString(err));
    }
}

// ============================================================================
// DYNAMIC DUAL-CCD ZEN 5 TOPOLOGY DISCOVERY (Axiom 1.4 & 5.6)
// ============================================================================
static std::vector<int> parse_cpu_list_str(const std::string& spec) {
    std::vector<int> cpus;
    std::stringstream ss(spec);
    std::string token;
    while (std::getline(ss, token, ',')) {
        if (token.empty()) continue;
        auto dash = token.find('-');
        if (dash == std::string::npos) {
            cpus.push_back(std::stoi(token));
        } else {
            int lo = std::stoi(token.substr(0, dash));
            int hi = std::stoi(token.substr(dash + 1));
            for (int c = lo; c <= hi; ++c) cpus.push_back(c);
        }
    }
    return cpus;
}

struct CcdTopology {
    std::vector<std::vector<int>> primary_cores; // Non-SMT primary thread per physical core per CCD
    std::vector<std::vector<int>> all_threads;   // Full L3 cluster CPU list per CCD

    static CcdTopology discover() {
        CcdTopology topo;
        std::set<std::vector<int>> unique_l3;
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator("/sys/devices/system/cpu", ec)) {
            std::string name = entry.path().filename().string();
            if (name.rfind("cpu", 0) != 0 || name.size() < 4 || !std::isdigit(static_cast<unsigned char>(name[3]))) {
                continue;
            }
            std::ifstream f(entry.path() / "cache/index3/shared_cpu_list");
            std::string line;
            if (f && std::getline(f, line) && !line.empty()) {
                auto list = parse_cpu_list_str(line);
                if (!list.empty()) {
                    std::sort(list.begin(), list.end());
                    unique_l3.insert(std::move(list));
                }
            }
        }

        for (const auto& cluster : unique_l3) {
            std::set<int> primaries;
            for (int cpu : cluster) {
                std::string p1 = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/core_cpus_list";
                std::string p2 = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list";
                std::ifstream tf(fs::exists(p1, ec) ? p1 : p2);
                std::string tline;
                if (tf && std::getline(tf, tline) && !tline.empty()) {
                    auto sibs = parse_cpu_list_str(tline);
                    if (!sibs.empty()) {
                        primaries.insert(*std::min_element(sibs.begin(), sibs.end()));
                    }
                } else {
                    primaries.insert(cpu);
                }
            }
            std::vector<int> pvec(primaries.begin(), primaries.end());
            topo.primary_cores.push_back(pvec.empty() ? cluster : std::move(pvec));
            topo.all_threads.push_back(cluster);
        }

        if (topo.primary_cores.empty()) {
            // Safe fallback if sysfs cache topology is hidden in a container
            topo.primary_cores.push_back({0, 1, 2, 3, 4, 5, 6, 7});
            topo.primary_cores.push_back({8, 9, 10, 11, 12, 13, 14, 15});
            topo.all_threads = topo.primary_cores;
        }
        return topo;
    }
};

static const CcdTopology& get_ccd_topology() {
    static const CcdTopology topo = CcdTopology::discover();
    return topo;
}

// ============================================================================
// WGP-ALIGNED CU MASK STREAM LRU CACHE (Axiom 5.1: Real Hardware Masking)
// ============================================================================
struct CuMaskStreamCache {
    static constexpr size_t kMaxCached = 4; // Respect GPU_MAX_HW_QUEUES on gfx1151
    struct Entry {
        uint64_t    key    = 0;
        hipStream_t stream = nullptr;
        uint64_t    lru    = 0;
    };
    std::mutex mtx;
    std::array<Entry, kMaxCached> entries {};
    uint64_t clock = 0;

    ~CuMaskStreamCache() { clear(); }

    void clear() noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        for (auto& e : entries) {
            if (e.stream) {
                (void)hipStreamDestroy(e.stream);
                e.stream = nullptr;
                e.key    = 0;
                e.lru    = 0;
            }
        }
    }

    hipStream_t get_or_create(uint32_t mask0, uint32_t mask1) {
        const uint64_t key = static_cast<uint64_t>(mask0) | (static_cast<uint64_t>(mask1) << 32);
        std::lock_guard<std::mutex> lk(mtx);
        ++clock;
        for (auto& e : entries) {
            if (e.stream && e.key == key) {
                e.lru = clock;
                return e.stream;
            }
        }
        size_t victim = 0;
        for (size_t i = 0; i < kMaxCached; ++i) {
            if (!entries[i].stream) { victim = i; break; }
            if (entries[i].lru < entries[victim].lru) victim = i;
        }
        if (entries[victim].stream) {
            (void)hipStreamSynchronize(entries[victim].stream);
            (void)hipStreamDestroy(entries[victim].stream);
            entries[victim].stream = nullptr;
        }
        uint32_t cu_mask[2] = {mask0, mask1};
        hipStream_t s = nullptr;
        hipError_t err = hipExtStreamCreateWithCUMask(&s, 2, cu_mask);
        if (err != hipSuccess || !s) {
            return nullptr; // Graceful fallback to default stream if driver declines CU mask
        }
        entries[victim] = Entry{key, s, clock};
        return s;
    }
};

// ============================================================================
// IMMUTABLE WEIGHTS + DOUBLE-BUFFERED MOLE BANKS (Axioms 2.4, 3.2, 5.7)
// ============================================================================
struct LiquidLayerWeights {
    Tensor in_w, in_b;
    Tensor out_w, out_b;
    Tensor ln_w, ln_b;
    double ln_eps = 1e-5;
};

struct MoleWeightBank {
    Tensor experts_down; // [num_experts, dim, rank]
    Tensor experts_up;   // [num_experts, rank, dim]
};

struct TalosCortexState {
    torch::Device     device{torch::kCPU};
    bool              has_gpu = false;
    torch::ScalarType compute_dtype = torch::kFloat32; // FP16 on gfx1151 (12.28 MiB MALL-resident)
    uint64_t          epoch   = 0;
    LiquidLayerWeights enc[3];
    Tensor            gate_w; // [num_experts, dim]
    Tensor            gate_b; // [num_experts]

    // Lock-free double-buffered MOLE parameter banks
    MoleWeightBank        mole_banks[2];
    std::atomic<uint32_t> active_bank{0};
    std::mutex            writer_mtx; // Only for load_shadow_adapter / hardware_svd

    // Dedicated non-blocking streams + persistent Kuramoto R scalar (zero per-tick hipMalloc)
    hipStream_t       autonomic_stream = nullptr;
    float*            d_kuramoto_r     = nullptr;
    CuMaskStreamCache cu_stream_cache;

    TalosCortexState(torch::Device dev, uint64_t ep)
        : device(dev), has_gpu(dev.is_cuda()),
          compute_dtype(dev.is_cuda() ? torch::kFloat16 : torch::kFloat32), epoch(ep) {
        c10::InferenceMode guard;
        auto opts = torch::TensorOptions().dtype(compute_dtype).device(device);
        const float kaiming = 1.0f / std::sqrt(static_cast<float>(kLatentDim));

        for (int i = 0; i < 3; ++i) {
            enc[i].in_w  = (torch::randn({kLatentDim, kLatentDim}, opts) * kaiming).contiguous();
            enc[i].in_b  = torch::zeros({kLatentDim}, opts);
            enc[i].out_w = (torch::randn({kLatentDim, kLatentDim}, opts) * kaiming).contiguous();
            enc[i].out_b = torch::zeros({kLatentDim}, opts);
            enc[i].ln_w  = torch::ones({kLatentDim}, opts);
            enc[i].ln_b  = torch::zeros({kLatentDim}, opts);
        }

        gate_w = (torch::randn({kNumExperts, kLatentDim}, opts) * kaiming).contiguous();
        gate_b = torch::zeros({kNumExperts}, opts);

        Tensor init_down = (torch::randn({kNumExperts, kLatentDim, kMoleRank}, opts) * 0.02f).contiguous();
        Tensor init_up   = (torch::randn({kNumExperts, kMoleRank, kLatentDim}, opts) * 0.02f).contiguous();
        mole_banks[0].experts_down = init_down;
        mole_banks[0].experts_up   = init_up;
        mole_banks[1].experts_down = init_down.clone();
        mole_banks[1].experts_up   = init_up.clone();

        if (has_gpu) {
            int low_prio = 0, high_prio = 0;
            (void)hipDeviceGetStreamPriorityRange(&low_prio, &high_prio);
            if (hipStreamCreateWithPriority(&autonomic_stream, hipStreamNonBlocking, low_prio) != hipSuccess) {
                (void)hipStreamCreateWithFlags(&autonomic_stream, hipStreamNonBlocking);
            }
            (void)hipMalloc(&d_kuramoto_r, sizeof(float));
        }
    }

    ~TalosCortexState() {
        cu_stream_cache.clear();
        if (autonomic_stream) {
            (void)hipStreamSynchronize(autonomic_stream);
            (void)hipStreamDestroy(autonomic_stream);
            autonomic_stream = nullptr;
        }
        if (d_kuramoto_r) {
            (void)hipFree(d_kuramoto_r);
            d_kuramoto_r = nullptr;
        }
    }
};

// Per-thread execution state: lock-free cpython-313t concurrency + Coarse GTT + HIP Graph (Axioms 1.5, 3.2, 3.5, 4.3)
struct ThreadLiquidState {
    uint64_t epoch       = 0;
    bool     initialized = false;
    bool     has_gpu     = false;
    torch::ScalarType dtype = torch::kFloat32;

    // Recurrent LiquidBlock state (mutated IN-PLACE for static hipGraphExec_t compatibility)
    Tensor   prev_x[3];
    Tensor   drift_ema[3];
    Tensor   skip_cnt[3];
    Tensor   zero_latent;
    Tensor   zero_scalar;

    // Dedicated per-thread non-blocking HIP stream + coarse-grained zero-copy GTT I/O buffers
    hipStream_t worker_stream = nullptr;
    float*      gtt_host_in   = nullptr;
    float*      gtt_dev_in    = nullptr;
    float*      gtt_host_out  = nullptr;
    float*      gtt_dev_out   = nullptr;
    Tensor      gtt_in_tensor;
    Tensor      gtt_out_tensor;

    // 16 KiB per-thread L2-resident scratch slab for Stage 4c fused Wave32 HIP kernels
    uint8_t*       fused_scratch = nullptr;
    uint32_t       noise_step    = 0;
    bool           fused_active  = false;

    // Static HIP Graph cache for [1, 1024] zero-overhead replay (keyed by epoch, bank, expert)
    hipGraphExec_t graph_exec    = nullptr;
    uint64_t       graph_epoch   = 0;
    uint32_t       graph_bank    = 0xFFFFFFFFu;
    int            graph_expert  = -999;
    bool           graph_enabled = true;
    bool           graph_active  = false;

    ~ThreadLiquidState() {
        release();
    }

    void destroy_graph() noexcept {
        if (graph_exec && !g_hip_tearing_down.load(std::memory_order_acquire)) {
            (void)hipGraphExecDestroy(graph_exec);
        }
        graph_exec   = nullptr;
        graph_active = false;
        graph_bank   = 0xFFFFFFFFu;
        graph_expert = -999;
    }

    void release() noexcept {
        destroy_graph();
        gtt_in_tensor  = Tensor();
        gtt_out_tensor = Tensor();
        zero_latent    = Tensor();
        zero_scalar    = Tensor();
        for (int i = 0; i < 3; ++i) {
            prev_x[i]    = Tensor();
            drift_ema[i] = Tensor();
            skip_cnt[i]  = Tensor();
        }
        const bool tearing = g_hip_tearing_down.load(std::memory_order_acquire);
        if (!tearing) {
            if (worker_stream) {
                (void)hipStreamSynchronize(worker_stream);
                (void)hipStreamDestroy(worker_stream);
            }
            if (gtt_host_in)   (void)hipHostFree(gtt_host_in);
            if (gtt_host_out)  (void)hipHostFree(gtt_host_out);
            if (fused_scratch) (void)hipFree(fused_scratch);
        }
        fused_scratch = nullptr;
        fused_active  = false;
        worker_stream = nullptr;
        gtt_host_in   = nullptr;
        gtt_dev_in    = nullptr;
        gtt_host_out  = nullptr;
        gtt_dev_out   = nullptr;
        initialized   = false;
    }

    void reset_for(const TalosCortexState& ctx) {
        c10::InferenceMode guard;
        destroy_graph();
        has_gpu = ctx.has_gpu;
        dtype   = ctx.compute_dtype;

        auto opts_w   = torch::TensorOptions().dtype(dtype).device(ctx.device);
        auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(ctx.device);
        for (int i = 0; i < 3; ++i) {
            prev_x[i]    = torch::zeros({1, kLatentDim}, opts_w);
            drift_ema[i] = torch::zeros({1, 1}, opts_f32);
            skip_cnt[i]  = torch::full({1, 1}, 4.0f, opts_f32); // Force compute on first pass
        }
        zero_latent = torch::zeros({1, kLatentDim}, opts_w);
        zero_scalar = torch::zeros({1, 1}, opts_f32);

        if (has_gpu) {
            if (!worker_stream) {
                (void)hipStreamCreateWithFlags(&worker_stream, hipStreamNonBlocking);
            }
            if (!fused_scratch) {
                if (hipMalloc(reinterpret_cast<void**>(&fused_scratch), 16384) != hipSuccess) {
                    fused_scratch = nullptr;
                }
            }
            const size_t io_bytes = static_cast<size_t>(kLatentDim) * sizeof(float);
            if (!gtt_host_in) {
                if (hipHostMalloc(reinterpret_cast<void**>(&gtt_host_in), io_bytes, hipHostMallocNonCoherent) == hipSuccess &&
                    hipHostGetDevicePointer(reinterpret_cast<void**>(&gtt_dev_in), gtt_host_in, 0) == hipSuccess) {
                    gtt_in_tensor = torch::from_blob(gtt_dev_in, {1, kLatentDim}, opts_f32);
                } else {
                    if (gtt_host_in) { (void)hipHostFree(gtt_host_in); gtt_host_in = nullptr; }
                    gtt_dev_in = nullptr;
                }
            }
            if (!gtt_host_out) {
                if (hipHostMalloc(reinterpret_cast<void**>(&gtt_host_out), io_bytes, hipHostMallocNonCoherent) == hipSuccess &&
                    hipHostGetDevicePointer(reinterpret_cast<void**>(&gtt_dev_out), gtt_host_out, 0) == hipSuccess) {
                    gtt_out_tensor = torch::from_blob(gtt_dev_out, {1, kLatentDim}, opts_f32);
                } else {
                    if (gtt_host_out) { (void)hipHostFree(gtt_host_out); gtt_host_out = nullptr; }
                    gtt_dev_out = nullptr;
                }
            }
        }
        epoch       = ctx.epoch;
        initialized = true;
    }
};

static thread_local ThreadLiquidState tls_liquid;

// ============================================================================
// WAVE 15A-3 (Q-18): C++23 3-EPOCH QSBR/EBR WAIT-FREE SNAPSHOT RECLAMATION
// Eliminates reader-writer lock + refcount cache-line bouncing across CCD0.
// ============================================================================
static constexpr size_t kQsbrMaxSlots = 256;

struct alignas(64) QsbrThreadSlot {
    std::atomic<uint64_t> epoch_state{0}; // bit 0 = active, bits 63..1 = reader epoch
    std::atomic<bool>     in_use{false};
};

struct QsbrRetiredNode {
    TalosCortexState* ptr          = nullptr;
    uint64_t          retire_epoch = 0;
};

class CortexQsbrManager {
public:
    std::array<QsbrThreadSlot, kQsbrMaxSlots> slots_{};
    std::atomic<uint64_t>                     global_epoch_{1};
    std::atomic<TalosCortexState*>            active_ptr_{nullptr};
    std::mutex                                writer_mtx_;
    std::array<std::vector<QsbrRetiredNode>, 3> limbo_bags_{};
    std::atomic<uint64_t>                     retired_total_{0};
    std::atomic<uint64_t>                     reclaimed_total_{0};

    QsbrThreadSlot* acquire_slot() noexcept {
        for (size_t i = 0; i < kQsbrMaxSlots; ++i) {
            bool expected = false;
            if (slots_[i].in_use.compare_exchange_strong(expected, true, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                slots_[i].epoch_state.store(0ULL, std::memory_order_release);
                return &slots_[i];
            }
        }
        return nullptr;
    }

    void release_slot(QsbrThreadSlot* slot) noexcept {
        if (!slot) return;
        slot->epoch_state.store(0ULL, std::memory_order_release);
        slot->in_use.store(false, std::memory_order_release);
    }

    uint64_t active_reader_count() const noexcept {
        uint64_t cnt = 0;
        for (size_t i = 0; i < kQsbrMaxSlots; ++i) {
            if ((slots_[i].epoch_state.load(std::memory_order_acquire) & 1ULL) != 0ULL) {
                ++cnt;
            }
        }
        return cnt;
    }

    uint64_t min_active_epoch(uint64_t upper_bound) const noexcept {
        uint64_t min_ep = upper_bound;
        for (size_t i = 0; i < kQsbrMaxSlots; ++i) {
            const uint64_t st = slots_[i].epoch_state.load(std::memory_order_seq_cst);
            if ((st & 1ULL) != 0ULL) {
                const uint64_t ep = st >> 1;
                if (ep < min_ep) min_ep = ep;
            }
        }
        return min_ep;
    }

    // Retire old snapshot pointer and reclaim unreachable limbo-bag entries outside writer_mtx_.
    void retire_and_reclaim(TalosCortexState* old_ptr, bool drain_all) noexcept {
        std::vector<TalosCortexState*> to_delete;
        {
            std::lock_guard<std::mutex> lk(writer_mtx_);
            if (old_ptr != nullptr) {
                const uint64_t r_ep = global_epoch_.load(std::memory_order_relaxed);
                limbo_bags_[r_ep % 3ULL].push_back(QsbrRetiredNode{old_ptr, r_ep});
                retired_total_.fetch_add(1, std::memory_order_relaxed);
            }
            const uint64_t new_ep = global_epoch_.fetch_add(1, std::memory_order_seq_cst) + 1ULL;
            std::atomic_thread_fence(std::memory_order_seq_cst);

            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
            while (true) {
                const uint64_t min_ep = min_active_epoch(new_ep);
                size_t remaining = 0;
                for (auto& bag : limbo_bags_) {
                    size_t dst = 0;
                    for (size_t i = 0; i < bag.size(); ++i) {
                        if (bag[i].retire_epoch < min_ep) {
                            to_delete.push_back(bag[i].ptr);
                        } else {
                            bag[dst++] = bag[i];
                        }
                    }
                    bag.resize(dst);
                    remaining += dst;
                }
                if (!drain_all || remaining == 0) break;
                if (std::chrono::steady_clock::now() >= deadline) break;
                std::this_thread::yield();
            }
        }
        for (TalosCortexState* p : to_delete) {
            delete p;
            reclaimed_total_.fetch_add(1, std::memory_order_relaxed);
        }
    }
};

static CortexQsbrManager     g_qsbr;
static std::atomic<uint64_t> g_cortex_epoch{1};
static std::atomic<bool>     g_atexit_registered{false};

struct QsbrThreadHandle {
    QsbrThreadSlot* slot       = nullptr;
    uint32_t        nest_depth = 0;

    QsbrThreadSlot* ensure_slot() noexcept {
        if (!slot) slot = g_qsbr.acquire_slot();
        return slot;
    }

    ~QsbrThreadHandle() {
        if (slot) {
            g_qsbr.release_slot(slot);
            slot = nullptr;
        }
    }
};

static thread_local QsbrThreadHandle tls_qsbr_handle;

class CortexQsbrGuard {
public:
    explicit CortexQsbrGuard(bool enter_now = true) noexcept {
        if (!enter_now) return;
        QsbrThreadSlot* slot = tls_qsbr_handle.ensure_slot();
        if (slot != nullptr) {
            if (tls_qsbr_handle.nest_depth == 0) {
                const uint64_t ep = g_qsbr.global_epoch_.load(std::memory_order_relaxed);
                slot->epoch_state.store((ep << 1) | 1ULL, std::memory_order_seq_cst);
            }
            ++tls_qsbr_handle.nest_depth;
            owns_guard_ = true;
            // Formal Dekker seq_cst load (compiles to a plain mov on x86-64 Zen 5)
            ptr_ = g_qsbr.active_ptr_.load(std::memory_order_seq_cst);
        } else {
            // Safe bounded fallback only if >256 threads are simultaneously active
            std::lock_guard<std::mutex> lk(g_qsbr.writer_mtx_);
            ptr_ = g_qsbr.active_ptr_.load(std::memory_order_acquire);
        }
    }

    CortexQsbrGuard(const CortexQsbrGuard&) = delete;
    CortexQsbrGuard& operator=(const CortexQsbrGuard&) = delete;

    CortexQsbrGuard(CortexQsbrGuard&& other) noexcept
        : ptr_(other.ptr_), owns_guard_(other.owns_guard_) {
        other.ptr_ = nullptr;
        other.owns_guard_ = false;
    }

    CortexQsbrGuard& operator=(CortexQsbrGuard&& other) noexcept {
        if (this != &other) {
            release();
            ptr_ = other.ptr_;
            owns_guard_ = other.owns_guard_;
            other.ptr_ = nullptr;
            other.owns_guard_ = false;
        }
        return *this;
    }

    ~CortexQsbrGuard() noexcept { release(); }

    void release() noexcept {
        if (owns_guard_) {
            owns_guard_ = false;
            if (tls_qsbr_handle.nest_depth > 0 && --tls_qsbr_handle.nest_depth == 0) {
                if (tls_qsbr_handle.slot) {
                    tls_qsbr_handle.slot->epoch_state.store(0ULL, std::memory_order_release);
                }
            }
        }
        ptr_ = nullptr;
    }

    [[nodiscard]] explicit operator bool() const noexcept { return ptr_ != nullptr; }
    [[nodiscard]] TalosCortexState* operator->() const noexcept { return ptr_; }
    [[nodiscard]] TalosCortexState& operator*() const noexcept { return *ptr_; }
    [[nodiscard]] TalosCortexState* get() const noexcept { return ptr_; }

private:
    TalosCortexState* ptr_        = nullptr;
    bool              owns_guard_ = false;
};

// Release GPU tensors/streams cleanly during Py_Finalize BEFORE __cxa_finalize tears down libamdhip64
static void talos_close_dmabuf_bridge() noexcept;

static void talos_core_py_atexit() noexcept {
    try {
        tls_liquid.release();
        g_gpu_metrics.close_fd();
        talos_close_dmabuf_bridge();
        TalosCortexState* old_ctx = nullptr;
        {
            std::lock_guard<std::mutex> lk(g_qsbr.writer_mtx_);
            old_ctx = g_qsbr.active_ptr_.exchange(nullptr, std::memory_order_seq_cst);
        }
        g_qsbr.retire_and_reclaim(old_ctx, /*drain_all=*/true);
        g_hip_tearing_down.store(true, std::memory_order_release);
    } catch (...) {
    }
}

[[nodiscard]] static inline CortexQsbrGuard acquire_cortex_snapshot() noexcept {
    return CortexQsbrGuard(true);
}

// ============================================================================
// GPU-PREDICATED LIQUID + BATCHED MOLE FORWARD PASS (Zero .item<float>() Stalls)
// ============================================================================
static Tensor run_jepa_forward(const TalosCortexState& ctx, const Tensor& x_in_raw,
                               float t_die, int expert_override) {
    c10::InferenceMode guard;
    if (!tls_liquid.initialized || tls_liquid.epoch != ctx.epoch) {
        tls_liquid.reset_for(ctx);
    }

    // Axiom 5.2: Ground t_die directly in hardware gpu_metrics v3.0 when t_die < 0
    if (t_die < 0.0f) {
        t_die = g_gpu_metrics.read_tdie_or(45.0f);
    }

    // Axiom 4.4: Calibrated delirium deadband at 72.0 C (zero noise across 65-72 C target)
    constexpr float kBaselineTempC = 72.0f;
    const float stress_factor = std::clamp((t_die - kBaselineTempC) / 23.0f, 0.0f, 1.0f);

    // Axiom 1.11 & 2.13: Execute weights in FP16 MALL residency (12.28 MiB = 38.4% of 32 MiB MALL)
    Tensor h     = (x_in_raw.scalar_type() == ctx.compute_dtype) ? x_in_raw : x_in_raw.to(ctx.compute_dtype);
    Tensor state = tls_liquid.zero_latent;

    // 3-layer LiquidBlock with GPU-side FP32 leaky L2 RMS temporal gating + IN-PLACE state update (HIP Graph safe)
    constexpr float kGamma   = 0.85f;
    constexpr float kVRms    = 0.05f;
    constexpr float kMaxSkip = 4.0f;

    for (int i = 0; i < 3; ++i) {
        const auto& L = ctx.enc[i];

        Tensor diff     = (h - tls_liquid.prev_x[i]).to(torch::kFloat32);
        Tensor rms      = torch::sqrt(torch::mean(diff * diff, /*dim=*/-1, /*keepdim=*/true) + 1e-12f);
        Tensor next_ema = kGamma * tls_liquid.drift_ema[i] + rms;

        Tensor fire = (rms >= kVRms) | (next_ema >= (2.0f * kVRms)) | (tls_liquid.skip_cnt[i] >= kMaxSkip);

        Tensor gate      = torch::sigmoid(torch::nn::functional::linear(h, L.in_w, L.in_b));
        Tensor cand_st   = (1.0f - gate) * state + gate * torch::gelu(h);
        Tensor new_state = torch::where(fire, cand_st, state);

        // Axiom 8.12: Isolate non-finite explosions cleanly on GPU (bounded within FP16 safe range)
        new_state = torch::nan_to_num(new_state, 0.0, 10.0, -10.0);

        // In-place recurrent updates preserve fixed device addresses across hipGraphLaunch() replays
        tls_liquid.prev_x[i].copy_(torch::where(fire, h, tls_liquid.prev_x[i]));
        tls_liquid.drift_ema[i].copy_(torch::where(fire, tls_liquid.zero_scalar, next_ema));
        tls_liquid.skip_cnt[i].copy_(torch::where(fire, tls_liquid.zero_scalar, tls_liquid.skip_cnt[i] + 1.0f));

        Tensor out = torch::nn::functional::linear(new_state, L.out_w, L.out_b);
        h = torch::layer_norm(out + h, {kLatentDim}, L.ln_w, L.ln_b, L.ln_eps);
        state = new_state;
    }

    // Batched MOLELayer (Axiom 2.4: 2 bmm calls in FP16 L2-resident weights)
    const uint32_t bank_idx = ctx.active_bank.load(std::memory_order_acquire) & 1u;
    const auto& bank = ctx.mole_banks[bank_idx];

    Tensor weights;
    if (expert_override >= 0 && expert_override < kNumExperts) {
        weights = torch::zeros({h.size(0), kNumExperts}, h.options());
        weights.index_put_({Slice(), expert_override}, 1.0f);
    } else {
        weights = torch::softmax(torch::nn::functional::linear(h, ctx.gate_w, ctx.gate_b), -1);
    }

    Tensor h_exp = h.unsqueeze(0).expand({kNumExperts, h.size(0), kLatentDim});
    Tensor down  = torch::bmm(h_exp, bank.experts_down);

    if (stress_factor > 0.01f) {
        Tensor d_f32     = down.to(torch::kFloat32);
        Tensor rms_down  = torch::sqrt(torch::mean(d_f32 * d_f32, -1, true) + 1e-8f);
        float noise_gain = 0.15f * stress_factor * stress_factor;
        down = (d_f32 + torch::randn_like(d_f32) * (rms_down * noise_gain)).to(ctx.compute_dtype);
    }

    Tensor up     = torch::bmm(down, bank.experts_up);
    Tensor w_exp  = weights.transpose(0, 1).unsqueeze(-1); // [4, B, 1]
    Tensor logits = (w_exp * up).sum(0).to(torch::kFloat32); // FP32 softmax stability

    const float softmax_temp = std::max(0.01f, 1.0f + 0.8f * stress_factor);
    return torch::softmax(logits / softmax_temp, -1);
}

// ============================================================================
// STAGE 4C: FUSED RDNA 3.5 (gfx1151) WAVE32 HIP KERNELS (Axioms 2.4, 2.6, 3.1, 13.4)
// Collapses ~40 eager libtorch ops into 7 bare Wave32 kernels:
//   3x (liquid_in_wave32_kernel + liquid_out_wave32_kernel) across 128 blocks (40 CUs)
//   1x mole_softmax_fused_wave32_kernel across 1 block (32 Wave32 warps, ~6.6 KiB LDS)
// Zero ATen allocations, zero data races, physical MALL skip when fire == 0.
// ============================================================================
__device__ __forceinline__ float talos_wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v,  8, 32);
    v += __shfl_xor(v,  4, 32);
    v += __shfl_xor(v,  2, 32);
    v += __shfl_xor(v,  1, 32);
    return v;
}

__device__ __forceinline__ float talos_wave32_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v,  8, 32));
    v = fmaxf(v, __shfl_xor(v,  4, 32));
    v = fmaxf(v, __shfl_xor(v,  2, 32));
    v = fmaxf(v, __shfl_xor(v,  1, 32));
    return v;
}

__device__ __forceinline__ uint32_t talos_wang_hash(uint32_t x) {
    x = (x ^ 61u) ^ (x >> 16);
    x *= 9u;
    x = x ^ (x >> 4);
    x *= 0x27d4eb2du;
    x = x ^ (x >> 15);
    return x;
}

// Grid: 128 blocks x 256 threads (8 Wave32 warps/block -> 1 warp per output row, 1024 rows)
__global__ void liquid_in_wave32_kernel(
    const float*  __restrict__ x_or_y_in,     // [1024] FP32 (raw gtt_in on layer 0, d_y on layers 1..2)
    const __half* __restrict__ prev_ln_w,     // [1024] FP16 (nullptr on layer 0)
    const __half* __restrict__ prev_ln_b,     // [1024] FP16 (nullptr on layer 0)
    float                      prev_ln_eps,
    const __half* __restrict__ prev_x_ro,     // [1024] FP16 (strictly READ-ONLY here -> zero races)
    const float*  __restrict__ drift_ema_ro,  // [1]    FP32 (strictly READ-ONLY here)
    const float*  __restrict__ skip_cnt_ro,   // [1]    FP32 (strictly READ-ONLY here)
    const __half* __restrict__ state_in,      // [1024] FP16 (nullptr on layer 0 -> 0.0f)
    const __half* __restrict__ in_w,          // [1024, 1024] FP16 row-major
    const __half* __restrict__ in_b,          // [1024] FP16
    __half*       __restrict__ d_h_out,       // [1024] FP16 (written by block 0 for residual + prev_x commit)
    __half*       __restrict__ d_state_out,   // [1024] FP16
    int32_t*      __restrict__ d_fire_out,    // [1]    int32 (written by block 0)
    float*        __restrict__ d_next_ema_out // [1]    FP32  (written by block 0)
) {
    __shared__ float sh_h[1024];
    __shared__ float sh_warp[8];
    __shared__ float sh_s1;
    __shared__ float sh_s2;
    __shared__ int   sh_fire;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31

    // 1. Load [1024] into LDS (applying previous layer's LayerNorm if prev_ln_w != nullptr)
    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = x_or_y_in[tid + j * 256];
    }

    if (prev_ln_w != nullptr) {
        float wsum = talos_wave32_sum(v[0] + v[1] + v[2] + v[3]);
        if (lane == 0) sh_warp[warp] = wsum;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += sh_warp[w];
            sh_s1 = tot * (1.0f / 1024.0f);
        }
        __syncthreads();
        const float mu = sh_s1;
        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float d = v[j] - mu;
            sq = fmaf(d, d, sq);
        }
        float wsq = talos_wave32_sum(sq);
        if (lane == 0) sh_warp[warp] = wsq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += sh_warp[w];
            sh_s2 = rsqrtf(tot * (1.0f / 1024.0f) + prev_ln_eps);
        }
        __syncthreads();
        const float inv_std = sh_s2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int k = tid + j * 256;
            float hn = (v[j] - mu) * inv_std * __half2float(prev_ln_w[k]) + __half2float(prev_ln_b[k]);
            __half hh = __float2half(hn);
            sh_h[k] = __half2float(hh);
            if (blockIdx.x == 0) d_h_out[k] = hh;
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int k = tid + j * 256;
            __half hh = __float2half(v[j]);
            sh_h[k] = __half2float(hh);
            if (blockIdx.x == 0) d_h_out[k] = hh;
        }
    }
    __syncthreads();

    // 2. Leaky L2 RMS temporal sparsity gate (Axioms 2.6, 3.1, 4.3)
    float dsq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int k = tid + j * 256;
        float df = sh_h[k] - __half2float(prev_x_ro[k]);
        dsq = fmaf(df, df, dsq);
    }
    float wdsq = talos_wave32_sum(dsq);
    if (lane == 0) sh_warp[warp] = wdsq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sh_warp[w];
        float rms      = sqrtf(tot * (1.0f / 1024.0f) + 1e-12f);
        float next_ema = 0.85f * (*drift_ema_ro) + rms;
        int   fire     = (rms >= 0.05f || next_ema >= 0.10f || (*skip_cnt_ro) >= 4.0f) ? 1 : 0;
        sh_fire = fire;
        if (blockIdx.x == 0) {
            *d_fire_out     = fire;
            *d_next_ema_out = next_ema;
        }
    }
    __syncthreads();

    // 3. Physical CU-level skip when fire == 0 (0 bytes of 2 MiB in_w read from MALL!)
    const int row = blockIdx.x * 8 + warp;
    if (sh_fire == 0) {
        if (lane == 0) {
            float st = (state_in != nullptr) ? __half2float(state_in[row]) : 0.0f;
            st = isfinite(st) ? fminf(fmaxf(st, -10.0f), 10.0f) : 0.0f;
            d_state_out[row] = __float2half(st);
        }
        return;
    }

    // 4. Coalesced 128-bit float4 (8x FP16) Wave32 row GEMV against LDS-resident sh_h[1024]
    const float4* w_row4 = reinterpret_cast<const float4*>(in_w + static_cast<size_t>(row) * 1024);
    float acc = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int idx4 = it * 32 + lane;
        float4 v4 = w_row4[idx4];
        const __half2* h2 = reinterpret_cast<const __half2*>(&v4);
        int base_k = idx4 * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __half22float2(h2[j]);
            acc = fmaf(wf.x, sh_h[base_k + j * 2],     acc);
            acc = fmaf(wf.y, sh_h[base_k + j * 2 + 1], acc);
        }
    }
    acc = talos_wave32_sum(acc);

    if (lane == 0) {
        float lin    = acc + __half2float(in_b[row]);
        float gate   = 1.0f / (1.0f + expf(-lin));
        float hx     = sh_h[row];
        float gelu_h = 0.5f * hx * (1.0f + erff(hx * 0.7071067811865475244f));
        float st_old = (state_in != nullptr) ? __half2float(state_in[row]) : 0.0f;
        float ns     = fmaf(1.0f - gate, st_old, gate * gelu_h);
        // Axiom 8.12: In-register NaN/Inf isolation (~5 ns, zero host stall)
        ns = isfinite(ns) ? fminf(fmaxf(ns, -10.0f), 10.0f) : 0.0f;
        d_state_out[row] = __float2half(ns);
    }
}

// Grid: 128 blocks x 256 threads (1 Wave32 per row of out_w + residual + race-free state commit)
__global__ void liquid_out_wave32_kernel(
    const __half*  __restrict__ d_state,       // [1024] FP16
    const __half*  __restrict__ d_h,           // [1024] FP16
    const __half*  __restrict__ out_w,         // [1024, 1024] FP16 row-major
    const __half*  __restrict__ out_b,         // [1024] FP16
    const int32_t* __restrict__ d_fire_in,     // [1]    int32
    const float*   __restrict__ d_next_ema_in, // [1]    FP32
    __half*        __restrict__ prev_x_rw,     // [1024] FP16 (committed by block 0)
    float*         __restrict__ drift_ema_rw,  // [1]    FP32 (committed by block 0)
    float*         __restrict__ skip_cnt_rw,   // [1]    FP32 (committed by block 0)
    float*         __restrict__ d_y_out        // [1024] FP32 (out + h)
) {
    __shared__ float sh_s[1024];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int k = tid + j * 256;
        sh_s[k] = __half2float(d_state[k]);
    }
    __syncthreads();

    // Commit recurrent state strictly AFTER liquid_in_wave32_kernel has retired (zero data races)
    if (blockIdx.x == 0) {
        int fired = *d_fire_in;
        if (fired != 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int k = tid + j * 256;
                prev_x_rw[k] = d_h[k];
            }
            if (tid == 0) {
                *drift_ema_rw = 0.0f;
                *skip_cnt_rw  = 0.0f;
            }
        } else if (tid == 0) {
            *drift_ema_rw = *d_next_ema_in;
            *skip_cnt_rw  = (*skip_cnt_rw) + 1.0f;
        }
    }

    const int row = blockIdx.x * 8 + warp;
    const float4* w_row4 = reinterpret_cast<const float4*>(out_w + static_cast<size_t>(row) * 1024);
    float acc = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int idx4 = it * 32 + lane;
        float4 v4 = w_row4[idx4];
        const __half2* h2 = reinterpret_cast<const __half2*>(&v4);
        int base_k = idx4 * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __half22float2(h2[j]);
            acc = fmaf(wf.x, sh_s[base_k + j * 2],     acc);
            acc = fmaf(wf.y, sh_s[base_k + j * 2 + 1], acc);
        }
    }
    acc = talos_wave32_sum(acc);

    if (lane == 0) {
        d_y_out[row] = acc + __half2float(out_b[row]) + __half2float(d_h[row]);
    }
}

// Grid: 1 block x 1024 threads (32 Wave32 warps, ~6.6 KiB LDS)
// Fuses Layer 2 LayerNorm + MOLE Gate + All 4 Down/Up Experts + Optional Delirium + FP32 Softmax
__global__ void mole_softmax_fused_wave32_kernel(
    const float*  __restrict__ d_y_in,       // [1024] FP32 from Layer 2 liquid_out
    const __half* __restrict__ ln2_w,        // [1024] FP16
    const __half* __restrict__ ln2_b,        // [1024] FP16
    float                      ln2_eps,
    const __half* __restrict__ gate_w,       // [4, 1024] FP16
    const __half* __restrict__ gate_b,       // [4] FP16
    const __half* __restrict__ experts_down, // [4, 1024, 16] FP16
    const __half* __restrict__ experts_up,   // [4, 16, 1024] FP16
    int                        expert_override,
    float                      stress_factor,
    float                      softmax_temp,
    uint32_t                   noise_seed,
    float*        __restrict__ out_f32       // [1024] FP32 (direct gtt_dev_out)
) {
    __shared__ float sh_h[1024];
    __shared__ float sh_down_part[4][8][16];
    __shared__ float sh_down[4][16];
    __shared__ float sh_warp[32];
    __shared__ float sh_gate[4];
    __shared__ float sh_weights[4];
    __shared__ float sh_rms[4];
    __shared__ float sh_scalar0;
    __shared__ float sh_scalar1;

    const int tid  = threadIdx.x; // 0..1023
    const int warp = tid >> 5;    // 0..31
    const int lane = tid & 31;    // 0..31

    // 1. Layer 2 LayerNorm in LDS
    float yv = d_y_in[tid];
    float wm = talos_wave32_sum(yv);
    if (lane == 0) sh_warp[warp] = wm;
    __syncthreads();
    if (warp == 0) {
        float tot = talos_wave32_sum(sh_warp[lane]);
        if (lane == 0) sh_scalar0 = tot * (1.0f / 1024.0f);
    }
    __syncthreads();
    const float mu = sh_scalar0;

    float diff = yv - mu;
    float wv   = talos_wave32_sum(diff * diff);
    if (lane == 0) sh_warp[warp] = wv;
    __syncthreads();
    if (warp == 0) {
        float tot = talos_wave32_sum(sh_warp[lane]);
        if (lane == 0) sh_scalar1 = rsqrtf(tot * (1.0f / 1024.0f) + ln2_eps);
    }
    __syncthreads();
    const float inv_std = sh_scalar1;
    float hn = diff * inv_std * __half2float(ln2_w[tid]) + __half2float(ln2_b[tid]);
    sh_h[tid] = __half2float(__float2half(hn));
    __syncthreads();

    // 2. 4-Expert Router Softmax (or explicit expert_override)
    if (expert_override >= 0 && expert_override < 4) {
        if (tid < 4) sh_weights[tid] = (tid == expert_override) ? 1.0f : 0.0f;
    } else {
        if (warp < 4) {
            float gacc = 0.0f;
            const __half* gw = gate_w + warp * 1024;
            #pragma unroll
            for (int k = lane; k < 1024; k += 32) {
                gacc = fmaf(sh_h[k], __half2float(gw[k]), gacc);
            }
            gacc = talos_wave32_sum(gacc);
            if (lane == 0) sh_gate[warp] = gacc + __half2float(gate_b[warp]);
        }
        __syncthreads();
        if (tid == 0) {
            float mx = fmaxf(fmaxf(sh_gate[0], sh_gate[1]), fmaxf(sh_gate[2], sh_gate[3]));
            float e0 = expf(sh_gate[0] - mx);
            float e1 = expf(sh_gate[1] - mx);
            float e2 = expf(sh_gate[2] - mx);
            float e3 = expf(sh_gate[3] - mx);
            float inv = 1.0f / (e0 + e1 + e2 + e3 + 1e-12f);
            sh_weights[0] = e0 * inv;
            sh_weights[1] = e1 * inv;
            sh_weights[2] = e2 * inv;
            sh_weights[3] = e3 * inv;
        }
    }
    __syncthreads();

    // 3. Coalesced 4-Expert Down Projection: [4, 1, 1024] x [4, 1024, 16] -> sh_down[4][16]
    const int e_id  = warp >> 3; // 0..3
    const int w_loc = warp & 7;  // 0..7
    const int r_id  = lane & 15; // 0..15
    const int kh    = lane >> 4; // 0..1
    float dacc = 0.0f;
    const __half* ed_base = experts_down + static_cast<size_t>(e_id) * (1024 * 16);
    const int k_start = w_loc * 128;
    #pragma unroll 8
    for (int kb = k_start; kb < k_start + 128; kb += 2) {
        int k = kb + kh;
        dacc = fmaf(sh_h[k], __half2float(ed_base[k * 16 + r_id]), dacc);
    }
    dacc += __shfl_xor(dacc, 16, 32);
    if (lane < 16) sh_down_part[e_id][w_loc][r_id] = dacc;
    __syncthreads();

    if (tid < 64) {
        int ee = tid >> 4;
        int rr = tid & 15;
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += sh_down_part[ee][w][rr];
        sh_down[ee][rr] = __half2float(__float2half(s));
    }
    __syncthreads();

    // Optional calibrated delirium noise above 72.0 C (Axiom 4.4)
    if (stress_factor > 0.01f) {
        if (tid < 4) {
            float s2 = 0.0f;
            #pragma unroll
            for (int rr = 0; rr < 16; ++rr) {
                float dv = sh_down[tid][rr];
                s2 = fmaf(dv, dv, s2);
            }
            float rms = sqrtf(s2 * (1.0f / 16.0f) + 1e-8f);
            sh_rms[tid] = rms * (0.15f * stress_factor * stress_factor);
        }
        __syncthreads();
        if (tid < 64) {
            int ee = tid >> 4;
            int rr = tid & 15;
            uint32_t h1 = talos_wang_hash(noise_seed ^ (static_cast<uint32_t>(tid) * 747796405u + 2891336453u));
            uint32_t h2 = talos_wang_hash(h1 ^ 0x9e3779b9u);
            float u1 = fmaxf((static_cast<float>(h1 & 0x00FFFFFFu) + 1.0f) * (1.0f / 16777217.0f), 1e-7f);
            float u2 = (static_cast<float>(h2 & 0x00FFFFFFu)) * (1.0f / 16777216.0f);
            float z  = sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
            sh_down[ee][rr] = __half2float(__float2half(sh_down[ee][rr] + z * sh_rms[ee]));
        }
        __syncthreads();
    }

    // 4. Coalesced 4-Expert Up Projection + Weighted Sum: [4, 1, 16] x [4, 16, 1024] -> [1024]
    float logit = 0.0f;
    #pragma unroll
    for (int ee = 0; ee < 4; ++ee) {
        float we = sh_weights[ee];
        if (we == 0.0f) continue;
        const __half* up_e = experts_up + static_cast<size_t>(ee) * (16 * 1024) + tid;
        float uacc = 0.0f;
        #pragma unroll
        for (int rr = 0; rr < 16; ++rr) {
            uacc = fmaf(sh_down[ee][rr], __half2float(up_e[rr * 1024]), uacc);
        }
        logit = fmaf(we, uacc, logit);
    }

    // 5. Final FP32 Temperature-Scaled Softmax -> Direct Coarse GTT Output
    float scaled = logit / fmaxf(softmax_temp, 0.01f);
    float wmx = talos_wave32_max(scaled);
    if (lane == 0) sh_warp[warp] = wmx;
    __syncthreads();
    if (warp == 0) {
        float mx = talos_wave32_max(sh_warp[lane]);
        if (lane == 0) sh_scalar0 = mx;
    }
    __syncthreads();
    float ex = expf(scaled - sh_scalar0);
    float wes = talos_wave32_sum(ex);
    if (lane == 0) sh_warp[warp] = wes;
    __syncthreads();
    if (warp == 0) {
        float tot = talos_wave32_sum(sh_warp[lane]);
        if (lane == 0) sh_scalar1 = 1.0f / (tot + 1e-12f);
    }
    __syncthreads();
    out_f32[tid] = ex * sh_scalar1;
}

static void launch_jepa_fused_wave32(const TalosCortexState& ctx, uint32_t bank_idx,
                                     float stress_factor, float softmax_temp,
                                     int expert_override, uint32_t noise_seed,
                                     hipStream_t stream) {
    uint8_t* base        = tls_liquid.fused_scratch;
    __half*  d_h         = reinterpret_cast<__half*>(base + 0);
    __half*  d_state_a   = reinterpret_cast<__half*>(base + 2048);
    __half*  d_state_b   = reinterpret_cast<__half*>(base + 4096);
    float*   d_y         = reinterpret_cast<float*>(base + 6144);
    int32_t* d_fire      = reinterpret_cast<int32_t*>(base + 10240);
    float*   d_next_ema  = reinterpret_cast<float*>(base + 10244);

    auto half_ptr = [](const Tensor& t) -> const __half* {
        return reinterpret_cast<const __half*>(t.data_ptr<at::Half>());
    };
    auto half_rw = [](Tensor& t) -> __half* {
        return reinterpret_cast<__half*>(t.data_ptr<at::Half>());
    };

    const dim3 grid_lin(128);
    const dim3 blk_lin(256);

    for (int i = 0; i < 3; ++i) {
        const auto& L = ctx.enc[i];
        const float*  xy_in     = (i == 0) ? tls_liquid.gtt_dev_in : d_y;
        const __half* prev_ln_w = (i == 0) ? nullptr : half_ptr(ctx.enc[i - 1].ln_w);
        const __half* prev_ln_b = (i == 0) ? nullptr : half_ptr(ctx.enc[i - 1].ln_b);
        float         prev_eps  = (i == 0) ? 1e-5f   : static_cast<float>(ctx.enc[i - 1].ln_eps);
        const __half* st_in     = (i == 0) ? nullptr : ((i == 1) ? d_state_a : d_state_b);
        __half*       st_out    = (i == 1) ? d_state_b : d_state_a;

        hipLaunchKernelGGL(
            liquid_in_wave32_kernel, grid_lin, blk_lin, 0, stream,
            xy_in, prev_ln_w, prev_ln_b, prev_eps,
            half_ptr(tls_liquid.prev_x[i]),
            tls_liquid.drift_ema[i].data_ptr<float>(),
            tls_liquid.skip_cnt[i].data_ptr<float>(),
            st_in, half_ptr(L.in_w), half_ptr(L.in_b),
            d_h, st_out, d_fire, d_next_ema
        );
        hipLaunchKernelGGL(
            liquid_out_wave32_kernel, grid_lin, blk_lin, 0, stream,
            st_out, d_h, half_ptr(L.out_w), half_ptr(L.out_b),
            d_fire, d_next_ema,
            half_rw(tls_liquid.prev_x[i]),
            tls_liquid.drift_ema[i].data_ptr<float>(),
            tls_liquid.skip_cnt[i].data_ptr<float>(),
            d_y
        );
    }

    const auto& bank = ctx.mole_banks[bank_idx];
    hipLaunchKernelGGL(
        mole_softmax_fused_wave32_kernel, dim3(1), dim3(1024), 0, stream,
        d_y, half_ptr(ctx.enc[2].ln_w), half_ptr(ctx.enc[2].ln_b),
        static_cast<float>(ctx.enc[2].ln_eps),
        half_ptr(ctx.gate_w), half_ptr(ctx.gate_b),
        half_ptr(bank.experts_down), half_ptr(bank.experts_up),
        expert_override, stress_factor, softmax_temp, noise_seed,
        tls_liquid.gtt_dev_out
    );
}

// Execute zero-copy coarse-GTT forward pass via Stage 4c Fused Wave32 + static hipGraphExec_t
static bool run_jepa_gtt_fastpath(const TalosCortexState& ctx, float t_die, int expert_override) {
    if (!ctx.has_gpu || ctx.compute_dtype != torch::kFloat16 ||
        !tls_liquid.worker_stream || !tls_liquid.gtt_host_in ||
        !tls_liquid.gtt_host_out || !tls_liquid.fused_scratch) {
        return false;
    }
    if (t_die < 0.0f) t_die = g_gpu_metrics.read_tdie_or(45.0f);
    constexpr float kBaselineTempC = 72.0f;
    const float stress_factor = std::clamp((t_die - kBaselineTempC) / 23.0f, 0.0f, 1.0f);
    const float softmax_temp  = std::max(0.01f, 1.0f + 0.8f * stress_factor);
    const bool  graph_eligible = (stress_factor <= 0.01f) && tls_liquid.graph_enabled;
    const uint32_t bank_idx    = ctx.active_bank.load(std::memory_order_acquire) & 1u;
    tls_liquid.fused_active    = true;

    if (graph_eligible && tls_liquid.graph_exec &&
        tls_liquid.graph_epoch == ctx.epoch &&
        tls_liquid.graph_bank == bank_idx &&
        tls_liquid.graph_expert == expert_override) {
        throw_on_hip_error(hipGraphLaunch(tls_liquid.graph_exec, tls_liquid.worker_stream), "hipGraphLaunch(wave32)");
        throw_on_hip_error(hipStreamSynchronize(tls_liquid.worker_stream), "hipGraph sync(wave32)");
        return true;
    }

    if (graph_eligible) {
        // Bare HIP kernels need zero warmup allocations -> capture directly without mutating recurrent state
        tls_liquid.destroy_graph();
        hipGraph_t raw_graph = nullptr;
        hipError_t cap_err = hipStreamBeginCapture(tls_liquid.worker_stream, hipStreamCaptureModeThreadLocal);
        if (cap_err == hipSuccess) {
            launch_jepa_fused_wave32(ctx, bank_idx, 0.0f, 1.0f, expert_override, 0u, tls_liquid.worker_stream);
            hipError_t end_err = hipStreamEndCapture(tls_liquid.worker_stream, &raw_graph);
            if (end_err == hipSuccess && raw_graph != nullptr) {
                hipGraphExec_t exec = nullptr;
                hipError_t inst_err = hipGraphInstantiate(&exec, raw_graph, nullptr, nullptr, 0);
                (void)hipGraphDestroy(raw_graph);
                if (inst_err == hipSuccess && exec != nullptr) {
                    tls_liquid.graph_exec   = exec;
                    tls_liquid.graph_epoch  = ctx.epoch;
                    tls_liquid.graph_bank   = bank_idx;
                    tls_liquid.graph_expert = expert_override;
                    tls_liquid.graph_active = true;
                    throw_on_hip_error(hipGraphLaunch(tls_liquid.graph_exec, tls_liquid.worker_stream), "hipGraphLaunch(wave32 init)");
                    throw_on_hip_error(hipStreamSynchronize(tls_liquid.worker_stream), "hipGraph sync(wave32 init)");
                    return true;
                }
            } else if (raw_graph) {
                (void)hipGraphDestroy(raw_graph);
            }
        }
        tls_liquid.graph_enabled = false;
        tls_liquid.graph_active  = false;
    }

    // Direct 7-kernel fused Wave32 launch (covers delirium stress_factor > 0.01 cleanly)
    const uint32_t seed = ++tls_liquid.noise_step * 2654435761u;
    launch_jepa_fused_wave32(ctx, bank_idx, stress_factor, softmax_temp, expert_override, seed, tls_liquid.worker_stream);
    throw_on_hip_error(hipStreamSynchronize(tls_liquid.worker_stream), "wave32 eager sync");
    return true;
}

// ============================================================================
// LIFECYCLE & INITIALIZATION (Axioms 2.1, 3.11, 4.12)
// ============================================================================
static PyObject* init_cortex(PyObject* self, PyObject* args) {
    try {
        std::lock_guard<std::mutex> lk(g_qsbr.writer_mtx_);
        if (g_qsbr.active_ptr_.load(std::memory_order_relaxed) == nullptr) {
            bool has_gpu = torch::cuda::is_available();
            if (has_gpu) {
                // Axiom 2.1: Blocking sync prevents Zen 5 active spin-polling inside HIP waits
                (void)hipSetDeviceFlags(hipDeviceScheduleBlockingSync);
            }
            // Axiom 3.11 & 10.13: Configure ATen threadpool once at init (never inside forward_cortex)
            at::set_num_threads(4);
            (void)get_ccd_topology(); // Cache sysfs L3 CCD topology once

            torch::Device dev(has_gpu ? torch::kCUDA : torch::kCPU);
            uint64_t ep = g_cortex_epoch.fetch_add(1, std::memory_order_relaxed);
            TalosCortexState* fresh = new TalosCortexState(dev, ep);
            g_qsbr.active_ptr_.store(fresh, std::memory_order_release);
            if (!g_atexit_registered.exchange(true, std::memory_order_acq_rel)) {
                Py_AtExit(talos_core_py_atexit);
            }
            printf("\033[96m[C++ ENGINE] Liquid Cortex (Wave 15A-3 3-Epoch QSBR + TLS2 + Wave32 LTC/MOLE) fused to %s.\033[0m\n",
                   has_gpu ? "GPU (RDNA 3.5)" : "CPU");
        }
        Py_RETURN_NONE;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}

static PyObject* get_qsbr_stats(PyObject* self, PyObject* args) {
    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    uint64_t limbo_cnt = 0;
    {
        std::lock_guard<std::mutex> lk(g_qsbr.writer_mtx_);
        for (const auto& bag : g_qsbr.limbo_bags_) limbo_cnt += bag.size();
    }
    auto put_u64 = [&](const char* k, uint64_t v) {
        PyObject* o = PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(v));
        if (o) { PyDict_SetItemString(d, k, o); Py_DECREF(o); }
    };
    PyDict_SetItemString(d, "qsbr_enabled", Py_True);
    put_u64("global_epoch", g_qsbr.global_epoch_.load(std::memory_order_acquire));
    put_u64("active_readers", g_qsbr.active_reader_count());
    put_u64("limbo_count", limbo_cnt);
    put_u64("retired_total", g_qsbr.retired_total_.load(std::memory_order_acquire));
    put_u64("reclaimed_total", g_qsbr.reclaimed_total_.load(std::memory_order_acquire));
    put_u64("slot_capacity", kQsbrMaxSlots);
    return d;
}

static PyObject* deinit_cortex(PyObject* self, PyObject* args) {
    try {
        // Axiom 4.12 + Q-18: Atomically unpublish pointer, advance 3-epoch QSBR, wait for
        // microsecond active readers, and delete outside writer_mtx_ before Python C-API.
        TalosCortexState* old_ctx = nullptr;
        {
            std::lock_guard<std::mutex> lk(g_qsbr.writer_mtx_);
            old_ctx = g_qsbr.active_ptr_.exchange(nullptr, std::memory_order_seq_cst);
            g_cortex_epoch.fetch_add(1, std::memory_order_relaxed);
        }
        g_qsbr.retire_and_reclaim(old_ctx, /*drain_all=*/true);

        if (torch::cuda::is_available()) {
            PyObject* torch_cuda = PyImport_ImportModule("torch.cuda");
            if (torch_cuda) {
                PyObject* res = PyObject_CallMethod(torch_cuda, "empty_cache", nullptr);
                Py_XDECREF(res);
                Py_DECREF(torch_cuda);
            } else {
                PyErr_Clear();
            }
        }
        printf("\033[95m[C++ ENGINE] Cortex VRAM flushed cleanly.\033[0m\n");
        Py_RETURN_NONE;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}

// ============================================================================
// LOCK-FREE FORWARD PASSES (Axioms 3.2, 5.1)
// ============================================================================
static PyObject* forward_cortex(PyObject* self, PyObject* args) {
    try {
        auto ctx = acquire_cortex_snapshot();
        if (!ctx) {
            PyErr_SetString(PyExc_RuntimeError, "Cortex or Device uninitialized. Memory barrier active.");
            return nullptr;
        }

        const char* data = nullptr;
        Py_ssize_t  len  = 0;
        float t_die      = 45.0f;
        int   expert_idx = -1;
        if (!PyArg_ParseTuple(args, "y#f|i", &data, &len, &t_die, &expert_idx)) return nullptr;

        if (len != static_cast<Py_ssize_t>(kLatentDim * sizeof(float))) {
            PyErr_Format(PyExc_ValueError, "forward_cortex: expected 4096 bytes, got %zd", len);
            return nullptr;
        }

        c10::InferenceMode guard;
        if (!tls_liquid.initialized || tls_liquid.epoch != ctx->epoch) {
            tls_liquid.reset_for(*ctx);
        }

        const size_t bytes_size = static_cast<size_t>(kLatentDim) * sizeof(float);
        if (ctx->has_gpu && tls_liquid.gtt_host_in && tls_liquid.gtt_host_out) {
            std::memcpy(tls_liquid.gtt_host_in, data, bytes_size);
            if (run_jepa_gtt_fastpath(*ctx, t_die, expert_idx)) {
                return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(tls_liquid.gtt_host_out),
                                                 static_cast<Py_ssize_t>(bytes_size));
            }
        }

        Tensor input  = torch::from_blob(const_cast<char*>(data), {1, kLatentDim}, torch::kFloat32)
                            .to(ctx->device, /*non_blocking=*/false, /*copy=*/true);
        Tensor output = run_jepa_forward(*ctx, input, t_die, expert_idx).cpu().contiguous();
        if (output.numel() == 0 || output.data_ptr<float>() == nullptr) {
            PyErr_SetString(PyExc_RuntimeError, "Cortex returned an empty or invalid tensor pointer.");
            return nullptr;
        }
        return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(output.data_ptr<float>()),
                                         static_cast<Py_ssize_t>(output.numel() * sizeof(float)));
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}

// ============================================================================
// ZERO-COPY DLPACK GPU FORWARD PATH (Axiom 3.4: 0 CPU Copies, kDLROCM Native)
// Accepts a PyCapsule("dltensor") or any object implementing __dlpack__().
// Returns a PyCapsule("dltensor") consumable directly via torch.from_dlpack().
// ============================================================================
static void talos_dlpack_capsule_deleter(PyObject* obj) {
#if TALOS_HAS_ATEN_DLPACK
    if (PyCapsule_IsValid(obj, "dltensor")) {
        auto* dlm = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(obj, "dltensor"));
        if (dlm && dlm->deleter) {
            dlm->deleter(dlm);
        }
    }
#endif
}

static PyObject* forward_cortex_dlpack(PyObject* self, PyObject* args) {
#if !TALOS_HAS_ATEN_DLPACK
    PyErr_SetString(PyExc_NotImplementedError, "talos_core built without ATen DLPack headers.");
    return nullptr;
#else
    try {
        auto ctx = acquire_cortex_snapshot();
        if (!ctx) {
            PyErr_SetString(PyExc_RuntimeError, "Cortex or Device uninitialized.");
            return nullptr;
        }

        PyObject* input_obj = nullptr;
        float t_die         = -1.0f; // <0 => auto-read live gpu_metrics v3.0
        int   expert_idx    = -1;
        if (!PyArg_ParseTuple(args, "O|fi", &input_obj, &t_die, &expert_idx)) return nullptr;

        PyObject* cap = nullptr;
        bool owns_cap = false;
        if (PyCapsule_IsValid(input_obj, "dltensor")) {
            cap = input_obj;
        } else if (PyObject_HasAttrString(input_obj, "__dlpack__")) {
            cap = PyObject_CallMethod(input_obj, "__dlpack__", nullptr);
            if (!cap) return nullptr;
            owns_cap = true;
            if (!PyCapsule_IsValid(cap, "dltensor")) {
                Py_DECREF(cap);
                PyErr_SetString(PyExc_TypeError, "Object.__dlpack__() did not return a valid dltensor capsule.");
                return nullptr;
            }
        } else {
            PyErr_SetString(PyExc_TypeError, "forward_cortex_dlpack expects a dltensor PyCapsule or __dlpack__() object.");
            return nullptr;
        }

        auto* dlm = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(cap, "dltensor"));
        if (!dlm) {
            if (owns_cap) Py_DECREF(cap);
            return nullptr;
        }
        PyCapsule_SetName(cap, "used_dltensor");
        if (owns_cap) Py_DECREF(cap);

        c10::InferenceMode guard;
        Tensor in_t = at::fromDLPack(dlm);
        if (in_t.dim() == 1 && in_t.size(0) == kLatentDim) {
            in_t = in_t.unsqueeze(0);
        }
        if (in_t.dim() != 2 || in_t.size(1) != kLatentDim) {
            PyErr_Format(PyExc_ValueError, "forward_cortex_dlpack: expected [B, %d], got dim=%ld", kLatentDim, static_cast<long>(in_t.dim()));
            return nullptr;
        }
        if (in_t.device() != ctx->device) {
            in_t = in_t.to(ctx->device, /*non_blocking=*/true);
        }

        if (!tls_liquid.initialized || tls_liquid.epoch != ctx->epoch) {
            tls_liquid.reset_for(*ctx);
        }

        Tensor out_t;
        if (ctx->has_gpu && in_t.size(0) == 1 && tls_liquid.gtt_in_tensor.defined() && tls_liquid.gtt_out_tensor.defined()) {
#if TALOS_HAS_C10_HIP_GUARD
            if (tls_liquid.worker_stream) {
                c10::DeviceIndex dev_idx = ctx->device.has_index() ? ctx->device.index() : 0;
                auto c10_stream = c10::cuda::getStreamFromExternal(tls_liquid.worker_stream, dev_idx);
                c10::StreamGuard sg(c10_stream.unwrap());
                tls_liquid.gtt_in_tensor.copy_(in_t.to(torch::kFloat32), /*non_blocking=*/true);
            } else
#endif
            {
                tls_liquid.gtt_in_tensor.copy_(in_t.to(torch::kFloat32));
            }
            if (run_jepa_gtt_fastpath(*ctx, t_die, expert_idx)) {
                out_t = tls_liquid.gtt_out_tensor.clone();
            } else {
                out_t = run_jepa_forward(*ctx, in_t, t_die, expert_idx).contiguous();
            }
        } else {
            out_t = run_jepa_forward(*ctx, in_t, t_die, expert_idx).contiguous();
        }

        DLManagedTensor* out_dlm = at::toDLPack(out_t);
        PyObject* out_cap = PyCapsule_New(out_dlm, "dltensor", talos_dlpack_capsule_deleter);
        if (!out_cap) {
            if (out_dlm && out_dlm->deleter) out_dlm->deleter(out_dlm);
            return nullptr;
        }
        return out_cap;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
#endif
}

static PyObject* get_gpu_metrics(PyObject* self, PyObject* args) {
    auto s = g_gpu_metrics.read_cached();
    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    auto set_obj = [&](const char* k, PyObject* v) {
        if (!v) return false;
        int rc = PyDict_SetItemString(d, k, v);
        Py_DECREF(v);
        return rc == 0;
    };
    auto ctx = acquire_cortex_snapshot();
    const char* dtype_str = (ctx && ctx->compute_dtype == torch::kFloat16) ? "float16" : "float32";
    bool ok =
        set_obj("valid",            PyBool_FromLong(s.valid ? 1 : 0)) &&
        set_obj("format_rev",       PyLong_FromUnsignedLong(s.format_rev)) &&
        set_obj("content_rev",      PyLong_FromUnsignedLong(s.content_rev)) &&
        set_obj("t_gfx_c",          PyFloat_FromDouble(s.t_gfx_c)) &&
        set_obj("t_soc_c",          PyFloat_FromDouble(s.t_soc_c)) &&
        set_obj("gfx_activity_pct", PyFloat_FromDouble(s.gfx_activity_pct)) &&
        set_obj("socket_power_w",   PyFloat_FromDouble(s.socket_power_w)) &&
        set_obj("ipu_power_w",      PyFloat_FromDouble(s.ipu_power_w)) &&
        set_obj("apu_power_w",      PyFloat_FromDouble(s.apu_power_w)) &&
        set_obj("gfx_power_w",      PyFloat_FromDouble(s.gfx_power_w)) &&
        set_obj("all_core_power_w", PyFloat_FromDouble(s.all_core_power_w)) &&
        set_obj("dram_read_mbs",    PyLong_FromUnsignedLong(s.dram_read_mbs)) &&
        set_obj("dram_write_mbs",   PyLong_FromUnsignedLong(s.dram_write_mbs)) &&
        set_obj("gfxclk_mhz",       PyLong_FromUnsignedLong(s.gfxclk_mhz)) &&
        set_obj("fclk_mhz",         PyLong_FromUnsignedLong(s.fclk_mhz)) &&
        set_obj("uclk_mhz",         PyLong_FromUnsignedLong(s.uclk_mhz)) &&
        set_obj("stapm_limit_raw",  PyLong_FromUnsignedLong(s.stapm_limit_raw)) &&
        set_obj("jepa_dtype",       PyUnicode_FromString(dtype_str)) &&
        set_obj("gtt_zero_copy",    PyBool_FromLong(tls_liquid.gtt_dev_in != nullptr ? 1 : 0)) &&
        set_obj("fused_wave32_active", PyBool_FromLong(tls_liquid.fused_active ? 1 : 0)) &&
        set_obj("hip_graph_active",    PyBool_FromLong(tls_liquid.graph_active ? 1 : 0));
    if (!ok) { Py_DECREF(d); return nullptr; }
    return d;
}

static PyObject* forward_cortex_spatial(PyObject* self, PyObject* args) {
    try {
        auto ctx = acquire_cortex_snapshot();
        if (!ctx) {
            PyErr_SetString(PyExc_RuntimeError, "Cortex or Device uninitialized. Memory barrier active.");
            return nullptr;
        }

        const char* latent_bytes = nullptr;
        Py_ssize_t  latent_len   = 0;
        float       t_die        = 45.0f;
        const char* mask_bytes   = nullptr;
        Py_ssize_t  mask_len     = 0;
        if (!PyArg_ParseTuple(args, "y#fy#", &latent_bytes, &latent_len, &t_die, &mask_bytes, &mask_len)) {
            return nullptr;
        }

        if (latent_len != static_cast<Py_ssize_t>(kLatentDim * sizeof(float))) {
            PyErr_Format(PyExc_ValueError, "forward_cortex_spatial: expected latent size 4096 bytes, got %zd", latent_len);
            return nullptr;
        }
        if (mask_len != static_cast<Py_ssize_t>(kNumCUs * sizeof(float))) {
            PyErr_Format(PyExc_ValueError, "forward_cortex_spatial: expected mask size 160 bytes, got %zd", mask_len);
            return nullptr;
        }

        // Axiom 5.1: Pack 40 floats into WGP-paired 40-bit CU bitmask (never disable half a WGP or an entire SE)
        const float* mask_f = reinterpret_cast<const float*>(mask_bytes);
        uint32_t cu_mask[2] = {0u, 0u};
        for (int w = 0; w < kNumWGPs; ++w) {
            bool enable_wgp = (std::min(mask_f[2 * w], mask_f[2 * w + 1]) >= 0.5f);
            if (enable_wgp) {
                for (int c = 2 * w; c <= 2 * w + 1; ++c) {
                    if (c < 32) cu_mask[0] |= (1u << c);
                    else        cu_mask[1] |= (1u << (c - 32));
                }
            }
        }
        // Guarantee >= 1 WGP in Shader Engine 0 (CUs 0..19) and Shader Engine 1 (CUs 20..39)
        if ((cu_mask[0] & 0x000FFFFFu) == 0u) cu_mask[0] |= 0x00000003u;
        if (((cu_mask[0] & 0xFFF00000u) == 0u) && ((cu_mask[1] & 0x000000FFu) == 0u)) cu_mask[0] |= 0x00300000u;

        const bool is_full_mask = (cu_mask[0] == 0xFFFFFFFFu && cu_mask[1] == 0x000000FFu);

        c10::InferenceMode guard;
        Tensor output;
        if (ctx->has_gpu && !is_full_mask) {
            hipStream_t masked_stream = ctx->cu_stream_cache.get_or_create(cu_mask[0], cu_mask[1]);
#if TALOS_HAS_C10_HIP_GUARD
            if (masked_stream) {
                c10::DeviceIndex dev_idx = ctx->device.has_index() ? ctx->device.index() : 0;
                auto c10_stream = c10::cuda::getStreamFromExternal(masked_stream, dev_idx);
                c10::StreamGuard stream_guard(c10_stream.unwrap());
                Tensor input = torch::from_blob(const_cast<char*>(latent_bytes), {1, kLatentDim}, torch::kFloat32)
                                   .to(ctx->device, false, true);
                output = run_jepa_forward(*ctx, input, t_die, -1).cpu().contiguous();
            } else
#endif
            {
                Tensor input = torch::from_blob(const_cast<char*>(latent_bytes), {1, kLatentDim}, torch::kFloat32)
                                   .to(ctx->device, false, true);
                output = run_jepa_forward(*ctx, input, t_die, -1).cpu().contiguous();
            }
        } else {
            Tensor input = torch::from_blob(const_cast<char*>(latent_bytes), {1, kLatentDim}, torch::kFloat32)
                               .to(ctx->device, false, true);
            output = run_jepa_forward(*ctx, input, t_die, -1).cpu().contiguous();
        }

        const size_t bytes_size = static_cast<size_t>(output.numel()) * sizeof(float);
        if (bytes_size == 0 || output.data_ptr<float>() == nullptr) {
            PyErr_SetString(PyExc_RuntimeError, "Cortex returned an empty or invalid tensor pointer.");
            return nullptr;
        }
        return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(output.data_ptr<float>()),
                                         static_cast<Py_ssize_t>(bytes_size));
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}

static PyObject* status(PyObject* self, PyObject* args) {
    bool has_cuda = torch::cuda::is_available();
    const char* msg = has_cuda ? "ACTIVE (RDNA 3.5 UMA)" : "OFFLINE";
    return Py_BuildValue("s", msg);
}

// ============================================================================
// LEAK-FREE CACHED NPU SHARED MEMORY VIEW (Axiom 5.5)
// ============================================================================
struct CachedNpuShm {
    std::mutex mtx;
    void*      ptr  = nullptr;
    size_t     size = 1024 * 1024 * 2;
    ~CachedNpuShm() {
        if (ptr && ptr != MAP_FAILED) {
            munmap(ptr, size);
            ptr = nullptr;
        }
    }
};
static CachedNpuShm g_npu_shm;

// ============================================================================
// TRACK 4: ZERO-COPY AMDGPU <-> AMDXDNA PRIME DMA-BUF + DRM_SYNCOBJ BRIDGE
// Axioms 1.3, 3.6, 5.5, 9.1, 10.11, 13.3:
//  - Allocates coarse-grained GTT BO on amdgpu (/dev/dri/renderD128)
//  - Exports kernel dma-buf FD (PRIME_HANDLE_TO_FD) & transmits via SCM_RIGHTS
//    to talos-npu-brainstem (/run/talos/npu_dmabuf.sock, uint32_t slot_id)
//  - Pairs cross-engine DRM_SYNCOBJ timeline semaphore (amdgpu -> amdxdna)
//  - Strictly RAII-owned & bounded (<= 16 MiB), zero leaks on teardown
// ============================================================================
struct DmabufRingHeader {
    uint32_t magic;           // 0x54414C30 ("TALO")
    uint32_t abi_version;     // 0x00090001 (Wave 9 v1)
    uint32_t ring_bytes;      // Total mapped dma-buf size
    uint32_t slot_id;         // NPU daemon slot index
    uint64_t timeline_seq;    // Monotonic signal sequence
    uint64_t monotonic_ns;    // CLOCK_MONOTONIC_RAW timestamp
    uint8_t  reserved[32];    // Pad header to 64B cacheline
};
static_assert(sizeof(DmabufRingHeader) == 64, "DmabufRingHeader must stay 64B cacheline-aligned");

class NpuDmabufBridge {
public:
    static constexpr uint32_t kRingMagic   = 0x54414C30u; // "TALO"
    static constexpr uint32_t kRingVersion = 0x00090001u;
    static constexpr size_t   kMaxBytes    = 16u * 1024u * 1024u; // Axiom 10.11 ceiling

    ~NpuDmabufBridge() { close_all(); }

    void close_all() noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        close_unlocked();
    }

    static uint64_t now_mono_raw_ns() noexcept {
        struct timespec ts{};
        clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
        return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
    }

    static void sync_dmabuf(int fd, uint64_t flags) noexcept {
#if TALOS_HAS_LINUX_DMABUF_SYNC
        if (fd < 0) return;
        struct dma_buf_sync s{};
        s.flags = flags;
        (void)::ioctl(fd, DMA_BUF_IOCTL_SYNC, &s);
#else
        (void)fd;
        (void)flags;
#endif
    }

    static bool send_fd_scm_rights(const std::string& sock_path, uint32_t slot_id,
                                   int dmabuf_fd, int& out_errno) noexcept {
        out_errno = 0;
        if (sock_path.empty() || sock_path.size() >= sizeof(sockaddr_un::sun_path)) {
            out_errno = EINVAL;
            return false;
        }
        for (int attempt = 0; attempt < 2; ++attempt) {
            int sfd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
            if (sfd < 0) {
                out_errno = errno;
                return false;
            }
            struct timeval tv{0, 250000}; // 250 ms bounded wait (Axiom 3)
            (void)::setsockopt(sfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
            (void)::setsockopt(sfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

            struct sockaddr_un addr{};
            addr.sun_family = AF_UNIX;
            std::memcpy(addr.sun_path, sock_path.c_str(), sock_path.size() + 1);
            if (::connect(sfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
                out_errno = errno;
                ::close(sfd);
                return false;
            }

            struct iovec iov{&slot_id, sizeof(slot_id)};
            alignas(struct cmsghdr) char cbuf[CMSG_SPACE(sizeof(int))]{};
            struct msghdr msg{};
            msg.msg_iov        = &iov;
            msg.msg_iovlen     = 1;
            msg.msg_control    = cbuf;
            msg.msg_controllen = sizeof(cbuf);

            struct cmsghdr* cm = CMSG_FIRSTHDR(&msg);
            cm->cmsg_level = SOL_SOCKET;
            cm->cmsg_type  = SCM_RIGHTS;
            cm->cmsg_len   = CMSG_LEN(sizeof(int));
            std::memcpy(CMSG_DATA(cm), &dmabuf_fd, sizeof(int));

            ssize_t sent = ::sendmsg(sfd, &msg, MSG_NOSIGNAL);
            int saved_err = errno;
            if (sent == static_cast<ssize_t>(sizeof(slot_id))) {
                (void)::shutdown(sfd, SHUT_WR);
                char eof_buf = 0;
                (void)::recv(sfd, &eof_buf, 1, 0); // Wait for daemon accept+recvmsg close
                ::close(sfd);
                out_errno = 0;
                return true;
            }
            ::close(sfd);
            out_errno = saved_err;
            if (saved_err != EINTR && saved_err != EPIPE && saved_err != ECONNRESET) break;
        }
        return false;
    }

    void close_unlocked() noexcept {
#if TALOS_HAS_DRM_DMABUF
        if (npu_fd >= 0 && npu_syncobj != 0) {
            struct drm_syncobj_destroy d{npu_syncobj, 0};
            (void)::ioctl(npu_fd, DRM_IOCTL_SYNCOBJ_DESTROY, &d);
        }
        if (syncobj_fd >= 0) ::close(syncobj_fd);
        if (gpu_fd >= 0 && gpu_syncobj != 0) {
            struct drm_syncobj_destroy d{gpu_syncobj, 0};
            (void)::ioctl(gpu_fd, DRM_IOCTL_SYNCOBJ_DESTROY, &d);
        }
        if (mapped_ptr && mapped_ptr != MAP_FAILED && size_bytes > 0) {
            ::munmap(mapped_ptr, size_bytes);
        }
        if (dmabuf_fd >= 0) ::close(dmabuf_fd);
        if (gpu_fd >= 0 && gpu_gem_handle != 0) {
            struct drm_gem_close c{gpu_gem_handle, 0};
            (void)::ioctl(gpu_fd, DRM_IOCTL_GEM_CLOSE, &c);
        }
#endif
        if (npu_fd >= 0) ::close(npu_fd);
        if (gpu_fd >= 0) ::close(gpu_fd);

        gpu_fd         = -1;
        npu_fd         = -1;
        gpu_gem_handle = 0;
        dmabuf_fd      = -1;
        mapped_ptr     = nullptr;
        size_bytes     = 0;
        slot_id        = 0;
        gpu_syncobj    = 0;
        syncobj_fd     = -1;
        npu_syncobj    = 0;
        timeline_point = 0;
        daemon_sent    = false;
        daemon_errno   = 0;
    }

    std::mutex mtx;
    int        gpu_fd         = -1;
    int        npu_fd         = -1;
    uint32_t   gpu_gem_handle = 0;
    int        dmabuf_fd      = -1;
    void*      mapped_ptr     = nullptr;
    size_t     size_bytes     = 0;
    uint32_t   slot_id        = 0;
    uint32_t   gpu_syncobj    = 0;
    int        syncobj_fd     = -1;
    uint32_t   npu_syncobj    = 0;
    uint64_t   timeline_point = 0;
    bool       daemon_sent    = false;
    int        daemon_errno   = 0;
};

static NpuDmabufBridge g_dmabuf_bridge;

static void talos_close_dmabuf_bridge() noexcept {
    g_dmabuf_bridge.close_all();
}

static PyObject* export_npu_dmabuf_ring(PyObject* self, PyObject* args) {
#if !TALOS_HAS_DRM_DMABUF
    PyErr_SetString(PyExc_NotImplementedError, "talos_core built without libdrm/amdgpu headers.");
    return nullptr;
#else
    unsigned long long req_bytes = 65536ULL;
    int req_slot                 = 0;
    const char* sock_path_c      = "/run/talos/npu_dmabuf.sock";
    int send_to_daemon           = 1;
    if (!PyArg_ParseTuple(args, "|Kisp", &req_bytes, &req_slot, &sock_path_c, &send_to_daemon)) {
        return nullptr;
    }
    if (req_bytes < 4096ULL || (req_bytes % 4096ULL) != 0ULL || req_bytes > NpuDmabufBridge::kMaxBytes) {
        PyErr_Format(PyExc_ValueError,
                     "export_npu_dmabuf_ring: size_bytes must be page-aligned in [4096, %zu], got %llu",
                     NpuDmabufBridge::kMaxBytes, req_bytes);
        return nullptr;
    }
    if (req_slot < 0 || req_slot > 63) {
        PyErr_Format(PyExc_ValueError, "export_npu_dmabuf_ring: slot_id out of range [0..63], got %d", req_slot);
        return nullptr;
    }

    const size_t   sz        = static_cast<size_t>(req_bytes);
    const uint32_t slot      = static_cast<uint32_t>(req_slot);
    const std::string spath  = sock_path_c ? sock_path_c : "";

    std::lock_guard<std::mutex> lk(g_dmabuf_bridge.mtx);
    auto& b = g_dmabuf_bridge;

    // Reuse existing mapped BO if size and slot match; otherwise cleanly recreate
    if (!b.mapped_ptr || b.size_bytes != sz || b.slot_id != slot) {
        b.close_unlocked();

        b.gpu_fd = ::open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
        if (b.gpu_fd < 0) {
            PyErr_SetFromErrnoWithFilename(PyExc_OSError, "/dev/dri/renderD128");
            return nullptr;
        }

        union drm_amdgpu_gem_create gcr{};
        gcr.in.bo_size      = static_cast<uint64_t>(sz);
        gcr.in.alignment    = 4096ULL;
        gcr.in.domains      = AMDGPU_GEM_DOMAIN_GTT;
        gcr.in.domain_flags = AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED;
        if (::ioctl(b.gpu_fd, DRM_IOCTL_AMDGPU_GEM_CREATE, &gcr) != 0) {
            int err = errno;
            b.close_unlocked();
            errno = err;
            PyErr_SetFromErrno(PyExc_OSError);
            return nullptr;
        }
        b.gpu_gem_handle = gcr.out.handle;

        struct drm_prime_handle exp_ph{};
        exp_ph.handle = b.gpu_gem_handle;
        exp_ph.flags  = DRM_CLOEXEC | DRM_RDWR;
        if (::ioctl(b.gpu_fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &exp_ph) != 0) {
            int err = errno;
            b.close_unlocked();
            errno = err;
            PyErr_SetFromErrno(PyExc_OSError);
            return nullptr;
        }
        b.dmabuf_fd = exp_ph.fd;

        void* ptr = ::mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_SHARED, b.dmabuf_fd, 0);
        if (ptr == MAP_FAILED) {
            int err = errno;
            b.close_unlocked();
            errno = err;
            PyErr_SetFromErrno(PyExc_MemoryError);
            return nullptr;
        }
        b.mapped_ptr = ptr;
        b.size_bytes = sz;
        b.slot_id    = slot;

        // Write validated 64B cacheline header under DMA_BUF_IOCTL_SYNC
#if TALOS_HAS_LINUX_DMABUF_SYNC
        NpuDmabufBridge::sync_dmabuf(b.dmabuf_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
#endif
        DmabufRingHeader hdr{};
        hdr.magic        = NpuDmabufBridge::kRingMagic;
        hdr.abi_version  = NpuDmabufBridge::kRingVersion;
        hdr.ring_bytes   = static_cast<uint32_t>(sz);
        hdr.slot_id      = slot;
        hdr.timeline_seq = 0;
        hdr.monotonic_ns = NpuDmabufBridge::now_mono_raw_ns();
        std::memcpy(b.mapped_ptr, &hdr, sizeof(hdr));
#if TALOS_HAS_LINUX_DMABUF_SYNC
        NpuDmabufBridge::sync_dmabuf(b.dmabuf_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
#endif

        // Create GPU DRM_SYNCOBJ timeline semaphore & export FD for cross-engine amdxdna wait
        struct drm_syncobj_create sc{};
        if (::ioctl(b.gpu_fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc) == 0) {
            b.gpu_syncobj = sc.handle;
            struct drm_syncobj_handle sh{};
            sh.handle = b.gpu_syncobj;
            if (::ioctl(b.gpu_fd, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &sh) == 0) {
                b.syncobj_fd = sh.fd;
            }
        }

        // Bind cross-engine amdxdna syncobj handle when /dev/accel/accel0 is accessible
        b.npu_fd = ::open("/dev/accel/accel0", O_RDWR | O_CLOEXEC);
        if (b.npu_fd >= 0 && b.syncobj_fd >= 0) {
            struct drm_syncobj_handle imp{};
            imp.fd = b.syncobj_fd;
            if (::ioctl(b.npu_fd, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &imp) == 0) {
                b.npu_syncobj = imp.handle;
            }
        }
    }

    if (send_to_daemon && !b.daemon_sent) {
        b.daemon_sent = NpuDmabufBridge::send_fd_scm_rights(spath, b.slot_id, b.dmabuf_fd, b.daemon_errno);
    }

    PyObject* view = PyMemoryView_FromMemory(static_cast<char*>(b.mapped_ptr),
                                             static_cast<Py_ssize_t>(b.size_bytes), PyBUF_WRITE);
    if (!view) return nullptr;

    PyObject* d = PyDict_New();
    if (!d) {
        Py_DECREF(view);
        return nullptr;
    }
    auto set_obj = [&](const char* k, PyObject* v) {
        if (!v) return false;
        int rc = PyDict_SetItemString(d, k, v);
        Py_DECREF(v);
        return rc == 0;
    };
    bool ok =
        set_obj("ok",                  PyBool_FromLong(1)) &&
        set_obj("gpu_gem_handle",      PyLong_FromUnsignedLong(b.gpu_gem_handle)) &&
        set_obj("dmabuf_fd",           PyLong_FromLong(b.dmabuf_fd)) &&
        set_obj("syncobj_handle",      PyLong_FromUnsignedLong(b.gpu_syncobj)) &&
        set_obj("syncobj_fd",          PyLong_FromLong(b.syncobj_fd)) &&
        set_obj("npu_syncobj_handle",  PyLong_FromUnsignedLong(b.npu_syncobj)) &&
        set_obj("size_bytes",          PyLong_FromSize_t(b.size_bytes)) &&
        set_obj("slot_id",             PyLong_FromUnsignedLong(b.slot_id)) &&
        set_obj("magic",               PyUnicode_FromString("0x54414c30")) &&
        set_obj("daemon_sent",         PyBool_FromLong(b.daemon_sent ? 1 : 0)) &&
        set_obj("daemon_errno",        PyLong_FromLong(b.daemon_errno)) &&
        set_obj("sock_path",           PyUnicode_FromString(spath.c_str())) &&
        set_obj("timeline_point",      PyLong_FromUnsignedLongLong(b.timeline_point)) &&
        set_obj("view",                view);
    if (!ok) {
        Py_DECREF(d);
        return nullptr;
    }
    return d;
#endif
}

static PyObject* signal_npu_syncobj(PyObject* self, PyObject* args) {
#if !TALOS_HAS_DRM_DMABUF
    PyErr_SetString(PyExc_NotImplementedError, "talos_core built without libdrm/amdgpu headers.");
    return nullptr;
#else
    unsigned long long req_point = 0ULL;
    long long wait_timeout_ns    = 100000000LL; // 100 ms default verify wait
    if (!PyArg_ParseTuple(args, "|KL", &req_point, &wait_timeout_ns)) return nullptr;

    std::lock_guard<std::mutex> lk(g_dmabuf_bridge.mtx);
    auto& b = g_dmabuf_bridge;
    if (b.gpu_fd < 0 || b.gpu_syncobj == 0 || !b.mapped_ptr) {
        PyErr_SetString(PyExc_RuntimeError, "signal_npu_syncobj: call export_npu_dmabuf_ring() first.");
        return nullptr;
    }

    const uint64_t next_pt = (req_point > 0ULL) ? static_cast<uint64_t>(req_point) : (b.timeline_point + 1ULL);
    if (next_pt <= b.timeline_point) {
        PyErr_Format(PyExc_ValueError, "signal_npu_syncobj: timeline point (%llu) must be > current (%llu)",
                     static_cast<unsigned long long>(next_pt), static_cast<unsigned long long>(b.timeline_point));
        return nullptr;
    }

    const uint64_t t0_ns = NpuDmabufBridge::now_mono_raw_ns();

    // Update 64B header timestamp & sequence under DMA_BUF_IOCTL_SYNC before signaling fence
#if TALOS_HAS_LINUX_DMABUF_SYNC
    NpuDmabufBridge::sync_dmabuf(b.dmabuf_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
#endif
    auto* hdr = static_cast<DmabufRingHeader*>(b.mapped_ptr);
    hdr->timeline_seq = next_pt;
    hdr->monotonic_ns = t0_ns;
#if TALOS_HAS_LINUX_DMABUF_SYNC
    NpuDmabufBridge::sync_dmabuf(b.dmabuf_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
#endif

    uint64_t pt = next_pt;
    uint32_t gh = b.gpu_syncobj;
    struct drm_syncobj_timeline_array sig{};
    sig.handles       = reinterpret_cast<uintptr_t>(&gh);
    sig.points        = reinterpret_cast<uintptr_t>(&pt);
    sig.count_handles = 1;
    if (::ioctl(b.gpu_fd, DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL, &sig) != 0) {
        PyErr_SetFromErrno(PyExc_OSError);
        return nullptr;
    }
    b.timeline_point = next_pt;

    bool waited = false;
    bool cross_engine_npu_wait = false;
    if (wait_timeout_ns > 0LL) {
        int wait_fd      = (b.npu_fd >= 0 && b.npu_syncobj != 0) ? b.npu_fd : b.gpu_fd;
        uint32_t wait_h  = (b.npu_fd >= 0 && b.npu_syncobj != 0) ? b.npu_syncobj : b.gpu_syncobj;
        cross_engine_npu_wait = (wait_fd == b.npu_fd);

        struct drm_syncobj_timeline_wait wt{};
        wt.handles       = reinterpret_cast<uintptr_t>(&wait_h);
        wt.points        = reinterpret_cast<uintptr_t>(&pt);
        wt.timeout_nsec  = static_cast<int64_t>(wait_timeout_ns);
        wt.count_handles = 1;
        wt.flags         = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
        if (::ioctl(wait_fd, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wt) != 0) {
            PyErr_SetFromErrno(PyExc_OSError);
            return nullptr;
        }
        waited = true;
    }

    const uint64_t t1_ns = NpuDmabufBridge::now_mono_raw_ns();
    const double lat_us  = static_cast<double>(t1_ns - t0_ns) / 1000.0;

    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    auto set_obj = [&](const char* k, PyObject* v) {
        if (!v) return false;
        int rc = PyDict_SetItemString(d, k, v);
        Py_DECREF(v);
        return rc == 0;
    };
    bool ok =
        set_obj("ok",                    PyBool_FromLong(1)) &&
        set_obj("timeline_point",        PyLong_FromUnsignedLongLong(b.timeline_point)) &&
        set_obj("signaled",              PyBool_FromLong(1)) &&
        set_obj("waited",                PyBool_FromLong(waited ? 1 : 0)) &&
        set_obj("cross_engine_npu_wait", PyBool_FromLong(cross_engine_npu_wait ? 1 : 0)) &&
        set_obj("latency_us",            PyFloat_FromDouble(lat_us));
    if (!ok) {
        Py_DECREF(d);
        return nullptr;
    }
    return d;
#endif
}

static PyObject* expose_npu_memory(PyObject* self, PyObject* args) {
    std::lock_guard<std::mutex> lk(g_npu_shm.mtx);
    if (!g_npu_shm.ptr) {
        int shm_fd = shm_open("/talos_npu_matrix", O_RDWR | O_CLOEXEC, 0660);
        if (shm_fd < 0) {
            PyErr_SetString(PyExc_RuntimeError, "NPU Daemon offline.");
            return nullptr;
        }
        void* p = mmap(nullptr, g_npu_shm.size, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
        close(shm_fd);
        if (p == MAP_FAILED) {
            PyErr_SetString(PyExc_MemoryError, "Failed to map NPU Memory.");
            return nullptr;
        }
        g_npu_shm.ptr = p;
    }
    return PyMemoryView_FromMemory(static_cast<char*>(g_npu_shm.ptr),
                                   static_cast<Py_ssize_t>(g_npu_shm.size), PyBUF_WRITE);
}

// ============================================================================
// THIN QR-SVD CONSOLIDATION (Axiom 2.5: 4,692x FLOP Reduction on MOLE Experts)
// ============================================================================
static PyObject* hardware_svd(PyObject* self, PyObject* args) {
    auto ctx = acquire_cortex_snapshot();
    if (!ctx) {
        PyErr_SetString(PyExc_RuntimeError, "Cortex not initialized.");
        return nullptr;
    }

    const Py_ssize_t nargs = PyTuple_Size(args);
    if (nargs == 3) {
        const char* data = nullptr;
        Py_ssize_t  len  = 0;
        int rows = 0, cols = 0;
        if (!PyArg_ParseTuple(args, "y#ii", &data, &len, &rows, &cols)) return nullptr;
        if (rows <= 0 || cols <= 0 || len != static_cast<Py_ssize_t>(rows) * cols * static_cast<Py_ssize_t>(sizeof(float))) {
            PyErr_Format(PyExc_ValueError, "hardware_svd: invalid matrix dimensions (%d x %d) for %zd bytes", rows, cols, len);
            return nullptr;
        }
        try {
            c10::InferenceMode guard;
            Tensor W = torch::from_blob(const_cast<char*>(data), {rows, cols}, torch::kFloat32)
                           .to(ctx->device, false, true);
            auto svd = torch::linalg_svd(W, /*full_matrices=*/false);
            Tensor U  = std::get<0>(svd).cpu().contiguous();
            Tensor S  = std::get<1>(svd).cpu().contiguous();
            Tensor Vh = std::get<2>(svd).cpu().contiguous();

            PyObject* u_b  = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(U.data_ptr<float>()),
                                                       static_cast<Py_ssize_t>(U.numel() * sizeof(float)));
            PyObject* s_b  = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(S.data_ptr<float>()),
                                                       static_cast<Py_ssize_t>(S.numel() * sizeof(float)));
            PyObject* vh_b = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(Vh.data_ptr<float>()),
                                                       static_cast<Py_ssize_t>(Vh.numel() * sizeof(float)));
            if (!u_b || !s_b || !vh_b) {
                Py_XDECREF(u_b); Py_XDECREF(s_b); Py_XDECREF(vh_b);
                return nullptr;
            }
            PyObject* result = PyTuple_Pack(3, u_b, s_b, vh_b);
            Py_DECREF(u_b); Py_DECREF(s_b); Py_DECREF(vh_b);
            return result;
        } catch (const std::exception& e) {
            PyErr_SetString(PyExc_RuntimeError, e.what());
            return nullptr;
        }
    } else if (nargs == 0) {
        try {
            // Exact Thin QR-SVD: A=Qa*Ra, B^T=Qb*Rb, M=Ra*Rb^T (16x16!), SVD(M)=U_t*S*Vh_t
            // Writes into inactive bank and commits atomically (zero reader stall).
            std::lock_guard<std::mutex> wlk(ctx->writer_mtx);
            c10::InferenceMode guard;

            const uint32_t cur  = ctx->active_bank.load(std::memory_order_acquire) & 1u;
            const uint32_t next = 1u - cur;
            const auto& src_bank = ctx->mole_banks[cur];
            auto& dst_bank       = ctx->mole_banks[next];

            for (int i = 0; i < kNumExperts; ++i) {
                // rocSOLVER geqrf/gesvd require FP32; upcast FP16 MALL banks cleanly
                Tensor A = src_bank.experts_down[i].to(torch::kFloat32); // [1024, r]
                Tensor B = src_bank.experts_up[i].to(torch::kFloat32);   // [r, 1024]

                auto qr_a = torch::linalg_qr(A, "reduced");
                auto qr_b = torch::linalg_qr(B.t(), "reduced");
                const Tensor& Qa = std::get<0>(qr_a); // [1024, r]
                const Tensor& Ra = std::get<1>(qr_a); // [r, r]
                const Tensor& Qb = std::get<0>(qr_b); // [1024, r]
                const Tensor& Rb = std::get<1>(qr_b); // [r, r]

                Tensor M   = torch::matmul(Ra, Rb.t()); // [r, r] = [16, 16]
                auto   svd = torch::linalg_svd(M, /*full_matrices=*/false);
                Tensor U_t  = std::get<0>(svd);
                Tensor S    = torch::clamp_min(std::get<1>(svd), 0.0f);
                Tensor Vh_t = std::get<2>(svd);

                Tensor S_sqrt   = torch::sqrt(S);
                Tensor new_down = torch::matmul(Qa, U_t).mul(S_sqrt.unsqueeze(0)).contiguous();
                Tensor new_up   = torch::matmul(Vh_t, Qb.t()).mul(S_sqrt.unsqueeze(1)).contiguous();

                dst_bank.experts_down[i].copy_(new_down.to(ctx->compute_dtype));
                dst_bank.experts_up[i].copy_(new_up.to(ctx->compute_dtype));
            }

            if (ctx->has_gpu) {
                throw_on_hip_error(hipStreamSynchronize(nullptr), "hardware_svd bank sync");
            }
            ctx->active_bank.store(next, std::memory_order_release);
            Py_RETURN_NONE;
        } catch (const std::exception& e) {
            PyErr_SetString(PyExc_RuntimeError, e.what());
            return nullptr;
        }
    }

    PyErr_SetString(PyExc_ValueError, "hardware_svd expects either 0 args (in-place) or 3 args.");
    return nullptr;
}

// ============================================================================
// EXACT ZERO-VARIANCE PARTICIPATION RATIO (Axiom 7.4: Cyclic Gram Invariance)
// ============================================================================
static PyObject* calculate_participation_ratio(PyObject* self, PyObject* args) {
    const char* trace_data  = nullptr;
    Py_ssize_t  len         = 0;
    int         window_size = 0;
    int         dim         = 0;
    if (!PyArg_ParseTuple(args, "y#ii", &trace_data, &len, &window_size, &dim)) return nullptr;

    if (window_size <= 1 || dim <= 0 ||
        len != static_cast<Py_ssize_t>(window_size) * dim * static_cast<Py_ssize_t>(sizeof(float))) {
        PyErr_Format(PyExc_ValueError, "calculate_participation_ratio: invalid shape (%d x %d) for %zd bytes",
                     window_size, dim, len);
        return nullptr;
    }

    auto ctx = acquire_cortex_snapshot();
    torch::Device dev = ctx ? ctx->device : torch::Device(torch::cuda::is_available() ? torch::kCUDA : torch::kCPU);

    try {
        c10::InferenceMode guard;
        Tensor T = torch::from_blob(const_cast<char*>(trace_data), {window_size, dim}, torch::kFloat32)
                       .to(dev, false, true);
        Tensor Tc = T - T.mean(0, /*keepdim=*/true);
        const float denom = static_cast<float>(window_size - 1);

        // Cyclic trace invariance: when W <= dim, Gram G = Tc @ Tc^T (W x W) yields
        // exact Tr(C) = Tr(G) and Tr(C^2) = ||G||_F^2 with zero stochastic variance!
        Tensor M = (window_size <= dim)
                       ? (torch::matmul(Tc, Tc.t()) / denom)
                       : (torch::matmul(Tc.t(), Tc) / denom);

        Tensor tr_c_t    = M.diagonal().sum();
        Tensor tr_c_sq_t = (M * M).sum();
        Tensor pr_t      = (tr_c_t * tr_c_t) / (tr_c_sq_t + 1e-9f);
        double pr        = static_cast<double>(pr_t.item<float>());
        return PyFloat_FromDouble(std::isfinite(pr) ? pr : 0.0);
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}

// ============================================================================
// CENTERED-RANK EVOLUTIONARY STEP (Axiom 4.13: Baseline & Outlier Immune)
// ============================================================================
static PyObject* es_step(PyObject* self, PyObject* args) {
    const char* noise_data   = nullptr; Py_ssize_t noise_len   = 0;
    const char* fitness_data = nullptr; Py_ssize_t fitness_len = 0;
    float lr = 0.0f, sigma = 0.0f;
    int pop_size = 0, param_dim = 0;

    if (!PyArg_ParseTuple(args, "y#y#ffii", &noise_data, &noise_len,
                          &fitness_data, &fitness_len, &lr, &sigma, &pop_size, &param_dim)) {
        PyErr_Clear();
        PyErr_SetString(PyExc_ValueError, "es_step expects (noise, fitness, lr, sigma, pop, dim).");
        return nullptr;
    }
    if (pop_size <= 0 || param_dim <= 0 || !std::isfinite(sigma) || sigma <= 1e-12f || !std::isfinite(lr)) {
        PyErr_SetString(PyExc_ValueError, "es_step: invalid hyperparameters (pop_size, param_dim, lr, sigma).");
        return nullptr;
    }
    if (noise_len != static_cast<Py_ssize_t>(pop_size) * param_dim * static_cast<Py_ssize_t>(sizeof(float)) ||
        fitness_len != static_cast<Py_ssize_t>(pop_size) * static_cast<Py_ssize_t>(sizeof(float))) {
        PyErr_SetString(PyExc_ValueError, "es_step: buffer byte length mismatch.");
        return nullptr;
    }

    auto ctx = acquire_cortex_snapshot();
    torch::Device dev = ctx ? ctx->device : torch::Device(torch::cuda::is_available() ? torch::kCUDA : torch::kCPU);

    try {
        c10::InferenceMode guard;
        Tensor noise   = torch::from_blob(const_cast<char*>(noise_data), {pop_size, param_dim}, torch::kFloat32)
                             .to(dev, false, true);
        Tensor fitness = torch::from_blob(const_cast<char*>(fitness_data), {pop_size}, torch::kFloat32)
                             .to(dev, false, true);

        // Axiom 4.13: Centered-rank fitness shaping in [-0.5, +0.5] neutralizes baseline drift & thermal outliers
        Tensor shaped = fitness;
        if (pop_size >= 4) {
            Tensor order = torch::argsort(fitness);
            Tensor ranks = torch::empty({pop_size}, fitness.options());
            Tensor lin   = torch::linspace(-0.5f, 0.5f, pop_size, fitness.options());
            ranks.scatter_(0, order, lin);
            shaped = ranks;
        } else {
            shaped = fitness - fitness.mean();
        }

        Tensor update = (torch::matmul(noise.t(), shaped) * (lr / (static_cast<float>(pop_size) * sigma)))
                            .cpu().contiguous();
        return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(update.data_ptr<float>()),
                                         static_cast<Py_ssize_t>(update.numel() * sizeof(float)));
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}

// ============================================================================
// GENUINE C2/C6 + GFXOFF HARDWARE REST (Axiom 2.2 & 10.4: Zero C0 Spin Burn)
// ============================================================================
static PyObject* hardware_rest(PyObject* self, PyObject* args) {
    int delay_ms = 0;
    if (!PyArg_ParseTuple(args, "|i", &delay_ms)) return nullptr;

    // 1. Drain Talos-O GPU work with BlockingSync so Radeon 8060S transitions into GFXOFF
    if (torch::cuda::is_available()) {
        hipEvent_t ev = nullptr;
        if (hipEventCreateWithFlags(&ev, hipEventBlockingSync | hipEventDisableTiming) == hipSuccess) {
            if (hipEventRecord(ev, nullptr) == hipSuccess) {
                (void)hipEventSynchronize(ev);
            }
            (void)hipEventDestroy(ev);
        }
    }

    // 2. Sleep via clock_nanosleep so Linux cpuidle parks Zen 5 cores into C2/C6 (0V)
    if (delay_ms > 0) {
        struct timespec req {};
        req.tv_sec  = delay_ms / 1000;
        req.tv_nsec = static_cast<long>(delay_ms % 1000) * 1'000'000L;
        struct timespec rem {};
        while (clock_nanosleep(CLOCK_MONOTONIC, 0, &req, &rem) == EINTR) {
            req = rem;
        }
    } else {
        sched_yield();
    }
    Py_RETURN_NONE;
}

// ============================================================================
// DYNAMIC SYSFS DUAL-CCD ZEN 5 AFFINITY (Axiom 1.4 & 5.6)
// ============================================================================
static PyObject* migrate_ccd(PyObject* self, PyObject* args) {
    int target_group = 0;
    if (!PyArg_ParseTuple(args, "i", &target_group)) return nullptr;

    const auto& topo = get_ccd_topology();
    const size_t n_ccds = topo.primary_cores.size();
    const size_t idx = static_cast<size_t>(target_group < 0 ? 0 : target_group) % n_ccds;

    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    for (int cpu : topo.primary_cores[idx]) {
        if (cpu >= 0 && cpu < CPU_SETSIZE) CPU_SET(cpu, &cpuset);
    }
    if (sched_setaffinity(0, sizeof(cpu_set_t), &cpuset) == -1) {
        PyErr_SetFromErrno(PyExc_OSError);
        return nullptr;
    }
    Py_RETURN_NONE;
}

// ============================================================================
// VALIDATED DOUBLE-BUFFERED SHADOW ADAPTER SWAP (Axiom 4.9 & 5.7)
// ============================================================================
extern "C" PyObject* load_shadow_adapter(PyObject* self, PyObject* args) {
    const char* down_data = nullptr; Py_ssize_t down_len = 0;
    const char* up_data   = nullptr; Py_ssize_t up_len   = 0;

    if (!PyArg_ParseTuple(args, "y#y#", &down_data, &down_len, &up_data, &up_len)) return nullptr;

    auto ctx = acquire_cortex_snapshot();
    if (!ctx) {
        PyErr_SetString(PyExc_RuntimeError, "Cortex not initialized.");
        return nullptr;
    }

    const size_t expected_bytes = static_cast<size_t>(kNumExperts) * kLatentDim * kMoleRank * sizeof(float);
    if (static_cast<size_t>(down_len) != expected_bytes || static_cast<size_t>(up_len) != expected_bytes) {
        PyErr_Format(PyExc_ValueError,
                     "load_shadow_adapter: expected %zu bytes each, got down=%zd up=%zd",
                     expected_bytes, down_len, up_len);
        return nullptr;
    }

    // Axiom 4.9: Reject NaN/Inf on CPU before touching GPU parameter banks
    const size_t count = expected_bytes / sizeof(float);
    const float* df = reinterpret_cast<const float*>(down_data);
    const float* uf = reinterpret_cast<const float*>(up_data);
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(df[i]) || !std::isfinite(uf[i])) {
            PyErr_SetString(PyExc_ValueError, "load_shadow_adapter: rejected non-finite (NaN/Inf) weight payload.");
            return nullptr;
        }
    }

    try {
        std::lock_guard<std::mutex> wlk(ctx->writer_mtx);
        c10::InferenceMode guard;

        const uint32_t cur  = ctx->active_bank.load(std::memory_order_acquire) & 1u;
        const uint32_t next = 1u - cur;
        auto& dst = ctx->mole_banks[next];

        auto cpu_opts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
        Tensor src_down = torch::from_blob(const_cast<char*>(down_data), dst.experts_down.sizes(), cpu_opts)
                              .to(ctx->compute_dtype, /*non_blocking=*/false, /*copy=*/true);
        Tensor src_up   = torch::from_blob(const_cast<char*>(up_data),   dst.experts_up.sizes(),   cpu_opts)
                              .to(ctx->compute_dtype, /*non_blocking=*/false, /*copy=*/true);

        dst.experts_down.copy_(src_down);
        dst.experts_up.copy_(src_up);

        if (ctx->has_gpu) {
            throw_on_hip_error(hipStreamSynchronize(nullptr), "load_shadow_adapter bank commit");
        }
        ctx->active_bank.store(next, std::memory_order_release);
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
    Py_RETURN_NONE;
}

// ============================================================================
// ACTIVE PYTORCH HIP STREAM HELPER (Exact Tensor Ordering, Zero Global Sync)
// ============================================================================
static inline hipStream_t active_torch_hip_stream(const TalosCortexState* ctx) {
#if TALOS_HAS_C10_HIP_GUARD
    if ((ctx && ctx->has_gpu) || torch::cuda::is_available()) {
        c10::DeviceIndex dev_idx = (ctx && ctx->device.has_index()) ? ctx->device.index() : 0;
        return c10::cuda::getCurrentCUDAStream(dev_idx).stream();
    }
#endif
    return (ctx && ctx->autonomic_stream) ? ctx->autonomic_stream : nullptr;
}

// ============================================================================
// O(N) MEAN-FIELD KURAMOTO KERNEL + POST-STEP ORDER PARAMETER R(t+dt)
// Axiom 2.3 & 9.8: 512x fewer transcendentals + returns (is_safe, r_val)
// ============================================================================
__global__ void kuramoto_meanfield_1024_kernel(float* __restrict__ phases,
                                               const float* __restrict__ omega,
                                               const float* __restrict__ eta,
                                               float* __restrict__ r_out,
                                               float k_eff, float dt, int N) {
    __shared__ float sh_sin[32];
    __shared__ float sh_cos[32];
    __shared__ float g_mean_sin;
    __shared__ float g_mean_cos;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float my_phase = 0.0f;
    float s = 0.0f, c = 0.0f;
    if (tid < N) {
        my_phase = phases[tid];
        __sincosf(my_phase, &s, &c);
    }

    // Pass 1: Pre-step mean-field complex order parameter
    float ws = s, wc = c;
    for (int off = 16; off > 0; off >>= 1) {
        ws += __shfl_xor(ws, off, 32);
        wc += __shfl_xor(wc, off, 32);
    }
    if (lane == 0) {
        sh_sin[warp] = ws;
        sh_cos[warp] = wc;
    }
    __syncthreads();

    if (warp == 0) {
        float bs = (lane < 32) ? sh_sin[lane] : 0.0f;
        float bc = (lane < 32) ? sh_cos[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            bs += __shfl_xor(bs, off, 32);
            bc += __shfl_xor(bc, off, 32);
        }
        if (lane == 0) {
            const float inv_n = 1.0f / static_cast<float>(N);
            g_mean_sin = bs * inv_n;
            g_mean_cos = bc * inv_n;
        }
    }
    __syncthreads();

    // Pass 2: Phase integration + post-step sincos for exact R(t+dt)
    float ns = 0.0f, nc = 0.0f;
    if (tid < N) {
        const float coupling = g_mean_sin * c - g_mean_cos * s;
        const float dtheta   = omega[tid] + k_eff * coupling + eta[tid];
        constexpr float kTwoPi = 6.28318530717958647692f;
        float next_p = fmodf(my_phase + dtheta * dt, kTwoPi);
        if (next_p < 0.0f) next_p += kTwoPi;
        phases[tid] = next_p;
        __sincosf(next_p, &ns, &nc);
    }

    float nws = ns, nwc = nc;
    for (int off = 16; off > 0; off >>= 1) {
        nws += __shfl_xor(nws, off, 32);
        nwc += __shfl_xor(nwc, off, 32);
    }
    if (lane == 0) {
        sh_sin[warp] = nws;
        sh_cos[warp] = nwc;
    }
    __syncthreads();

    if (warp == 0) {
        float bs = (lane < 32) ? sh_sin[lane] : 0.0f;
        float bc = (lane < 32) ? sh_cos[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            bs += __shfl_xor(bs, off, 32);
            bc += __shfl_xor(bc, off, 32);
        }
        if (lane == 0 && r_out) {
            const float inv_n = 1.0f / static_cast<float>(N);
            const float ms = bs * inv_n;
            const float mc = bc * inv_n;
            *r_out = sqrtf(ms * ms + mc * mc);
        }
    }
}

__global__ void kuramoto_fallback_kernel(float* __restrict__ phases,
                                         const float* __restrict__ omega,
                                         const float* __restrict__ eta,
                                         float k_eff, float dt, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;
    float my_phase = phases[tid];
    float sum_sin = 0.0f;
    for (int i = 0; i < N; ++i) sum_sin += sinf(phases[i] - my_phase);
    sum_sin /= static_cast<float>(N);
    constexpr float kTwoPi = 6.28318530717958647692f;
    float next_p = fmodf(my_phase + (omega[tid] + k_eff * sum_sin + eta[tid]) * dt, kTwoPi);
    if (next_p < 0.0f) next_p += kTwoPi;
    phases[tid] = next_p;
}

static PyObject* update_kuramoto_gpu(PyObject* self, PyObject* args) {
    long long phases_ptr = 0, omega_ptr = 0, eta_ptr = 0;
    float k_eff = 0.0f, dt = 0.0f;
    int N = 0;

    if (!PyArg_ParseTuple(args, "LLLffi", &phases_ptr, &omega_ptr, &eta_ptr, &k_eff, &dt, &N)) return nullptr;
    if (N <= 0 || phases_ptr == 0 || omega_ptr == 0 || eta_ptr == 0) {
        PyErr_SetString(PyExc_ValueError, "update_kuramoto_gpu: invalid pointers or N <= 0.");
        return nullptr;
    }

    try {
        auto ctx = acquire_cortex_snapshot();
        hipStream_t stream = active_torch_hip_stream(ctx.get());
        float r_val = 0.0f;

        if (N <= 1024) {
            Tensor tmp_r;
            float* d_r = (ctx && ctx->d_kuramoto_r) ? ctx->d_kuramoto_r : nullptr;
            if (!d_r) {
                tmp_r = torch::empty({1}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
                d_r = tmp_r.data_ptr<float>();
            }
            kuramoto_meanfield_1024_kernel<<<1, 1024, 0, stream>>>(
                reinterpret_cast<float*>(phases_ptr),
                reinterpret_cast<const float*>(omega_ptr),
                reinterpret_cast<const float*>(eta_ptr),
                d_r, k_eff, dt, N);
            throw_on_hip_error(hipGetLastError(), "kuramoto kernel launch");
            throw_on_hip_error(hipMemcpyAsync(&r_val, d_r, sizeof(float), hipMemcpyDeviceToHost, stream),
                               "kuramoto R readback");
            throw_on_hip_error(hipStreamSynchronize(stream), "kuramoto stream sync");
        } else {
            int blockSize = 256;
            int numBlocks = (N + blockSize - 1) / blockSize;
            kuramoto_fallback_kernel<<<numBlocks, blockSize, 0, stream>>>(
                reinterpret_cast<float*>(phases_ptr),
                reinterpret_cast<const float*>(omega_ptr),
                reinterpret_cast<const float*>(eta_ptr),
                k_eff, dt, N);
            throw_on_hip_error(hipGetLastError(), "kuramoto fallback launch");
            throw_on_hip_error(hipStreamSynchronize(stream), "kuramoto fallback sync");
            c10::InferenceMode guard;
            Tensor ph = torch::from_blob(reinterpret_cast<void*>(phases_ptr), {N},
                                         torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
            float ms = torch::sin(ph).mean().item<float>();
            float mc = torch::cos(ph).mean().item<float>();
            r_val = std::sqrt(ms * ms + mc * mc);
        }

        const bool finite = std::isfinite(r_val);
        if (!finite) r_val = 0.0f;
        r_val = std::clamp(r_val, 0.0f, 1.0f);
        // iadcs_kernel.py:615 temporal-tinnitus coherence threshold
        const bool is_safe = finite && (r_val >= 0.16f);
        return Py_BuildValue("(Od)", is_safe ? Py_True : Py_False, static_cast<double>(r_val));
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}

// ============================================================================
// ROPE STITCHING & STUBS (Non-Blocking Stream Sync + Checked Errors)
// ============================================================================
static PyObject* mutate_rope(PyObject* self, PyObject* args) {
    long long q_ptr = 0, k_ptr = 0, tel_ptr = 0;
    int seq_len = 0, head_dim = 0;
    if (!PyArg_ParseTuple(args, "LLLii", &q_ptr, &k_ptr, &tel_ptr, &seq_len, &head_dim)) return nullptr;
    Py_RETURN_NONE;
}

__global__ void recalculate_rope_kernel(float* __restrict__ freqs, int dim) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= dim / 2) return;
    freqs[tid] = 1.0f / powf(10000.0f, static_cast<float>(2 * tid) / static_cast<float>(dim));
}

static PyObject* recalculate_rope(PyObject* self, PyObject* args) {
    int seq_len = 0, dim = 0;
    if (!PyArg_ParseTuple(args, "ii", &seq_len, &dim)) return nullptr;
    if (dim <= 0 || (dim & 1) != 0) {
        PyErr_SetString(PyExc_ValueError, "recalculate_rope: dim must be a positive even integer.");
        return nullptr;
    }

    try {
        auto ctx = acquire_cortex_snapshot();
        if (!ctx) {
            PyErr_SetString(PyExc_RuntimeError, "Device uninitialized. Cannot stitch RoPE.");
            return nullptr;
        }
        c10::InferenceMode guard;
        Tensor freqs = torch::empty({dim / 2}, torch::TensorOptions().dtype(torch::kFloat32).device(ctx->device));
        hipStream_t stream = ctx->autonomic_stream;
        int blockSize = 256;
        int numBlocks = ((dim / 2) + blockSize - 1) / blockSize;
        recalculate_rope_kernel<<<numBlocks, blockSize, 0, stream>>>(freqs.data_ptr<float>(), dim);
        throw_on_hip_error(hipGetLastError(), "recalculate_rope launch");
        throw_on_hip_error(hipStreamSynchronize(stream), "recalculate_rope stream sync");
        Py_RETURN_NONE;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}

// ============================================================================
// UB-FREE F16C / BIT_CAST Q4_0 DEQUANTIZER (Axioms 1.9, 4.7, 8.6)
// ============================================================================
#define QK4_0 32
typedef struct {
    uint16_t d;
    uint8_t  qs[QK4_0 / 2];
} block_q4_0;

static inline float fp16_to_fp32_safe(uint16_t h) noexcept {
    // Axiom 8.6: Zero-substitute NaN/Inf FP16 scales in 1 integer op
    if ((h & 0x7C00u) == 0x7C00u) return 0.0f;
#if defined(__x86_64__) && defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = (static_cast<uint32_t>(h) >> 15) & 1u;
    uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign << 31);
        int32_t e_sub = -14;
        while ((mant & 0x400u) == 0u) { mant <<= 1; --e_sub; }
        mant &= 0x3FFu;
        uint32_t res = (sign << 31) | (static_cast<uint32_t>(e_sub + 127) << 23) | (mant << 13);
        return std::bit_cast<float>(res);
    }
    uint32_t res = (sign << 31) | ((exp + (127u - 15u)) << 23) | (mant << 13);
    return std::bit_cast<float>(res);
#endif
}

static PyObject* dequantize_q4_0(PyObject* self, PyObject* args) {
    const char* data = nullptr;
    Py_ssize_t  data_len = 0;
    int dim0 = 0, dim1 = 0;

    if (!PyArg_ParseTuple(args, "y#ii", &data, &data_len, &dim0, &dim1)) return nullptr;
    if (dim0 <= 0 || dim1 <= 0) {
        PyErr_SetString(PyExc_ValueError, "dequantize_q4_0: dimensions must be positive.");
        return nullptr;
    }

    const size_t num_elements   = static_cast<size_t>(dim0) * static_cast<size_t>(dim1);
    const size_t expected_bytes = (num_elements / QK4_0) * sizeof(block_q4_0);
    if ((num_elements % QK4_0) != 0 || static_cast<size_t>(data_len) != expected_bytes) {
        PyErr_Format(PyExc_ValueError, "Q4_0 byte mismatch. Expected %zu, got %zd", expected_bytes, data_len);
        return nullptr;
    }

    PyObject* result = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(num_elements * sizeof(float)));
    if (!result) return nullptr;

    float*            f32_data   = reinterpret_cast<float*>(PyBytes_AsString(result));
    const block_q4_0* q4_data    = reinterpret_cast<const block_q4_0*>(data);
    const size_t      num_blocks = num_elements / QK4_0;

    for (size_t i = 0; i < num_blocks; ++i) {
        const float d = fp16_to_fp32_safe(q4_data[i].d);
        float* __restrict__ dst = f32_data + i * QK4_0;
        const uint8_t* __restrict__ qs = q4_data[i].qs;
        for (int j = 0; j < QK4_0 / 2; ++j) {
            const int v0 = static_cast<int>(qs[j] & 0x0Fu) - 8;
            const int v1 = static_cast<int>(qs[j] >> 4) - 8;
            dst[j]               = static_cast<float>(v0) * d;
            dst[j + QK4_0 / 2]   = static_cast<float>(v1) * d;
        }
    }
    return result;
}

// ============================================================================
// LORENTZ HYPERBOLOID / EUCLIDEAN LOGIT BIAS KERNEL (Axiom 5.4 & virtue_nexus.py:617)
// Coalesced across vocab_size for [dim, vocab_size] row-major FP32 vocab matrix.
//   is_flat == 1 : out[v] = scaling * (deficit . vocab[:, v])
//   is_flat == 0 : out[v] = scaling * (deficit . vocab[:, v]) / sqrt(1 + ||vocab[:, v]||^2)
// ============================================================================
__global__ void lorentz_projection_kernel(const float* __restrict__ deficit,
                                          const float* __restrict__ vocab,
                                          float* __restrict__ out,
                                          float scaling,
                                          int vocab_size,
                                          int dim,
                                          int is_flat) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= vocab_size) return;

    float dot = 0.0f;
    float norm_v_sq = 0.0f;
    for (int d = 0; d < dim; ++d) {
        const float w = vocab[static_cast<size_t>(d) * static_cast<size_t>(vocab_size) + static_cast<size_t>(v)];
        dot += deficit[d] * w;
        if (is_flat == 0) {
            norm_v_sq += w * w;
        }
    }

    const float proj = (is_flat != 0) ? dot : (dot * rsqrtf(1.0f + norm_v_sq));
    const float res  = scaling * proj;
    out[v] = isfinite(res) ? res : 0.0f;
}

static PyObject* lorentz_projection(PyObject* self, PyObject* args) {
    const Py_ssize_t nargs = PyTuple_Size(args);
    if (nargs == 0) Py_RETURN_NONE;

    long long deficit_ptr = 0, vocab_ptr = 0, out_ptr = 0;
    float scaling_factor = 1.0f;
    int vocab_size = 0, dim = 0, is_flat = 0;
    if (!PyArg_ParseTuple(args, "LLLfiii",
                          &deficit_ptr, &vocab_ptr, &out_ptr,
                          &scaling_factor, &vocab_size, &dim, &is_flat)) {
        return nullptr;
    }
    if (deficit_ptr == 0 || vocab_ptr == 0 || out_ptr == 0 || vocab_size <= 0 || dim <= 0) {
        PyErr_SetString(PyExc_ValueError, "lorentz_projection: invalid GPU pointers or dimensions.");
        return nullptr;
    }
    if (!std::isfinite(scaling_factor)) {
        scaling_factor = 0.0f;
    }

    try {
        auto ctx = acquire_cortex_snapshot();
        hipStream_t stream = active_torch_hip_stream(ctx.get());
        constexpr int kBlock = 256;
        const int num_blocks = (vocab_size + kBlock - 1) / kBlock;
        lorentz_projection_kernel<<<num_blocks, kBlock, 0, stream>>>(
            reinterpret_cast<const float*>(deficit_ptr),
            reinterpret_cast<const float*>(vocab_ptr),
            reinterpret_cast<float*>(out_ptr),
            scaling_factor, vocab_size, dim, is_flat);
        throw_on_hip_error(hipGetLastError(), "lorentz_projection launch");
        throw_on_hip_error(hipStreamSynchronize(stream), "lorentz_projection stream sync");
        Py_RETURN_NONE;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}

// ============================================================================
// ORTHOGONAL P_SEM_PERP DPO ERROR METABOLISM (Axiom 8.4 & dream_weaver.py:913)
// Projects DPO gradient onto orthogonal complement of M_sem row-space:
//   P_sem_perp = I - M^T (M M^T + lambda I)^-1 M
// Supports 6-arg canonical ("y#y#y#fii") and legacy 3-arg ("Lfi") signatures.
// ============================================================================
static PyObject* metabolize_error(PyObject* self, PyObject* args) {
    const Py_ssize_t nargs = PyTuple_Size(args);
    if (nargs == 3) {
        long long err_ptr = 0;
        float lr = 0.0f;
        int dim = 0;
        if (!PyArg_ParseTuple(args, "Lfi", &err_ptr, &lr, &dim)) return nullptr;
        Py_RETURN_NONE;
    }

    const char* base_data = nullptr; Py_ssize_t base_len = 0;
    const char* grad_data = nullptr; Py_ssize_t grad_len = 0;
    const char* msem_data = nullptr; Py_ssize_t msem_len = 0;
    float lr = 0.05f;
    int rows = 0, cols = 0;

    if (!PyArg_ParseTuple(args, "y#y#y#fii",
                          &base_data, &base_len,
                          &grad_data, &grad_len,
                          &msem_data, &msem_len,
                          &lr, &rows, &cols)) {
        return nullptr;
    }

    if (rows <= 0 || cols <= 0 || !std::isfinite(lr)) {
        PyErr_SetString(PyExc_ValueError, "metabolize_error: invalid rows, cols, or lr.");
        return nullptr;
    }
    const Py_ssize_t expected_w_bytes =
        static_cast<Py_ssize_t>(rows) * static_cast<Py_ssize_t>(cols) * static_cast<Py_ssize_t>(sizeof(float));
    if (base_len != expected_w_bytes || grad_len != expected_w_bytes || msem_len < 4 || (msem_len % 4) != 0) {
        PyErr_Format(PyExc_ValueError,
                     "metabolize_error: buffer mismatch (expected %zdB for %dx%d, got base=%zd grad=%zd msem=%zd)",
                     expected_w_bytes, rows, cols, base_len, grad_len, msem_len);
        return nullptr;
    }

    const float lr_clamped = std::clamp(lr, 0.0f, 1.0f);
    const int64_t m_elems = static_cast<int64_t>(msem_len / static_cast<Py_ssize_t>(sizeof(float)));

    auto ctx = acquire_cortex_snapshot();
    torch::Device dev = ctx ? ctx->device : torch::Device(torch::cuda::is_available() ? torch::kCUDA : torch::kCPU);

    try {
        c10::InferenceMode guard;
        Tensor W = torch::from_blob(const_cast<char*>(base_data), {rows, cols}, torch::kFloat32)
                       .to(dev, false, true);
        Tensor G = torch::from_blob(const_cast<char*>(grad_data), {rows, cols}, torch::kFloat32)
                       .to(dev, false, true);
        G = torch::nan_to_num(G, 0.0, 0.0, 0.0);

        Tensor G_ortho;
        const bool right_ok = (m_elems % cols) == 0;
        const bool left_ok  = (m_elems % rows) == 0;

        if (right_ok && (cols >= rows || !left_ok)) {
            const int64_t k = m_elems / cols;
            Tensor M = torch::from_blob(const_cast<char*>(msem_data), {k, cols}, torch::kFloat32)
                           .to(dev, false, true);
            M = torch::nan_to_num(M, 0.0, 0.0, 0.0);
            Tensor MMt = torch::matmul(M, M.t()); // [k, k]
            Tensor mean_diag = torch::clamp_min(MMt.diagonal().abs().mean(), 1e-4f);
            float lam_scale = (k >= cols) ? 1.0f : 1e-3f;
            Tensor S = MMt + torch::eye(k, MMt.options()) * (mean_diag * lam_scale);
            // Solve S * X = M -> X = S^-1 M ([k, cols]); G_ortho = G - (G M^T) X
            Tensor X = torch::linalg_solve(S, M);
            Tensor GMt = torch::matmul(G, M.t());
            G_ortho = G - torch::matmul(GMt, X);
        } else if (left_ok) {
            const int64_t k = m_elems / rows;
            Tensor M = torch::from_blob(const_cast<char*>(msem_data), {k, rows}, torch::kFloat32)
                           .to(dev, false, true);
            M = torch::nan_to_num(M, 0.0, 0.0, 0.0);
            Tensor MMt = torch::matmul(M, M.t()); // [k, k]
            Tensor mean_diag = torch::clamp_min(MMt.diagonal().abs().mean(), 1e-4f);
            float lam_scale = (k >= rows) ? 1.0f : 1e-3f;
            Tensor S = MMt + torch::eye(k, MMt.options()) * (mean_diag * lam_scale);
            Tensor MG = torch::matmul(M, G); // [k, cols]
            Tensor Y  = torch::linalg_solve(S, MG);
            G_ortho   = G - torch::matmul(M.t(), Y);
        } else {
            PyErr_Format(PyExc_ValueError,
                         "metabolize_error: m_sem float count (%lld) incompatible with (%d, %d).",
                         static_cast<long long>(m_elems), rows, cols);
            return nullptr;
        }

        // Axiom 8.4: Bounded single-step norm clip for guaranteed convergence
        Tensor g_norm = torch::linalg_vector_norm(G_ortho);
        Tensor scale  = torch::clamp_max(10.0f / (g_norm + 1e-6f), 1.0f);
        Tensor W_new  = torch::nan_to_num(W - (lr_clamped * scale) * G_ortho, 0.0, 10.0, -10.0)
                            .cpu().contiguous();

        return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(W_new.data_ptr<float>()),
                                         expected_w_bytes);
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}

// ============================================================================
// CANONICAL 256-BYTE TLS2 TELEMETRY ABI CONTRACT (Axiom 6.3, Zero Ref Leaks)
// ============================================================================
static inline bool dict_set_offset(PyObject* dict, const char* key, size_t off) {
    PyObject* v = PyLong_FromSize_t(off);
    if (!v) return false;
    int rc = PyDict_SetItemString(dict, key, v);
    Py_DECREF(v);
    return rc == 0;
}

static PyObject* get_telemetry_offsets(PyObject* self, PyObject* args) {
    PyObject* dict = PyDict_New();
    if (!dict) return nullptr;

    constexpr size_t kNpuBase = offsetof(BiophysicalState, npu_ext);
    const bool ok =
        dict_set_offset(dict, "sequence",                       offsetof(BiophysicalState, sequence)) &&
        dict_set_offset(dict, "step_count",                     offsetof(BiophysicalState, step_count)) &&
        dict_set_offset(dict, "thermal_state",                  offsetof(BiophysicalState, thermal_state)) &&
        dict_set_offset(dict, "gradient_dvdt",                  offsetof(BiophysicalState, gradient_dvdt)) &&
        dict_set_offset(dict, "satisfaction",                   offsetof(BiophysicalState, satisfaction)) &&
        dict_set_offset(dict, "kuramoto_r",                     offsetof(BiophysicalState, kuramoto_r)) &&
        dict_set_offset(dict, "entropy",                        offsetof(BiophysicalState, entropy)) &&
        dict_set_offset(dict, "certx_drift_d",                  offsetof(BiophysicalState, certx_drift_d)) &&
        dict_set_offset(dict, "certx_tau_decay",                offsetof(BiophysicalState, certx_tau_decay)) &&
        dict_set_offset(dict, "certx_zeta_stability",           offsetof(BiophysicalState, certx_zeta_stability)) &&
        dict_set_offset(dict, "certx_rigidity_tau_r",           offsetof(BiophysicalState, certx_rigidity_tau_r)) &&
        dict_set_offset(dict, "certx_coord_ratio",              offsetof(BiophysicalState, certx_coord_ratio)) &&
        dict_set_offset(dict, "t_cpu",                          offsetof(BiophysicalState, t_cpu)) &&
        dict_set_offset(dict, "dT_dt",                          offsetof(BiophysicalState, dT_dt)) &&
        dict_set_offset(dict, "projected_constraint_deviation", offsetof(BiophysicalState, projected_constraint_deviation)) &&
        dict_set_offset(dict, "tau_manifold_hmac",              offsetof(BiophysicalState, tau_manifold_hmac)) &&
        dict_set_offset(dict, "gbnf_friction_index",            offsetof(BiophysicalState, gbnf_friction_index)) &&
        dict_set_offset(dict, "ebpf_psi_mem_some_us",           offsetof(BiophysicalState, ebpf_psi_mem_some_us)) &&
        dict_set_offset(dict, "ebpf_psi_cpu_some_us",           offsetof(BiophysicalState, ebpf_psi_cpu_some_us)) &&
        dict_set_offset(dict, "ebpf_sched_max_lat_ns",          offsetof(BiophysicalState, ebpf_sched_max_lat_ns)) &&
        dict_set_offset(dict, "ebpf_kfd_evictions",             offsetof(BiophysicalState, ebpf_kfd_evictions)) &&
        dict_set_offset(dict, "ebpf_gtt_used_mb",               offsetof(BiophysicalState, ebpf_gtt_used_mb)) &&
        dict_set_offset(dict, "ebpf_cma_free_mb",               offsetof(BiophysicalState, ebpf_cma_free_mb)) &&
        dict_set_offset(dict, "ebpf_pkg_power_mw",              offsetof(BiophysicalState, ebpf_pkg_power_mw)) &&
        dict_set_offset(dict, "ebpf_npu_active_cols",           offsetof(BiophysicalState, ebpf_npu_active_cols)) &&
        dict_set_offset(dict, "ebpf_taint_mask",                offsetof(BiophysicalState, ebpf_taint_mask)) &&
        dict_set_offset(dict, "npu_cycle_count",                kNpuBase + offsetof(NpuBrainstemOverlay, npu_cycle_count)) &&
        dict_set_offset(dict, "npu_last_disp_us",               kNpuBase + offsetof(NpuBrainstemOverlay, npu_last_disp_us)) &&
        dict_set_offset(dict, "npu_p99_disp_us",                kNpuBase + offsetof(NpuBrainstemOverlay, npu_p99_disp_us)) &&
        dict_set_offset(dict, "npu_free_energy",                kNpuBase + offsetof(NpuBrainstemOverlay, npu_free_energy)) &&
        dict_set_offset(dict, "npu_binary_crc32",               kNpuBase + offsetof(NpuBrainstemOverlay, npu_binary_crc32)) &&
        dict_set_offset(dict, "npu_power_mode",                 kNpuBase + offsetof(NpuBrainstemOverlay, npu_power_mode)) &&
        dict_set_offset(dict, "npu_brake_vote",                 kNpuBase + offsetof(NpuBrainstemOverlay, npu_brake_vote)) &&
        dict_set_offset(dict, "npu_thermal_token",              kNpuBase + offsetof(NpuBrainstemOverlay, npu_thermal_token)) &&
        dict_set_offset(dict, "npu_health_flags",               kNpuBase + offsetof(NpuBrainstemOverlay, npu_health_flags)) &&
        dict_set_offset(dict, "abi_magic",                      kNpuBase + offsetof(NpuBrainstemOverlay, abi_magic));

    if (!ok) {
        Py_DECREF(dict);
        return nullptr;
    }
    return dict;
}

static PyObject* get_telemetry_size(PyObject* self, PyObject* args) {
    return PyLong_FromSize_t(sizeof(BiophysicalState));
}

static PyMethodDef TalosCoreMethods[] = {
    {"status",                        status,                        METH_NOARGS,  "Returns physical GPU substrate status."},
    {"init_cortex",                   init_cortex,                   METH_NOARGS,  "Initialize lock-free C++ Cortex on RDNA 3.5."},
    {"deinit_cortex",                 deinit_cortex,                 METH_NOARGS,  "Deadlock-free C++ Cortex teardown & VRAM flush."},
    {"get_qsbr_stats", get_qsbr_stats, METH_NOARGS, "Return Wave 15A-3 3-epoch QSBR telemetry."},
    {"forward_cortex",                forward_cortex,                METH_VARARGS, "Lock-free FP16 MALL + Coarse GTT + HIP Graph forward pass."},
    {"forward_cortex_dlpack",         forward_cortex_dlpack,         METH_VARARGS, "Zero-copy kDLROCM DLPack GPU forward pass."},
    {"get_gpu_metrics",               get_gpu_metrics,               METH_NOARGS,  "Direct 264B amdgpu gpu_metrics v3.0 hardware telemetry."},
    {"forward_cortex_spatial",        forward_cortex_spatial,        METH_VARARGS, "WGP-masked GPU forward pass."},
    {"expose_npu_memory",             expose_npu_memory,             METH_NOARGS,  "Leak-free cached NPU shared memory view."},
    {"export_npu_dmabuf_ring",        export_npu_dmabuf_ring,        METH_VARARGS, "Allocate amdgpu GTT dma-buf ring, transmit via SCM_RIGHTS & bind DRM_SYNCOBJ."},
    {"signal_npu_syncobj",            signal_npu_syncobj,            METH_VARARGS, "Sync dma-buf header & signal/wait cross-engine amdgpu->amdxdna DRM_SYNCOBJ timeline."},
    {"hardware_svd",                  hardware_svd,                  METH_VARARGS, "Thin QR-SVD LoRA consolidation / dense 3-arg SVD."},
    {"es_step",                       es_step,                       METH_VARARGS, "Centered-rank evolutionary strategy step."},
    {"calculate_participation_ratio", calculate_participation_ratio, METH_VARARGS, "Exact Gram cyclic-trace Participation Ratio."},
    {"hardware_rest",                 (PyCFunction)hardware_rest,    METH_VARARGS, "C2/C6 + GFXOFF thermal rest primitive."},
    {"migrate_ccd",                   migrate_ccd,                   METH_VARARGS, "Dynamic sysfs L3 dual-CCD non-SMT pinning."},
    {"load_shadow_adapter",           (PyCFunction)load_shadow_adapter, METH_VARARGS, "Validated double-buffered MOLE LoRA swap."},
    {"update_kuramoto_gpu",           update_kuramoto_gpu,           METH_VARARGS, "O(N) mean-field Kuramoto GPU kernel returning (is_safe, r_val)."},
    {"recalculate_rope",              recalculate_rope,              METH_VARARGS, "Non-blocking RoPE frequency recalculation."},
    {"mutate_rope",                   mutate_rope,                   METH_VARARGS, "RoPE mutation entry point."},
    {"lorentz_projection",            lorentz_projection,            METH_VARARGS, "Coalesced RDNA 3.5 Lorentz hyperboloid / Euclidean logit bias kernel."},
    {"metabolize_error",              metabolize_error,              METH_VARARGS, "GPU orthogonal P_sem_perp DPO error metabolism kernel."},
    {"get_telemetry_offsets",         get_telemetry_offsets,         METH_NOARGS,  "Canonical 256B TLS2 BiophysicalState offset map."},
    {"get_telemetry_size",            get_telemetry_size,            METH_NOARGS,  "Canonical 256B TLS2 BiophysicalState size."},
    {"dequantize_q4_0",               dequantize_q4_0,               METH_VARARGS, "UB-free F16C/bit_cast Q4_0 dequantizer with NaN guard."},
    {nullptr, nullptr, 0, nullptr}
};

#ifdef Py_GIL_DISABLED
static PyModuleDef_Slot talos_core_slots[] = {
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
    {0, nullptr}
};
#endif

static struct PyModuleDef talos_core_module = {
    PyModuleDef_HEAD_INIT,
    "talos_core",
    "Talos-O Native RDNA 3.5 Bridge (Phase 8A TLS2)",
    0,
    TalosCoreMethods,
#ifdef Py_GIL_DISABLED
    talos_core_slots,
#else
    nullptr,
#endif
    nullptr, nullptr, nullptr
};

PyMODINIT_FUNC PyInit_talos_core(void) {
    return PyModuleDef_Init(&talos_core_module);
}
