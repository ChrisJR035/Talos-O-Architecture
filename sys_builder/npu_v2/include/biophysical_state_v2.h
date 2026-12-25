#pragma once
// =============================================================================
// TALOS-O: CANONICAL 256-BYTE BIOPHYSICAL STATE & ZERO-SYSCALL BPF ABI (v2.0)
// Reconciled byte-for-byte with Linux 7.3.10 talos_scx.bpf.c & talos_telemetry.bpf.c
// =============================================================================

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

static constexpr size_t   kPageBytes              = 4096;
static constexpr size_t   kTensorBytes            = 8192;
static constexpr size_t   kMaxImportedDmabufBytes = 256ULL * 1024ULL * 1024ULL;
static constexpr size_t   kMaxImportedSlots       = 8;
static constexpr uint32_t kAbiMagic               = 0x544C5332U; // "TLS2"
static constexpr uint64_t kVoteStaleNs            = 5'000'000'000ULL;

static constexpr const char* kShmIngress   = "/talos_latent_in";
static constexpr const char* kShmEgress    = "/talos_latent_out";
static constexpr const char* kShmTelemetry = "/talos_telemetry";
static constexpr const char* kBpfBrakePath = "/sys/fs/bpf/talos_scx/talos_brake_state";
static constexpr const char* kBpfTelemPath = "/sys/fs/bpf/talos_telemetry/talos_telem_map";

struct NpuBrainstemOverlay {
    uint64_t npu_cycle_count;    // 224..231
    uint32_t npu_last_disp_us;   // 232..235
    uint32_t npu_p99_disp_us;    // 236..239
    float    npu_free_energy;    // 240..243
    uint32_t npu_binary_crc32;   // 244..247
    uint8_t  npu_power_mode;     // 248 (amdxdna_power_mode_type 0..4)
    uint8_t  npu_brake_vote;     // 249 (0=NORM, 1=SOFT, 2=HARD)
    uint8_t  npu_thermal_token;  // 250 (0..100% proportional GPU budget)
    uint8_t  npu_health_flags;   // 251 (b0=hw_bound, b1=bpf_brake, b2=bpf_telem, b3=degraded)
    uint32_t abi_magic;          // 252..255 (0x544C5332 "TLS2")
};
static_assert(sizeof(NpuBrainstemOverlay) == 32, "NpuBrainstemOverlay must be exactly 32 bytes");

struct BiophysicalState {
    uint64_t sequence;
    uint64_t step_count;
    uint8_t  thermal_state;
    uint8_t  padding[7];
    double   gradient_dvdt;
    double   satisfaction;
    double   kuramoto_r;
    double   entropy;
    // CERTX 5D Cognitive Dynamics
    double   certx_drift_d;
    double   certx_tau_decay;
    double   certx_zeta_stability;
    double   certx_rigidity_tau_r;
    double   certx_coord_ratio;
    // Thermodynamic Telemetry
    double   t_cpu;
    double   dT_dt;
    float    projected_constraint_deviation[5];
    uint8_t  tau_manifold_hmac[32];
    uint8_t  implicit_padding[4];
    double   gbnf_friction_index;
    // Phase 3B Zero-Copy eBPF Block (Bytes 176..223)
    uint64_t ebpf_psi_mem_some_us;
    uint64_t ebpf_psi_cpu_some_us;
    uint64_t ebpf_sched_max_lat_ns;
    uint64_t ebpf_kfd_evictions;
    uint32_t ebpf_gtt_used_mb;
    uint32_t ebpf_cma_free_mb;
    uint32_t ebpf_pkg_power_mw;
    uint16_t ebpf_npu_active_cols;
    uint16_t ebpf_taint_mask;
    // Bytes 224..255
    union {
        uint8_t             certx_padding[32];
        NpuBrainstemOverlay npu_ext;
    };
};

static_assert(sizeof(BiophysicalState) == 256, "ABI FRACTURE: BiophysicalState != 256 bytes");
static_assert(offsetof(BiophysicalState, t_cpu) == 96, "t_cpu offset mismatch");
static_assert(offsetof(BiophysicalState, ebpf_psi_mem_some_us) == 176, "eBPF block offset mismatch");
static_assert(offsetof(BiophysicalState, certx_padding) == 224, "certx_padding offset mismatch");

struct alignas(64) SynapsePacketHeader {
    uint64_t req_gen;
    uint64_t submit_ts_ns;
    uint32_t opcode;        // 3=STDP/QNVM, 4=Epistemic, 5=MPC
    uint32_t payload_bytes;
    uint64_t nonce;
    uint8_t  reserved[32];
};
static_assert(sizeof(SynapsePacketHeader) == 64, "SynapsePacketHeader must be 64 bytes");

// Exact match to live forge_v80/scx/talos_scx.bpf.c (64 bytes)
struct TalosBrakeMap {
    uint32_t brake_level;          // 0..3:   effective level read by talos_phronesis
    uint32_t vote_npu;             // 4..7:   talos_npu_daemon v19.0 vote
    uint64_t autonomic_dispatches; // 8..15:  kernel counter (never overwritten by userspace)
    uint64_t cortex_dispatches;    // 16..23: kernel counter
    uint64_t cortex_throttled;     // 24..31: kernel counter
    uint64_t last_hard_ns;         // 32..39: kernel timestamp
    uint32_t vote_guard;           // 40..43: talos-autonomic-guard.py vote
    uint32_t vote_manual;          // 44..47: manual override vote
    uint64_t npu_ts_ns;            // 48..55: CLOCK_MONOTONIC ns of last NPU vote
    uint64_t guard_ts_ns;          // 56..63: CLOCK_MONOTONIC ns of last Guard vote
};
static_assert(sizeof(TalosBrakeMap) == 64, "TalosBrakeMap must match 64-byte kernel ABI");
static_assert(offsetof(TalosBrakeMap, vote_guard) == 40, "vote_guard offset mismatch");
static_assert(offsetof(TalosBrakeMap, npu_ts_ns) == 48, "npu_ts_ns offset mismatch");

// Exact match to live forge_v80/ebpf/talos_telemetry.bpf.c (256 bytes)
struct TalosTelemBpfMap {
    uint64_t sequence;               // 0..7
    uint64_t sched_samples;          // 8..15
    uint64_t ebpf_sched_max_lat_ns;  // 16..23
    uint64_t ebpf_sched_last_lat_ns; // 24..31
    uint64_t ebpf_bo_moves;          // 32..39
    uint64_t ebpf_npu_jobs;          // 40..47
    uint64_t ebpf_npu_irqs;          // 48..55
    uint64_t reserved[25];           // 56..255
};
static_assert(sizeof(TalosTelemBpfMap) == 256, "TalosTelemBpfMap must match 256-byte kernel ABI");

// Sound C++20 Seqlock Writer: copies ONLY bytes 8..255 inside odd-sequence window
inline void write_telemetry_seqlock(BiophysicalState* shm_tel, const BiophysicalState& src) noexcept {
    if (!shm_tel) return;
    std::atomic_ref<uint64_t> seq(shm_tel->sequence);
    uint64_t s = seq.load(std::memory_order_relaxed);
    if (s & 1ULL) ++s; // Heal orphaned odd sequence from prior crashed writer
    seq.store(s + 1, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_acq_rel);
    std::memcpy(reinterpret_cast<uint8_t*>(shm_tel) + sizeof(uint64_t),
                reinterpret_cast<const uint8_t*>(&src) + sizeof(uint64_t),
                sizeof(BiophysicalState) - sizeof(uint64_t));
    std::atomic_thread_fence(std::memory_order_release);
    seq.store(s + 2, std::memory_order_release);
}

inline bool read_telemetry_seqlock(const BiophysicalState* shm_tel, BiophysicalState& dst) noexcept {
    if (!shm_tel) return false;
    auto* mut_seq = const_cast<uint64_t*>(&shm_tel->sequence);
    std::atomic_ref<uint64_t> seq(*mut_seq);
    for (int i = 0; i < 64; ++i) {
        uint64_t s1 = seq.load(std::memory_order_acquire);
        if (s1 & 1ULL) {
#if defined(__x86_64__)
            _mm_pause();
#endif
            continue;
        }
        std::memcpy(reinterpret_cast<uint8_t*>(&dst) + sizeof(uint64_t),
                    reinterpret_cast<const uint8_t*>(shm_tel) + sizeof(uint64_t),
                    sizeof(BiophysicalState) - sizeof(uint64_t));
        std::atomic_thread_fence(std::memory_order_acquire);
        uint64_t s2 = seq.load(std::memory_order_acquire);
        if (s1 == s2) {
            dst.sequence = s1;
            return true;
        }
    }
    return false;
}

// Field-granular Max-Vote update (touches ONLY vote_npu, npu_ts_ns, and brake_level)
inline uint32_t apply_npu_brake_vote(TalosBrakeMap* map, uint32_t vote,
                                     uint64_t now_ns, bool can_release) noexcept {
    if (!map) return vote;
    std::atomic_ref<uint32_t> level_ref(map->brake_level);
    std::atomic_ref<uint32_t> npu_vote_ref(map->vote_npu);
    std::atomic_ref<uint64_t> npu_ts_ref(map->npu_ts_ns);

    npu_vote_ref.store(vote, std::memory_order_release);
    npu_ts_ref.store(now_ns, std::memory_order_release);

    uint32_t guard_vote = std::atomic_ref<uint32_t>(map->vote_guard).load(std::memory_order_acquire);
    uint64_t guard_ts   = std::atomic_ref<uint64_t>(map->guard_ts_ns).load(std::memory_order_acquire);
    if (guard_ts == 0 || (now_ns > guard_ts && (now_ns - guard_ts) > kVoteStaleNs)) {
        guard_vote = 0;
    }
    uint32_t manual_vote = std::atomic_ref<uint32_t>(map->vote_manual).load(std::memory_order_acquire);
    uint32_t desired = std::max({vote, guard_vote, manual_vote});
    uint32_t cur = level_ref.load(std::memory_order_acquire);
    if (desired > cur || can_release) {
        level_ref.store(desired, std::memory_order_release);
        return desired;
    }
    return cur;
}
