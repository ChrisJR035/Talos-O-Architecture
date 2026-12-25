// $TALOS_ROOT/cognitive_plane/cortex/kernels/talos_aut2_abi.h
#pragma once
#include <stdint.h>

static constexpr uint32_t TALOS_AUT2_MAGIC = 0x41555432u; // "AUT2"
static constexpr uint32_t TALOS_FLAG_RESEED = 0x00000001u;

// Zero-memcpy bit-cast helpers (avoids Peano's -fno-builtin-memcpy trap)
static inline uint32_t talos_f32_to_u32(float v) {
    return __builtin_bit_cast(uint32_t, v);
}

static inline float talos_u32_to_f32(uint32_t v) {
    return __builtin_bit_cast(float, v);
}

static inline uint32_t talos_fnv1a_words(const uint32_t *w, int count) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < count; ++i) {
        h ^= w[i];
        h *= 16777619u;
    }
    return h;
}

#ifdef __AIE_ARCH__
static inline uint32_t talos_read_tile_cycles() {
#ifdef TALOS_NO_TILE_CYCLES
    return 0u;
#else
    return static_cast<uint32_t>(::get_cycles());
#endif
}
#endif

// bo0: 4 KiB Host -> NPU Telemetry Input Frame (1024 x int32 = 4096 B, 64B aligned)
struct alignas(64) TalosTelemetryIn {
    uint32_t seq_id;
    uint32_t flags;             // bit 0: TALOS_FLAG_RESEED
    int32_t  t_curr_mC;         // Current package temp (mC)
    int32_t  t_warn_mC;         // Chassis ceiling: 78000 (Corsair) / 74000 (ZBook)
    int32_t  power_mW;          // Current SoC PPT (mW)
    int32_t  gpu_util_permille; // 0..1000
    int32_t  ambient_mC;        // Baseline ambient (mC)
    int32_t  dt_ms;             // Tick interval (100 ms at 10 Hz)
    int32_t  coupling_k_q15;    // Kuramoto global coupling K in Q15
    int32_t  reserved_hdr[7];   // Pad header to 64 bytes
    int16_t  omega_q15[64];     // 64 oscillator intrinsic frequencies (128 B, 64B aligned)
    int32_t  reserved_pad[976];
};
static_assert(sizeof(TalosTelemetryIn) == 4096, "bo0 must be exactly 4 KiB");

// bo3: 4 KiB NPU -> Host AUT2 Output & Introspection Frame (4096 B, 64B aligned)
struct alignas(64) TalosAut2Out {
    uint32_t magic;            // TALOS_AUT2_MAGIC ("AUT2")
    uint32_t seq_id;           // Echoed from bo0
    int32_t  t_pred_5s_mC;     // 50-step (5.0s) MPC predicted temperature (mC)
    uint32_t brake_hint;       // Proactive thermal brake 0..1000 permille
    int32_t  kuramoto_r_q15;   // Synchronization order parameter R in Q15 (0..32767)
    int32_t  stdp_net_delta;   // Summed synaptic plasticity delta
    int32_t  epistemic_kl_q15; // Cross-entropy / KL divergence audit score (Q15)
    uint32_t checksum;         // FNV-1a integrity word over header words 0..6
    uint32_t mpc_cycles;       // Tile (0,2) hardware cycle delta
    uint32_t kuramoto_cycles;  // Tile (0,3) hardware cycle delta
    uint32_t stdp_cycles;      // Tile (1,2) hardware cycle delta
    uint32_t audit_cycles;     // Tile (1,3) hardware cycle delta
    uint32_t reserved[1012];
};
static_assert(sizeof(TalosAut2Out) == 4096, "bo3 must be exactly 4 KiB");

static inline uint32_t talos_aut2_checksum(const TalosAut2Out &out) {
    return talos_fnv1a_words(reinterpret_cast<const uint32_t *>(&out), 7);
}
