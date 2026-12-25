// $TALOS_ROOT/cognitive_plane/cortex/kernels/kuramoto_aie2p.cc
#include <aie_api/aie.hpp>
#include "aie_bank_placement.h"
#include "talos_aut2_abi.h"

alignas(64) static const int16_t kSinLut64[64] AIE_BANK_A = {
         0,   3212,   6393,   9512,  12539,  15446,  18204,  20787,
     23170,  25329,  27245,  28898,  30273,  31356,  32137,  32609,
     32767,  32609,  32137,  31356,  30273,  28898,  27245,  25329,
     23170,  20787,  18204,  15446,  12539,   9512,   6393,   3212,
         0,  -3212,  -6393,  -9512, -12539, -15446, -18204, -20787,
    -23170, -25329, -27245, -28898, -30273, -31356, -32137, -32609,
    -32767, -32609, -32137, -31356, -30273, -28898, -27245, -25329,
    -23170, -20787, -18204, -15446, -12539,  -9512,  -6393,  -3212
};

alignas(64) static const int16_t kCosLut64[64] AIE_BANK_B = {
     32767,  32609,  32137,  31356,  30273,  28898,  27245,  25329,
     23170,  20787,  18204,  15446,  12539,   9512,   6393,   3212,
         0,  -3212,  -6393,  -9512, -12539, -15446, -18204, -20787,
    -23170, -25329, -27245, -28898, -30273, -31356, -32137, -32609,
    -32767, -32609, -32137, -31356, -30273, -28898, -27245, -25329,
    -23170, -20787, -18204, -15446, -12539,  -9512,  -6393,  -3212,
         0,   3212,   6393,   9512,  12539,  15446,  18204,  20787,
     23170,  25329,  27245,  28898,  30273,  31356,  32137,  32609
};

extern "C" {

void kuramoto_aie2p(const int32_t *__restrict bo0_raw,
                    const int32_t *__restrict bo1_seed,
                    int16_t *__restrict phase_state_q15,
                    int32_t *__restrict bo1_ckpt,
                    int32_t *__restrict kuramoto_out_pkt) {
    event0();
    const uint32_t t0 = talos_read_tile_cycles();
    const auto *in = reinterpret_cast<const TalosTelemetryIn *>(bo0_raw);

    // 1. Re-hydrate L1 oscillator phases from host bo1 on cold start / s0i3 resume
    if ((in->flags & TALOS_FLAG_RESEED) != 0u) {
        const auto *seed16 = reinterpret_cast<const int16_t *>(bo1_seed);
        aie::store_v(phase_state_q15,      aie::load_v<32>(seed16));
        aie::store_v(phase_state_q15 + 32, aie::load_v<32>(seed16 + 32));
    }

    // 2. Mean-field order parameter: (C, S) = (1/64) * sum(cos(theta), sin(theta))
    alignas(64) int16_t sin_v[64];
    alignas(64) int16_t cos_v[64];
    int32_t sum_sin = 0;
    int32_t sum_cos = 0;

    #pragma clang loop unroll(disable)
    for (int i = 0; i < 64; ++i) {
        const uint32_t idx = (static_cast<uint16_t>(phase_state_q15[i]) >> 10) & 63u;
        const int16_t s = kSinLut64[idx];
        const int16_t c = kCosLut64[idx];
        sin_v[i] = s;
        cos_v[i] = c;
        sum_sin += s;
        sum_cos += c;
    }

    const int16_t mean_sin = static_cast<int16_t>(sum_sin >> 6);
    const int16_t mean_cos = static_cast<int16_t>(sum_cos >> 6);
    const int16_t k_couple = static_cast<int16_t>(in->coupling_k_q15);

    // 3. Vectorized 32-lane INT16 phase update + aligned bo1 checkpoint writeback
    auto *ckpt16 = reinterpret_cast<int16_t *>(bo1_ckpt);
    const auto v_msin = aie::broadcast<int16_t, 32>(mean_sin);
    const auto v_mcos = aie::broadcast<int16_t, 32>(mean_cos);
    const auto v_k    = aie::broadcast<int16_t, 32>(k_couple);

    #pragma clang loop unroll(disable)
    for (int blk = 0; blk < 2; ++blk) {
        const int off = blk * 32;
        const auto th = aie::load_v<32>(phase_state_q15 + off);
        const auto om = aie::load_v<32>(in->omega_q15 + off);
        const auto sv = aie::load_v<32>(sin_v + off);
        const auto cv = aie::load_v<32>(cos_v + off);

        auto acc = aie::mul(v_msin, cv);
        acc = aie::msc(acc, v_mcos, sv);
        const auto sin_diff = acc.to_vector<int16_t>(15);

        auto acc_d = aie::mul(v_k, sin_diff);
        const auto coup = acc_d.to_vector<int16_t>(15);

        const auto th_next = aie::add(th, aie::add(om, coup));
        aie::store_v(phase_state_q15 + off, th_next);
        aie::store_v(ckpt16 + off, th_next);
    }

    const float rf = static_cast<float>(mean_sin) * static_cast<float>(mean_sin) +
                     static_cast<float>(mean_cos) * static_cast<float>(mean_cos);
    const int32_t r_q15 = static_cast<int32_t>(aie::sqrt(rf));

    bo1_ckpt[32] = static_cast<int32_t>(in->seq_id);
    bo1_ckpt[33] = r_q15;

    const uint32_t t1 = talos_read_tile_cycles();
    kuramoto_out_pkt[0] = r_q15;
    kuramoto_out_pkt[1] = static_cast<int32_t>(t1 - t0);
    event1();
}

} // extern "C"
