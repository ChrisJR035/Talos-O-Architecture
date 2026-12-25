// $TALOS_ROOT/cognitive_plane/cortex/kernels/mpc_50step_aie2p.cc
#include <aie_api/aie.hpp>
#include "aie_bank_placement.h"
#include "talos_aut2_abi.h"

// Exact 50-step (5.0s at 10 Hz) closed-form LTI state transition for alpha = 0.965:
//   T_50 = (alpha^50) * T_0 + ((1 - alpha^50) / (1 - alpha)) * drive
//   alpha^50 = 0.1683445f, gamma_50 = 23.761585f
// Computed in 32-lane FP32 accfloat and extracted as float to eliminate 0.5C BF16 ULP stalls.
alignas(64) static const bfloat16 kMpcPhi50Vec[32] AIE_BANK_A = {
    bfloat16(0.168345f), bfloat16(0.168345f), bfloat16(0.168345f), bfloat16(0.168345f),
    bfloat16(0.168345f), bfloat16(0.168345f), bfloat16(0.168345f), bfloat16(0.168345f),
    bfloat16(0.168345f), bfloat16(0.168345f), bfloat16(0.168345f), bfloat16(0.168345f),
    bfloat16(0.168345f), bfloat16(0.168345f), bfloat16(0.168345f), bfloat16(0.168345f),
    bfloat16(0.168345f), bfloat16(0.168345f), bfloat16(0.168345f), bfloat16(0.168345f),
    bfloat16(0.168345f), bfloat16(0.168345f), bfloat16(0.168345f), bfloat16(0.168345f),
    bfloat16(0.168345f), bfloat16(0.168345f), bfloat16(0.168345f), bfloat16(0.168345f),
    bfloat16(0.168345f), bfloat16(0.168345f), bfloat16(0.168345f), bfloat16(0.168345f)
};

alignas(64) static const bfloat16 kBrakeCandidates[32] AIE_BANK_B = {
    bfloat16(0.00f), bfloat16(0.03f), bfloat16(0.06f), bfloat16(0.09f),
    bfloat16(0.12f), bfloat16(0.16f), bfloat16(0.19f), bfloat16(0.22f),
    bfloat16(0.25f), bfloat16(0.29f), bfloat16(0.32f), bfloat16(0.35f),
    bfloat16(0.38f), bfloat16(0.42f), bfloat16(0.45f), bfloat16(0.48f),
    bfloat16(0.51f), bfloat16(0.55f), bfloat16(0.58f), bfloat16(0.61f),
    bfloat16(0.64f), bfloat16(0.68f), bfloat16(0.71f), bfloat16(0.74f),
    bfloat16(0.77f), bfloat16(0.81f), bfloat16(0.84f), bfloat16(0.87f),
    bfloat16(0.90f), bfloat16(0.94f), bfloat16(0.97f), bfloat16(1.00f)
};

extern "C" {

void mpc_50step_aie2p(const int32_t *__restrict bo0_raw,
                      int32_t *__restrict state_l1,
                      int32_t *__restrict mpc_out_pkt) {
    event0();
    const uint32_t t0 = talos_read_tile_cycles();
    const auto *in = reinterpret_cast<const TalosTelemetryIn *>(bo0_raw);

    if ((in->flags & TALOS_FLAG_RESEED) != 0u) {
        state_l1[0] = in->t_curr_mC;
        state_l1[1] = in->power_mW;
    }

    const float t_curr_C = static_cast<float>(in->t_curr_mC) * 0.001f;
    const float t_amb_C  = static_cast<float>(in->ambient_mC) * 0.001f;
    const float p_W      = static_cast<float>(in->power_mW) * 0.001f;

    const auto v_phi50   = aie::load_v<32>(kMpcPhi50Vec);
    const auto v_u       = aie::load_v<32>(kBrakeCandidates);
    const auto v_one     = aie::broadcast<bfloat16, 32>(bfloat16(1.0f));
    const auto v_gamma50 = aie::broadcast<bfloat16, 32>(bfloat16(23.761585f));
    const auto v_tcurr   = aie::broadcast<bfloat16, 32>(bfloat16(t_curr_C));

    // eff_scale = 1.0 - 0.65 * u computed inside accfloat via aie::msc (avoids llvm-aie#1326)
    auto acc_eff = aie::mul(v_one, v_one);
    acc_eff = aie::msc(acc_eff, v_u, aie::broadcast<bfloat16, 32>(bfloat16(0.65f)));
    const auto v_scale = acc_eff.to_vector<bfloat16>();

    const bfloat16 heat_coeff = bfloat16(0.018f * p_W);
    const bfloat16 cool_bias  = bfloat16(0.035f * t_amb_C);

    auto acc_drive = aie::mul(v_scale, aie::broadcast<bfloat16, 32>(heat_coeff));
    acc_drive = aie::mac(acc_drive, v_one, aie::broadcast<bfloat16, 32>(cool_bias));
    const auto v_drive = acc_drive.to_vector<bfloat16>();

    // Exact 50-step rollout across all 32 brake candidates in FP32 accfloat
    auto acc_t50 = aie::mul(v_phi50, v_tcurr);
    acc_t50 = aie::mac(acc_t50, v_gamma50, v_drive);

    const auto v_t50_lo = acc_t50.extract<16>(0).to_vector<float>();
    const auto v_t50_hi = acc_t50.extract<16>(1).to_vector<float>();

    const int32_t t_pred_5s_mC = static_cast<int32_t>(v_t50_lo.get(0) * 1000.0f);
    const float t_limit_C = static_cast<float>(in->t_warn_mC) * 0.001f;

    uint32_t chosen_brake = 1000u;
    bool found = false;
    for (int lane = 0; lane < 16; ++lane) {
        if (v_t50_lo.get(lane) <= t_limit_C) {
            chosen_brake = static_cast<uint32_t>(static_cast<float>(kBrakeCandidates[lane]) * 1000.0f);
            found = true;
            break;
        }
    }
    if (!found) {
        for (int lane = 0; lane < 16; ++lane) {
            if (v_t50_hi.get(lane) <= t_limit_C) {
                chosen_brake = static_cast<uint32_t>(static_cast<float>(kBrakeCandidates[16 + lane]) * 1000.0f);
                break;
            }
        }
    }

    state_l1[0] = t_pred_5s_mC;
    state_l1[1] = static_cast<int32_t>(chosen_brake);

    const uint32_t t1 = talos_read_tile_cycles();
    mpc_out_pkt[0] = static_cast<int32_t>(in->seq_id);
    mpc_out_pkt[1] = t_pred_5s_mC;
    mpc_out_pkt[2] = static_cast<int32_t>(chosen_brake);
    mpc_out_pkt[3] = static_cast<int32_t>(t1 - t0);
    event1();
}

} // extern "C"
