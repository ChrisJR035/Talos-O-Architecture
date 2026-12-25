// $TALOS_ROOT/cognitive_plane/cortex/kernels/epistemic_audit_aie2p.cc
#include <aie_api/aie.hpp>
#include "talos_aut2_abi.h"

extern "C" {

// Flat 1024-bf16 input buffer (first 512 = p_probs, second 512 = log_ratio, both 64B aligned)
void epistemic_audit_aie2p(const bfloat16 *__restrict audit_in,
                           const int32_t *__restrict mpc_pkt,
                           const int32_t *__restrict kura_pkt,
                           const int32_t *__restrict stdp_pkt,
                           int32_t *__restrict bo3_raw) {
    event0();
    const uint32_t t0 = talos_read_tile_cycles();

    auto pP = aie::begin_restrict_vector<32>(audit_in);
    auto pL = aie::begin_restrict_vector<32>(audit_in + 512);
    auto acc = aie::zeros<accfloat, 32>();

    #pragma clang loop unroll(disable)
    for (int i = 0; i < 16; ++i) {
        acc = aie::mac(acc, *pP++, *pL++);
    }

    const auto kl_vec = acc.to_vector<bfloat16>();
    float kl_sum = 0.0f;
    for (int lane = 0; lane < 32; ++lane) {
        kl_sum += static_cast<float>(kl_vec.get(lane));
    }

    const uint32_t t1 = talos_read_tile_cycles();
    auto *out = reinterpret_cast<TalosAut2Out *>(bo3_raw);
    out->magic            = TALOS_AUT2_MAGIC;
    out->seq_id           = static_cast<uint32_t>(mpc_pkt[0]);
    out->t_pred_5s_mC     = mpc_pkt[1];
    out->brake_hint       = static_cast<uint32_t>(mpc_pkt[2]);
    out->kuramoto_r_q15   = kura_pkt[0];
    out->stdp_net_delta   = stdp_pkt[0];
    out->epistemic_kl_q15 = static_cast<int32_t>(kl_sum * 32768.0f);
    out->checksum         = talos_aut2_checksum(*out);
    out->mpc_cycles       = static_cast<uint32_t>(mpc_pkt[3]);
    out->kuramoto_cycles  = static_cast<uint32_t>(kura_pkt[1]);
    out->stdp_cycles      = static_cast<uint32_t>(stdp_pkt[1]);
    out->audit_cycles     = static_cast<uint32_t>(t1 - t0);
    event1();
}

} // extern "C"
