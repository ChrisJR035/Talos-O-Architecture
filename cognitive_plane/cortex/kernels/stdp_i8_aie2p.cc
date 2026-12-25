// $TALOS_ROOT/cognitive_plane/cortex/kernels/stdp_i8_aie2p.cc
#include <aie_api/aie.hpp>
#include "talos_aut2_abi.h"

extern "C" {

// Updates 4096 INT8 synaptic weights in-place against 4096 INT8 eligibility traces
// using 64-lane INT8 vector MACs and hoisted acc32 reduction (1 reduction vs 64).
void stdp_i8_aie2p(int8_t *__restrict weights_io,
                   const int8_t *__restrict trace_in,
                   int32_t *__restrict stdp_out_pkt) {
    event0();
    const uint32_t t0 = talos_read_tile_cycles();

    aie::set_rounding(aie::rounding_mode::conv_even);
    aie::set_saturation(aie::saturation_mode::saturate);

    auto pTr = aie::begin_restrict_vector<64>(trace_in);
    const auto v_eta = aie::broadcast<int8_t, 64>(int8_t(16)); // eta = 16/256 (Q8)
    const auto v_one = aie::broadcast<int8_t, 64>(int8_t(1));
    auto delta_acc = aie::zeros<acc32, 64>();

    // 4096 bytes / 64 lanes = 64 vector iterations
    #pragma clang loop unroll(disable)
    for (int i = 0; i < 64; ++i) {
        const int off = i * 64;
        const auto w  = aie::load_v<64>(weights_io + off);
        const auto tr = *pTr++;
        auto acc = aie::mul(tr, v_eta);
        const auto dw = acc.to_vector<int8_t>(8);
        aie::store_v(weights_io + off, aie::add(w, dw));
        delta_acc = aie::mac(delta_acc, dw, v_one);
    }

    int32_t net_delta = 0;
    net_delta += aie::reduce_add(delta_acc.extract<16>(0).to_vector<int32_t>(0));
    net_delta += aie::reduce_add(delta_acc.extract<16>(1).to_vector<int32_t>(0));
    net_delta += aie::reduce_add(delta_acc.extract<16>(2).to_vector<int32_t>(0));
    net_delta += aie::reduce_add(delta_acc.extract<16>(3).to_vector<int32_t>(0));

    const uint32_t t1 = talos_read_tile_cycles();
    stdp_out_pkt[0] = net_delta;
    stdp_out_pkt[1] = static_cast<int32_t>(t1 - t0);
    event1();
}

} // extern "C"
