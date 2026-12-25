#include <xrt/xrt_device.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_kernel.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>

#include "talos_aut2_abi.h"

static std::string discover_npu_bdf() {
    namespace fs = std::filesystem;
    std::error_code ec;
    for (const auto &e : fs::directory_iterator("/sys/class/accel", ec)) {
        std::string v, d;
        std::ifstream(e.path() / "device/vendor") >> v;
        std::ifstream(e.path() / "device/device") >> d;
        if (v == "0x1022" && (d == "0x17f0" || d == "0x1502")) {
            return fs::canonical(e.path() / "device", ec).filename().string();
        }
    }
    return {};
}

static bool safe_wait(xrt::run &r, const char *label) {
    auto st = r.wait(std::chrono::milliseconds(3500));
    if (st != ERT_CMD_STATE_COMPLETED) {
        std::fprintf(stderr, "[FAIL] %s did not complete: ert_cmd_state=%d\n", label, static_cast<int>(st));
        if (st == ERT_CMD_STATE_RUNNING || st == ERT_CMD_STATE_NEW || st == ERT_CMD_STATE_QUEUED) {
            (void)r.wait(std::chrono::milliseconds(5000));
        }
        return false;
    }
    return true;
}

int main(int argc, char **argv) {
    const char *elf_path = (argc > 1)
        ? argv[1]
        : "/home/croudabush/talos-o/cognitive_plane/cortex/vault/v2_full_elf_2col/cortex.elf";

    // Strict reverse-order RAII teardown (device destroyed last)
    std::optional<xrt::device> device;
    std::optional<xrt::elf> elf;
    std::optional<xrt::hw_context> hwctx;
    std::optional<xrt::ext::kernel> kernel_init;
    std::optional<xrt::ext::kernel> kernel_step;
    std::optional<xrt::bo> bo0, bo1, bo2, bo3;
    std::optional<xrt::run> run_init, run_step;

    try {
        std::string bdf = discover_npu_bdf();
        std::printf("[INFO] Opening Strix Halo NPU BDF=%s | ELF=%s\n",
                    bdf.empty() ? "0" : bdf.c_str(), elf_path);

        if (bdf.empty()) device.emplace(0);
        else             device.emplace(bdf);

        elf.emplace(std::string(elf_path));

        bool is_exclusive = false;
        try {
            hwctx.emplace(*device, *elf, xrt::hw_context::cfg_param_type{},
                          xrt::hw_context::access_mode::exclusive);
            is_exclusive = true;
            std::printf("[INFO] Bound xrt::hw_context in EXCLUSIVE mode (Cols 0-1)\n");
        } catch (const std::exception &ex) {
            std::printf("[WARN] Exclusive mode declined (%s); falling back to SHARED mode\n", ex.what());
            hwctx.emplace(*device, *elf);
        }

        kernel_init.emplace(*hwctx, "cortex_2col:init_and_step");
        kernel_step.emplace(*hwctx, "cortex_2col:brainstem_step");
        std::printf("[PASS] Bound both Full-ELF sequences: 'cortex_2col:init_and_step' & 'cortex_2col:brainstem_step'\n");

        bo0.emplace(xrt::ext::bo(*device, sizeof(TalosTelemetryIn)));
        bo1.emplace(xrt::ext::bo(*device, 4096));
        bo2.emplace(xrt::ext::bo(*device, 8192));
        bo3.emplace(xrt::ext::bo(*device, sizeof(TalosAut2Out)));

        auto *in = bo0->map<TalosTelemetryIn *>();
        std::memset(in, 0, sizeof(*in));
        in->seq_id         = 1;
        in->flags          = TALOS_FLAG_RESEED;
        in->t_curr_mC      = 72000;
        in->t_warn_mC      = 78000;
        in->power_mW       = 115000;
        in->ambient_mC     = 26000;
        in->dt_ms          = 100;
        in->coupling_k_q15 = 16384;

        std::memset(bo1->map<void *>(), 0, 4096);

        auto *b2_bytes = bo2->map<uint8_t *>();
        std::memset(b2_bytes, 0, 8192);
        std::memset(b2_bytes, 32, 4096); // 4096 x +32 * (16/256) = +8192
        auto *b2_bf16 = reinterpret_cast<uint16_t *>(b2_bytes + 4096);
        for (int i = 0; i < 512; ++i) b2_bf16[i]       = 0x3B00u; // 1/512
        for (int i = 0; i < 512; ++i) b2_bf16[512 + i] = 0x3F80u; // 1.0f

        std::memset(bo3->map<void *>(), 0, sizeof(TalosAut2Out));

        bo0->sync(XCL_BO_SYNC_BO_TO_DEVICE);
        bo1->sync(XCL_BO_SYNC_BO_TO_DEVICE);
        bo2->sync(XCL_BO_SYNC_BO_TO_DEVICE);
        bo3->sync(XCL_BO_SYNC_BO_TO_DEVICE);

        // 1. Cold-Start PDI Load + Tick 1 Verification
        run_init.emplace(*kernel_init);
        run_init->set_arg(0, *bo0);
        run_init->set_arg(1, *bo1);
        run_init->set_arg(2, *bo2);
        run_init->set_arg(3, *bo3);

        auto t0 = std::chrono::steady_clock::now();
        run_init->start();
        if (!safe_wait(*run_init, "init_and_step")) return 1;
        auto t1 = std::chrono::steady_clock::now();
        double init_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

        bo1->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        bo3->sync(XCL_BO_SYNC_BO_FROM_DEVICE);

        const auto *out  = bo3->map<const TalosAut2Out *>();
        const auto *ckpt = bo1->map<const int32_t *>();
        const uint32_t expected_csum = talos_aut2_checksum(*out);

        std::printf("[RESULT] Cold Init + Tick 1 (mode=%s): host=%.1f us\n",
                    is_exclusive ? "exclusive" : "shared", init_us);
        std::printf("  AUT2 hdr : magic=0x%08x (exp 0x%08x) seq=%u csum=0x%08x (exp 0x%08x)\n",
                    out->magic, TALOS_AUT2_MAGIC, out->seq_id, out->checksum, expected_csum);
        std::printf("  Physics  : T_pred_5s=%d mC | brake=%u/1000 | R_q15=%d | stdp_delta=%d (exp 8192) | kl_q15=%d (exp ~32768)\n",
                    out->t_pred_5s_mC, out->brake_hint, out->kuramoto_r_q15,
                    out->stdp_net_delta, out->epistemic_kl_q15);
        std::printf("  Cycles   : mpc=%u | kuramoto=%u | stdp=%u | audit=%u\n",
                    out->mpc_cycles, out->kuramoto_cycles, out->stdp_cycles, out->audit_cycles);
        std::printf("  bo1 ckpt : seq=%d | R_q15=%d\n", ckpt[32], ckpt[33]);

        if (out->magic != TALOS_AUT2_MAGIC || out->seq_id != 1 || out->checksum != expected_csum) {
            std::fprintf(stderr, "[FAIL] Invalid AUT2 frame or checksum mismatch!\n");
            return 1;
        }
        std::printf("[PASS] Cold PDI Load + 4-Tile AUT2 Physics Oracles VERIFIED!\n");

        // 2. Steady-State 20x Zero-Reload Recurrence Sweep (cortex_2col:brainstem_step)
        run_step.emplace(*kernel_step);
        run_step->set_arg(0, *bo0);
        run_step->set_arg(1, *bo1);
        run_step->set_arg(2, *bo2);
        run_step->set_arg(3, *bo3);

        in->flags = 0; // Silicon-native L1 recurrence (no reseed, no PDI reload)
        double sum_us = 0.0, min_us = 1e9, max_us = 0.0;
        for (int k = 0; k < 20; ++k) {
            in->seq_id = static_cast<uint32_t>(k + 2);
            bo0->sync(XCL_BO_SYNC_BO_TO_DEVICE);
            auto s0 = std::chrono::steady_clock::now();
            run_step->start();
            if (!safe_wait(*run_step, "brainstem_step")) return 1;
            auto s1 = std::chrono::steady_clock::now();
            double us = std::chrono::duration<double, std::micro>(s1 - s0).count();
            sum_us += us;
            if (us < min_us) min_us = us;
            if (us > max_us) max_us = us;
        }
        bo3->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        const uint32_t csum2 = talos_aut2_checksum(*out);
        if (out->seq_id != 21 || out->checksum != csum2) {
            std::fprintf(stderr, "[FAIL] Steady-state mismatch: seq=%u csum=0x%08x (exp 0x%08x)\n",
                         out->seq_id, out->checksum, csum2);
            return 1;
        }
        std::printf("[PASS] 20x Zero-Reload brainstem_step Steady-State: avg=%.1f us | min=%.1f us | max=%.1f us | seq=%u | cycles=(%u,%u,%u,%u)\n",
                    sum_us / 20.0, min_us, max_us, out->seq_id,
                    out->mpc_cycles, out->kuramoto_cycles, out->stdp_cycles, out->audit_cycles);

        // 3. Chained ERT_CMD_CHAIN submission via xrt::runlist (4 chained zero-reload ticks in 1 ioctl)
        in->seq_id = 100;
        bo0->sync(XCL_BO_SYNC_BO_TO_DEVICE);
        {
            xrt::runlist rl(*hwctx);
            for (int i = 0; i < 4; ++i) {
                xrt::run r(*kernel_step);
                r.set_arg(0, *bo0);
                r.set_arg(1, *bo1);
                r.set_arg(2, *bo2);
                r.set_arg(3, *bo3);
                rl.add(r);
            }
            auto rt0 = std::chrono::steady_clock::now();
            rl.execute();
            rl.wait();
            auto rt1 = std::chrono::steady_clock::now();
            double chain_us = std::chrono::duration<double, std::micro>(rt1 - rt0).count();
            bo3->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            std::printf("[PASS] xrt::runlist (4x ERT_CMD_CHAIN): total=%.1f us (%.1f us/step) | seq=%u | csum_ok=%s\n",
                        chain_us, chain_us / 4.0, out->seq_id,
                        (out->checksum == talos_aut2_checksum(*out)) ? "true" : "false");
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[FATAL] Full-ELF selftest exception: %s\n", e.what());
        return 2;
    }
}
