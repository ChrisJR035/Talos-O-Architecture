#include "biophysical_state_v2.h"
#include <atomic>
#include <cassert>
#include <iostream>
#include <thread>
#include <vector>

static void test_seqlock_fuzz() {
    alignas(64) BiophysicalState shared {};
    std::atomic<bool> stop {false};
    std::atomic<uint64_t> reads_ok {0};
    std::atomic<uint64_t> tears {0};

    std::thread writer([&]() {
        BiophysicalState local {};
        for (uint64_t i = 1; i <= 2'000'000ULL; ++i) {
            local.step_count              = i;
            local.t_cpu                   = static_cast<double>(i);
            local.npu_ext.npu_cycle_count = i;
            local.npu_ext.abi_magic       = kAbiMagic;
            write_telemetry_seqlock(&shared, local);
        }
        stop.store(true, std::memory_order_release);
    });

    std::vector<std::thread> readers;
    for (int r = 0; r < 3; ++r) {
        readers.emplace_back([&]() {
            BiophysicalState snap {};
            while (!stop.load(std::memory_order_acquire)) {
                if (read_telemetry_seqlock(&shared, snap)) {
                    if (snap.step_count > 0) {
                        bool ok = (snap.t_cpu == static_cast<double>(snap.step_count)) &&
                                  (snap.npu_ext.npu_cycle_count == snap.step_count) &&
                                  (snap.npu_ext.abi_magic == kAbiMagic);
                        if (!ok) tears.fetch_add(1, std::memory_order_relaxed);
                        reads_ok.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        });
    }
    writer.join();
    for (auto& t : readers) t.join();
    assert(tears.load() == 0);
    assert(reads_ok.load() > 0);
    std::cout << "[PASS] Seqlock 4-thread fuzz: 2,000,000 writes, "
              << reads_ok.load() << " verified reads, 0 tears\n";
}

static void test_max_vote_logic() {
    TalosBrakeMap m {};
    m.autonomic_dispatches = 12345;
    m.cortex_throttled     = 678;

    const uint64_t t0 = 10'000'000'000ULL;
    // Guard votes 1, NPU votes 2 -> effective must be 2
    m.vote_guard  = 1;
    m.guard_ts_ns = t0;
    assert(apply_npu_brake_vote(&m, 2, t0 + 1000, false) == 2);
    assert(m.brake_level == 2 && m.vote_npu == 2);

    // NPU releases to 0 while guard is fresh at 1 -> must hold at 1
    assert(apply_npu_brake_vote(&m, 0, t0 + 1'000'000'000ULL, true) == 1);
    assert(m.brake_level == 1);

    // Guard timestamp goes stale (> 5s) -> NPU release drops brake_level to 0
    assert(apply_npu_brake_vote(&m, 0, t0 + 6'000'000'000ULL, true) == 0);
    assert(m.brake_level == 0);

    // Kernel counters at bytes 8..39 must remain untouched
    assert(m.autonomic_dispatches == 12345);
    assert(m.cortex_throttled == 678);
    std::cout << "[PASS] Max-Vote isolation, 5s staleness expiry & kernel counter preservation\n";
}

int main() {
    std::cout << "[PASS] Compile-time ABI assertions: BiophysicalState="
              << sizeof(BiophysicalState) << "B, TalosBrakeMap="
              << sizeof(TalosBrakeMap) << "B, TalosTelemBpfMap="
              << sizeof(TalosTelemBpfMap) << "B\n";
    test_seqlock_fuzz();
    test_max_vote_logic();
    return 0;
}
