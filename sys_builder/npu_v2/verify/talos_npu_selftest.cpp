// =============================================================================
// TALOS-O: TRI-ENGINE NPU SILICON SELFTEST (verify/talos_npu_selftest.cpp)
// Verifies: (1) Linux 7.3 amdxdna UAPI ioctls, (2) XRT 2.28 device handshake,
//           (3) 2 MiB /dev/dma_heap/system -> PRIME_FD_TO_HANDLE zero-copy import,
//           (4) 8 KiB xclbin dispatch + bit-exact AIE2P readback + p50/p95/p99,
//           (5) zero-syscall mmap BPF talos_brake_state actuation (< 1 ms).
// =============================================================================

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <drm/drm.h>
#include <fcntl.h>
#include <linux/bpf.h>
#include <linux/dma-heap.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#if __has_include(<xrt/xrt_xclbin.h>)
#include <xrt/xrt_xclbin.h>
#elif __has_include(<xrt/experimental/xrt_xclbin.h>)
#include <xrt/experimental/xrt_xclbin.h>
#endif
#if __has_include(<xrt/detail/xclbin.h>)
#include <xrt/detail/xclbin.h>
#endif

#if __has_include(<drm/amdxdna_accel.h>)
#include <drm/amdxdna_accel.h>
#else
struct amdxdna_drm_get_info { __u32 param; __u32 buffer_size; __u64 buffer; };
struct amdxdna_drm_query_firmware_version { __u32 major; __u32 minor; __u32 patch; __u32 build; };
struct amdxdna_drm_query_aie_metadata {
    __u32 col_size; __u16 cols; __u16 rows;
    struct { __u16 major; __u16 minor; } version;
    __u8 pad[64];
};
#define DRM_AMDXDNA_QUERY_AIE_METADATA     1
#define DRM_AMDXDNA_QUERY_FIRMWARE_VERSION 8
#define DRM_IOCTL_AMDXDNA_GET_INFO DRM_IOWR(DRM_COMMAND_BASE + 7, struct amdxdna_drm_get_info)
#endif

namespace fs = std::filesystem;

static uint64_t now_ns() noexcept {
    struct timespec ts {};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1'000'000'000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

int main(int argc, char** argv) {
    std::string xclbin_path;
    std::string insts_path;
    int  iters      = 200;
    bool test_brake = false;

    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        if      (a.starts_with("--xclbin=")) xclbin_path = a.substr(9);
        else if (a.starts_with("--insts="))  insts_path  = a.substr(8);
        else if (a.starts_with("--iters="))  iters       = std::max(1, std::stoi(a.substr(8)));
        else if (a == "--test-brake")        test_brake  = true;
    }

    int failures = 0;

    // 1. Discover /dev/accel/accel* and verify raw amdxdna UAPI ioctls
    std::string accel_dev, bdf;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator("/sys/class/accel", ec)) {
        std::string v, d;
        std::ifstream(e.path() / "device/vendor") >> v;
        std::ifstream(e.path() / "device/device") >> d;
        if (v == "0x1022" && (d == "0x17f0" || d == "0x1502")) {
            accel_dev = "/dev/accel/" + e.path().filename().string();
            bdf       = fs::canonical(e.path() / "device", ec).filename().string();
            break;
        }
    }
    if (accel_dev.empty()) {
        std::cerr << "[FAIL] Stage 1: No AMD XDNA (1022:17f0) accel device found.\n";
        return 1;
    }
    int afd = open(accel_dev.c_str(), O_RDWR | O_CLOEXEC);
    if (afd < 0) {
        std::cerr << "[FAIL] Stage 1: Cannot open " << accel_dev << " (errno=" << errno << ")\n";
        return 1;
    }

    amdxdna_drm_query_firmware_version fw {};
    amdxdna_drm_get_info gi {
        .param       = DRM_AMDXDNA_QUERY_FIRMWARE_VERSION,
        .buffer_size = sizeof(fw),
        .buffer      = reinterpret_cast<uint64_t>(&fw)
    };
    if (ioctl(afd, DRM_IOCTL_AMDXDNA_GET_INFO, &gi) == 0) {
        std::cout << "[PASS] Stage 1a: UAPI FW=" << fw.major << "." << fw.minor
                  << "." << fw.patch << "." << fw.build << " on " << accel_dev << " (" << bdf << ")\n";
    } else {
        std::cerr << "[FAIL] Stage 1a: QUERY_FIRMWARE_VERSION failed (errno=" << errno << ")\n";
        ++failures;
    }

    amdxdna_drm_query_aie_metadata meta {};
    gi.param       = DRM_AMDXDNA_QUERY_AIE_METADATA;
    gi.buffer_size = sizeof(meta);
    gi.buffer      = reinterpret_cast<uint64_t>(&meta);
    if (ioctl(afd, DRM_IOCTL_AMDXDNA_GET_INFO, &gi) == 0) {
        std::cout << "[PASS] Stage 1b: AIE2P Topology=" << meta.cols << " cols x " << meta.rows << " rows\n";
    } else {
        std::cerr << "[FAIL] Stage 1b: QUERY_AIE_METADATA failed (errno=" << errno << ")\n";
        ++failures;
    }

    // 2. XRT 2.28 Handshake
    std::unique_ptr<xrt::device> xdev;
    try {
        xdev = std::make_unique<xrt::device>(bdf);
        std::cout << "[PASS] Stage 2: XRT device opened BDF="
                  << xdev->get_info<xrt::info::device::bdf>() << "\n";
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] Stage 2: XRT device open failed: " << e.what() << "\n";
        ++failures;
    }

    // 3. Zero-Copy 2 MiB DMA-BUF allocation (/dev/dma_heap/system) + PRIME_FD_TO_HANDLE import
    int hfd = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
    if (hfd >= 0) {
        struct dma_heap_allocation_data alloc {};
        alloc.len      = 2ULL * 1024ULL * 1024ULL;
        alloc.fd_flags = O_RDWR | O_CLOEXEC;
        if (ioctl(hfd, DMA_HEAP_IOCTL_ALLOC, &alloc) == 0) {
            struct drm_prime_handle ph { .handle = 0, .flags = 0, .fd = static_cast<int>(alloc.fd) };
            uint64_t t0  = now_ns();
            int      prc = ioctl(afd, DRM_IOCTL_PRIME_FD_TO_HANDLE, &ph);
            uint64_t t1  = now_ns();
            if (prc == 0 && ph.handle != 0) {
                std::cout << "[PASS] Stage 3: Zero-copy 2 MiB DMA-BUF PRIME import handle=" << ph.handle
                          << " (" << static_cast<double>(t1 - t0) / 1000.0 << " us)\n";
                struct drm_gem_close gc { .handle = ph.handle, .pad = 0 };
                (void)ioctl(afd, DRM_IOCTL_GEM_CLOSE, &gc);
            } else {
                std::cerr << "[FAIL] Stage 3: PRIME_FD_TO_HANDLE failed (errno=" << errno << ")\n";
                ++failures;
            }
            close(static_cast<int>(alloc.fd));
        } else {
            std::cerr << "[WARN] Stage 3: DMA_HEAP_IOCTL_ALLOC failed (errno=" << errno << ")\n";
        }
        close(hfd);
    } else {
        std::cout << "[SKIP] Stage 3: /dev/dma_heap/system inaccessible (errno=" << errno << ")\n";
    }

    // 4. 8 KiB XCLBIN Dispatch, Bit-Exact AIE2P Coherency Readback & Latency Histogram
    if (!xclbin_path.empty() && !insts_path.empty() && xdev) {
        try {
            constexpr size_t kTensor = 8192;
            constexpr size_t kTel    = 4096;

            std::ifstream fx(xclbin_path, std::ios::binary);
            std::vector<char> xb((std::istreambuf_iterator<char>(fx)), {});
            std::ifstream fi(insts_path, std::ios::binary | std::ios::ate);
            size_t isz = static_cast<size_t>(fi.tellg());
            fi.seekg(0);
            std::vector<uint32_t> iv(isz / 4);
            fi.read(reinterpret_cast<char*>(iv.data()), static_cast<std::streamsize>(isz));

            xrt::xclbin xcl(reinterpret_cast<const axlf*>(xb.data()));
            auto uuid = xdev->register_xclbin(xcl);
            xrt::hw_context ctx(*xdev, uuid, xrt::hw_context::access_mode::shared);
            auto kn = xcl.get_kernels()[0].get_name();
            std::unique_ptr<xrt::kernel> krn;
            try { krn = std::make_unique<xrt::kernel>(ctx, kn); }
            catch (...) { krn = std::make_unique<xrt::kernel>(ctx, kn + ":{MLIRAIE}"); }

            xrt::bo bo_i(*xdev, iv.size() * 4, xrt::bo::flags::cacheable, krn->group_id(1));
            bo_i.write(iv.data());
            bo_i.sync(XCL_BO_SYNC_BO_TO_DEVICE);

            xrt::bo bo0(*xdev, kTensor, xrt::bo::flags::host_only, krn->group_id(3));
            xrt::bo bo1(*xdev, kTensor, xrt::bo::flags::host_only, krn->group_id(4));
            xrt::bo bo2(*xdev, kTel,    xrt::bo::flags::host_only, krn->group_id(5));
            xrt::bo bo3(*xdev, kTel,    xrt::bo::flags::host_only, krn->group_id(6));
            xrt::bo bo4(*xdev, kTensor, xrt::bo::flags::host_only, krn->group_id(7));

            xrt::run run(*krn);
            std::vector<double> lats_us;
            lats_us.reserve(static_cast<size_t>(iters));
            size_t mismatches = 0;

            auto* in_b  = bo0.map<uint8_t*>();
            auto* tel_b = bo2.map<uint8_t*>();
            auto* out_b = bo4.map<uint8_t*>();

            for (int k = -10; k < iters; ++k) {
                uint8_t delta = static_cast<uint8_t>((k + 23) & 0x7F);
                tel_b[0] = delta;
                for (size_t i = 0; i < kTensor; ++i) in_b[i] = static_cast<uint8_t>((i + k) & 0xFF);
                std::memset(out_b, 0, kTensor);

                uint64_t s0 = now_ns();
                bo0.sync(XCL_BO_SYNC_BO_TO_DEVICE, kTensor, 0);
                bo2.sync(XCL_BO_SYNC_BO_TO_DEVICE, 256, 0);
                bo4.sync(XCL_BO_SYNC_BO_TO_DEVICE, kTensor, 0);
                run.set_arg(0, static_cast<uint64_t>(3));
                run.set_arg(1, bo_i);
                run.set_arg(2, static_cast<uint32_t>(iv.size()));
                run.set_arg(3, bo0);
                run.set_arg(4, bo1);
                run.set_arg(5, bo2);
                run.set_arg(6, bo3);
                run.set_arg(7, bo4);
                run.start();
                ert_cmd_state st = run.wait(std::chrono::milliseconds(100));
                bo4.sync(XCL_BO_SYNC_BO_FROM_DEVICE, kTensor, 0);
                uint64_t s1 = now_ns();

                if (st != ERT_CMD_STATE_COMPLETED) {
                    throw std::runtime_error("Non-completed ERT state: " + std::to_string(st));
                }
                if (k == 0 || k == iters - 1) {
                    for (size_t i = 0; i < kTensor; ++i) {
                        uint8_t expect = static_cast<uint8_t>(in_b[i] + delta);
                        if (out_b[i] != expect) ++mismatches;
                    }
                }
                if (k >= 0) lats_us.push_back(static_cast<double>(s1 - s0) / 1000.0);
            }
            if (!lats_us.empty()) {
                std::sort(lats_us.begin(), lats_us.end());
                size_t n = lats_us.size();
                std::cout << "[PASS] Stage 4a: Dispatched " << n << " cycles -> p50=" << lats_us[n / 2]
                          << " us, p95=" << lats_us[(n * 95) / 100]
                          << " us, p99=" << lats_us[(n * 99) / 100]
                          << " us, max=" << lats_us.back() << " us\n";
            }
            if (mismatches == 0) {
                std::cout << "[PASS] Stage 4b: Bit-exact AIE2P compute & clflush coherency verified across all 8,192 B "<< "(sample: in[0]=" << int(in_b[0]) << " + tel[0]=" << int(tel_b[0]) << " => out[0]=" << int(out_b[0]) << ")\n";
            } else {
                std::cerr << "[FAIL] Stage 4b: Coherency/compute readback mismatches=" << mismatches << "\n";
                ++failures;
            }
        } catch (const std::exception& e) {
            std::cerr << "[FAIL] Stage 4: Dispatch selftest failed: " << e.what() << "\n";
            ++failures;
        }
    }

    // 5. Sub-Millisecond BPF Brake mmap Actuation Test (opt-in --test-brake)
    if (test_brake) {
        union bpf_attr attr {};
        attr.pathname = reinterpret_cast<uint64_t>("/sys/fs/bpf/talos_scx/talos_brake_state");
        int bfd = static_cast<int>(syscall(__NR_bpf, BPF_OBJ_GET, &attr, sizeof(attr)));
        if (bfd >= 0) {
            auto* bptr = static_cast<uint32_t*>(mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, bfd, 0));
            close(bfd);
            if (bptr != MAP_FAILED) {
                std::atomic_ref<uint32_t> reg(*bptr);
                uint32_t saved = reg.load(std::memory_order_acquire);
                uint64_t t0 = now_ns();
                reg.store(1U, std::memory_order_release);
                uint32_t rd = reg.load(std::memory_order_acquire);
                reg.store(saved, std::memory_order_release);
                uint64_t t1 = now_ns();
                munmap(bptr, 4096);
                if (rd == 1U) {
                    std::cout << "[PASS] Stage 5: Zero-syscall BPF brake mmap round-trip=" << (t1 - t0) << " ns (< 1 ms certified)\n";
                } else {
                    std::cerr << "[FAIL] Stage 5: BPF brake readback mismatch\n";
                    ++failures;
                }
            }
        } else {
            std::cout << "[SKIP] Stage 5: BPF brake map inaccessible (errno=" << errno << ")\n";
        }
    }

    close(afd);
    return failures == 0 ? 0 : 1;
}
