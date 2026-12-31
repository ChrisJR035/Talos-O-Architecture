// =============================================================================
// TALOS-O: SOVEREIGN XDNA 2 AUTONOMIC BRAINSTEM DAEMON (v19.2)
// Silicon: AMD Strix Halo (1022:17f0, AIE2P/NPU5) | Linux 7.3.10 in-tree amdxdna
// =============================================================================

#include "biophysical_state_v2.h"

#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include <drm/drm.h>
#include <fcntl.h>
#include <linux/bpf.h>
#ifndef F_GET_SEALS
#define F_GET_SEALS   1034
#define F_SEAL_SHRINK 0x0002
#endif
#include <pthread.h>
#include <sched.h>
#include <sys/epoll.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <sys/resource.h>
#include <sys/signalfd.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/timerfd.h>
#include <sys/un.h>
#include <unistd.h>

#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <xrt/xrt_uuid.h>
#if __has_include(<xrt/xrt_xclbin.h>)
#include <xrt/xrt_xclbin.h>
#elif __has_include(<xrt/experimental/xrt_xclbin.h>)
#include <xrt/experimental/xrt_xclbin.h>
#endif
#if __has_include(<xrt/detail/xclbin.h>)
#include <xrt/detail/xclbin.h>
#endif

#if __has_include(<xrt/experimental/xrt_elf.h>) && __has_include(<xrt/experimental/xrt_ext.h>)
#define TALOS_HAS_XRT_ELF 1
#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_kernel.h>
#include "talos_aut2_abi.h"
#else
#define TALOS_HAS_XRT_ELF 0
#endif

#if __has_include(<drm/amdxdna_accel.h>)
#include <drm/amdxdna_accel.h>
#else
enum amdxdna_drm_ioctl_id {
    DRM_AMDXDNA_GET_INFO  = 7,
    DRM_AMDXDNA_GET_ARRAY = 10,
};
enum amdxdna_drm_get_param {
    DRM_AMDXDNA_QUERY_AIE_METADATA     = 1,
    DRM_AMDXDNA_QUERY_CLOCK_METADATA   = 3,
    DRM_AMDXDNA_QUERY_SENSORS          = 4,
    DRM_AMDXDNA_QUERY_HW_CONTEXTS      = 5,
    DRM_AMDXDNA_QUERY_FIRMWARE_VERSION = 8,
    DRM_AMDXDNA_GET_POWER_MODE         = 9,
};
enum amdxdna_drm_get_array_type {
    DRM_AMDXDNA_HW_CONTEXT_ALL    = 0,
    DRM_AMDXDNA_HW_LAST_ASYNC_ERR = 2,
};
struct amdxdna_drm_get_info {
    __u32 param;
    __u32 buffer_size;
    __u64 buffer;
};
struct amdxdna_drm_query_hwctx {
    __u32 context_id;
    __u32 start_col;
    __u32 num_col;
    __u32 pad;
    __s64 pid;
    __u64 command_submissions;
    __u64 command_completions;
    __u64 migrations;
    __u64 preemptions;
    __u64 errors;
};
struct amdxdna_drm_get_array {
    __u32 param;
    __u32 element_size;
    __u32 num_element;
    __u32 pad;
    __u64 buffer;
};
#define DRM_IOCTL_AMDXDNA_GET_INFO \
    DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDXDNA_GET_INFO, struct amdxdna_drm_get_info)
#define DRM_IOCTL_AMDXDNA_GET_ARRAY \
    DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDXDNA_GET_ARRAY, struct amdxdna_drm_get_array)
#endif

namespace fs = std::filesystem;

static uint64_t mono_now_ns() noexcept {
    struct timespec ts {};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1'000'000'000ULL +
           static_cast<uint64_t>(ts.tv_nsec);
}

static uint32_t crc32_buf(const uint8_t* data, size_t len) noexcept {
    uint32_t crc = 0xFFFFFFFFU;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b)
            crc = (crc >> 1) ^ (0xEDB88320U & (-(crc & 1U)));
    }
    return ~crc;
}

class JsonLogger {
public:
    explicit JsonLogger(const std::string& path) {
        std::error_code ec;
        fs::create_directories(fs::path(path).parent_path(), ec);
        fd_ = open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0640);
    }
    ~JsonLogger() {
        if (fd_ >= 0) close(fd_);
    }
    void emit(std::string_view level, std::string_view event, const std::string& fields_json) {
        std::ostringstream oss;
        oss << "{\"ts_ns\":" << mono_now_ns()
            << ",\"level\":\"" << level
            << "\",\"event\":\"" << event << "\"";
        if (!fields_json.empty()) oss << "," << fields_json;
        oss << "}\n";
        std::string line = oss.str();
        (void)write(STDERR_FILENO, line.data(), line.size());
        if (fd_ >= 0) (void)write(fd_, line.data(), line.size());
    }
private:
    int fd_ = -1;
};

static void sd_notify_msg(std::string_view msg) noexcept {
    const char* sock_path = getenv("NOTIFY_SOCKET");
    if (!sock_path || sock_path[0] == '\0') return;
    int fd = socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return;
    struct sockaddr_un addr {};
    addr.sun_family = AF_UNIX;
    size_t len = std::strlen(sock_path);
    if (len >= sizeof(addr.sun_path)) { close(fd); return; }
    std::memcpy(addr.sun_path, sock_path, len);
    socklen_t alen = static_cast<socklen_t>(offsetof(struct sockaddr_un, sun_path) + len);
    if (addr.sun_path[0] == '@') addr.sun_path[0] = '\0';
    (void)sendto(fd, msg.data(), msg.size(), MSG_NOSIGNAL,
                 reinterpret_cast<struct sockaddr*>(&addr), alen);
    close(fd);
}

class BpfMmapBridge {
public:
    BpfMmapBridge() = default;
    ~BpfMmapBridge() {
        if (brake_ptr_ && brake_ptr_ != MAP_FAILED) munmap(brake_ptr_, kPageBytes);
        if (telem_ptr_ && telem_ptr_ != MAP_FAILED) munmap(const_cast<TalosTelemBpfMap*>(telem_ptr_), kPageBytes);
    }

    bool attach_brake(const char* pinned_path) {
        int fd = bpf_obj_get(pinned_path, 0);
        if (fd < 0) return false;
        void* p = mmap(nullptr, kPageBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        if (p == MAP_FAILED) return false;
        brake_ptr_ = static_cast<TalosBrakeMap*>(p);
        return true;
    }

    bool attach_telem(const char* pinned_path) {
        // Linux 7.3 bpf_map_mmap requires file_flags=0 even for PROT_READ mappings
        int fd = bpf_obj_get(pinned_path, 0);
        if (fd < 0) return false;
        void* p = mmap(nullptr, kPageBytes, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (p == MAP_FAILED) return false;
        telem_ptr_ = static_cast<const TalosTelemBpfMap*>(p);
        return true;
    }

    uint32_t set_npu_brake_vote(uint32_t vote, bool can_release) noexcept {
        return apply_npu_brake_vote(brake_ptr_, vote, mono_now_ns(), can_release);
    }

    TalosTelemBpfMap read_telem() const noexcept {
        TalosTelemBpfMap out {};
        if (!telem_ptr_) return out;
        out.sequence               = __atomic_load_n(&telem_ptr_->sequence, __ATOMIC_ACQUIRE);
        out.sched_samples          = __atomic_load_n(&telem_ptr_->sched_samples, __ATOMIC_ACQUIRE);
        out.ebpf_sched_max_lat_ns  = __atomic_load_n(&telem_ptr_->ebpf_sched_max_lat_ns, __ATOMIC_ACQUIRE);
        out.ebpf_sched_last_lat_ns = __atomic_load_n(&telem_ptr_->ebpf_sched_last_lat_ns, __ATOMIC_ACQUIRE);
        out.ebpf_bo_moves          = __atomic_load_n(&telem_ptr_->ebpf_bo_moves, __ATOMIC_ACQUIRE);
        out.ebpf_npu_jobs          = __atomic_load_n(&telem_ptr_->ebpf_npu_jobs, __ATOMIC_ACQUIRE);
        out.ebpf_npu_irqs          = __atomic_load_n(&telem_ptr_->ebpf_npu_irqs, __ATOMIC_ACQUIRE);
        return out;
    }

private:
    static int bpf_obj_get(const char* path, uint32_t flags) noexcept {
        union bpf_attr attr {};
        attr.pathname = reinterpret_cast<uint64_t>(path);
        attr.file_flags = flags;
        return static_cast<int>(syscall(__NR_bpf, BPF_OBJ_GET, &attr, sizeof(attr)));
    }
    TalosBrakeMap*          brake_ptr_ = nullptr;
    const TalosTelemBpfMap* telem_ptr_ = nullptr;
};

struct SensorSnapshot {
    double   t_cpu_c         = 45.0;
    double   dT_dt           = 0.0;
    uint32_t pkg_power_mw    = 0;
    int32_t  fan1_rpm        = -1;
    int32_t  fan2_rpm        = -1;
    double   psi_mem_avg10   = 0.0;
    uint64_t psi_mem_some_us = 0;
    uint64_t psi_cpu_some_us = 0;
    uint32_t gtt_used_mb     = 0;
    uint32_t cma_free_mb     = 0;
    bool     on_battery      = false;
    bool     fan_stall       = false;
};

class HardwareProprioceptor {
public:
    HardwareProprioceptor() { discover(); }
    ~HardwareProprioceptor() {
        for (int fd : {fd_tctl_, fd_ppt_, fd_fan1_, fd_fan2_, fd_psi_mem_, fd_psi_cpu_, fd_gtt_, fd_meminfo_}) {
            if (fd >= 0) close(fd);
        }
    }

    void discover() {
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator("/sys/class/hwmon", ec)) {
            std::ifstream nf(entry.path() / "name");
            std::string name;
            if (!(nf >> name)) continue;
            if (name == "k10temp" && fd_tctl_ < 0) {
                fd_tctl_ = open((entry.path() / "temp1_input").c_str(), O_RDONLY | O_CLOEXEC);
            } else if (name == "amdgpu" && fd_ppt_ < 0) {
                fd_ppt_ = open((entry.path() / "power1_average").c_str(), O_RDONLY | O_CLOEXEC);
            }
        }
        fd_fan1_    = open("/sys/class/ec_su_axb35/fan1/rpm", O_RDONLY | O_CLOEXEC);
        fd_fan2_    = open("/sys/class/ec_su_axb35/fan2/rpm", O_RDONLY | O_CLOEXEC);
        fd_psi_mem_ = open("/proc/pressure/memory", O_RDONLY | O_CLOEXEC);
        fd_psi_cpu_ = open("/proc/pressure/cpu", O_RDONLY | O_CLOEXEC);
        fd_meminfo_ = open("/proc/meminfo", O_RDONLY | O_CLOEXEC);

        for (const auto& entry : fs::directory_iterator("/sys/class/drm", ec)) {
            auto gtt_path = entry.path() / "device/mem_info_gtt_used";
            if (fs::exists(gtt_path, ec)) {
                fd_gtt_ = open(gtt_path.c_str(), O_RDONLY | O_CLOEXEC);
                break;
            }
        }
        for (const auto& entry : fs::directory_iterator("/sys/class/power_supply", ec)) {
            if (entry.path().filename().string().rfind("BAT", 0) == 0) {
                bat_status_path_ = (entry.path() / "status").string();
                break;
            }
        }
    }

    SensorSnapshot sample(uint64_t tick_idx, std::optional<double> injected_temp_c) {
        SensorSnapshot s {};
        if (injected_temp_c.has_value()) {
            s.t_cpu_c = *injected_temp_c;
        } else if (auto v = pread_i64(fd_tctl_)) {
            s.t_cpu_c = static_cast<double>(*v) / 1000.0;
        }
        if (has_prev_) {
            double raw_deriv = (s.t_cpu_c - prev_t_c_) / 0.1;
            ema_deriv_ = 0.25 * raw_deriv + 0.75 * ema_deriv_;
            s.dT_dt = ema_deriv_;
        }
        prev_t_c_ = s.t_cpu_c;
        has_prev_ = true;

        if (auto uw = pread_i64(fd_ppt_)) s.pkg_power_mw = static_cast<uint32_t>(*uw / 1000);
        if (auto f1 = pread_i64(fd_fan1_)) s.fan1_rpm = static_cast<int32_t>(*f1);
        if (auto f2 = pread_i64(fd_fan2_)) s.fan2_rpm = static_cast<int32_t>(*f2);

        if ((s.fan1_rpm == 0 || s.fan2_rpm == 0) && s.t_cpu_c > 55.0) {
            ++fan_zero_streak_;
        } else {
            fan_zero_streak_ = 0;
        }
        s.fan_stall = (fan_zero_streak_ >= 10);

        if (tick_idx % 10 == 0) {
            parse_psi(fd_psi_mem_, cached_psi_mem_avg10_, cached_psi_mem_total_);
            double dummy_cpu = 0.0;
            parse_psi(fd_psi_cpu_, dummy_cpu, cached_psi_cpu_total_);
            if (auto gtt_b = pread_i64(fd_gtt_))
                cached_gtt_mb_ = static_cast<uint32_t>(*gtt_b / (1024ULL * 1024ULL));
            cached_cma_mb_ = parse_cma_free_mb(fd_meminfo_);
            if (!bat_status_path_.empty()) {
                std::ifstream bf(bat_status_path_);
                std::string st;
                cached_on_battery_ = (bf >> st) && (st == "Discharging");
            }
        }
        s.psi_mem_avg10   = cached_psi_mem_avg10_;
        s.psi_mem_some_us = cached_psi_mem_total_;
        s.psi_cpu_some_us = cached_psi_cpu_total_;
        s.gtt_used_mb     = cached_gtt_mb_;
        s.cma_free_mb     = cached_cma_mb_;
        s.on_battery      = cached_on_battery_;
        return s;
    }

private:
    static std::optional<int64_t> pread_i64(int fd) noexcept {
        if (fd < 0) return std::nullopt;
        char buf[64];
        ssize_t n = pread(fd, buf, sizeof(buf) - 1, 0);
        if (n <= 0) return std::nullopt;
        buf[n] = '\0';
        char* end = nullptr;
        long long v = std::strtoll(buf, &end, 10);
        if (end == buf) return std::nullopt;
        return static_cast<int64_t>(v);
    }
    static void parse_psi(int fd, double& avg10, uint64_t& total_us) noexcept {
        if (fd < 0) return;
        char buf[512];
        ssize_t n = pread(fd, buf, sizeof(buf) - 1, 0);
        if (n <= 0) return;
        buf[n] = '\0';
        if (const char* p = std::strstr(buf, "avg10=")) avg10 = std::strtod(p + 6, nullptr);
        if (const char* t = std::strstr(buf, "total=")) total_us = std::strtoull(t + 6, nullptr, 10);
    }
    static uint32_t parse_cma_free_mb(int fd) noexcept {
        if (fd < 0) return 0;
        char buf[4096];
        ssize_t n = pread(fd, buf, sizeof(buf) - 1, 0);
        if (n <= 0) return 0;
        buf[n] = '\0';
        if (const char* p = std::strstr(buf, "CmaFree:")) {
            uint64_t kb = std::strtoull(p + 8, nullptr, 10);
            return static_cast<uint32_t>(kb / 1024ULL);
        }
        return 0;
    }

    int fd_tctl_ = -1, fd_ppt_ = -1, fd_fan1_ = -1, fd_fan2_ = -1;
    int fd_psi_mem_ = -1, fd_psi_cpu_ = -1, fd_gtt_ = -1, fd_meminfo_ = -1;
    std::string bat_status_path_;
    bool has_prev_ = false;
    double prev_t_c_ = 45.0, ema_deriv_ = 0.0;
    uint32_t fan_zero_streak_ = 0;
    double cached_psi_mem_avg10_ = 0.0;
    uint64_t cached_psi_mem_total_ = 0, cached_psi_cpu_total_ = 0;
    uint32_t cached_gtt_mb_ = 0, cached_cma_mb_ = 0;
    bool cached_on_battery_ = false;
};

struct DiscoveredNpu {
    std::string accel_path;
    std::string bdf;
    std::string iommu_type;
    bool        pmf_amdi0105_bound = false;
};

static std::optional<DiscoveredNpu> discover_strix_halo_npu(std::string_view expected_dev_id = "0x17f0") {
    std::error_code ec;
    if (!fs::exists("/sys/class/accel", ec)) return std::nullopt;
    for (const auto& entry : fs::directory_iterator("/sys/class/accel", ec)) {
        auto dev_dir = entry.path() / "device";
        std::string vendor, devid;
        {
            std::ifstream vf(dev_dir / "vendor");
            std::ifstream df(dev_dir / "device");
            if (!(vf >> vendor) || !(df >> devid)) continue;
        }
        if (vendor != "0x1022") continue;
        if (!expected_dev_id.empty() && devid != expected_dev_id && devid != "0x1502") continue;
        auto drv_link = fs::read_symlink(dev_dir / "driver", ec);
        if (ec || drv_link.filename() != "amdxdna") continue;
        std::string bdf = fs::canonical(dev_dir, ec).filename().string();
        if (ec || bdf.empty()) continue;

        std::string iommu_type = "unknown";
        if (std::ifstream imf(dev_dir / "iommu_group/type"); imf) imf >> iommu_type;

        DiscoveredNpu npu;
        npu.accel_path       = "/dev/accel/" + entry.path().filename().string();
        npu.bdf              = bdf;
        npu.iommu_type       = iommu_type;
        npu.pmf_amdi0105_bound = (access("/sys/bus/platform/drivers/amd-pmf/AMDI0105:00", F_OK) == 0);
        return npu;
    }
    return std::nullopt;
}

enum class BinaryKind { Invalid, Xclbin, Elf };
struct ValidatedBinary {
    BinaryKind            kind = BinaryKind::Invalid;
    std::vector<uint8_t>  bytes;
    std::vector<uint32_t> insts;
    uint32_t              crc32 = 0;
    std::string           path;
    std::string           error;
};

static ValidatedBinary load_and_validate_binary(const fs::path& bin_path, const fs::path& insts_path) {
    ValidatedBinary out;
    out.path = bin_path.string();
    struct stat st {};
    if (stat(bin_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
        out.error = "binary missing or not regular file";
        return out;
    }
    if ((st.st_mode & 0002) != 0) {
        out.error = "refusing world-writable binary artifact";
        return out;
    }
    if (st.st_size < 64 || st.st_size > 64 * 1024 * 1024) {
        out.error = "binary size out of bounds (64B..64MiB)";
        return out;
    }
    std::ifstream f(bin_path, std::ios::binary);
    out.bytes.resize(static_cast<size_t>(st.st_size));
    if (!f.read(reinterpret_cast<char*>(out.bytes.data()), st.st_size)) {
        out.error = "short read on binary";
        return out;
    }
    if (std::memcmp(out.bytes.data(), "\x7f""ELF", 4) == 0) {
        out.kind = BinaryKind::Elf;
    } else if (std::memcmp(out.bytes.data(), "xclbin2", 7) == 0) {
        out.kind = BinaryKind::Xclbin;
        struct stat ist {};
        if (stat(insts_path.c_str(), &ist) != 0 || !S_ISREG(ist.st_mode) ||
            ist.st_size == 0 || ist.st_size > 16 * 1024 * 1024 || (ist.st_size % 4) != 0) {
            out.kind = BinaryKind::Invalid;
            out.error = "invalid or misaligned insts.bin";
            return out;
        }
        std::ifstream fi(insts_path, std::ios::binary);
        out.insts.resize(static_cast<size_t>(ist.st_size) / sizeof(uint32_t));
        if (!fi.read(reinterpret_cast<char*>(out.insts.data()), ist.st_size)) {
            out.kind = BinaryKind::Invalid;
            out.error = "short read on insts.bin";
            return out;
        }
    } else {
        out.error = "unrecognized magic (expected xclbin2 or ELF)";
        return out;
    }
    out.crc32 = crc32_buf(out.bytes.data(), out.bytes.size());
    return out;
}

struct ImportedDmabufSlot {
    int                      fd           = -1;
    uint32_t                 gem_handle   = 0;
    void*                    mapped       = nullptr;
    size_t                   size         = 0;
    uint64_t                 last_used_ns = 0;
    std::unique_ptr<xrt::bo> bo;
};

class NpuEngine {
public:
    NpuEngine(const DiscoveredNpu& info, bool exclusive_ctx, JsonLogger& log)
        : info_(info), exclusive_(exclusive_ctx), log_(log) {
        accel_fd_ = open(info_.accel_path.c_str(), O_RDWR | O_CLOEXEC);
        device_ = std::make_unique<xrt::device>(info_.bdf);
        std::string xrt_bdf = device_->get_info<xrt::info::device::bdf>();
        std::string suffix = info_.bdf.size() >= 7 ? info_.bdf.substr(info_.bdf.size() - 7) : info_.bdf;
        if (xrt_bdf.find(suffix) == std::string::npos) {
            throw std::runtime_error("XRT BDF mismatch: expected " + info_.bdf + ", got " + xrt_bdf);
        }
        chassis_warn_mC_ = detect_chassis_warn_mC();
    }
    ~NpuEngine() {
        release_all_dmabufs();
        teardown_context();
        if (accel_fd_ >= 0) close(accel_fd_);
    }

    bool bind_validated(const ValidatedBinary& bin, void* shm_in, void* shm_out, void* tel_page) {
        try {
            teardown_context();
            shm_in_ptr_  = shm_in;
            shm_out_ptr_ = shm_out;
            if (bin.kind == BinaryKind::Xclbin) {
                xrt::xclbin xcl(reinterpret_cast<const axlf*>(bin.bytes.data()));
                auto uuid = device_->register_xclbin(xcl);
                hw_ctx_ = std::make_unique<xrt::hw_context>(
                    *device_, uuid,
                    exclusive_ ? xrt::hw_context::access_mode::exclusive
                               : xrt::hw_context::access_mode::shared);
                exclusive_active_ = exclusive_;

                auto kernels = xcl.get_kernels();
                if (kernels.empty()) return false;
                std::string kname = kernels[0].get_name();
                try {
                    kernel_ = std::make_unique<xrt::kernel>(*hw_ctx_, kname);
                } catch (...) {
                    kernel_ = std::make_unique<xrt::kernel>(*hw_ctx_, kname + ":{MLIRAIE}");
                }

                bo_instr_ = std::make_unique<xrt::bo>(*device_, bin.insts.size() * sizeof(uint32_t),
                                                      xrt::bo::flags::cacheable, kernel_->group_id(1));
                bo_instr_->write(bin.insts.data());
                bo_instr_->sync(XCL_BO_SYNC_BO_TO_DEVICE);

                bo_in_   = std::make_unique<xrt::bo>(*device_, shm_in,   kTensorBytes, xrt::bo::flags::host_only, kernel_->group_id(3));
                bo_int1_ = std::make_unique<xrt::bo>(*device_, kTensorBytes,           xrt::bo::flags::host_only, kernel_->group_id(4));
                bo_tel_  = std::make_unique<xrt::bo>(*device_, tel_page, kPageBytes,   xrt::bo::flags::host_only, kernel_->group_id(5));
                bo_int2_ = std::make_unique<xrt::bo>(*device_, kTensorBytes,           xrt::bo::flags::host_only, kernel_->group_id(6));
                bo_out_  = std::make_unique<xrt::bo>(*device_, shm_out,  kTensorBytes, xrt::bo::flags::host_only, kernel_->group_id(7));

                reusable_run_ = std::make_unique<xrt::run>(*kernel_);
                instr_words_  = static_cast<uint32_t>(bin.insts.size());
                active_kind_  = BinaryKind::Xclbin;
            } else if (bin.kind == BinaryKind::Elf) {
#if TALOS_HAS_XRT_ELF
                // Retain xrt::elf for full context lifetime; request 2-col EXCLUSIVE with SHARED fallback
                elf_obj_ = std::make_unique<xrt::elf>(bin.path);
                try {
                    hw_ctx_ = std::make_unique<xrt::hw_context>(
                        *device_, *elf_obj_, xrt::hw_context::cfg_param_type{},
                        xrt::hw_context::access_mode::exclusive);
                    exclusive_active_ = true;
                } catch (const std::exception& ex) {
                    log_.emit("WARN", "elf_exclusive_fallback_shared",
                              std::string("\"what\":\"") + ex.what() + "\"");
                    hw_ctx_ = std::make_unique<xrt::hw_context>(*device_, *elf_obj_);
                    exclusive_active_ = false;
                }

                // Certified XRT 2.28.0 2-argument Full-ELF binding (no xrt::module)
                ext_kernel_init_ = std::make_unique<xrt::ext::kernel>(*hw_ctx_, "cortex_2col:init_and_step");
                ext_kernel_step_ = std::make_unique<xrt::ext::kernel>(*hw_ctx_, "cortex_2col:brainstem_step");

                // Value-semantic Full-ELF BOs (bo0=TelemetryIn, bo1=Seed/Ckpt, bo2=8KiB STDP+Audit, bo3=AUT2Out)
                elf_bo0_.emplace(xrt::ext::bo(*device_, sizeof(TalosTelemetryIn)));
                elf_bo1_.emplace(xrt::ext::bo(*device_, 4096));
                elf_bo2_.emplace(xrt::ext::bo(*device_, 8192));
                elf_bo3_.emplace(xrt::ext::bo(*device_, sizeof(TalosAut2Out)));

                std::memset(elf_bo0_->map<void*>(), 0, sizeof(TalosTelemetryIn));
                std::memset(elf_bo1_->map<void*>(), 0, 4096);
                std::memset(elf_bo2_->map<void*>(), 0, 8192);
                std::memset(elf_bo3_->map<void*>(), 0, sizeof(TalosAut2Out));
                // Axiom 1: Flush dirty zeroed Zen 5 cache lines BEFORE NPU DMA writes DRAM
                // (x86 CLFLUSH on FROM_DEVICE writes back dirty lines and would overwrite AUT2 output)
                elf_bo0_->sync(XCL_BO_SYNC_BO_TO_DEVICE);
                elf_bo1_->sync(XCL_BO_SYNC_BO_TO_DEVICE);
                elf_bo2_->sync(XCL_BO_SYNC_BO_TO_DEVICE);
                elf_bo3_->sync(XCL_BO_SYNC_BO_TO_DEVICE);

                init_run_ = std::make_unique<xrt::run>(*ext_kernel_init_);
                init_run_->set_arg(0, *elf_bo0_);
                init_run_->set_arg(1, *elf_bo1_);
                init_run_->set_arg(2, *elf_bo2_);
                init_run_->set_arg(3, *elf_bo3_);

                reusable_run_ = std::make_unique<xrt::run>(*ext_kernel_step_);
                reusable_run_->set_arg(0, *elf_bo0_);
                reusable_run_->set_arg(1, *elf_bo1_);
                reusable_run_->set_arg(2, *elf_bo2_);
                reusable_run_->set_arg(3, *elf_bo3_);

                needs_pdi_init_   = true;
                needs_reseed_     = true;
                needs_recovery_   = false;
                mpc_valid_        = false;
                mpc_over_ticks_   = 0;
                mpc_miss_streak_  = 0;
                mpc_brake_vote_   = 0;
                active_kind_      = BinaryKind::Elf;
                log_.emit("INFO", "full_elf_2col_bound",
                          std::string("\"access_mode\":\"") + (exclusive_active_ ? "exclusive" : "shared") +
                          "\",\"warn_mC\":" + std::to_string(chassis_warn_mC_));
#else
                log_.emit("ERROR", "elf_unsupported", "\"msg\":\"XRT headers lack experimental/xrt_elf.h\"");
                return false;
#endif
            } else {
                return false;
            }
            active_crc32_ = bin.crc32;
            active_path_  = bin.path;
            bound_        = true;
            return true;
        } catch (const std::exception& e) {
            log_.emit("ERROR", "npu_bind_failed", std::string("\"what\":\"") + e.what() + "\"");
            teardown_context();
            return false;
        }
    }

    bool execute_pulse(uint64_t opcode, const BiophysicalState& tel_snapshot, void* tel_page,
                       xrt::bo* override_in_bo, uint32_t& out_disp_us, bool write_shm_out = true) {
        if (!bound_ || !reusable_run_) return false;
        if (active_kind_ == BinaryKind::Elf) {
            return execute_full_elf_tick(
                tel_snapshot.t_cpu, tel_snapshot.ebpf_pkg_power_mw, false,
                override_in_bo, write_shm_out, out_disp_us);
        }
        const uint64_t t0 = mono_now_ns();
        try {
            // Legacy XCLBIN path preserved verbatim for zero-downtime rollback
            std::memcpy(tel_page, &tel_snapshot, sizeof(BiophysicalState));
            bo_tel_->sync(XCL_BO_SYNC_BO_TO_DEVICE, sizeof(BiophysicalState), 0);

            xrt::bo& in_ref = override_in_bo ? *override_in_bo : *bo_in_;
            in_ref.sync(XCL_BO_SYNC_BO_TO_DEVICE, kTensorBytes, 0);

            reusable_run_->set_arg(0, opcode);
            reusable_run_->set_arg(1, *bo_instr_);
            reusable_run_->set_arg(2, instr_words_);
            reusable_run_->set_arg(3, in_ref);
            reusable_run_->set_arg(4, *bo_int1_);
            reusable_run_->set_arg(5, *bo_tel_);
            reusable_run_->set_arg(6, *bo_int2_);
            reusable_run_->set_arg(7, *bo_out_);

            reusable_run_->start();
            if (!safe_wait_run(*reusable_run_, std::chrono::milliseconds(100), opcode)) {
                return false;
            }
            bo_out_->sync(XCL_BO_SYNC_BO_FROM_DEVICE, kTensorBytes, 0);
            out_disp_us = static_cast<uint32_t>((mono_now_ns() - t0) / 1000ULL);
            return true;
        } catch (const std::exception& e) {
            log_.emit("ERROR", "npu_exec_exception", std::string("\"what\":\"") + e.what() + "\"");
            return false;
        }
    }

    bool dispatch_autonomic_tick(double t_cpu_c, uint32_t pkg_power_mw, bool on_battery,
                                 uint32_t& out_disp_us, TalosAut2Out& out_copy) {
        if (!bound_ || active_kind_ != BinaryKind::Elf) return false;
        bool ok = execute_full_elf_tick(t_cpu_c, pkg_power_mw, on_battery, nullptr, false, out_disp_us);
        if (ok) {
            out_copy = last_aut2_;
            mpc_miss_streak_ = 0;
        } else if (++mpc_miss_streak_ >= 3) {
            mpc_valid_      = false;
            mpc_brake_vote_ = 0;
        }
        return ok;
    }

    bool import_dmabuf_fd(int received_fd, size_t slot_idx) {
        if (received_fd < 0) return false;
        struct stat st {};
        if (fstat(received_fd, &st) != 0 || st.st_size < static_cast<off_t>(kPageBytes) ||
            static_cast<size_t>(st.st_size) > kMaxImportedDmabufBytes ||
            (static_cast<size_t>(st.st_size) % kPageBytes) != 0) {
            close(received_fd);
            log_.emit("WARN", "dmabuf_reject_size", "\"msg\":\"FD failed size/alignment bounds\"");
            return false;
        }
        int seals = fcntl(received_fd, F_GET_SEALS);
        if (seals >= 0 && !(seals & F_SEAL_SHRINK)) {
            close(received_fd);
            log_.emit("WARN", "dmabuf_reject_unsealed", "\"msg\":\"memfd missing F_SEAL_SHRINK\"");
            return false;
        }
        size_t idx = slot_idx % kMaxImportedSlots;
        release_slot(slots_[idx]);

        uint32_t prime_hdl = 0;
        if (accel_fd_ >= 0) {
            struct drm_prime_handle ph {};
            ph.fd = received_fd;
            if (ioctl(accel_fd_, DRM_IOCTL_PRIME_FD_TO_HANDLE, &ph) == 0) prime_hdl = ph.handle;
        }
        void* mapped = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ | PROT_WRITE,
                            MAP_SHARED, received_fd, 0);
        if (mapped == MAP_FAILED) {
            if (prime_hdl && accel_fd_ >= 0) {
                struct drm_gem_close gc { .handle = prime_hdl, .pad = 0 };
                (void)ioctl(accel_fd_, DRM_IOCTL_GEM_CLOSE, &gc);
            }
            close(received_fd);
            return false;
        }
        try {
            auto bo = std::make_unique<xrt::bo>(*device_, mapped, static_cast<size_t>(st.st_size),
                                                xrt::bo::flags::host_only, kernel_ ? kernel_->group_id(3) : 0);
            slots_[idx].fd           = received_fd;
            slots_[idx].gem_handle   = prime_hdl;
            slots_[idx].mapped       = mapped;
            slots_[idx].size         = static_cast<size_t>(st.st_size);
            slots_[idx].last_used_ns = mono_now_ns();
            slots_[idx].bo           = std::move(bo);
            active_dmabuf_slot_      = idx;
            log_.emit("INFO", "dmabuf_bound",
                      "\"slot\":" + std::to_string(idx) + ",\"bytes\":" + std::to_string(st.st_size) +
                      ",\"prime_hdl\":" + std::to_string(prime_hdl));
            return true;
        } catch (const std::exception& e) {
            // Wave 10 Fix: amdgpu PRIME dma-bufs map as VM_PFNMAP, which amdxdna userptr
            // xrt::bo(device, mapped, ...) rejects with -EFAULT (err=-14). When kernel
            // DRM_IOCTL_PRIME_FD_TO_HANDLE already imported prime_hdl > 0 cleanly, retain
            // the zero-copy PRIME GEM handle + mmap directly without userptr re-pinning.
            if (prime_hdl != 0) {
                uint32_t hdr_magic = 0;
                if (st.st_size >= static_cast<off_t>(sizeof(hdr_magic))) {
                    std::memcpy(&hdr_magic, mapped, sizeof(hdr_magic));
                }
                slots_[idx].fd           = received_fd;
                slots_[idx].gem_handle   = prime_hdl;
                slots_[idx].mapped       = mapped;
                slots_[idx].size         = static_cast<size_t>(st.st_size);
                slots_[idx].last_used_ns = mono_now_ns();
                slots_[idx].bo.reset();
                active_dmabuf_slot_      = idx;
                log_.emit("INFO", "dmabuf_bound",
                          "\"mode\":\"prime_dmabuf_direct\",\"slot\":" + std::to_string(idx) +
                          ",\"bytes\":" + std::to_string(st.st_size) +
                          ",\"prime_hdl\":" + std::to_string(prime_hdl) +
                          ",\"hdr_magic\":" + std::to_string(hdr_magic));
                return true;
            }
            munmap(mapped, static_cast<size_t>(st.st_size));
            close(received_fd);
            log_.emit("ERROR", "dmabuf_xrt_wrap_failed", std::string("\"what\":\"") + e.what() + "\"");
            return false;
        }
    }

    uint16_t query_active_cols() const noexcept {
        if (accel_fd_ < 0) return bound_ ? 2 : 0;
        std::array<amdxdna_drm_query_hwctx, 16> ctxs {};
        amdxdna_drm_get_array arr {};
        arr.param        = DRM_AMDXDNA_HW_CONTEXT_ALL;
        arr.element_size = sizeof(amdxdna_drm_query_hwctx);
        arr.num_element  = static_cast<uint32_t>(ctxs.size());
        arr.buffer       = reinterpret_cast<uint64_t>(ctxs.data());
        if (ioctl(accel_fd_, DRM_IOCTL_AMDXDNA_GET_ARRAY, &arr) != 0) return bound_ ? 2 : 0;
        uint32_t mask = 0;
        uint32_t count = std::min<uint32_t>(arr.num_element, static_cast<uint32_t>(ctxs.size()));
        for (uint32_t i = 0; i < count; ++i) {
            if (ctxs[i].start_col < 32 && ctxs[i].num_col > 0 && ctxs[i].num_col <= 32) {
                mask |= (((1U << ctxs[i].num_col) - 1U) << ctxs[i].start_col);
            }
        }
        return static_cast<uint16_t>(__builtin_popcount(mask));
    }

    uint8_t query_power_mode() const noexcept {
        if (accel_fd_ < 0) return 0;
        uint32_t mode = 0;
        amdxdna_drm_get_info info {};
        info.param       = DRM_AMDXDNA_GET_POWER_MODE;
        info.buffer_size = sizeof(mode);
        info.buffer      = reinterpret_cast<uint64_t>(&mode);
        if (ioctl(accel_fd_, DRM_IOCTL_AMDXDNA_GET_INFO, &info) == 0) {
            return static_cast<uint8_t>(mode & 0xFF);
        }
        return 0;
    }

    // Strict reverse-order teardown prevents CVE-2026-99485 dangling mailbox reuse
    void teardown_context() noexcept {
        bound_          = false;
        mpc_valid_      = false;
        needs_recovery_ = false;
        mpc_brake_vote_ = 0;
        reusable_run_.reset();
        init_run_.reset();
        kernel_.reset();
#if TALOS_HAS_XRT_ELF
        ext_kernel_step_.reset();
        ext_kernel_init_.reset();
        elf_bo3_.reset();
        elf_bo2_.reset();
        elf_bo1_.reset();
        elf_bo0_.reset();
#endif
        bo_out_.reset();
        bo_int2_.reset();
        bo_tel_.reset();
        bo_int1_.reset();
        bo_in_.reset();
        bo_instr_.reset();
        hw_ctx_.reset();
#if TALOS_HAS_XRT_ELF
        elf_obj_.reset();
#endif
        active_kind_ = BinaryKind::Invalid;
    }

    bool     is_bound() const noexcept { return bound_; }
    bool     is_elf_mode() const noexcept { return active_kind_ == BinaryKind::Elf; }
    bool     is_exclusive() const noexcept { return exclusive_active_; }
    bool     mpc_valid() const noexcept { return mpc_valid_; }
    bool     needs_recovery() const noexcept { return needs_recovery_; }
    uint32_t mpc_miss_streak() const noexcept { return mpc_miss_streak_; }
    uint32_t mpc_brake_vote() const noexcept { return mpc_valid_ ? mpc_brake_vote_ : 0U; }
    const TalosAut2Out& last_aut2() const noexcept { return last_aut2_; }
    uint32_t active_crc32() const noexcept { return active_crc32_; }
    int32_t  chassis_warn_mC() const noexcept { return chassis_warn_mC_; }
    xrt::bo* active_dmabuf_bo() noexcept {
        if (!active_dmabuf_slot_) return nullptr;
        return slots_[*active_dmabuf_slot_].bo.get();
    }

private:
    static int32_t detect_chassis_warn_mC() noexcept {
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator("/sys/class/power_supply", ec)) {
            if (entry.path().filename().string().rfind("BAT", 0) == 0) return 74000;
        }
        std::ifstream pf("/sys/class/dmi/id/product_name");
        std::string prod;
        if (std::getline(pf, prod) && prod.find("ZBook Ultra") != std::string::npos) return 74000;
        return 78000;
    }

    bool safe_wait_run(xrt::run& r, std::chrono::milliseconds timeout_ms, uint64_t tag) noexcept {
        ert_cmd_state st = r.wait(timeout_ms);
        if (st == ERT_CMD_STATE_COMPLETED) return true;
        log_.emit("ERROR", "npu_exec_fault",
                  "\"ert_state\":" + std::to_string(static_cast<int>(st)) +
                  ",\"opcode\":" + std::to_string(tag));
        query_and_log_last_async_err();
        // Drain in-flight command past kernel TDR so destructor never hits XRT SIGABRT
        if (st == ERT_CMD_STATE_RUNNING || st == ERT_CMD_STATE_NEW ||
            st == ERT_CMD_STATE_QUEUED  || st == ERT_CMD_STATE_TIMEOUT) {
            (void)r.wait(std::chrono::milliseconds(6000));
        }
        return false;
    }

    bool execute_full_elf_tick(double t_cpu_c, uint32_t pkg_power_mw, bool on_battery,
                               xrt::bo* override_in_bo, bool write_shm_out, uint32_t& out_disp_us) {
#if TALOS_HAS_XRT_ELF
        if (!elf_bo0_ || !elf_bo1_ || !elf_bo2_ || !elf_bo3_ || !init_run_ || !reusable_run_) return false;
        const uint64_t t0 = mono_now_ns();
        try {
            const int32_t warn_mC = on_battery ? 74000 : chassis_warn_mC_;
            const int32_t curr_mC = (t_cpu_c > 1.0 && t_cpu_c < 115.0)
                                        ? static_cast<int32_t>(std::llround(t_cpu_c * 1000.0))
                                        : 45000;
            const int32_t pwr_mW  = (pkg_power_mw > 0 && pkg_power_mw < 250000)
                                        ? static_cast<int32_t>(pkg_power_mw)
                                        : 35000;

            auto* in = elf_bo0_->map<TalosTelemetryIn*>();
            std::memset(in, 0, sizeof(*in));
            const uint32_t seq = ++elf_seq_id_;
            in->seq_id         = seq;
            in->flags          = needs_reseed_ ? TALOS_FLAG_RESEED : 0U;
            in->t_curr_mC      = curr_mC;
            in->t_warn_mC      = warn_mC;
            in->power_mW       = pwr_mW;
            in->ambient_mC     = 26000;
            in->dt_ms          = 100;
            in->coupling_k_q15 = 16384;

            if (needs_reseed_) {
                std::memcpy(elf_bo1_->map<void*>(), state_ckpt_, sizeof(state_ckpt_));
                elf_bo1_->sync(XCL_BO_SYNC_BO_TO_DEVICE);
            }

            // Populate bo2 (4096 B INT8 STDP traces + 2048 B BF16 Audit vectors) safely
            auto* b2 = elf_bo2_->map<uint8_t*>();
            std::memset(b2, 0, 8192);
            if (override_in_bo && override_in_bo->size() >= 4096) {
                const size_t copy_n = std::min<size_t>(override_in_bo->size(), 6144);
                std::memcpy(b2, override_in_bo->map<const void*>(), copy_n);
            } else if (write_shm_out && shm_in_ptr_ != nullptr && kTensorBytes > 64) {
                const size_t copy_n = std::min<size_t>(kTensorBytes - 64, 6144);
                std::memcpy(b2, static_cast<const uint8_t*>(shm_in_ptr_) + 64, copy_n);
            }
            // If Audit slice (bytes 4096..6143) is zeroed, seed neutral normalized BF16 baseline (p=1/512, log=0)
            bool audit_nonzero = false;
            const auto* aud_u16 = reinterpret_cast<const uint16_t*>(b2 + 4096);
            for (int i = 0; i < 64; ++i) {
                if (aud_u16[i] != 0) { audit_nonzero = true; break; }
            }
            if (!audit_nonzero) {
                auto* b2_bf16 = reinterpret_cast<uint16_t*>(b2 + 4096);
                for (int i = 0; i < 512; ++i) b2_bf16[i]       = 0x3B00u; // 1/512
                for (int i = 0; i < 512; ++i) b2_bf16[512 + i] = 0x0000u; // log_ratio = 0.0 -> KL = 0
            }

            elf_bo0_->sync(XCL_BO_SYNC_BO_TO_DEVICE);
            elf_bo2_->sync(XCL_BO_SYNC_BO_TO_DEVICE);

            xrt::run& active_run = needs_pdi_init_ ? *init_run_ : *reusable_run_;
            const auto wait_ms   = needs_pdi_init_ ? std::chrono::milliseconds(2500)
                                                   : std::chrono::milliseconds(500);
            active_run.start();
            if (!safe_wait_run(active_run, wait_ms, needs_pdi_init_ ? 0ULL : 5ULL)) {
                mpc_valid_      = false;
                mpc_brake_vote_ = 0;
                needs_pdi_init_ = true;
                needs_reseed_   = true;
                needs_recovery_ = true;
                return false;
            }

            elf_bo1_->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            elf_bo3_->sync(XCL_BO_SYNC_BO_FROM_DEVICE);

            std::memcpy(state_ckpt_, elf_bo1_->map<const void*>(), sizeof(state_ckpt_));
            const TalosAut2Out out = *elf_bo3_->map<const TalosAut2Out*>();
            out_disp_us = static_cast<uint32_t>((mono_now_ns() - t0) / 1000ULL);

            // Axiom 4 & 10: Fail-Closed AUT2 Integrity & Physical Bounds Gate
            const bool sane = (out.magic == TALOS_AUT2_MAGIC) &&
                              (out.seq_id == seq) &&
                              (out.checksum == talos_aut2_checksum(out)) &&
                              (out.t_pred_5s_mC >= 15000 && out.t_pred_5s_mC <= 115000) &&
                              (out.brake_hint <= 1000U);
            if (!sane) {
                log_.emit("WARN", "aut2_integrity_reject",
                          "\"magic\":" + std::to_string(out.magic) +
                          ",\"seq\":" + std::to_string(out.seq_id) +
                          ",\"exp_seq\":" + std::to_string(seq) +
                          ",\"t_pred_mC\":" + std::to_string(out.t_pred_5s_mC));
                mpc_valid_      = false;
                mpc_brake_vote_ = 0;
                return false;
            }

            // 2-Tick Persistence & 3C Hysteresis Predictive Brake Fusion (Monotonic Max-Clamp)
            if (out.t_pred_5s_mC > (warn_mC - 2000)) {
                ++mpc_over_ticks_;
            } else if (out.t_pred_5s_mC < (warn_mC - 5000)) {
                mpc_over_ticks_ = 0;
            }
            if (mpc_over_ticks_ >= 2 && out.brake_hint > 0U) {
                mpc_brake_vote_ = (out.brake_hint >= 650U || out.t_pred_5s_mC >= (warn_mC + 6000)) ? 2U : 1U;
            } else {
                mpc_brake_vote_ = 0U;
            }

            const bool was_init = needs_pdi_init_;
            last_aut2_      = out;
            mpc_valid_      = true;
            needs_pdi_init_ = false;
            needs_reseed_   = false;
            if (was_init) {
                log_.emit("INFO", "full_elf_pdi_initialized",
                          "\"disp_us\":" + std::to_string(out_disp_us) +
                          ",\"t_pred_5s_mC\":" + std::to_string(out.t_pred_5s_mC) +
                          ",\"brake_hint\":" + std::to_string(out.brake_hint) +
                          ",\"kuramoto_r_q15\":" + std::to_string(out.kuramoto_r_q15) +
                          ",\"stdp_net_delta\":" + std::to_string(out.stdp_net_delta) +
                          ",\"epistemic_kl_q15\":" + std::to_string(out.epistemic_kl_q15) +
                          ",\"cycles\":[" + std::to_string(out.mpc_cycles) + "," +
                          std::to_string(out.kuramoto_cycles) + "," +
                          std::to_string(out.stdp_cycles) + "," +
                          std::to_string(out.audit_cycles) + "]");
            }

            // Mirror verified AUT2 frame into SHM egress payload (bytes 64..end) only for IPC pulses
            if (write_shm_out && shm_out_ptr_ != nullptr && kTensorBytes > 64) {
                const size_t copy_n = std::min<size_t>(sizeof(TalosAut2Out), kTensorBytes - 64);
                std::memcpy(static_cast<uint8_t*>(shm_out_ptr_) + 64, &out, copy_n);
            }
            return true;
        } catch (const std::exception& e) {
            log_.emit("ERROR", "npu_elf_exec_exception", std::string("\"what\":\"") + e.what() + "\"");
            mpc_valid_      = false;
            mpc_brake_vote_ = 0;
            needs_pdi_init_ = true;
            needs_reseed_   = true;
            needs_recovery_ = true;
            return false;
        }
#else
        (void)t_cpu_c; (void)pkg_power_mw; (void)on_battery;
        (void)override_in_bo; (void)write_shm_out; (void)out_disp_us;
        return false;
#endif
    }

    void query_and_log_last_async_err() noexcept {
        if (accel_fd_ < 0) return;
        uint64_t err_buf[4] {};
        amdxdna_drm_get_array arr {};
        arr.param        = DRM_AMDXDNA_HW_LAST_ASYNC_ERR;
        arr.element_size = sizeof(err_buf);
        arr.num_element  = 1;
        arr.buffer       = reinterpret_cast<uint64_t>(err_buf);
        if (ioctl(accel_fd_, DRM_IOCTL_AMDXDNA_GET_ARRAY, &arr) == 0) {
            log_.emit("ERROR", "amdxdna_last_async_err",
                      "\"w0\":" + std::to_string(err_buf[0]) + ",\"w1\":" + std::to_string(err_buf[1]));
        }
    }
    void release_slot(ImportedDmabufSlot& s) noexcept {
        s.bo.reset();
        if (s.mapped && s.mapped != MAP_FAILED) munmap(s.mapped, s.size);
        if (s.gem_handle && accel_fd_ >= 0) {
            struct drm_gem_close gc { .handle = s.gem_handle, .pad = 0 };
            (void)ioctl(accel_fd_, DRM_IOCTL_GEM_CLOSE, &gc);
        }
        if (s.fd >= 0) close(s.fd);
        s = ImportedDmabufSlot {};
    }
    void release_all_dmabufs() noexcept {
        for (auto& s : slots_) release_slot(s);
        active_dmabuf_slot_.reset();
    }

    DiscoveredNpu info_;
    bool          exclusive_        = false;
    bool          exclusive_active_ = false;
    JsonLogger&   log_;
    int           accel_fd_         = -1;
    bool          bound_            = false;
    BinaryKind    active_kind_      = BinaryKind::Invalid;
    uint32_t      instr_words_      = 0;
    uint32_t      active_crc32_     = 0;
    int32_t       chassis_warn_mC_  = 78000;
    std::string   active_path_;
    void*         shm_in_ptr_       = nullptr;
    void*         shm_out_ptr_      = nullptr;

    // Full-ELF two-sequence recurrence & AUT2 MPC state
    bool          needs_pdi_init_   = true;
    bool          needs_reseed_     = true;
    bool          needs_recovery_   = false;
    bool          mpc_valid_        = false;
    uint32_t      elf_seq_id_       = 0;
    uint32_t      mpc_over_ticks_   = 0;
    uint32_t      mpc_miss_streak_  = 0;
    uint32_t      mpc_brake_vote_   = 0;
    alignas(64) uint8_t state_ckpt_[4096] {};
    TalosAut2Out  last_aut2_        {};

    // Declaration order guarantees reverse-order RAII destruction (device_ destroyed last)
    std::unique_ptr<xrt::device>     device_;
#if TALOS_HAS_XRT_ELF
    std::unique_ptr<xrt::elf>        elf_obj_;
#endif
    std::unique_ptr<xrt::hw_context> hw_ctx_;
    std::unique_ptr<xrt::kernel>     kernel_;
#if TALOS_HAS_XRT_ELF
    std::unique_ptr<xrt::ext::kernel> ext_kernel_init_;
    std::unique_ptr<xrt::ext::kernel> ext_kernel_step_;
    std::optional<xrt::bo>            elf_bo0_, elf_bo1_, elf_bo2_, elf_bo3_;
#endif
    std::unique_ptr<xrt::bo>  bo_instr_, bo_in_, bo_int1_, bo_tel_, bo_int2_, bo_out_;
    std::unique_ptr<xrt::run> init_run_, reusable_run_;
    std::array<ImportedDmabufSlot, kMaxImportedSlots> slots_ {};
    std::optional<size_t> active_dmabuf_slot_;
};

struct ModeProfile {
    std::string name        = "mechanic";
    double      soft_temp_c = 74.0;
    double      hard_temp_c = 84.0;
    double      soft_f      = 2.0;
    double      hard_f      = 4.5;
    uint32_t    tick_ms     = 100;
};

static ModeProfile make_profile(std::string_view mode) {
    ModeProfile p;
    p.name = std::string(mode);
    if (mode == "architect") {
        p.soft_temp_c = 78.0; p.hard_temp_c = 88.0; p.soft_f = 2.5; p.hard_f = 5.0; p.tick_ms = 50;
    } else if (mode == "dream-jit") {
        p.soft_temp_c = 70.0; p.hard_temp_c = 80.0; p.soft_f = 1.8; p.hard_f = 4.0; p.tick_ms = 100;
    } else if (mode == "thermal-cage") {
        p.soft_temp_c = 68.0; p.hard_temp_c = 76.0; p.soft_f = 1.5; p.hard_f = 3.5; p.tick_ms = 100;
    }
    return p;
}

class LatencyRing {
public:
    void push(uint32_t us) noexcept {
        ring_[idx_ & 1023U] = us;
        ++idx_;
        if (count_ < 1024) ++count_;
    }
    void percentiles(uint32_t& p50, uint32_t& p95, uint32_t& p99, uint32_t& mx) const noexcept {
        if (count_ == 0) { p50 = p95 = p99 = mx = 0; return; }
        std::array<uint32_t, 1024> tmp;
        std::copy_n(ring_.begin(), count_, tmp.begin());
        std::sort(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(count_));
        p50 = tmp[(count_ * 50) / 100];
        p95 = tmp[(count_ * 95) / 100];
        p99 = tmp[(count_ * 99) / 100];
        mx  = tmp[count_ - 1];
    }
private:
    std::array<uint32_t, 1024> ring_ {};
    size_t idx_ = 0, count_ = 0;
};

static int create_unix_server(const std::string& path, int type, mode_t mode) {
    std::error_code ec;
    fs::create_directories(fs::path(path).parent_path(), ec);
    unlink(path.c_str());
    int fd = socket(AF_UNIX, type | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;
    struct sockaddr_un addr {};
    addr.sun_family = AF_UNIX;
    if (path.size() >= sizeof(addr.sun_path)) { close(fd); return -1; }
    std::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
    if (bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) { close(fd); return -1; }
    chmod(path.c_str(), mode);
    if (type == SOCK_STREAM && listen(fd, 8) != 0) { close(fd); return -1; }
    return fd;
}

static void* open_shm_region(const char* name, size_t bytes, int& out_fd) {
    out_fd = shm_open(name, O_CREAT | O_RDWR | O_CLOEXEC, 0660);
    if (out_fd < 0) return MAP_FAILED;
    (void)fchmod(out_fd, 0660);
    struct stat st {};
    if (fstat(out_fd, &st) != 0 || static_cast<size_t>(st.st_size) < bytes) {
        if (ftruncate(out_fd, static_cast<off_t>(bytes)) != 0) {
            close(out_fd); out_fd = -1; return MAP_FAILED;
        }
    }
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, out_fd, 0);
    if (p == MAP_FAILED) { close(out_fd); out_fd = -1; }
    return p;
}

static void pin_brainstem_affinity() noexcept {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    long ncpu = sysconf(_SC_NPROCESSORS_CONF);
    for (int c : {12, 13, 28, 29}) {
        if (ncpu > 0 && c < static_cast<int>(ncpu)) CPU_SET(c, &cpuset);
    }
    if (CPU_COUNT(&cpuset) > 0) {
        (void)pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
    }
}

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);

    std::string mode_name  = "mechanic";
    std::string cortex_dir = "/var/lib/talos/cortex/current";
    std::string run_dir    = "/run/talos";
    std::string log_path   = "/var/lib/talos/npu_brainstem.jsonl";
    bool exclusive_ctx = false;
    bool selftest_only = false;
    std::optional<double> injected_temp;

    if (const char* env_c = getenv("TALOS_CORTEX_DIR"); env_c && env_c[0]) cortex_dir = env_c;
    if (const char* env_r = getenv("TALOS_RUN_DIR");    env_r && env_r[0]) run_dir    = env_r;

    for (int i = 1; i < argc; ++i) {
        std::string_view a(argv[i]);
        if      (a.starts_with("--mode="))        mode_name     = std::string(a.substr(7));
        else if (a.starts_with("--cortex-dir="))  cortex_dir    = std::string(a.substr(13));
        else if (a.starts_with("--run-dir="))     run_dir       = std::string(a.substr(10));
        else if (a.starts_with("--log="))         log_path      = std::string(a.substr(6));
        else if (a == "--exclusive")              exclusive_ctx = true;
        else if (a == "--selftest-only")          selftest_only = true;
        else if (a.starts_with("--inject-temp=")) injected_temp = std::stod(std::string(a.substr(14)));
    }

    JsonLogger log(log_path);
    ModeProfile profile = make_profile(mode_name);

    if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
        log.emit("WARN", "mlockall_failed", "\"errno\":" + std::to_string(errno));
    }
    pin_brainstem_affinity();

    BpfMmapBridge bpf;
    bool brake_ok = bpf.attach_brake(kBpfBrakePath);
    bool telem_ok = bpf.attach_telem(kBpfTelemPath);
    HardwareProprioceptor sensors;

    int fd_in = -1, fd_out = -1, fd_tel = -1;
    void* shm_in  = open_shm_region(kShmIngress,   kTensorBytes, fd_in);
    void* shm_out = open_shm_region(kShmEgress,    kTensorBytes, fd_out);
    void* shm_tel = open_shm_region(kShmTelemetry, kPageBytes,   fd_tel);
    if (shm_in == MAP_FAILED || shm_out == MAP_FAILED || shm_tel == MAP_FAILED) {
        log.emit("FATAL", "shm_init_failed", "\"errno\":" + std::to_string(errno));
        return 1;
    }
    auto* tel_shm_ptr = static_cast<BiophysicalState*>(shm_tel);

    void* tel_bo_page = nullptr;
    if (posix_memalign(&tel_bo_page, kPageBytes, kPageBytes) != 0 || !tel_bo_page) return 1;
    std::memset(tel_bo_page, 0, kPageBytes);

    auto npu_info = discover_strix_halo_npu();
    std::unique_ptr<NpuEngine> npu;
    bool degraded_sensor_only = false;

    if (npu_info) {
        log.emit("INFO", "npu_discovered",
                 "\"accel\":\"" + npu_info->accel_path + "\",\"bdf\":\"" + npu_info->bdf +
                 "\",\"iommu\":\"" + npu_info->iommu_type + "\",\"pmf_amdi0105\":" +
                 (npu_info->pmf_amdi0105_bound ? "true" : "false"));
        try {
            npu = std::make_unique<NpuEngine>(*npu_info, exclusive_ctx, log);
            fs::path elf_p = fs::path(cortex_dir) / "cortex.elf";
            fs::path xcl_p = fs::path(cortex_dir) / "cortex.xclbin";
            fs::path ins_p = fs::path(cortex_dir) / "insts.bin";
            fs::path chosen = fs::exists(elf_p) ? elf_p : xcl_p;
            auto vbin = load_and_validate_binary(chosen, ins_p);
            if (vbin.kind != BinaryKind::Invalid && npu->bind_validated(vbin, shm_in, shm_out, tel_bo_page)) {
                log.emit("INFO", "npu_context_bound",
                         "\"binary\":\"" + vbin.path + "\",\"crc32\":" + std::to_string(vbin.crc32));
            } else {
                degraded_sensor_only = true;
                log.emit("WARN", "npu_degraded_sensor_only", "\"reason\":\"" + vbin.error + "\"");
            }
        } catch (const std::exception& e) {
            degraded_sensor_only = true;
            log.emit("WARN", "npu_init_degraded", std::string("\"what\":\"") + e.what() + "\"");
        }
    } else {
        degraded_sensor_only = true;
        log.emit("WARN", "npu_absent_sensor_only", "\"msg\":\"No 1022:17f0 amdxdna device; thermal guard active\"");
    }

    if (selftest_only) {
        uint32_t disp_us = 0;
        BiophysicalState st {};
        st.npu_ext.abi_magic = kAbiMagic;
        bool ok = (!degraded_sensor_only && npu && npu->execute_pulse(3, st, tel_bo_page, nullptr, disp_us));
        log.emit(ok ? "INFO" : "ERROR", "selftest_result",
                 std::string("\"ok\":") + (ok ? "true" : "false") +
                 ",\"disp_us\":" + std::to_string(disp_us) +
                 ",\"bpf_brake\":" + (brake_ok ? "true" : "false") +
                 ",\"bpf_telem\":" + (telem_ok ? "true" : "false"));
        npu.reset();
        munmap(shm_in, kTensorBytes); munmap(shm_out, kTensorBytes); munmap(shm_tel, kPageBytes);
        close(fd_in); close(fd_out); close(fd_tel);
        free(tel_bo_page);
        return ok ? 0 : 2;
    }

    int epfd       = epoll_create1(EPOLL_CLOEXEC);
    int evfd_pulse = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    int tfd        = timerfd_create(CLOCK_MONOTONIC, TFD_NONBLOCK | TFD_CLOEXEC);
    struct itimerspec its {};
    its.it_interval.tv_sec  = profile.tick_ms / 1000;
    its.it_interval.tv_nsec = (profile.tick_ms % 1000) * 1'000'000L;
    its.it_value = its.it_interval;
    timerfd_settime(tfd, 0, &its, nullptr);

    sigset_t mask;
    sigemptyset(&mask);
    sigaddset(&mask, SIGINT);
    sigaddset(&mask, SIGTERM);
    sigaddset(&mask, SIGHUP);
    sigprocmask(SIG_BLOCK, &mask, nullptr);
    int sfd = signalfd(-1, &mask, SFD_NONBLOCK | SFD_CLOEXEC);

    int ctl_fd      = create_unix_server(run_dir + "/npu_ctl.sock",      SOCK_STREAM, 0660);
    int dmabuf_fd   = create_unix_server(run_dir + "/npu_dmabuf.sock",   SOCK_STREAM, 0660);
    int doorbell_fd = create_unix_server(run_dir + "/npu_doorbell.sock", SOCK_DGRAM,  0660);

    auto ep_add = [&](int fd, uint32_t ev) {
        if (fd < 0) return;
        struct epoll_event e {};
        e.events  = ev;
        e.data.fd = fd;
        epoll_ctl(epfd, EPOLL_CTL_ADD, fd, &e);
    };
    ep_add(evfd_pulse,  EPOLLIN);
    ep_add(tfd,         EPOLLIN);
    ep_add(sfd,         EPOLLIN);
    ep_add(ctl_fd,      EPOLLIN);
    ep_add(dmabuf_fd,   EPOLLIN);
    ep_add(doorbell_fd, EPOLLIN);

    BiophysicalState state {};
    (void)read_telemetry_seqlock(tel_shm_ptr, state);
    state.npu_ext.abi_magic = kAbiMagic;

    LatencyRing lat_ring;
    uint64_t tick_idx = 0, cycle_count = 0, last_req_gen = 0, last_brake_change_ns = 0;
    uint32_t current_brake = 0, cool_ticks = 0, slow_dispatch_streak = 0, last_disp_us = 0;
    uint64_t last_tier1_recovery_ns = 0;
    uint32_t tier1_recovery_streak  = 0;
    double   last_free_energy = 0.0;
    bool     paused_for_sleep = false;

    sd_notify_msg("READY=1\nSTATUS=Talos NPU Brainstem v19.2 Full-ELF 2-col active");
    log.emit("INFO", "brainstem_ready",
             "\"mode\":\"" + profile.name + "\",\"bpf_brake\":" + (brake_ok ? "true" : "false") +
             ",\"bpf_telem\":" + (telem_ok ? "true" : "false"));

    auto process_synapse_pulse = [&]() {
        if (paused_for_sleep || degraded_sensor_only || !npu || !npu->is_bound()) return;
        auto* hdr = static_cast<SynapsePacketHeader*>(shm_in);
        uint64_t req_gen = std::atomic_ref<uint64_t>(hdr->req_gen).load(std::memory_order_acquire);
        uint32_t opcode  = hdr->opcode;
        if (req_gen != 0) {
            if (req_gen <= last_req_gen) return;
            uint64_t now = mono_now_ns();
            if (hdr->submit_ts_ns > 0 && now > hdr->submit_ts_ns && (now - hdr->submit_ts_ns) > 500'000'000ULL) {
                log.emit("WARN", "stale_pulse_dropped", "\"req_gen\":" + std::to_string(req_gen));
                last_req_gen = req_gen;
                return;
            }
        }
        last_req_gen = req_gen;
        if (opcode == 0) opcode = 3;

        uint32_t disp_us = 0;
        bool ok = npu->execute_pulse(opcode, state, tel_bo_page, npu->active_dmabuf_bo(), disp_us);
        if (ok) {
            last_disp_us = disp_us;
            lat_ring.push(disp_us);
            ++cycle_count;
            if (disp_us > 50'000) {
                if (++slow_dispatch_streak >= 3) {
                    log.emit("WARN", "io_page_fault_anomaly", "\"disp_us\":" + std::to_string(disp_us));
                    state.ebpf_taint_mask |= 0x04U;
                }
            } else {
                slow_dispatch_streak = 0;
            }
            auto* out_hdr = static_cast<SynapsePacketHeader*>(shm_out);
            out_hdr->nonce = hdr->nonce;
            std::atomic_ref<uint64_t>(out_hdr->req_gen).store(req_gen, std::memory_order_release);
        } else {
            log.emit("WARN", "npu_tier1_recovery", "\"msg\":\"Reloading last-known-good binary\"");
            fs::path elf_p = fs::path(cortex_dir) / "cortex.elf";
            fs::path xcl_p = fs::path(cortex_dir) / "cortex.xclbin";
            auto vbin = load_and_validate_binary(fs::exists(elf_p) ? elf_p : xcl_p, fs::path(cortex_dir) / "insts.bin");
            if (vbin.kind == BinaryKind::Invalid || !npu->bind_validated(vbin, shm_in, shm_out, tel_bo_page)) {
                degraded_sensor_only = true;
            }
        }
    };

    auto execute_canary_hotswap = [&](const fs::path& candidate_dir) -> bool {
        if (!npu) return false;
        fs::path c_elf = candidate_dir / "cortex.elf";
        fs::path c_xcl = candidate_dir / "cortex.xclbin";
        fs::path c_ins = candidate_dir / "insts.bin";
        auto cand = load_and_validate_binary(fs::exists(c_elf) ? c_elf : c_xcl, c_ins);
        if (cand.kind == BinaryKind::Invalid) {
            log.emit("ERROR", "hotswap_validate_fail", "\"err\":\"" + cand.error + "\"");
            return false;
        }
        fs::path prev_elf = fs::path(cortex_dir) / "cortex.elf";
        fs::path prev_xcl = fs::path(cortex_dir) / "cortex.xclbin";
        auto prev_bin = load_and_validate_binary(fs::exists(prev_elf) ? prev_elf : prev_xcl,
                                                 fs::path(cortex_dir) / "insts.bin");
        uint32_t canary_us = 0;
        bool bound     = npu->bind_validated(cand, shm_in, shm_out, tel_bo_page);
        bool canary_ok = bound && npu->execute_pulse(3, state, tel_bo_page, nullptr, canary_us);
        if (canary_ok) {
            cortex_dir = candidate_dir.string();
            degraded_sensor_only = false;
            log.emit("INFO", "hotswap_committed",
                     "\"dir\":\"" + cortex_dir + "\",\"canary_us\":" + std::to_string(canary_us));
            return true;
        }
        log.emit("ERROR", "hotswap_canary_failed_rollback", "\"dir\":\"" + candidate_dir.string() + "\"");
        if (prev_bin.kind != BinaryKind::Invalid) {
            (void)npu->bind_validated(prev_bin, shm_in, shm_out, tel_bo_page);
        }
        return false;
    };

    bool running = true;
    std::array<struct epoll_event, 16> events {};
    while (running) {
        int nfds = epoll_wait(epfd, events.data(), static_cast<int>(events.size()), 1000);
        if (nfds < 0) {
            if (errno == EINTR) continue;
            break;
        }
        for (int i = 0; i < nfds; ++i) {
            int fd = events[i].data.fd;
            if (fd == sfd) {
                struct signalfd_siginfo si {};
                if (read(sfd, &si, sizeof(si)) == sizeof(si)) {
                    log.emit("INFO", "signal_shutdown", "\"signo\":" + std::to_string(si.ssi_signo));
                }
                running = false;
            } else if (fd == tfd) {
                uint64_t expirations = 0;
                (void)read(tfd, &expirations, sizeof(expirations));
                ++tick_idx;

                SensorSnapshot   s  = sensors.sample(tick_idx, injected_temp);
                TalosTelemBpfMap bt = bpf.read_telem();

                constexpr double mu_t  = 65.0;
                constexpr double var_t = 50.0;
                double dt_over = std::max(0.0, s.t_cpu_c - mu_t);
                // Wave 20A-4: Smooth derivative ramp over [65.0, 72.0] C above mu_t;
                // eliminates the 58.0 C step cliff that false-tripped HARD_BRAKE at 58.125 C.
                double deriv_ramp = std::clamp((s.t_cpu_c - mu_t) / 7.0, 0.0, 1.0);
                double dpos       = deriv_ramp * std::max(0.0, s.dT_dt);
                double F       = (dt_over * dt_over) / (2.0 * var_t) +
                                 0.5 * (dpos * dpos) +
                                 0.15 * s.psi_mem_avg10 +
                                 (s.fan_stall ? 6.0 : 0.0);
                last_free_energy = F;

                uint32_t target_brake = current_brake;
                const uint64_t now_ns = mono_now_ns();
                const uint64_t elapsed_ms = (now_ns - last_brake_change_ns) / 1'000'000ULL;

                if (s.fan_stall || s.t_cpu_c >= profile.hard_temp_c ||
                    (s.t_cpu_c >= profile.soft_temp_c && F >= profile.hard_f)) {
                    target_brake = 2;
                    cool_ticks   = 0;
                } else if (F >= profile.soft_f || s.t_cpu_c >= profile.soft_temp_c) {
                    if (current_brake < 2 || (elapsed_ms >= 3000 && s.t_cpu_c <= (profile.hard_temp_c - 9.0) && s.dT_dt <= 0.0)) {
                        target_brake = 1;
                    }
                    cool_ticks = 0;
                } else {
                    if (current_brake == 2 && elapsed_ms >= 3000 && s.t_cpu_c <= (profile.hard_temp_c - 9.0) && s.dT_dt <= 0.0) {
                        if (++cool_ticks >= 10) { target_brake = 1; cool_ticks = 0; }
                    } else if (current_brake == 1 && elapsed_ms >= 2000 && s.t_cpu_c <= (profile.soft_temp_c - 6.0) && F <= 1.0) {
                        if (++cool_ticks >= 10) { target_brake = 0; cool_ticks = 0; }
                    }
                }

                if (!paused_for_sleep && !degraded_sensor_only && npu &&
                    ((npu->is_bound() && npu->is_elf_mode()) || tier1_recovery_streak > 0)) {
                    bool do_recover = !npu->is_bound() || npu->needs_recovery();
                    if (!do_recover) {
                        uint32_t aut_us = 0;
                        TalosAut2Out aut_out {};
                        if (npu->dispatch_autonomic_tick(s.t_cpu_c, s.pkg_power_mw, s.on_battery, aut_us, aut_out)) {
                            tier1_recovery_streak = 0;
                            last_disp_us = aut_us;
                            lat_ring.push(aut_us);
                            ++cycle_count;
                            state.kuramoto_r = static_cast<double>(aut_out.kuramoto_r_q15) / 32767.0;
                            state.projected_constraint_deviation[0] =
                                static_cast<float>(aut_out.t_pred_5s_mC - (s.on_battery ? 74000 : npu->chassis_warn_mC())) * 0.001f;
                            // Axiom 10: Monotonic max-clamp (MPC can tighten proactively, never loosen reactive clamp)
                            target_brake = std::max(target_brake, npu->mpc_brake_vote());
                        } else {
                            do_recover = npu->needs_recovery();
                        }
                    }
                    if (do_recover) {
                        // Axiom 8 & 10: Never reuse a kernel-invalidated xrt::hw_context (CVE-2026-99485);
                        // enforce rate-limited reverse-order teardown + Tier-1 rebind with zero log spam.
                        if (tier1_recovery_streak >= 5) {
                            degraded_sensor_only = true;
                            npu->teardown_context();
                            log.emit("ERROR", "npu_tier1_exhausted_sensor_only",
                                     "\"attempts\":" + std::to_string(tier1_recovery_streak));
                        } else if ((now_ns - last_tier1_recovery_ns) >= 2'000'000'000ULL) {
                            last_tier1_recovery_ns = now_ns;
                            ++tier1_recovery_streak;
                            log.emit("WARN", "npu_tier1_recovery_autonomic",
                                     "\"attempt\":" + std::to_string(tier1_recovery_streak) +
                                     ",\"msg\":\"Tearing down poisoned hw_ctx and rebinding Full-ELF\"");
                            fs::path elf_p = fs::path(cortex_dir) / "cortex.elf";
                            fs::path xcl_p = fs::path(cortex_dir) / "cortex.xclbin";
                            auto vbin = load_and_validate_binary(
                                fs::exists(elf_p) ? elf_p : xcl_p, fs::path(cortex_dir) / "insts.bin");
                            if (vbin.kind == BinaryKind::Invalid ||
                                !npu->bind_validated(vbin, shm_in, shm_out, tel_bo_page)) {
                                log.emit("ERROR", "npu_tier1_rebind_failed",
                                         "\"attempt\":" + std::to_string(tier1_recovery_streak));
                            }
                        }
                    }
                }
            if (target_brake != current_brake) {
                    bool releasing = (target_brake < current_brake);
                    current_brake        = target_brake;
                    last_brake_change_ns = now_ns;
                    (void)bpf.set_npu_brake_vote(current_brake, releasing);
                    log.emit(current_brake == 2 ? "CRITICAL" : "WARN", "thermal_brake_transition",
                             "\"brake\":" + std::to_string(current_brake) +
                             ",\"F\":" + std::to_string(F) +
                             ",\"t_cpu\":" + std::to_string(s.t_cpu_c) +
                             ",\"dT_dt\":" + std::to_string(s.dT_dt) +
                             ",\"fan_stall\":" + (s.fan_stall ? "true" : "false"));
                    if (current_brake == 2) {
                        if (std::ifstream pf(run_dir + "/talos_daemon.pid"); pf) {
                            pid_t pid = 0;
                            if (pf >> pid && pid > 1) kill(pid, SIGRTMIN);
                        }
                    }
                } else if (tick_idx % 10 == 0) {
                    (void)bpf.set_npu_brake_vote(current_brake, false);
                }

                double raw_tok = 100.0 - 8.0 * std::max(0.0, s.t_cpu_c - 64.0) - 15.0 * dpos;
                uint8_t tok = (current_brake == 2) ? 0
                            : (current_brake == 1) ? 15
                            : static_cast<uint8_t>(std::clamp(raw_tok, 15.0, 100.0));

                state.t_cpu                 = s.t_cpu_c;
                state.dT_dt                 = s.dT_dt;
                state.thermal_state         = static_cast<uint8_t>(current_brake);
                state.ebpf_psi_mem_some_us  = s.psi_mem_some_us;
                state.ebpf_psi_cpu_some_us  = s.psi_cpu_some_us;
                state.ebpf_sched_max_lat_ns = bt.ebpf_sched_max_lat_ns;
                state.ebpf_kfd_evictions    = bt.ebpf_bo_moves;
                state.ebpf_gtt_used_mb      = s.gtt_used_mb;
                state.ebpf_cma_free_mb      = s.cma_free_mb;
                state.ebpf_pkg_power_mw     = s.pkg_power_mw;
                if (s.fan_stall) state.ebpf_taint_mask |= 0x01U;

                if (tick_idx % 10 == 0) {
                    uint32_t p50, p95, p99, mx;
                    lat_ring.percentiles(p50, p95, p99, mx);
                    state.npu_ext.npu_p99_disp_us = p99;
                    if (npu) {
                        state.ebpf_npu_active_cols     = npu->query_active_cols();
                        state.npu_ext.npu_power_mode   = npu->query_power_mode();
                        state.npu_ext.npu_binary_crc32 = npu->active_crc32();
                    }
                }
                state.npu_ext.npu_cycle_count   = cycle_count;
                state.npu_ext.npu_last_disp_us  = last_disp_us;
                state.npu_ext.npu_free_energy   = static_cast<float>(F);
                state.npu_ext.npu_brake_vote    = static_cast<uint8_t>(current_brake);
                state.npu_ext.npu_thermal_token = tok;
                state.npu_ext.npu_health_flags  = static_cast<uint8_t>(
                    (npu && npu->is_bound() ? 1U : 0U) |
                    (brake_ok ? 2U : 0U) |
                    (telem_ok ? 4U : 0U) |
                    (degraded_sensor_only ? 8U : 0U));
                state.npu_ext.abi_magic = kAbiMagic;
                write_telemetry_seqlock(tel_shm_ptr, state);

                if (tick_idx % 30 == 0) sd_notify_msg("WATCHDOG=1");
            } else if (fd == evfd_pulse) {
                uint64_t cnt = 0;
                (void)read(evfd_pulse, &cnt, sizeof(cnt));
                process_synapse_pulse();
            } else if (fd == doorbell_fd) {
                char dbuf[64];
                while (recv(doorbell_fd, dbuf, sizeof(dbuf), MSG_DONTWAIT) > 0) {}
                process_synapse_pulse();
            } else if (fd == dmabuf_fd) {
                int cfd = accept4(dmabuf_fd, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
                if (cfd >= 0) {
                    uint32_t slot_id = 0;
                    struct iovec iov { .iov_base = &slot_id, .iov_len = sizeof(slot_id) };
                    alignas(struct cmsghdr) char cbuf[CMSG_SPACE(sizeof(int) * 4)] {};
                    struct msghdr msg {};
                    msg.msg_iov        = &iov;
                    msg.msg_iovlen     = 1;
                    msg.msg_control    = cbuf;
                    msg.msg_controllen = sizeof(cbuf);
                    struct pollfd pfd { .fd = cfd, .events = POLLIN, .revents = 0 };
                    int prc = 0;
                    do { prc = poll(&pfd, 1, 25); } while (prc < 0 && errno == EINTR);
                    ssize_t r = (prc > 0 && (pfd.revents & (POLLIN | POLLHUP)))
                        ? recvmsg(cfd, &msg, MSG_CMSG_CLOEXEC)
                        : -1;
                    if (r >= 0) {
                        bool truncated = (msg.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) != 0;
                        for (struct cmsghdr* cm = CMSG_FIRSTHDR(&msg); cm; cm = CMSG_NXTHDR(&msg, cm)) {
                            if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS) {
                                size_t nfd = (cm->cmsg_len - CMSG_LEN(0)) / sizeof(int);
                                const int* fds = reinterpret_cast<const int*>(CMSG_DATA(cm));
                                for (size_t k = 0; k < nfd; ++k) {
                                    if (truncated || k > 0 || !npu) close(fds[k]);
                                    else (void)npu->import_dmabuf_fd(fds[k], slot_id);
                                }
                            }
                        }
                    }
                    close(cfd);
                }
            } else if (fd == ctl_fd) {
                int cfd = accept4(ctl_fd, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
                if (cfd >= 0) {
                    char cmd[512] {};
                    struct pollfd pfd { .fd = cfd, .events = POLLIN, .revents = 0 };
                    int prc = 0;
                    do { prc = poll(&pfd, 1, 25); } while (prc < 0 && errno == EINTR);
                    ssize_t n = (prc > 0 && (pfd.revents & (POLLIN | POLLHUP)))
                        ? recv(cfd, cmd, sizeof(cmd) - 1, 0)
                        : -1;
                    std::string reply = "{\"ok\":false}\n";
                    if (n > 0) {
                        std::string_view sv(cmd, static_cast<size_t>(n));
                        while (!sv.empty() && (sv.back() == '\n' || sv.back() == '\r')) sv.remove_suffix(1);
                        uint32_t p50, p95, p99, mx;
                        lat_ring.percentiles(p50, p95, p99, mx);
                        if (sv == "status" || sv == "metrics") {
                            TalosTelemBpfMap bt = bpf.read_telem();
                            std::ostringstream oss;
                            oss << "{\"ok\":true,\"mode\":\"" << profile.name
                                << "\",\"bdf\":\"" << (npu_info ? npu_info->bdf : "none")
                                << "\",\"bound\":" << ((npu && npu->is_bound()) ? "true" : "false")
                                << ",\"degraded\":" << (degraded_sensor_only ? "true" : "false")
                                << ",\"bpf_brake\":" << (brake_ok ? "true" : "false")
                                << ",\"bpf_telem\":" << (telem_ok ? "true" : "false")
                                << ",\"active_cols\":" << state.ebpf_npu_active_cols
                                << ",\"power_mode\":" << static_cast<int>(state.npu_ext.npu_power_mode)
                                << ",\"t_cpu_c\":" << state.t_cpu
                                << ",\"dT_dt\":" << state.dT_dt
                                << ",\"free_energy\":" << last_free_energy
                                << ",\"brake_vote\":" << current_brake
                                << ",\"thermal_token\":" << static_cast<int>(state.npu_ext.npu_thermal_token)
                                << ",\"cycles\":" << cycle_count
                                << ",\"ebpf_npu_jobs\":" << bt.ebpf_npu_jobs
                                << ",\"binary_kind\":\"" << ((npu && npu->is_elf_mode()) ? "elf" : "xclbin") << "\""
                                << ",\"access_mode\":\"" << ((npu && npu->is_exclusive()) ? "exclusive" : "shared") << "\""
                                << ",\"mpc_valid\":" << ((npu && npu->mpc_valid()) ? "true" : "false")
                                << ",\"t_pred_5s_mC\":" << (npu ? npu->last_aut2().t_pred_5s_mC : 0)
                                << ",\"mpc_brake_hint\":" << (npu ? npu->last_aut2().brake_hint : 0U)
                                << ",\"kuramoto_r_q15\":" << (npu ? npu->last_aut2().kuramoto_r_q15 : 0)
                                << ",\"stdp_net_delta\":" << (npu ? npu->last_aut2().stdp_net_delta : 0)
                                << ",\"epistemic_kl_q15\":" << (npu ? npu->last_aut2().epistemic_kl_q15 : 0)
                                << ",\"tile_cycles\":{\"mpc\":" << (npu ? npu->last_aut2().mpc_cycles : 0U)
                                << ",\"kura\":" << (npu ? npu->last_aut2().kuramoto_cycles : 0U)
                                << ",\"stdp\":" << (npu ? npu->last_aut2().stdp_cycles : 0U)
                                << ",\"audit\":" << (npu ? npu->last_aut2().audit_cycles : 0U) << "}"
                                << ",\"ebpf_npu_irqs\":" << bt.ebpf_npu_irqs
                                << ",\"lat_us\":{\"p50\":" << p50 << ",\"p95\":" << p95
                                << ",\"p99\":" << p99 << ",\"max\":" << mx << "}}\n";
                            reply = oss.str();
                        } else if (sv.starts_with("mode ")) {
                            profile = make_profile(sv.substr(5));
                            its.it_interval.tv_sec  = profile.tick_ms / 1000;
                            its.it_interval.tv_nsec = (profile.tick_ms % 1000) * 1'000'000L;
                            its.it_value = its.it_interval;
                            timerfd_settime(tfd, 0, &its, nullptr);
                            reply = "{\"ok\":true,\"mode\":\"" + profile.name + "\"}\n";
                        } else if (sv.starts_with("hotswap ")) {
                            bool hs = execute_canary_hotswap(std::string(sv.substr(8)));
                            reply = std::string("{\"ok\":") + (hs ? "true" : "false") + "}\n";
                        } else if (sv == "validate") {
                            uint32_t dus = 0;
                            bool ok = (npu && npu->execute_pulse(3, state, tel_bo_page, nullptr, dus));
                            reply = std::string("{\"ok\":") + (ok ? "true" : "false") +
                                    ",\"disp_us\":" + std::to_string(dus) + "}\n";
                        } else if (sv == "suspend") {
                            paused_for_sleep = true;
                            if (npu) npu->teardown_context();
                            reply = "{\"ok\":true,\"state\":\"suspended\"}\n";
                        } else if (sv == "resume") {
                            paused_for_sleep = false;
                            bool ok = execute_canary_hotswap(cortex_dir);
                            reply = std::string("{\"ok\":") + (ok ? "true" : "false") + ",\"state\":\"resumed\"}\n";
                        } else if (sv.starts_with("inject-temp ")) {
                            std::string_view arg = sv.substr(12);
                            if (arg == "clear") injected_temp.reset();
                            else injected_temp = std::stod(std::string(arg));
                            reply = "{\"ok\":true}\n";
                        }
                    }
                    (void)send(cfd, reply.data(), reply.size(), MSG_NOSIGNAL);
                    close(cfd);
                }
            }
        }
    }

    sd_notify_msg("STOPPING=1");
    if (state.t_cpu < 72.0) (void)bpf.set_npu_brake_vote(0, true);
    else                    (void)bpf.set_npu_brake_vote(1, false);

    close(epfd); close(evfd_pulse); close(tfd); close(sfd);
    if (ctl_fd >= 0) close(ctl_fd);
    if (dmabuf_fd >= 0) close(dmabuf_fd);
    if (doorbell_fd >= 0) close(doorbell_fd);
    munmap(shm_in, kTensorBytes); munmap(shm_out, kTensorBytes); munmap(shm_tel, kPageBytes);
    close(fd_in); close(fd_out); close(fd_tel);
    free(tel_bo_page);
    return 0;
}
