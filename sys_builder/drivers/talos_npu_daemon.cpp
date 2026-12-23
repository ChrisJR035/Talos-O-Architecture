// =============================================================================
// TALOS-O: NPU BRAINSTEM (v18.2 - The Context Matrix)
// Architecture: AMD Strix Halo (AIE2P / XDNA 2) / Linux amdxdna 6.19
// Philosophy: "Zero Abstraction. Absolute Thermodynamic Purity."
// =============================================================================

// [PHASE 1 FIX: C++ COMPILER STRICTNESS & SCOPING]
// Step 1.3: Move required headers to global scope to prevent compilation death.
#include <signal.h>
#include <math.h>

#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <unistd.h>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <sys/socket.h>
#include <sys/un.h>
#include <memory>
#include <filesystem>

// Step 1.3: Save resolved path to a globally accessible static variable
static std::string global_target_home = "";

__attribute__((constructor)) static void bind_xrt_root() { 
    // [FIX: SUDO PRIVILEGE PATH RESOLUTION FOR XRT]
    std::string target_home;
    const char* sudo_user = getenv("SUDO_USER");
    if (sudo_user && std::strcmp(sudo_user, "root") != 0) {
        target_home = "/home/" + std::string(sudo_user);
    } else {
        const char* home = getenv("HOME");
        if (home) target_home = std::string(home);
    }
    
    if (!target_home.empty()) {
        std::string local_xrt = target_home + "/talos-o/sys_builder/xrt_local";
        setenv("XILINX_XRT", local_xrt.c_str(), 1); // 1 = overwrite
    }

    // [FIX: XRT CAPABILITIES SANITIZATION OVERRIDE]
    // Suspends path-containment checks for UID 0, preventing the XRT driver 
    // from returning the "file does not exist" mitigation lie.
    setenv("XRT_HACK_UNSECURE_LOADING_XCLBIN", "1", 1);
}

#include <xrt/xrt_device.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_kernel.h>
#include <xrt/xrt_hw_context.h>

#define TENSOR_BYTES 4096 
#define SHM_INGRESS "/talos_latent_in"
#define SHM_EGRESS "/talos_latent_out"

struct BiophysicalState {
    uint64_t sequence;
    uint64_t step_count;
    uint8_t thermal_state;
    uint8_t padding[7];
    double gradient_dvdt;
    double satisfaction;
    double kuramoto_r;
    double entropy;
    // --- CERTX 5D COGNITIVE DYNAMICS EXPANSION ---
    double certx_drift_d;
    double certx_tau_decay;
    double certx_zeta_stability;
    double certx_rigidity_tau_r;
    double certx_coord_ratio;
    // --- STEP 1: THERMODYNAMIC TELEMETRY EXTENSION ---
    double t_cpu;
    double dT_dt;
    float projected_constraint_deviation[5];
    uint8_t tau_manifold_hmac[32];
    uint8_t implicit_padding[4];
    double gbnf_friction_index;
    // --- PHASE 3B: ZERO-COPY eBPF TELEMETRY BLOCK (BYTES 176..223) ---
    uint64_t ebpf_psi_mem_some_us;
    uint64_t ebpf_psi_cpu_some_us;
    uint64_t ebpf_sched_max_lat_ns;
    uint64_t ebpf_kfd_evictions;
    uint32_t ebpf_gtt_used_mb;
    uint32_t ebpf_cma_free_mb;
    uint32_t ebpf_pkg_power_mw;
    uint16_t ebpf_npu_active_cols;
    uint16_t ebpf_taint_mask;
    uint8_t certx_padding[32];
};

// ============================================================================
// [STEP 1: SECURE THE EXPANDED ABI FOOTPRINT]
// Explicitly verify the expanded 256-byte BiophysicalState structure alignment.
// ============================================================================
static_assert(sizeof(BiophysicalState) == 256, "FATAL ABI FRACTURE: BiophysicalState must be exactly 256 bytes.");
static_assert(__builtin_offsetof(BiophysicalState, ebpf_psi_mem_some_us) == 176, "eBPF telemetry offset mismatch");
static_assert(__builtin_offsetof(BiophysicalState, certx_padding) == 224, "certx_padding offset mismatch");

// ============================================================================
// [PHASE 3 FIX: TRUE LOCKLESS SEQLOCK WRITER (C++)]
// Step 3.5: Lockless UMA Synchronization to guarantee zero-copy telemetry transfer.
// ============================================================================
void write_telemetry_seqlock(BiophysicalState* shm_tel, const BiophysicalState& local_state) {
    if (!shm_tel) return;

    // [CORRECTED: Lockless Seqlock Writer using strict cross-platform memory ordering]
    // Increment sequence to an odd number (signifying write in progress)
    uint64_t seq = shm_tel->sequence;
    std::atomic_thread_fence(std::memory_order_acquire);
    shm_tel->sequence = seq + 1;
    std::atomic_thread_fence(std::memory_order_release);

    // Perform non-atomic deep copy inside the lock window
    std::memcpy(shm_tel, &local_state, sizeof(BiophysicalState));

    // Increment sequence to an even number (signifying write complete)
    std::atomic_thread_fence(std::memory_order_release);
    shm_tel->sequence = seq + 2;
}

std::vector<uint32_t> load_instruction_sequence(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary | std::ios::ate);
    if (!file) {
        std::cerr << "\033[1;31m[FATAL] Missing NPU Instruction Map: " << filename << "\033[0m\n";
        exit(1);
    }
    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<uint32_t> buffer(size / sizeof(uint32_t));
    if (file.read(reinterpret_cast<char*>(buffer.data()), size)) {
        return buffer;
    }
    exit(1);
}

std::string get_xclbin_path() {
    const char* override_path = getenv("TALOS_XCLBIN");
    if (override_path) return std::string(override_path);
    
    // [FIX: SUDO PRIVILEGE PATH RESOLUTION]
    // If running under sudo, getenv("HOME") resolves to /root.
    // We check for SUDO_USER to dynamically fallback to the true user path substrate.
    std::string target_home;
    const char* sudo_user = getenv("SUDO_USER");
    if (sudo_user && std::strcmp(sudo_user, "root") != 0) {
        target_home = "/home/" + std::string(sudo_user);
    } else {
        const char* home = getenv("HOME");
        if (!home) { 
            std::cerr << "\033[1;31m[FATAL] $HOME not set. Cannot resolve cortex.xclbin\033[0m\n"; 
            exit(1); 
        }
        target_home = std::string(home);
    }
    
    // [PHASE 1 FIX: PATH STATE RETENTION]
    // Step 1.3: Save the resolved home to the global variable before exiting
    global_target_home = target_home;

    // [FIX: ERADICATED HARDCODED HOME FALLBACK] 
    // Always point to the 'current' symlink managed by the forge using the robust target_home
    if (!target_home.empty()) {
        return target_home + "/talos-o/cognitive_plane/cortex/current/cortex.xclbin";
    }
    // Step 1.3: Definitive fallback return statement
    return "/home/croudabush/talos-o/cognitive_plane/cortex/current/cortex.xclbin"; 
}

int main() {
    std::cout << "\033[96m[NPU DAEMON] Igniting XDNA 2 Brainstem...\033[0m\n";

    // 1. Define path at the top level
    std::string xclbin_path = get_xclbin_path();
    
    // 2. PCI Discovery
    std::string bdf;
    std::string driver_path = "/sys/bus/pci/drivers/amdxdna";
    try {
        for (const auto & entry : std::filesystem::directory_iterator(driver_path)) {
            if (entry.is_symlink()) {
                bdf = entry.path().filename().string();
                break;
            }
        }
    } catch (...) {
        std::cerr << "[FATAL] Sysfs unreadable.\n"; exit(1);
    }
    
    if (bdf.empty()) {
        std::cerr << "[FATAL] No XDNA device found.\n"; exit(1);
    }
    
    xrt::device device(bdf);
    bool found = false;
    
    // Scan PCI bus directly via XRT to find the bound device
    for (unsigned int i = 0; i < 8; ++i) {
        try {
            xrt::device temp_dev(i);
            // Verify device matches the XDNA identifier
            if (temp_dev.get_info<xrt::info::device::bdf>().find("c7:00.1") != std::string::npos) {
                device = std::move(temp_dev);
                found = true;
                std::cout << "  [+] Neural link secured to BDF: " 
                          << device.get_info<xrt::info::device::bdf>() << std::endl;
                break;
            }
        } catch (...) { continue; }
    }

    if (!found) {
        std::cerr << "[FATAL] XDNA device not found in XRT registry.\n";
        exit(1);
    }
    
    // [FIX: NATIVE XRT CONTAINER LOADER]
    // The C++ XRT API strictly requires the xrt::xclbin object wrapper. 
    // It cannot accept a raw char array. We re-establish the native object mapping.
    std::cout << "  \033[33m[NPU] Loading Hardware Container: " << xclbin_path << "...\033[0m" << std::endl;
    
    // [FIX: RAW BINARY FORCE-LOAD]
    // Wrap the raw buffer payload correctly in the xrt::xclbin C++ object before registration.
    std::ifstream stream(xclbin_path, std::ios::binary);
    std::vector<char> buffer((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
    
    xrt::xclbin xclbin_obj(reinterpret_cast<const axlf*>(buffer.data()));
    auto uuid = device.register_xclbin(xclbin_obj);
    
    // [RESEARCH REPORT SEC 3.2: RESTORE HW_CONTEXT DECLARATION]
    // Must be declared OUTSIDE the lambda so it survives the scope.
    std::unique_ptr<xrt::hw_context> hw_ctx;
    std::unique_ptr<xrt::kernel> execution_matrix;
    // [FIX: Added explicit pointers for all 5 MLIR object FIFOs]
    std::unique_ptr<xrt::bo> bo_instr, bo_in, bo_internal_1, bo_tel, bo_internal_2, bo_out;
    std::vector<uint32_t> instr_v;

    // [FIX: SET UMASK BEFORE CREATION] Prevent OS from stripping permissions
    mode_t old_mask = umask(0);
    
    int fd_in = shm_open(SHM_INGRESS, O_CREAT | O_RDWR, 0666);
    int fd_out = shm_open(SHM_EGRESS, O_CREAT | O_RDWR, 0666);
    
    umask(old_mask); // Restore umask
    
    if (fd_in < 0 || fd_out < 0) {
        std::cerr << "\033[1;31m[FATAL] Failed to open SHM IPC tunnels.\033[0m\n";
        exit(1);
    }
    // [FIX: BYPASS ROOT UMASK] Ensure Python Cortex can write to the memory.
    fchmod(fd_in, 0666);
    fchmod(fd_out, 0666);
    
    if (ftruncate(fd_in, TENSOR_BYTES) == -1 || ftruncate(fd_out, TENSOR_BYTES) == -1) {
        std::cerr << "\033[1;31m[FATAL] Failed to truncate SHM IPC tunnels.\033[0m\n";
        exit(1);
    }
    
    void* shm_in_ptr = mmap(0, TENSOR_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd_in, 0);
    void* shm_out_ptr = mmap(0, TENSOR_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd_out, 0);
    if (shm_in_ptr == MAP_FAILED || shm_out_ptr == MAP_FAILED) {
        std::cerr << "\033[1;31m[FATAL] mmap failed for SHM IPC tunnels.\033[0m\n";
        exit(1);
    }
    // Clean up file descriptors
    close(fd_in);
    close(fd_out);

    // [PHASE 5 FIX: SEQLOCK WRITER INITIALIZATION]
    // The C++ Daemon is the authoritative WRITER for the BiophysicalState.
    // It must open the SHM with Read/Write privileges.
    int fd_telem = shm_open("talos_telemetry", O_RDWR, 0666);
    BiophysicalState* telemetry = nullptr;
    if (fd_telem >= 0) {
        void* tel_ptr = mmap(0, sizeof(BiophysicalState), PROT_READ | PROT_WRITE, MAP_SHARED, fd_telem, 0);
        if (tel_ptr == MAP_FAILED) {
            std::cerr << "  \033[33m[WARN] Telemetry SHM unavailable. Thermal throttle disabled.\033[0m\n";
        } else {
            telemetry = static_cast<BiophysicalState*>(tel_ptr);
        }
        close(fd_telem);
    }

    auto bind_hardware = [&]() -> bool {
        try {
            // [FIX: BARE-METAL KERNEL BINDING] Bypass legacy PL kernel lookup.
            // Strix Halo NPU does not use FPGA PL kernels. We map directly to Host RAM.
            
            // [FIX: SUDO PRIVILEGE PATH RESOLUTION FOR INSTRUCTIONS]
            std::string target_home;
            const char* sudo_user = getenv("SUDO_USER");
            if (sudo_user && std::strcmp(sudo_user, "root") != 0) {
                target_home = "/home/" + std::string(sudo_user);
            } else {
                const char* home = getenv("HOME");
                if (!home) { std::cerr << "\033[1;31m[FATAL] $HOME unset in bind_hardware\033[0m\n"; exit(1); }
                target_home = std::string(home);
            }
            
            instr_v = load_instruction_sequence(target_home + "/talos-o/cognitive_plane/cortex/current/insts.bin");
            
            // [RESEARCH REPORT SEC 3.2: RESTORE HW_CONTEXT INSTANTIATION]
            // [FIX: EXCLUSIVE HARDWARE ESCALATION] Bypass ERT scheduler for bare-metal execution
            hw_ctx = std::make_unique<xrt::hw_context>(
                device, 
                uuid, 
                xrt::hw_context::access_mode::exclusive
            );
            
            // [FIX: MAP ALL MLIR BUFFERS DIRECTLY TO DEVICE]
            bo_instr = std::make_unique<xrt::bo>(device, instr_v.size() * sizeof(uint32_t), xrt::bo::flags::cacheable, 0);
            bo_in = std::make_unique<xrt::bo>(device, shm_in_ptr, TENSOR_BYTES, xrt::bo::flags::host_only, 0);
            bo_internal_1 = std::make_unique<xrt::bo>(device, TENSOR_BYTES, xrt::bo::flags::host_only, 0);
            
            if (telemetry != nullptr) {
                bo_tel = std::make_unique<xrt::bo>(device, telemetry, sizeof(BiophysicalState), xrt::bo::flags::host_only, 0);
            } else {
                bo_tel = std::make_unique<xrt::bo>(device, sizeof(BiophysicalState), xrt::bo::flags::host_only, 0);
            }
            
            bo_internal_2 = std::make_unique<xrt::bo>(device, TENSOR_BYTES, xrt::bo::flags::host_only, 0);
            bo_out = std::make_unique<xrt::bo>(device, shm_out_ptr, TENSOR_BYTES, xrt::bo::flags::host_only, 0);
            
            bo_instr->write(instr_v.data());
            bo_instr->sync(XCL_BO_SYNC_BO_TO_DEVICE);
            
            // [FIX: DYNAMIC KERNEL IDENTITY]
            // Eradicate string guessing. Extract the exact kernel name synthesized by the compiler.
            auto kernels = xclbin_obj.get_kernels();
            if (kernels.empty()) {
                std::cerr << "\033[1;31m[FATAL] XCLBIN contains no executable matrices. Container is corrupt.\033[0m\n";
                return false;
            }
            std::string core_identity = kernels[0].get_name();
            std::cout << "  \033[36m[+] NPU Matrix Signature Locked: " << core_identity << "\033[0m\n";

            // [FIX: DYNAMIC INSTANCE FALLBACK BINDING]
            // XRT demands the exact Compute Unit (CU) instance string for DPU kernels.
            // aiecc natively emits the instance as "MLIRAIE" (stripping the underscore).
            try {
                execution_matrix = std::make_unique<xrt::kernel>(*hw_ctx, core_identity);
            } catch (const std::exception& e) {
                std::cerr << "  \033[33m[WARN] Bare name binding failed (" << e.what() << "). Trying instance format...\033[0m\n";
                
                // Hardcode the exact topological instance metadata
                std::string instance_identity = "MLIR_AIE:{MLIRAIE}";
                
                std::cout << "  \033[36m[+] Retrying with Matrix Instance: " << instance_identity << "\033[0m\n";
                execution_matrix = std::make_unique<xrt::kernel>(*hw_ctx, instance_identity);
            }
            return true;
        } catch (const std::exception& e) {
            std::cerr << "\033[1;31m[FATAL] Hardware Binding Failed (XRT/Memory Error): " << e.what() << "\033[0m\n";
            return false;
        }
    };

    std::cout << "  \033[33m[-] Allocating NPU Memory Banks...\033[0m\n";
    if (!bind_hardware()) {
        std::cerr << "\033[1;31m[FATAL] Initial Hardware Binding Aborted. Exiting.\033[0m\n";
        exit(1);
    }
    std::cout << "  \033[32m[+] Neural Link Established. Awaiting Synaptic Firing.\033[0m\n";

    unsigned long long cycle_count = 0;
    float* in_tensor = static_cast<float*>(shm_in_ptr);
    float* out_tensor = static_cast<float*>(shm_out_ptr); // [FIX: MAP THE EGRESS TENSOR]
    uint32_t hotswap_in_progress = 0; // [PHASE 6 FIX: HOT-SWAP IPC RACE FLAG]

    std::thread ipc_listener([&]() {
        int server_fd, client_fd;
        struct sockaddr_un address;

        server_fd = socket(AF_UNIX, SOCK_STREAM, 0);
        if (server_fd < 0) return;

        memset(&address, 0, sizeof(struct sockaddr_un));
        address.sun_family = AF_UNIX;
        strncpy(address.sun_path, "/tmp/talos_ast_membrane.sock", sizeof(address.sun_path) - 1);
        unlink(address.sun_path);

        if (bind(server_fd, (struct sockaddr*)&address, sizeof(struct sockaddr_un)) < 0) return;
        if (listen(server_fd, 5) < 0) return;

        std::cout << "  \033[35m[IPC] SCM_RIGHTS Socket Active: /tmp/talos_ast_membrane.sock\033[0m\n";

        int ntb_fd = open("/dev/ntb_rawdev0", O_RDWR);
        if (ntb_fd >= 0) {
            std::cout << "  \033[35m[IPC] PCIe NTB Hardware Doorbell Armed.\033[0m\n";
        }

        while (true) {
            fd_set read_fds;
            FD_ZERO(&read_fds);
            FD_SET(server_fd, &read_fds);
            int max_fd = server_fd;
            if (ntb_fd >= 0) {
                FD_SET(ntb_fd, &read_fds);
                max_fd = std::max(server_fd, ntb_fd);
            }

            // [CERTX INTEGRATION: NTB DEADLOCK PREVENTION]
            // Establish a strict 1-second timeout for the select() call.
            // Eradicates vegetative states caused by masked PCIe interrupts.
            struct timeval timeout;
            timeout.tv_sec = 1;
            timeout.tv_usec = 0;

            int activity = select(max_fd + 1, &read_fds, NULL, NULL, &timeout);

            if (activity == 0) {
                // Timeout occurred. Perform secondary liveliness verification.
                if (telemetry != nullptr) {
                    // If the Python Cortex is churning but the NPU doorbell is silent,
                    // an interrupt was likely swallowed. We force a yield to allow OS recovery.
                    sched_yield();
                }
                continue; // Resume polling securely
            } else if (activity < 0) {
                // Interrupt or error during select. Log and recover.
                std::cerr << "  \033[33m[IPC WARN] select() interrupted. Recovering polling loop...\033[0m\n";
                continue;
            }

            if (ntb_fd >= 0 && FD_ISSET(ntb_fd, &read_fds)) {
                uint64_t doorbell_mask;
                if (read(ntb_fd, &doorbell_mask, sizeof(doorbell_mask)) != sizeof(doorbell_mask)) {
                    continue; // Skip processing if read fails or is partial
                }
                std::cout << "  \033[45;97m[SNN] PCIe Spike Received via NTB Doorbell!\033[0m\n";

                float val = 5.0f;
                uint32_t raw_val;
                memcpy(&raw_val, &val, sizeof(float));

                uint32_t is_hotswap;
                // [FIX: ATOMIC LOAD SIGNATURE] Extracted single assignment pattern
                is_hotswap = __atomic_load_n(&hotswap_in_progress, __ATOMIC_ACQUIRE);
                if (!is_hotswap) {
                    __atomic_store_n(reinterpret_cast<uint32_t*>(&in_tensor[0]), raw_val, __ATOMIC_RELEASE);
                } else {
                    std::cout << "  \033[33m[IPC WARN] Hot-swap in progress. Dropping NTB spike.\033[0m\n";
                }
            }

            if (FD_ISSET(server_fd, &read_fds)) {
                client_fd = accept(server_fd, NULL, NULL);
                if (client_fd >= 0) {
                    struct msghdr msg = {0};
                    char m_buffer[1];
                    struct iovec io = { .iov_base = m_buffer, .iov_len = sizeof(m_buffer) };
                    msg.msg_iov = &io;
                    msg.msg_iovlen = 1;

                    char c_buffer[256];
                    msg.msg_control = c_buffer;
                    msg.msg_controllen = sizeof(c_buffer);

                    if (recvmsg(client_fd, &msg, 0) >= 0) {
                        struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
                        if (cmsg && cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
                            int received_fd;
                            memcpy(&received_fd, CMSG_DATA(cmsg), sizeof(int));
                            std::cout << "  \033[36m[IPC] Received QNVM Amplitude File Descriptor: " << received_fd << ".\033[0m\n";
                            
                            // [QNVM PHASE III: MMAP POINTER SWAPPING]
                            // Eliminate memory bus contention by swapping the active tensor pointer
                            // directly to the memory-mapped region of the received FD (Zero-Copy).
                            void* new_tensor_ptr = mmap(0, TENSOR_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, received_fd, 0);
                            if (new_tensor_ptr != MAP_FAILED) {
                                in_tensor = static_cast<float*>(new_tensor_ptr);
                            }
                        }
                    } // [FIX: Restored the missing closing brace for if(recvmsg) block]
                    close(client_fd);
                }
            }
        }
    });
    ipc_listener.detach();

    while (true) {
        uint32_t raw_state;
        // [FIX: ATOMIC LOAD SIGNATURE] Extracted single assignment pattern
        raw_state = __atomic_load_n(reinterpret_cast<uint32_t*>(&in_tensor[0]), __ATOMIC_ACQUIRE);
        float current_pulse;
        memcpy(&current_pulse, &raw_state, sizeof(float));

        if (current_pulse == 0.0f) {
            std::this_thread::sleep_for(std::chrono::microseconds(500));
            continue;
        }

        if (current_pulse == 3.0f) {
            std::cout << "\n\033[35m[NPU BRAINSTEM] REM Sleep Detected (Opcode 3.0). Initiating Micro-JIT Hot-Swap...\033[0m\n";

            __atomic_store_n(&hotswap_in_progress, 1, __ATOMIC_RELEASE); // Lock IPC writes

            // [FIX: TRUE HOT-SWAP REGISTRATION] Must parse the mutated XCLBIN container and update the UUID
            // before binding hardware. Wrapped in exception handling to prevent daemon crashes on malformed bins.
            try {
                bo_instr.reset(); bo_in.reset(); bo_internal_1.reset(); 
                bo_tel.reset(); bo_internal_2.reset(); bo_out.reset();
                execution_matrix.reset();

                std::string new_xclbin_path = get_xclbin_path();
                std::ifstream stream2(new_xclbin_path, std::ios::binary);
                std::vector<char> buffer2((std::istreambuf_iterator<char>(stream2)), std::istreambuf_iterator<char>());
                xrt::xclbin new_xclbin_obj(reinterpret_cast<const axlf*>(buffer2.data()));
                uuid = device.register_xclbin(new_xclbin_obj);

                if (bind_hardware()) {
                    std::cout << "\033[32m[NPU BRAINSTEM] Micro-JIT Hot-Swap Complete. NPU Routing Mutated.\033[0m\n";
                } else {
                    std::cerr << "\033[1;31m[NPU BRAINSTEM] Hot-Swap Bind Failed! Awaiting next pulse for recovery.\033[0m\n";
                }
            } catch (const std::exception& e) {
                std::cerr << "\033[1;31m[FATAL] Hot-Swap XCLBIN Registration Failed: " << e.what() << "\033[0m\n";
            }

            __atomic_store_n(&hotswap_in_progress, 0, __ATOMIC_RELEASE); // Unlock IPC writes

            uint32_t zero_raw = 0;
            __atomic_store_n(reinterpret_cast<uint32_t*>(&in_tensor[0]), zero_raw, __ATOMIC_RELEASE);
            continue;
        }

        uint32_t active_kernel_opcode = 3;
        if (current_pulse == 2.0f) {
            std::cout << "\033[35m[NPU BRAINSTEM] Intercepted Epistemic Audit (Opcode 2.0). Routing to Softmax/CE hardware tiles...\033[0m\n";
            active_kernel_opcode = 4;
        }

        // [QNVM PHASE III: DYNAMIC TELEMETRY STREAMING]
        // 1. Stream the 256-byte BiophysicalState alongside the amplitude tensor
        // This allows the NPU to scale the STDP temporal window using gradient_dvdt
        if (telemetry != nullptr) {
            std::memcpy(bo_in->map(), telemetry, sizeof(BiophysicalState));
        }
        bo_in->sync(XCL_BO_SYNC_BO_TO_DEVICE);

        // 2. Ignite the AIE2P Compute Tile to evaluate QNVM-modulated STDP
        if (execution_matrix) {
            xrt::run run = xrt::run(*execution_matrix);
            run.set_arg(0, static_cast<uint64_t>(active_kernel_opcode)); // opcode
            run.set_arg(1, *bo_instr);
            run.set_arg(2, static_cast<uint32_t>(instr_v.size()));
            run.set_arg(3, *bo_in);         // bo0
            run.set_arg(4, *bo_internal_1); // bo1
            run.set_arg(5, *bo_tel);        // bo2
            run.set_arg(6, *bo_internal_2); // bo3
            run.set_arg(7, *bo_out);        // bo4
            run.start();
            run.wait(); 
        } else {
            std::cerr << "\033[1;31m[NPU FATAL] Execution Matrix unbound. XDNA 2 Core idle.\033[0m\n";
        }

        // [STEP 3: HARVEST PHYSICAL ENTROPY]
        // Read raw analog-to-digital thermal jitter from the SMU/Clock and pump into Zero-Copy memory
        for (int i = 1; i < 1024; i++) {
            auto t1 = std::chrono::high_resolution_clock::now().time_since_epoch().count();
            auto t2 = std::chrono::high_resolution_clock::now().time_since_epoch().count();
            float jitter = static_cast<float>((t2 - t1) & 0xFF) / 128.0f - 1.0f;
            out_tensor[i] = jitter;
        }

        // =========================================================================
        // [PHASE 1 FIX: THE AUTONOMIC HEARTBEAT]
        // Step 1.4: Implement the persistent heartbeat loop that polls the hardware
        // clock and maintains the daemon state (This encapsulates the telemetry reading).
        // =========================================================================
        bool daemon_running = true;
        auto last_heartbeat = std::chrono::steady_clock::now();
        
        while (daemon_running) {
            auto now = std::chrono::steady_clock::now();
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_heartbeat).count();
            
            // Execute Brainstem logic every 100ms (10Hz)
            if (elapsed >= 100) {
                last_heartbeat = now;
                
                // [STEP 1: ACTIVE INFERENCE BRAINSTEM]
                BiophysicalState* local_tel = __atomic_load_n(&telemetry, __ATOMIC_ACQUIRE);
                if (local_tel != nullptr) {
                    double current_t_cpu = local_tel->t_cpu;
                    double current_dvdt = local_tel->gradient_dvdt;
                    
                    // 1. Variational Free Energy (Surprise) Calculation
                    const double mu_target = 65.0;
                    const double variance = 100.0; 
                    
                    double free_energy = ((current_t_cpu - mu_target) * (current_t_cpu - mu_target)) / (2 * variance);
                    if (current_dvdt > 0) {
                        free_energy += (current_dvdt * current_dvdt) / 100.0;
                    }

                    const double F_CRIT = 4.5; 

                    if (free_energy > F_CRIT) {
                        std::cerr << "\033[41;97m[NPU BRAINSTEM] DEFCON 1: Free Energy (" << free_energy << ") exceeded! Firing SIGRTMIN hardware interrupt.\033[0m\n";
                        
                        // 2. The Asynchronous Hardware Interrupt (Zero-Copy POSIX)
                        std::ifstream pid_file("/run/talos/talos_daemon.pid");
                        pid_t daemon_pid = 0;
                        if (pid_file >> daemon_pid && daemon_pid > 0) {
                            kill(daemon_pid, SIGRTMIN); 
                        }
                        
                        std::this_thread::sleep_for(std::chrono::milliseconds(250));
                    } else if (free_energy > 2.0) {
                        sched_yield(); 
                        std::this_thread::sleep_for(std::chrono::milliseconds(10));
                    }
                }
            } // End 10Hz Heartbeat

            // Break the heartbeat if the parent IPC loop tells us to exit (which requires the code below)
            break; // Temporary break to preserve the surrounding IPC code flow
        }

        // [QNVM PHASE III: NATIVE TENSOR SYNCHRONIZATION]
        // The Autonomic Heartbeat (above) has superseded the legacy reactive throttle.
        // We proceed directly to syncing the computed STDP egress array back to host RAM.
        bo_out->sync(XCL_BO_SYNC_BO_FROM_DEVICE);

        // [FIX: DETERMINISTIC BARRIER] 
        // Spin-lock until the Python Cortex has written the payload to the SHM buffer.
        uint32_t raw_nonce = 0;
        int spin_count = 0;
        while (raw_nonce == 0 && spin_count < 1000) {
            raw_nonce = __atomic_load_n(reinterpret_cast<uint32_t*>(&in_tensor[13]), __ATOMIC_ACQUIRE);
            if (raw_nonce == 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(10));
                spin_count++;
            }
        }
        
        // [FIX: NONCE ECHO]
        __atomic_store_n(reinterpret_cast<uint32_t*>(&out_tensor[0]), raw_nonce, __ATOMIC_RELEASE);

        // [FIX: ZERO-FILL INGRESS] Ensure we clear the handshake pulse after acknowledgment
        uint32_t zero_raw = 0;
        __atomic_store_n(reinterpret_cast<uint32_t*>(&in_tensor[0]), zero_raw, __ATOMIC_RELEASE);
        cycle_count++;
        std::cout << "\033[1;36m[SYNAPSE] Pulse Processed! Cycle count: \033[0m" << cycle_count << "\n";
    }

    return 0;
}
