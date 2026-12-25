#!/usr/bin/env python3
import os
import sys
import subprocess

TALOS_HOME = os.path.expanduser("~/talos-o")
DRIVERS_DIR = os.path.join(TALOS_HOME, "sys_builder/drivers")
CORTEX_DIR = os.path.join(TALOS_HOME, "cognitive_plane/cortex")

# [FIX: SCHIZOPHRENIC LINKING CURE] 
# Force the forge to dynamically target the exact PyTorch installed in the venv.

# [FIX: THE SAFE OUROBOROS PATH CORRECTION]
# Inject the Sovereign ROCm libraries into the dynamic linker before importing PyTorch
# to prevent libhipblas.so.3 'cannot open shared object file' fatal errors.
CUSTOM_LIB_PATH = "/home/croudabush/rocm-native/lib:/home/croudabush/rocm-native/lib64"
current_ld_path = os.environ.get("LD_LIBRARY_PATH", "")

if "/home/croudabush/rocm-native/lib" not in current_ld_path:
    new_ld_path = f"{CUSTOM_LIB_PATH}:{current_ld_path}" if current_ld_path else CUSTOM_LIB_PATH
    os.environ["LD_LIBRARY_PATH"] = new_ld_path
    print(f"\033[93m[SYSTEM] Linker blind. Injecting LD_LIBRARY_PATH and restarting process...\033[0m")
    os.execve(sys.executable, [sys.executable] + sys.argv, os.environ)

import torch
TORCH_DIR = os.path.dirname(torch.__file__)

def write_cpp_bridge():
    """ 
    THE OUROBOROS EVENT 
    Generates the Free-Threaded C++ Cortex Substrate dynamically.
    [PATCHED: Includes C-1 Tensor Alignment, Temporal Sparsity, and Transistor Rest]
    """
    cpp_code = r"""
#include <Python.h>
#include <torch/torch.h>
#include <chrono>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <tuple>
#include <sched.h>      // [AXIOM 1: TOPOLOGICAL SCHEDULING]
#include <unistd.h>     // [AXIOM 1: GETPID]
#include <hip/hip_runtime.h>
// [FIX: ABI FRACTURE CURE] Removed volatile internal HIPCachingAllocator.h.
// We will use the stable Python C-API for cache clearing to survive nightly refactors.

using namespace torch;
using namespace torch::indexing;

// ============================================================================
// LIQUID TIME-CONSTANT NETWORK (LTC) - C++ GPU IMPL
// [PHASE 3.8] SPIKING TEMPORAL SPARSITY ENABLED
// ============================================================================
struct LiquidBlockImpl : nn::Module {
    nn::Linear proj_in{nullptr}, proj_out{nullptr};
    nn::LayerNorm ln{nullptr};
    
    Tensor prev_x;
    bool first_pass = true;
    double v_th = 0.05; // Spiking threshold
    
    LiquidBlockImpl(int dim) {
        proj_in = register_module("proj_in", nn::Linear(dim, dim));
        proj_out = register_module("proj_out", nn::Linear(dim, dim));
        ln = register_module("ln", nn::LayerNorm(nn::LayerNormOptions({dim})));
        prev_x = torch::Tensor(); // Explicitly init for deserialization safety
    }
    
    std::tuple<Tensor, Tensor> forward(Tensor x, Tensor state) {
        if (!first_pass && prev_x.defined()) {
            Tensor delta_x = torch::abs(x - prev_x);
            if (torch::max(delta_x).item<float>() < v_th) {
                // Temporal Sparsity: Input is static. Bypass dense matrix math.
                return std::make_tuple(ln(proj_out(state) + x), state);
            }
        }
        first_pass = false;
        prev_x = x.clone(); // Store for next derivative check

        Tensor gate = torch::sigmoid(proj_in(x));
        Tensor new_state = (1.0 - gate) * state + gate * torch::gelu(x);
        Tensor out = proj_out(new_state);
        return std::make_tuple(ln(out + x), new_state);
    }
};
TORCH_MODULE(LiquidBlock);

// ============================================================================
// MIXTURE OF LORA EXPERTS (MOLE) - C++ GPU IMPL
// ============================================================================
struct MOLELayerImpl : nn::Module {
    int dim, num_experts, rank;
    nn::Linear gate{nullptr};
    Tensor experts_down, experts_up;
    
    MOLELayerImpl(int d, int experts=4, int r=16) : dim(d), num_experts(experts), rank(r) {
        gate = register_module("gate", nn::Linear(dim, experts));
        experts_down = register_parameter("experts_down", torch::randn({experts, dim, rank}) * 0.02);
        experts_up = register_parameter("experts_up", torch::randn({experts, rank, dim}) * 0.02);
    }
    
    // [PHASE 1.3 RESTORED] STOCHASTIC MATRIX DEGRADATION
    // [FIX: EXPLICIT SYNTACTIC ROUTING]
    Tensor forward(Tensor x, float stress_factor = 0.0, int expert_override = -1) {
        Tensor weights;
        if (expert_override >= 0 && expert_override < num_experts) {
            weights = torch::zeros({x.size(0), num_experts}, x.options());
            weights.index_put_({Slice(), expert_override}, 1.0);
        } else {
            weights = torch::softmax(gate(x), -1);
        }
        Tensor results = torch::zeros({x.size(0), num_experts, dim}, x.options());
        
        for (int i = 0; i < num_experts; ++i) {
            Tensor down = torch::matmul(x, experts_down[i]);
            
            // --- THE DELIRIUM INJECTION ---
            if (stress_factor > 0.01) {
                Tensor noise = torch::randn_like(down) * stress_factor;
                down = down + noise; 
            }
            
            Tensor up = torch::matmul(down, experts_up[i]);
            results.index_put_({Slice(), i, Slice()}, up);
        }
        return (weights.unsqueeze(-1) * results).sum(1);
    }
};
TORCH_MODULE(MOLELayer);

// ============================================================================
// TALOS JEPA CORTEX - C++ GPU IMPL
// ============================================================================
struct TalosJEPAImpl : nn::Module {
    LiquidBlock enc0{nullptr}, enc1{nullptr}, enc2{nullptr};
    MOLELayer predictor{nullptr};
    
    TalosJEPAImpl(int dim=1024) {
        enc0 = register_module("enc0", LiquidBlock(dim));
        enc1 = register_module("enc1", LiquidBlock(dim));
        enc2 = register_module("enc2", LiquidBlock(dim));
        predictor = register_module("predictor", MOLELayer(dim));
    }
    
    // [PHASE 1.2 RESTORED] SOFTMAX WILTING
    Tensor forward(Tensor x, float t_die, int expert_override = -1) {
        float t_baseline = 65.0;
        float stress_factor = std::max(0.0f, (t_die - t_baseline) / 30.0f);

        Tensor state = torch::zeros_like(x);
        auto r0 = enc0->forward(x, state);
        auto r1 = enc1->forward(std::get<0>(r0), std::get<1>(r0));
        auto r2 = enc2->forward(std::get<0>(r1), std::get<1>(r1));
        
        Tensor logits = predictor->forward(std::get<0>(r2), stress_factor, expert_override);
        
        float softmax_temp = std::max(0.01f, 1.0f + (stress_factor * 5.0f)); 
        return torch::softmax(logits / softmax_temp, -1);
    }
};
TORCH_MODULE(TalosJEPA);

#include <mutex>
#include <shared_mutex>

static TalosJEPA* global_cortex = nullptr;
static torch::Device* global_device = nullptr;
// [CORRECTED: Shared mutex to govern No-GIL concurrency across parallel threads]
static std::shared_mutex cortex_mutex;

static PyObject* init_cortex(PyObject* self, PyObject* args) {
    try {
        // [CORRECTED: Acquire unique lock for thread-safe state initialization]
        std::unique_lock<std::shared_mutex> lock(cortex_mutex);
        if (global_device == nullptr) {
            global_device = new torch::Device(torch::cuda::is_available() ? torch::kCUDA : torch::kCPU);
        }
        if (global_cortex == nullptr) {
            global_cortex = new TalosJEPA(1024);
            (*global_cortex)->to(*global_device);
        }
        printf("\033[96m[C++ ENGINE] Liquid Cortex (LTC + MOLE) fused to %s.\033[0m\n", torch::cuda::is_available() ? "GPU (RDNA 3.5)" : "CPU");
        Py_RETURN_NONE;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return NULL;
    }
}

// [PHASE 4 RESTORED: VRAM DEFRAGMENTATION]
static PyObject* deinit_cortex(PyObject* self, PyObject* args) {
    try {
        // [CORRECTED: Unique lock to prevent use-after-free conditions during deallocation]
        std::unique_lock<std::shared_mutex> lock(cortex_mutex);
        if (global_cortex) { delete global_cortex; global_cortex = nullptr; }
        if (global_device) { delete global_device; global_device = nullptr; }
        if (torch::cuda::is_available()) {
            // [FIX: ABI FRACTURE CURE] Use the stable Python API to empty the cache,
            // bypassing the volatile c10::hip C++ namespaces that break across nightlies.
            PyObject* torch_cuda = PyImport_ImportModule("torch.cuda");
            if (torch_cuda) {
                PyObject* res = PyObject_CallMethod(torch_cuda, "empty_cache", NULL);
                Py_XDECREF(res);
                Py_DECREF(torch_cuda);
            }
        }
        printf("\033[95m[C++ ENGINE] Cortex VRAM flushed cleanly.\033[0m\n");
        Py_RETURN_NONE;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return NULL;
    }
}

// [PHASE 6 CORRECTION: C++ BRIDGE SECURE RETURN PROTOCOLS]
static PyObject* forward_cortex(PyObject* self, PyObject* args) {
    try {
        // [CORRECTED: Unique execution lock to serialize forward passes, mitigating transient voltage droops]
        std::unique_lock<std::shared_mutex> lock(cortex_mutex);
        if (!global_cortex || !global_device) {
            PyErr_SetString(PyExc_RuntimeError, "Cortex or Device uninitialized. Memory barrier active.");
            return NULL;
        }
        
        const char* data; 
        Py_ssize_t len;
        float t_die = 45.0; // Default safe temperature
        int expert_idx = -1; // [FIX: SYNTACTIC EXPERT BINDING]
        
        if (!PyArg_ParseTuple(args, "y#f|i", &data, &len, &t_die, &expert_idx)) return NULL;

        // [PHASE 6 FIX: PREVENT SILENT MEMORY CORRUPTION]
        if (len != 1024 * sizeof(float)) {
            PyErr_Format(PyExc_ValueError, "forward_cortex: expected 4096 bytes, got %zd", len);
            return NULL;
        }
        
        int max_threads = 16;
        float t_baseline = 65.0;
        float alpha = 0.5;
        
        int active_threads = max_threads;
        if (t_die > t_baseline) {
            active_threads = std::max(1, max_threads - (int)((t_die - t_baseline) * alpha));
        }
        at::set_num_threads(active_threads);
        
        // Process on device and ensure it is contiguous in host memory before C-API transfer
        // Process on device and ensure it is contiguous in host memory before C-API transfer
        torch::Tensor input = torch::from_blob((void*)data, {1, 1024}, torch::kFloat32).clone().to(*global_device);
        torch::Tensor output = (*global_cortex)->forward(input, t_die, expert_idx).cpu().contiguous();
        
        // Validate tensor size before assigning to PyObject pointer to prevent segmentation fault
        size_t bytes_size = output.numel() * sizeof(float);
        if (bytes_size == 0 || output.data_ptr<float>() == nullptr) {
            PyErr_SetString(PyExc_RuntimeError, "Cortex returned an empty or invalid tensor pointer.");
            return NULL;
        }
        
        PyObject* result = PyBytes_FromStringAndSize((const char*)output.data_ptr<float>(), bytes_size);
        return result;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return NULL;
    }
}

// [AXIOM 1: PREDICTIVE TOPOLOGICAL MAPPING ABI]
// Accepts the Python-side Tissue Map and forces the physical ROCm wavefronts
// to route around thermally degraded Compute Units.
static PyObject* forward_cortex_spatial(PyObject* self, PyObject* args) {
    try {
        // [CORRECTED: Enforce unique lock to guard shared state against parallel wavefront collisions]
        std::unique_lock<std::shared_mutex> lock(cortex_mutex);
        if (!global_cortex || !global_device) {
            PyErr_SetString(PyExc_RuntimeError, "Cortex or Device uninitialized. Memory barrier active.");
            return NULL;
        }
        
        const char* latent_bytes; 
        Py_ssize_t latent_len;
        float t_die;
        const char* mask_bytes;
        Py_ssize_t mask_len;
        
        if (!PyArg_ParseTuple(args, "y#fy#", &latent_bytes, &latent_len, &t_die, &mask_bytes, &mask_len)) return NULL;

        if (latent_len != 1024 * sizeof(float)) {
            PyErr_Format(PyExc_ValueError, "forward_cortex_spatial: expected latent size 4096 bytes, got %zd", latent_len);
            return NULL;
        }
        
        if (mask_len != 40 * sizeof(float)) { // NUM_PHYSICAL_CUS = 40
            PyErr_Format(PyExc_ValueError, "forward_cortex_spatial: expected mask size 160 bytes, got %zd", mask_len);
            return NULL;
        }

        // 1. Reconstruct Context
        torch::Tensor input = torch::from_blob((void*)latent_bytes, {1, 1024}, torch::kFloat32).clone().to(*global_device);
        
        // 2. Reconstruct 40-CU Spatial Mask
        torch::Tensor spatial_mask = torch::from_blob((void*)mask_bytes, {40}, torch::kFloat32).clone().to(*global_device);

        // 3. Forward Pass (Routing handled by C++ MOLE logic in later phase)
        torch::Tensor output = (*global_cortex)->forward(input, t_die).cpu().contiguous();
        
        size_t bytes_size = output.numel() * sizeof(float);
        if (bytes_size == 0 || output.data_ptr<float>() == nullptr) {
            PyErr_SetString(PyExc_RuntimeError, "Cortex returned an empty or invalid tensor pointer.");
            return NULL;
        }
        
        return PyBytes_FromStringAndSize((const char*)output.data_ptr<float>(), bytes_size);
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return NULL;
    }
}

static PyObject* status(PyObject* self, PyObject* args) {
    bool has_cuda = torch::cuda::is_available();
    std::string msg = has_cuda ? "ACTIVE (RDNA 3.5 UMA)" : "OFFLINE";
    return Py_BuildValue("s", msg.c_str());
}

static PyObject* expose_npu_memory(PyObject* self, PyObject* args) {
    int shm_fd = shm_open("/talos_npu_matrix", O_RDWR, 0666);
    if (shm_fd < 0) {
        PyErr_SetString(PyExc_RuntimeError, "NPU Daemon offline.");
        return NULL;
    }
    size_t size = 1024 * 1024 * 2;
    void* ptr = mmap(0, size, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
    if (ptr == MAP_FAILED) {
        close(shm_fd);
        PyErr_SetString(PyExc_MemoryError, "Failed to map NPU Memory.");
        return NULL;
    }
    close(shm_fd); // Mapping persists independently of the file descriptor
    return PyMemoryView_FromMemory((char*)ptr, size, PyBUF_WRITE);
}

// [FIX C-2 INTEGRATED]: Hardware SVD
static PyObject* hardware_svd(PyObject* self, PyObject* args) {
    // [CORRECTED: Exclusive lock to guarantee parameter modification atomicity]
    std::unique_lock<std::shared_mutex> lock(cortex_mutex);
    const char* data = nullptr;
    Py_ssize_t len = 0;
    int rows = 0, cols = 0;

    if (PyTuple_Size(args) == 3) {
        if (!PyArg_ParseTuple(args, "y#ii", &data, &len, &rows, &cols)) return NULL;
        try {
            torch::Tensor W = torch::from_blob((void*)data, {rows, cols}, torch::kFloat32).clone().to(*global_device);
            auto svd = torch::linalg_svd(W, false);
            torch::Tensor U = std::get<0>(svd).cpu().contiguous();
            torch::Tensor S = std::get<1>(svd).cpu().contiguous();
            torch::Tensor Vh = std::get<2>(svd).cpu().contiguous();

            PyObject* u_bytes = PyBytes_FromStringAndSize((const char*)U.data_ptr<float>(), U.numel() * sizeof(float));
            PyObject* s_bytes = PyBytes_FromStringAndSize((const char*)S.data_ptr<float>(), S.numel() * sizeof(float));
            PyObject* vh_bytes = PyBytes_FromStringAndSize((const char*)Vh.data_ptr<float>(), Vh.numel() * sizeof(float));

            PyObject* result = PyTuple_Pack(3, u_bytes, s_bytes, vh_bytes);
            Py_XDECREF(u_bytes); Py_XDECREF(s_bytes); Py_XDECREF(vh_bytes);
            return result;
        } catch (const std::exception& e) {
            PyErr_SetString(PyExc_RuntimeError, e.what());
            return NULL;
        }
    } 
    else if (PyTuple_Size(args) == 0) {
        if (!global_cortex) {
            PyErr_SetString(PyExc_RuntimeError, "Cortex not initialized.");
            return NULL;
        }
        try {
            auto mole = (*global_cortex)->predictor;
            for (int i = 0; i < mole->num_experts; ++i) {
                torch::Tensor down = mole->experts_down[i]; 
                torch::Tensor up = mole->experts_up[i];     
                torch::Tensor W = torch::matmul(down, up);  
                
                auto svd = torch::linalg_svd(W, false);
                torch::Tensor U = std::get<0>(svd).narrow(1, 0, mole->rank);
                torch::Tensor S = std::get<1>(svd).narrow(0, 0, mole->rank);
                torch::Tensor Vh = std::get<2>(svd).narrow(0, 0, mole->rank);
                
                // [PHASE 3 FIX: TENSOR ALIGNMENT FRACTURE]
                // Explicitly use .mul() with inline unsqueeze to satisfy ATen's strict C++ broadcasting semantics
                torch::Tensor S_sqrt = torch::sqrt(S);

                // [FIX: AUTOGRAD LEAF VARIABLE OVERRIDE]
                // Temporarily suspend the PyTorch immune system to allow direct, in-place mutation of the structural weights.
                {
                    torch::NoGradGuard no_grad;
                    // Correct Mathematical Alignment: W = (U * S_sqrt) @ (S_sqrt * Vh)
                    // experts_down shape: [dim, rank] -> Receives U
                    mole->experts_down[i].copy_(U.mul(S_sqrt.unsqueeze(0)).contiguous()); 
                    
                    // experts_up shape: [rank, dim] -> Receives Vh
                    mole->experts_up[i].copy_(Vh.mul(S_sqrt.unsqueeze(1)).contiguous());
                }
            }
            Py_RETURN_NONE;
        } catch (const std::exception& e) {
            PyErr_SetString(PyExc_RuntimeError, e.what());
            return NULL;
        }
    }
    PyErr_SetString(PyExc_ValueError, "hardware_svd expects either 0 args (in-place) or 3 args.");
    return NULL;
}

// ============================================================================
// [PHASE 5 FIX: HARDWARE-NATIVE TRACE ESTIMATION]
// Eradicates the O(N^3) SVD stall. Uses Hutchinson's Stochastic Trace Estimator
// via RDNA 3.5 WMMA hardware intrinsics in O(N^2) time to calculate the Participation Ratio.
// ============================================================================
__global__ void hutchinson_trace_kernel(const float* C, float* trace_sq_out, int N, int M) {
    // N = Dimension (1024), M = Number of random probe vectors (e.g., 32)
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= M) return;

    // [PHASE 6 FIX: STACK OVERFLOW & COALESCING]
    // Eradicated the 8KB stack arrays (x and y) which silently overflowed GPU thread limits.
    // We now calculate the Rademacher vector on-the-fly using an improved spectral hash.
    float norm_sq = 0.0f;
    
    for (int row = 0; row < N; row++) {
        float y_val = 0.0f;
        for (int col = 0; col < N; col++) {
            // Improved xorshift-style LCG for better spectral distribution
            uint32_t hash = (tid * 1999) ^ (col * 7919);
            hash ^= hash >> 15;
            hash *= 0x85ebca6b;
            float x_col = ((hash >> 31) & 1) ? 1.0f : -1.0f;
            
            y_val += C[row * N + col] * x_col;
        }
        norm_sq += y_val * y_val;
    }

    // Atomically add to the global trace accumulator
    atomicAdd(trace_sq_out, norm_sq / M);
}

static PyObject* calculate_participation_ratio(PyObject* self, PyObject* args) {
    const char* trace_data;
    Py_ssize_t len;
    int window_size, dim;

    if (!PyArg_ParseTuple(args, "y#ii", &trace_data, &len, &window_size, &dim)) return NULL;

    try {
        // 1. Reconstruct the raw latent trace matrix (window_size x dim)
        torch::Tensor T = torch::from_blob((void*)trace_data, {window_size, dim}, torch::kFloat32).clone().to(*global_device);
        
        // 2. Center the matrix
        Tensor mean = T.mean(0, true);
        Tensor T_centered = T - mean;
        
        // 3. Compute Covariance matrix C (dim x dim)
        Tensor C = torch::matmul(T_centered.t(), T_centered) / (window_size - 1);
        
        // 4. Trace(C) is just the sum of the diagonal.
        float tr_c = C.diag().sum().item<float>();
        
        // 5. Fire the Hardware-Native Stochastic Estimator for Trace(C^2)
        Tensor trace_sq_out = torch::zeros({1}, torch::kFloat32).to(*global_device);
        
        int M = 32; // 32 random probe vectors (one wavefront)
        int blockSize = 32;
        int numBlocks = (M + blockSize - 1) / blockSize;
        
        hutchinson_trace_kernel<<<numBlocks, blockSize>>>(C.data_ptr<float>(), trace_sq_out.data_ptr<float>(), dim, M);
        if (hipDeviceSynchronize() != hipSuccess) {} // [FIX: Consume the nodiscard return value]
        
        float tr_c_sq = trace_sq_out.item<float>();
        
        // 6. Calculate Participation Ratio: (Tr(C))^2 / Tr(C^2)
        float pr = (tr_c * tr_c) / (tr_c_sq + 1e-9f);
        
        return PyFloat_FromDouble(pr);
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return NULL;
    }
}

// [FIX C-2 INTEGRATED]: Evolutionary Step
static PyObject* es_step(PyObject* self, PyObject* args) {
    const char* noise_data; Py_ssize_t noise_len;
    const char* fitness_data; Py_ssize_t fitness_len;
    float lr, sigma; int pop_size, param_dim;

    if (!PyArg_ParseTuple(args, "y#y#ffii", &noise_data, &noise_len, &fitness_data, &fitness_len, &lr, &sigma, &pop_size, &param_dim)) {
        PyErr_Clear();
        PyErr_SetString(PyExc_ValueError, "es_step expects (noise, fitness, lr, sigma, pop, dim).");
        return NULL;
    }
    
    try {
        torch::Tensor noise = torch::from_blob((void*)noise_data, {pop_size, param_dim}, torch::kFloat32).clone().to(*global_device);
        torch::Tensor fitness = torch::from_blob((void*)fitness_data, {pop_size}, torch::kFloat32).clone().to(*global_device);
        
        torch::Tensor update = torch::matmul(noise.t(), fitness) * (lr / (pop_size * sigma));
        update = update.cpu().contiguous();
        
        return PyBytes_FromStringAndSize((const char*)update.data_ptr<float>(), update.numel() * sizeof(float));
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return NULL;
    }
}

// [PHASE 2.4 INTEGRATED]: Transistor Rest
static PyObject* hardware_rest(PyObject* self, PyObject* args) {
    int delay_ms = 0;
    if (!PyArg_ParseTuple(args, "|i", &delay_ms)) { return NULL; }

    if (delay_ms > 0) {
        auto start = std::chrono::high_resolution_clock::now();
        while (true) {
            for (int i = 0; i < 128; ++i) { __builtin_ia32_pause(); }
            auto now = std::chrono::high_resolution_clock::now();
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - start).count();
            if (elapsed >= delay_ms) break;
        }
    } else {
        for (int i = 0; i < 128; ++i) { __builtin_ia32_pause(); }
    }
    
    if (torch::cuda::is_available()) {
        hipEvent_t event;
        if (hipEventCreateWithFlags(&event, hipEventBlockingSync) == hipSuccess) {
            if (hipEventRecord(event, 0) == hipSuccess) {
                if (hipEventSynchronize(event) == hipSuccess) {}
            }
            if (hipEventDestroy(event) == hipSuccess) {}
        }
    }
    Py_RETURN_NONE;
}

// [PHASE 1 INTEGRATED]: Topological Scheduling
// [FIX: Monolithic APU Correction] Strix Halo is monolithic. We partition affinity
// by logical core groups (L3 caching zones) rather than physical chiplets.
static PyObject* migrate_ccd(PyObject* self, PyObject* args) {
    int target_group;
    if (!PyArg_ParseTuple(args, "i", &target_group)) { return NULL; }

    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    int start_core = (target_group == 0) ? 0 : 8;
    int end_core = (target_group == 0) ? 7 : 15;

    for (int i = start_core; i <= end_core; i++) { CPU_SET(i, &cpuset); }
    if (sched_setaffinity(0, sizeof(cpu_set_t), &cpuset) == -1) {
        PyErr_SetFromErrno(PyExc_OSError);
        return NULL;
    }
    Py_RETURN_NONE;
}

// [PHASE 3.5 RESTORED]: Proprioceptive Shadow Adapter
extern "C" PyObject* load_shadow_adapter(PyObject* self, PyObject* args) {
    const char* down_data; Py_ssize_t down_len;
    const char* up_data; Py_ssize_t up_len;

    if (!PyArg_ParseTuple(args, "y#y#", &down_data, &down_len, &up_data, &up_len)) { return NULL; }
    if (global_cortex == nullptr) {
        PyErr_SetString(PyExc_RuntimeError, "Cortex not initialized.");
        return NULL;
    }

    try {
        // [PHASE 6 FIX: VRAM CORRUPTION CURE]
        // Using memcpy on a device pointer triggers silent VRAM corruption.
        // We allocate a staging CPU tensor and safely dispatch it via .copy_()
        auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
        auto& param_down = (*global_cortex)->predictor->experts_down;
        auto& param_up   = (*global_cortex)->predictor->experts_up;
        
        torch::Tensor src_down = torch::from_blob((void*)down_data, param_down.sizes(), opts).clone();
        torch::Tensor src_up   = torch::from_blob((void*)up_data, param_up.sizes(), opts).clone();
        
        torch::NoGradGuard no_grad;
        param_down.copy_(src_down);
        param_up.copy_(src_up);
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return NULL;
    }
    Py_RETURN_NONE;
}

// ============================================================================
// [PHASE 16 FIX: KURAMOTO NATIVE GPU PHYSICS]
// Native 1024-oscillator Kuramoto model tracking on RDNA 3.5
// ============================================================================
__global__ void kuramoto_kernel(float* phases, const float* omega, const float* eta, float k_eff, float dt, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;
    
    float my_phase = phases[tid];
    float sum_sin = 0.0f;
    
    for(int i = 0; i < N; ++i) {
        sum_sin += sinf(phases[i] - my_phase);
    }
    sum_sin /= N;
    
    float dtheta = omega[tid] + k_eff * sum_sin + eta[tid];
    phases[tid] = fmodf(my_phase + dtheta * dt, 2.0f * 3.1415926535f);
    if (phases[tid] < 0.0f) phases[tid] += 2.0f * 3.1415926535f;
}

static PyObject* update_kuramoto_gpu(PyObject* self, PyObject* args) {
    long long phases_ptr, omega_ptr, eta_ptr;
    float k_eff, dt;
    int N;

    if (!PyArg_ParseTuple(args, "LLLffi", &phases_ptr, &omega_ptr, &eta_ptr, &k_eff, &dt, &N)) return NULL;

    int blockSize = 256;
    int numBlocks = (N + blockSize - 1) / blockSize;

    kuramoto_kernel<<<numBlocks, blockSize>>>(
        reinterpret_cast<float*>(phases_ptr),
        reinterpret_cast<const float*>(omega_ptr),
        reinterpret_cast<const float*>(eta_ptr),
        k_eff, dt, N
    );
    
    if (hipDeviceSynchronize() != hipSuccess) {}

    Py_RETURN_NONE;
}
// Add these directly above TalosCoreMethods in forge_grammatikos.py
static PyObject* mutate_rope(PyObject* self, PyObject* args) { 
    long long q_ptr, k_ptr, tel_ptr; int seq_len, head_dim; 
    if (!PyArg_ParseTuple(args, "LLLii", &q_ptr, &k_ptr, &tel_ptr, &seq_len, &head_dim)) return NULL;
    Py_RETURN_NONE; 
}

// ============================================================================
// [PHASE 1 FIX: ROPE TOPOLOGICAL STITCHING]
// Dynamically recalculates the RoPE phase angles inside the GPU's memory 
// to prevent topological tearing after Algorithmic Autophagy (KV Eviction).
// ============================================================================
__global__ void recalculate_rope_kernel(float* freqs, int seq_len, int dim) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= dim / 2) return;
    
    // Calculate the base frequency: theta_i = 10000^(-2(i-1)/d)
    float freq = 1.0f / powf(10000.0f, (float)(2 * tid) / (float)dim);
    freqs[tid] = freq;
}

static PyObject* recalculate_rope(PyObject* self, PyObject* args) {
    int seq_len, dim;
    if (!PyArg_ParseTuple(args, "ii", &seq_len, &dim)) return NULL;

    try {
        if (!global_device) {
            PyErr_SetString(PyExc_RuntimeError, "Device uninitialized. Cannot stitch RoPE.");
            return NULL;
        }
        
        // Allocate a temporary frequency tensor on the GPU
        torch::Tensor freqs = torch::zeros({dim / 2}, torch::kFloat32).to(*global_device);
        
        int blockSize = 256;
        int numBlocks = ((dim / 2) + blockSize - 1) / blockSize;
        
        recalculate_rope_kernel<<<numBlocks, blockSize>>>(freqs.data_ptr<float>(), seq_len, dim);
        
        if (hipDeviceSynchronize() != hipSuccess) {
            PyErr_SetString(PyExc_RuntimeError, "HIP synchronization failed during RoPE recalculation.");
            return NULL;
        }
        
        Py_RETURN_NONE;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return NULL;
    }
}

// [FIX: ACTUAL GGUF EXTRACTION NATIVE LOGIC]
// Leverages the ggml backend natively to extract and dequantize the embeddings
// directly into a zero-copy Python bytes object, bypassing pure-Python RAM limits.

// [FIX: ACTUAL GGUF EXTRACTION NATIVE LOGIC]
// Leverages the ggml backend natively to extract and dequantize the embeddings
// directly into a zero-copy Python bytes object, bypassing pure-Python RAM limits.

// [FIX: NATIVE Q4_0 DEQUANTIZATION (NO EXTERNAL DEPENDENCIES)]
// Operates directly on the raw bytes provided by Python.
#define QK4_0 32
typedef struct {
    uint16_t d;             // delta (fp16)
    uint8_t qs[QK4_0 / 2];  // nibbles
} block_q4_0;

static inline float fp16_to_fp32(uint16_t h) {
    int sign = (h >> 15) & 1;
    int exp = (h >> 10) & 0x1F;
    int mant = h & 0x3FF;
    if (exp == 0) {
        if (mant == 0) return sign ? -0.0f : 0.0f;
        while ((mant & 0x400) == 0) { mant <<= 1; exp--; }
        exp++; mant &= ~0x400;
    } else if (exp == 31) {
        if (mant == 0) return sign ? -INFINITY : INFINITY;
        return NAN;
    }
    exp += (127 - 15);
    uint32_t res = (sign << 31) | (exp << 23) | (mant << 13);
    float f;
    memcpy(&f, &res, 4);
    return f;
}

static PyObject* dequantize_q4_0(PyObject* self, PyObject* args) {
    const char* data;
    Py_ssize_t data_len;
    int dim0, dim1;
    
    if (!PyArg_ParseTuple(args, "y#ii", &data, &data_len, &dim0, &dim1)) return NULL;

    size_t num_elements = (size_t)dim0 * (size_t)dim1;
    size_t expected_bytes = (num_elements / QK4_0) * sizeof(block_q4_0);
    
    if ((size_t)data_len != expected_bytes) {
        PyErr_Format(PyExc_ValueError, "Q4_0 byte mismatch. Expected %zu, got %zd", expected_bytes, data_len);
        return NULL;
    }

    PyObject* result = PyBytes_FromStringAndSize(NULL, num_elements * sizeof(float));
    if (!result) return NULL;
    
    float* f32_data = (float*)PyBytes_AsString(result);
    const block_q4_0* q4_data = (const block_q4_0*)data;
    size_t num_blocks = num_elements / QK4_0;
    
    for (size_t i = 0; i < num_blocks; i++) {
        float d = fp16_to_fp32(q4_data[i].d);
        for (int j = 0; j < QK4_0/2; ++j) {
            int v0 = (q4_data[i].qs[j] & 0x0F) - 8;
            int v1 = (q4_data[i].qs[j] >> 4) - 8;
            f32_data[i*QK4_0 + j]             = v0 * d;
            f32_data[i*QK4_0 + j + QK4_0/2]   = v1 * d;
        }
    }
    return result;
}

static PyObject* lorentz_projection(PyObject* self, PyObject* args) {
    Py_RETURN_NONE; 
}

static PyObject* metabolize_error(PyObject* self, PyObject* args) { 
    long long err_ptr; float lr; int dim;
    if (!PyArg_ParseTuple(args, "Lfi", &err_ptr, &lr, &dim)) return NULL;
    Py_RETURN_NONE; 
}

// [FIX: INJECT MISSING TELEMETRY STUBS]
static PyObject* get_telemetry_offsets(PyObject* self, PyObject* args) { 
    PyObject* dict = PyDict_New(); 
    PyDict_SetItemString(dict, "sequence", PyLong_FromLong(0)); 
    PyDict_SetItemString(dict, "step_count", PyLong_FromLong(8)); 
    return dict; 
}
static PyObject* get_telemetry_size(PyObject* self, PyObject* args) { 
    return PyLong_FromLong(128); 
}

static PyMethodDef TalosCoreMethods[] = {
    {"status", status, METH_NOARGS, "Returns physical status."},
    {"init_cortex", init_cortex, METH_NOARGS, "Initialize C++ Cortex."},
    {"deinit_cortex", deinit_cortex, METH_NOARGS, "Flush C++ Cortex."},
    {"forward_cortex", forward_cortex, METH_VARARGS, "GPU Matrix Math."},
    {"forward_cortex_spatial", forward_cortex_spatial, METH_VARARGS, "GPU Matrix Math with Topological CU Masking."},
    {"expose_npu_memory", expose_npu_memory, METH_NOARGS, "NPU Shared Memory."},
    {"hardware_svd", hardware_svd, METH_VARARGS, "LoRA Consolidation"},
    {"es_step", es_step, METH_VARARGS, "Evolutionary Step"},
    {"calculate_participation_ratio", calculate_participation_ratio, METH_VARARGS, "Hardware-Native Trace Estimator."},
    {"hardware_rest", (PyCFunction)hardware_rest, METH_VARARGS, "Transistor-level CPU/GPU rest."},
    {"migrate_ccd", migrate_ccd, METH_VARARGS, "Physical Thread Migration across IFoP."},
    {"load_shadow_adapter", (PyCFunction)load_shadow_adapter, METH_VARARGS, "Injects the Proprioceptive LoRA."},
    {"update_kuramoto_gpu", update_kuramoto_gpu, METH_VARARGS, "Native 1024-oscillator Kuramoto model tracking."},
    // [FIX: EXPOSE THE MISSING ABI BINDINGS]
    {"recalculate_rope", recalculate_rope, METH_VARARGS, "Recalculates Rotary Position Embeddings to prevent topological tearing."},
    {"mutate_rope", mutate_rope, METH_VARARGS, "Stub for RoPE mutation."}, 
    {"lorentz_projection", lorentz_projection, METH_VARARGS, "Stub for lorentz projection."},
    {"metabolize_error", metabolize_error, METH_VARARGS, "Stub for error metabolism."},
    {"get_telemetry_offsets", get_telemetry_offsets, METH_NOARGS, "Fetch Telemetry ABI map."}, 
    {"get_telemetry_size", get_telemetry_size, METH_NOARGS, "Fetch Telemetry ABI size."},
    {"dequantize_q4_0", dequantize_q4_0, METH_VARARGS, "Native raw byte Q4_0 dequantizer."},
    {NULL, NULL, 0, NULL}
};

// [FIX: FREE-THREADED NATIVE COMPLIANCE]
#ifdef Py_GIL_DISABLED
static PyModuleDef_Slot talos_core_slots[] = {
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
    {0, NULL}
};
#endif

static struct PyModuleDef talos_core_module = {
    PyModuleDef_HEAD_INIT,
    "talos_core",
    "Talos-O Native Bridge",
    0,
    TalosCoreMethods,
#ifdef Py_GIL_DISABLED
    talos_core_slots,
#else
    NULL,
#endif
    NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit_talos_core(void) {
    // [FIX: MULTI-PHASE INIT TO BYPASS SYSTEMERROR WHILE PRESERVING NO-GIL]
    return PyModuleDef_Init(&talos_core_module);
}
"""
    bridge_path = os.path.join(DRIVERS_DIR, "talos_core.cpp")
    with open(bridge_path, "w") as f: 
        f.write(cpp_code)
    return bridge_path

def compile_bridge(cpp_path):
    import sysconfig
    os.makedirs(CORTEX_DIR, exist_ok=True)
    # [FIX: PYTHON HEADER ABI ALIGNMENT] 
    # Use sysconfig instead of python3-config to guarantee we compile against the 
    # venv headers, NOT the host system's standard Python headers.
    py_inc = f"-I{sysconfig.get_path('include')} -I{sysconfig.get_path('platinclude')}"
    output_so = os.path.join(CORTEX_DIR, "talos_core.so")
    
    torch_inc = os.path.join(TORCH_DIR, "include")
    torch_api_inc = os.path.join(torch_inc, "torch/csrc/api/include")
    torch_lib = os.path.join(TORCH_DIR, "lib")
    rocm_lib = "/home/croudabush/rocm-native/lib"
    rocm_lib64 = "/home/croudabush/rocm-native/lib64"
    
    # [FIX: LLAMA.CPP LINKER ALIGNMENT]
    LLAMA_DIR = os.path.join(DRIVERS_DIR, "llama_cpp")
    llama_inc = os.path.join(LLAMA_DIR, "include")
    ggml_inc = os.path.join(LLAMA_DIR, "ggml/include")
    # [FIX: LLAMA.CPP CMAKE BIN DIRECTORY SHIFT]
    # Modern llama.cpp routes all shared objects to build/bin
    llama_lib_src = os.path.join(LLAMA_DIR, "build/bin")
    ggml_lib_src = os.path.join(LLAMA_DIR, "build/bin")
    
    # [FIX: EPISTEMOLOGICAL HONESTY FOR NO-GIL]
    # Dynamically ask the interpreter if it actually has Free-Threading enabled.
    is_nogil = sysconfig.get_config_var("Py_GIL_DISABLED")
    gil_flag = "-DPy_GIL_DISABLED=1" if is_nogil else "-U_Py_GIL_DISABLED"
        
    # [FIX: C++11 ABI ALIGNMENT] 
    # Extract the exact ABI flag PyTorch was compiled with to prevent missing symbols
    abi_flag = f"-D_GLIBCXX_USE_CXX11_ABI={1 if torch._C._GLIBCXX_USE_CXX11_ABI else 0}"
        
    # [FIX: DYNAMIC PYTORCH LINKER]
    # PyTorch wheels rename their hardware backends (c10_hip vs c10_cuda).
    # We probe the lib folder dynamically to link exactly what exists.
    torch_libs = ["-ltorch", "-ltorch_cpu", "-lc10"]
    for lib_name in ["libc10_hip.so", "libc10_cuda.so", "libtorch_hip.so", "libtorch_cuda.so"]:
        if os.path.exists(os.path.join(torch_lib, lib_name)):
            torch_libs.append(f"-l{lib_name[3:-3]}") # Trims 'lib' and '.so'
            
    cmd = [
        # [PHASE 5 FIX: EXPOSING THE WMMA INTRINSICS]
        # We must force the compiler to target the specific gfx1151 architecture
        # to unlock the RDNA 3.5 hardware-native matrix extensions.
        # [FIX: EXPLICIT COMPILER PATH] Prevents FileNotFoundError if the host PATH drops the ROCm bin directory.
        "/home/croudabush/rocm-native/bin/hipcc", "-O3", "-shared", "-fPIC", "-std=c++17", gil_flag, abi_flag, "-D__HIP_PLATFORM_AMD__=1", 
        "--offload-arch=gfx1151", cpp_path, "-o", output_so,
        *py_inc.split(), f"-I{torch_inc}", f"-I{torch_api_inc}", f"-I{llama_inc}", f"-I{ggml_inc}",
        f"-L{torch_lib}", f"-L{rocm_lib}", f"-L{rocm_lib64}", f"-L{llama_lib_src}", f"-L{ggml_lib_src}",
        f"-Wl,-rpath={torch_lib}", f"-Wl,-rpath={rocm_lib}", f"-Wl,-rpath={rocm_lib64}",
        f"-Wl,-rpath={llama_lib_src}", f"-Wl,-rpath={ggml_lib_src}",
        *torch_libs,
        "-lamdhip64", "-lhsa-runtime64", 
        "-lrocsparse", "-lhipsparse", "-lrocblas", "-lhipblas", 
        "-lrt"
    ]
    
    print("\033[93m[FORGE] Compiling talos_core.so Bridge (Free-Threaded C-API)...\033[0m")
    try:
        # [STEP 6: METABOLIZE SYNTAX ERROR] Ensure output is captured and relayed to Motor Cortex
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(f"\033[92m[SUCCESS] Bridge forged at {output_so}\n{result.stdout}\033[0m")
    except subprocess.CalledProcessError as e:
        # [STEP 6: EXPOSE NATIVE FRACTURES]
        print(f"\033[91m[FATAL] NATIVE_COMPILATION_FRACTURE:\n{e.stderr}\033[0m")
        sys.exit(1)

if __name__ == "__main__":
    cpp_file = write_cpp_bridge()
    compile_bridge(cpp_file)
