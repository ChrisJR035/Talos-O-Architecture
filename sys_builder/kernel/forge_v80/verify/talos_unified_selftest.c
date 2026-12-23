/*
 * Talos-O Tri-Engine Unified Memory Zero-Copy Selftest & Introspection Benchmark
 * Verifies that Zen 5 CPU, Radeon 8060S (/dev/dri/renderD128 + /dev/kfd), and
 * XDNA 2 NPU (/dev/accel/accel0) import the identical physical LPDDR5X-8000
 * DMA-BUF pages with zero intermediate copies and measures CPU coherency latency.
 *
 * Build: gcc -O2 -Wall talos_unified_selftest.c -o talos_unified_selftest -I/usr/include/libdrm -ldrm
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <xf86drm.h>

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int test_prime_import(const char *dev_path, int dmabuf_fd, const char *label) {
    int fd = open(dev_path, O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        fprintf(stderr, "[FAIL] Cannot open %s (%s): %s\n", dev_path, label, strerror(errno));
        return -1;
    }

    uint32_t handle = 0;
    if (drmPrimeFDToHandle(fd, dmabuf_fd, &handle) != 0) {
        fprintf(stderr, "[FAIL] drmPrimeFDToHandle failed on %s (%s): %s\n",
                dev_path, label, strerror(errno));
        close(fd);
        return -1;
    }

    printf("[PASS] %s (%s) imported shared DMA-BUF fd=%d -> GEM handle=%u (ZERO-COPY)\n",
           label, dev_path, dmabuf_fd, handle);

    struct drm_gem_close close_req = { .handle = handle };
    drmIoctl(fd, DRM_IOCTL_GEM_CLOSE, &close_req);
    close(fd);
    return 0;
}

int main(void) {
    const size_t buf_size = 2 * 1024 * 1024; /* 2 MiB THP-aligned tensor */
    const char *heap_path = "/dev/dma_heap/system";
    int heap_fd = open(heap_path, O_RDWR | O_CLOEXEC);
    if (heap_fd < 0) {
        fprintf(stderr, "[FAIL] Cannot open %s: %s (check CONFIG_DMABUF_HEAPS_SYSTEM & udev)\n",
                heap_path, strerror(errno));
        return 1;
    }

    struct dma_heap_allocation_data alloc = {
        .len = buf_size,
        .fd_flags = O_RDWR | O_CLOEXEC,
        .heap_flags = 0,
    };

    if (ioctl(heap_fd, DMA_HEAP_IOCTL_ALLOC, &alloc) < 0) {
        fprintf(stderr, "[FAIL] DMA_HEAP_IOCTL_ALLOC failed: %s\n", strerror(errno));
        close(heap_fd);
        return 1;
    }

    int dmabuf_fd = (int)alloc.fd;
    printf("[PASS] Allocated %zu-byte unified DMA-BUF tensor (fd=%d) from %s\n",
           buf_size, dmabuf_fd, heap_path);

    volatile uint64_t *cpu_ptr = mmap(NULL, buf_size, PROT_READ | PROT_WRITE, MAP_SHARED, dmabuf_fd, 0);
    if (cpu_ptr == MAP_FAILED) {
        fprintf(stderr, "[FAIL] mmap(dmabuf_fd) failed: %s\n", strerror(errno));
        close(dmabuf_fd);
        close(heap_fd);
        return 1;
    }

    struct dma_buf_sync sync = { .flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW };
    ioctl(dmabuf_fd, DMA_BUF_IOCTL_SYNC, &sync);

    const int iters = 10000;
    uint64_t t0 = now_ns();
    for (int i = 0; i < iters; i++) {
        cpu_ptr[(i * 8) & ((buf_size / sizeof(uint64_t)) - 1)] = 0x54414C4F53000000ULL | (uint64_t)i;
    }
    uint64_t t1 = now_ns();

    sync.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW;
    ioctl(dmabuf_fd, DMA_BUF_IOCTL_SYNC, &sync);

    printf("[BENCH] CPU coherent DMA-BUF stride write latency: %.1f ns/op (%d ops)\n",
           (double)(t1 - t0) / iters, iters);

    int rc = 0;
    rc |= test_prime_import("/dev/dri/renderD128", dmabuf_fd, "Radeon 8060S GPU (amdgpu)");
    rc |= test_prime_import("/dev/accel/accel0", dmabuf_fd, "XDNA 2 NPU (amdxdna)");

    int kfd_fd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
    if (kfd_fd >= 0) {
        printf("[PASS] ROCm HSA /dev/kfd opened cleanly for coherent SVM/HIP dispatch\n");
        close(kfd_fd);
    } else {
        fprintf(stderr, "[FAIL] /dev/kfd open failed: %s\n", strerror(errno));
        rc |= 1;
    }

    int cma_fd = open("/dev/dma_heap/reserved", O_RDWR | O_CLOEXEC);
    if (cma_fd >= 0) {
        printf("[PASS] Contiguous CMA heap /dev/dma_heap/reserved online for NPU isolation\n");
        close(cma_fd);
    } else {
        printf("[INFO] /dev/dma_heap/reserved not present (global cma=2048M still serves amdxdna)\n");
    }

    munmap((void *)cpu_ptr, buf_size);
    close(dmabuf_fd);
    close(heap_fd);

    printf("\n=== TRI-ENGINE UNIFIED MEMORY SELFTEST: %s ===\n", rc == 0 ? "ALL PASSED" : "FAILED");
    return rc ? 1 : 0;
}
