// SPDX-License-Identifier: Apache-2.0
// Talos-O Zero-Copy Kernel Introspection Probe (Forge v80.0 + NPU v2.0 / Axiom 9.3 & 9.7)
#include "vmlinux.h"
#include <bpf/bpf_helpers.h>

char LICENSE[] SEC("license") = "Dual BSD/GPL";

struct talos_ebpf_snapshot {
    __u64 sequence;               /* 0..7   */
    __u64 sched_samples;          /* 8..15  */
    __u64 ebpf_sched_max_lat_ns;  /* 16..23 */
    __u64 ebpf_sched_last_lat_ns; /* 24..31 */
    __u64 ebpf_bo_moves;          /* 32..39 */
    __u64 ebpf_npu_jobs;          /* 40..47: amdxdna:xdna_job events */
    __u64 ebpf_npu_irqs;          /* 48..55: amdxdna:mbox_irq_handle events */
    __u64 reserved[25];           /* Exact 256-byte (4 x 64B cache lines) mmapable struct */
};

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, struct talos_ebpf_snapshot);
    __uint(map_flags, BPF_F_MMAPABLE);
} talos_telem_map SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_HASH);
    __uint(max_entries, 16384);
    __type(key, __u32);
    __type(value, __u64);
} wakeup_ts_map SEC(".maps");

SEC("tracepoint/sched/sched_wakeup")
int handle_sched_wakeup(struct trace_event_raw_sched_wakeup_template *ctx) {
    __u32 pid = ctx->pid;
    __u64 ts = bpf_ktime_get_ns();
    bpf_map_update_elem(&wakeup_ts_map, &pid, &ts, BPF_ANY);
    return 0;
}

SEC("tracepoint/sched/sched_switch")
int handle_sched_switch(struct trace_event_raw_sched_switch *ctx) {
    __u32 pid = ctx->next_pid;
    __u64 *ts = bpf_map_lookup_elem(&wakeup_ts_map, &pid);
    if (!ts)
        return 0;

    __u64 now = bpf_ktime_get_ns();
    __u64 delta = (now > *ts) ? (now - *ts) : 0;
    bpf_map_delete_elem(&wakeup_ts_map, &pid);

    __u32 zero = 0;
    struct talos_ebpf_snapshot *snap = bpf_map_lookup_elem(&talos_telem_map, &zero);
    if (snap) {
        __sync_fetch_and_add(&snap->sequence, 1);
        __sync_fetch_and_add(&snap->sched_samples, 1);
        snap->ebpf_sched_last_lat_ns = delta;
        if (delta > snap->ebpf_sched_max_lat_ns)
            snap->ebpf_sched_max_lat_ns = delta;
    }
    return 0;
}

SEC("tracepoint/amdgpu/amdgpu_bo_move")
int handle_amdgpu_bo_move(void *ctx) {
    __u32 zero = 0;
    struct talos_ebpf_snapshot *snap = bpf_map_lookup_elem(&talos_telem_map, &zero);
    if (snap) {
        __sync_fetch_and_add(&snap->sequence, 1);
        __sync_fetch_and_add(&snap->ebpf_bo_moves, 1);
    }
    return 0;
}

SEC("tracepoint/amdxdna/xdna_job")
int handle_amdxdna_job(void *ctx) {
    __u32 zero = 0;
    struct talos_ebpf_snapshot *snap = bpf_map_lookup_elem(&talos_telem_map, &zero);
    if (snap) {
        __sync_fetch_and_add(&snap->sequence, 1);
        __sync_fetch_and_add(&snap->ebpf_npu_jobs, 1);
    }
    return 0;
}

SEC("tracepoint/amdxdna/mbox_irq_handle")
int handle_amdxdna_irq(void *ctx) {
    __u32 zero = 0;
    struct talos_ebpf_snapshot *snap = bpf_map_lookup_elem(&talos_telem_map, &zero);
    if (snap) {
        __sync_fetch_and_add(&snap->sequence, 1);
        __sync_fetch_and_add(&snap->ebpf_npu_irqs, 1);
    }
    return 0;
}
