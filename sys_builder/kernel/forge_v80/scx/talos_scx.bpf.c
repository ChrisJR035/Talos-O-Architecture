// SPDX-License-Identifier: GPL-2.0
// Talos-O Phronesis sched_ext Autonomic Scheduler & Sub-Millisecond Thermal Brake (Axioms 3.3 & 10.1)
#include "vmlinux.h"
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>
#include <bpf/bpf_core_read.h>

char _license[] SEC("license") = "GPL";

#define DSQ_AUTONOMIC        0ULL
#define DSQ_GENERAL          1ULL
#define DSQ_CORTEX           2ULL

#define SLICE_SOFT_NS        (2ULL * 1000000ULL)    /* 2 ms under SOFT_BRAKE */
#define SLICE_HARD_NS        (500ULL * 1000ULL)     /* 500 us under HARD_BRAKE */
#define HARD_BRAKE_PERIOD_NS (200ULL * 1000000ULL)  /* 1 burst / 200 ms on CPU 0 */

struct talos_scx_config {
    __u64 brainstem_cgid;
    __u64 cortex_cgid;
};

struct talos_brake_ctrl {
    __u32 brake_level;          /* 0..3:   0=NORMAL, 1=SOFT_BRAKE, 2=HARD_BRAKE */
    __u32 vote_npu;             /* 4..7:   talos_npu_daemon v19.0 vote */
    __u64 autonomic_dispatches; /* 8..15:  kernel counter */
    __u64 cortex_dispatches;    /* 16..23: kernel counter */
    __u64 cortex_throttled;     /* 24..31: kernel counter */
    __u64 last_hard_ns;         /* 32..39: kernel timestamp */
    __u32 vote_guard;           /* 40..43: talos-autonomic-guard.py vote */
    __u32 vote_manual;          /* 44..47: operator manual override vote */
    __u64 npu_ts_ns;            /* 48..55: CLOCK_MONOTONIC ns of last NPU vote */
    __u64 guard_ts_ns;          /* 56..63: CLOCK_MONOTONIC ns of last Guard vote */
};
_Static_assert(sizeof(struct talos_brake_ctrl) == 64, "talos_brake_ctrl must stay 64 bytes");

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, struct talos_scx_config);
} talos_scx_cfg SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, struct talos_brake_ctrl);
    __uint(map_flags, BPF_F_MMAPABLE);
} talos_brake_state SEC(".maps");

static __always_inline __u64 classify_task(struct task_struct *p)
{
    __u32 zero = 0;
    struct talos_scx_config *cfg = bpf_map_lookup_elem(&talos_scx_cfg, &zero);
    if (!cfg)
        return DSQ_GENERAL;

    struct kernfs_node *kn = BPF_CORE_READ(p, cgroups, dfl_cgrp, kn);
    #pragma unroll
    for (int depth = 0; depth < 5; depth++) {
        if (!kn)
            break;
        __u64 id = BPF_CORE_READ(kn, id);
        if (cfg->brainstem_cgid && id == cfg->brainstem_cgid)
            return DSQ_AUTONOMIC;
        if (cfg->cortex_cgid && id == cfg->cortex_cgid)
            return DSQ_CORTEX;
        kn = BPF_CORE_READ(kn, __parent);
    }
    return DSQ_GENERAL;
}

SEC("struct_ops/talos_select_cpu")
s32 BPF_PROG(talos_select_cpu, struct task_struct *p, s32 prev_cpu, u64 wake_flags)
{
    bool is_idle = false;
    s32 cpu = scx_bpf_select_cpu_dfl(p, prev_cpu, wake_flags, &is_idle);

    if (is_idle) {
        __u64 cls = classify_task(p);
        __u32 zero = 0;
        struct talos_brake_ctrl *st = bpf_map_lookup_elem(&talos_brake_state, &zero);
        __u32 brake = st ? st->brake_level : 0;

        /* Bypass direct local dispatch for Cortex whenever any thermal brake is active */
        if (cls != DSQ_CORTEX || brake == 0) {
            if (cls == DSQ_AUTONOMIC && st)
                __sync_fetch_and_add(&st->autonomic_dispatches, 1);
            else if (cls == DSQ_CORTEX && st)
                __sync_fetch_and_add(&st->cortex_dispatches, 1);
            scx_bpf_dsq_insert(p, SCX_DSQ_LOCAL, SCX_SLICE_DFL, 0);
        }
    }
    return cpu;
}

SEC("struct_ops/talos_enqueue")
void BPF_PROG(talos_enqueue, struct task_struct *p, u64 enq_flags)
{
    __u64 cls = classify_task(p);
    __u32 zero = 0;
    struct talos_brake_ctrl *st = bpf_map_lookup_elem(&talos_brake_state, &zero);
    __u32 brake = st ? st->brake_level : 0;

    if (cls == DSQ_AUTONOMIC) {
        if (st)
            __sync_fetch_and_add(&st->autonomic_dispatches, 1);
        scx_bpf_dsq_insert(p, DSQ_AUTONOMIC, SCX_SLICE_DFL, enq_flags);
    } else if (cls == DSQ_CORTEX) {
        __u64 slice = SCX_SLICE_DFL;
        if (brake == 1)
            slice = SLICE_SOFT_NS;
        else if (brake >= 2)
            slice = SLICE_HARD_NS;
        if (st)
            __sync_fetch_and_add(&st->cortex_dispatches, 1);
        scx_bpf_dsq_insert(p, DSQ_CORTEX, slice, enq_flags);
    } else {
        scx_bpf_dsq_insert(p, DSQ_GENERAL, SCX_SLICE_DFL, enq_flags);
    }
}

SEC("struct_ops/talos_dispatch")
void BPF_PROG(talos_dispatch, s32 cpu, struct task_struct *prev)
{
    if (scx_bpf_dsq_move_to_local(DSQ_AUTONOMIC))
        return;
    if (scx_bpf_dsq_move_to_local(DSQ_GENERAL))
        return;

    __u32 zero = 0;
    struct talos_brake_ctrl *st = bpf_map_lookup_elem(&talos_brake_state, &zero);
    __u32 brake = st ? st->brake_level : 0;

    if (brake == 0) {
        scx_bpf_dsq_move_to_local(DSQ_CORTEX);
        return;
    }

    if (brake == 1) {
        if (cpu >= 0 && cpu < 8) {
            scx_bpf_dsq_move_to_local(DSQ_CORTEX);
        } else if (st) {
            __sync_fetch_and_add(&st->cortex_throttled, 1);
        }
        return;
    }

    /* brake >= 2 (HARD_BRAKE): quarantine Cortex to CPU 0, 500 us / 200 ms */
    if (cpu == 0) {
        __u64 now = bpf_ktime_get_ns();
        if (st && (now - st->last_hard_ns) >= HARD_BRAKE_PERIOD_NS) {
            st->last_hard_ns = now;
            scx_bpf_dsq_move_to_local(DSQ_CORTEX);
        } else if (st) {
            __sync_fetch_and_add(&st->cortex_throttled, 1);
        }
    } else if (st) {
        __sync_fetch_and_add(&st->cortex_throttled, 1);
    }
}

SEC("struct_ops.s/talos_init")
s32 BPF_PROG(talos_init)
{
    s32 err;
    err = scx_bpf_create_dsq(DSQ_AUTONOMIC, -1);
    if (err)
        return err;
    err = scx_bpf_create_dsq(DSQ_GENERAL, -1);
    if (err)
        return err;
    err = scx_bpf_create_dsq(DSQ_CORTEX, -1);
    if (err)
        return err;
    return 0;
}

SEC("struct_ops/talos_exit")
void BPF_PROG(talos_exit, struct scx_exit_info *ei)
{
    (void)ei;
}

SEC(".struct_ops.link")
struct sched_ext_ops talos_ops = {
    .select_cpu = (void *)talos_select_cpu,
    .enqueue    = (void *)talos_enqueue,
    .dispatch   = (void *)talos_dispatch,
    .init       = (void *)talos_init,
    .exit       = (void *)talos_exit,
    .timeout_ms = 30000,
    .name       = "talos_phronesis",
};
