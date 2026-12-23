#ifndef TALOS_BIOPHYSICAL_STATE_V2_H
#define TALOS_BIOPHYSICAL_STATE_V2_H

#include <stdint.h>

struct BiophysicalState {
    uint64_t sequence;                          /* 0..7 */
    uint64_t step_count;                        /* 8..15 */
    uint8_t  thermal_state;                     /* 16 */
    uint8_t  padding[7];                        /* 17..23 */
    double   gradient_dvdt;                     /* 24..31 */
    double   satisfaction;                      /* 32..39 */
    double   kuramoto_r;                        /* 40..47 */
    double   entropy;                           /* 48..55 */
    double   certx_drift_d;                     /* 56..63 */
    double   certx_tau_decay;                   /* 64..71 */
    double   certx_zeta_stability;              /* 72..79 */
    double   certx_rigidity_tau_r;              /* 80..87 */
    double   certx_coord_ratio;                 /* 88..95 */
    double   t_cpu;                             /* 96..103 */
    double   dT_dt;                             /* 104..111 */
    float    projected_constraint_deviation[5]; /* 112..131 */
    uint8_t  tau_manifold_hmac[32];             /* 132..163 */
    uint8_t  implicit_padding[4];               /* 164..167 */
    double   gbnf_friction_index;               /* 168..175 */
    uint64_t ebpf_psi_mem_some_us;              /* 176..183 */
    uint64_t ebpf_psi_cpu_some_us;              /* 184..191 */
    uint64_t ebpf_sched_max_lat_ns;             /* 192..199 */
    uint64_t ebpf_kfd_evictions;                /* 200..207 */
    uint32_t ebpf_gtt_used_mb;                  /* 208..211 */
    uint32_t ebpf_cma_free_mb;                  /* 212..215 */
    uint32_t ebpf_pkg_power_mw;                 /* 216..219 */
    uint16_t ebpf_npu_active_cols;              /* 220..221 */
    uint16_t ebpf_taint_mask;                   /* 222..223 */
    uint8_t  certx_padding[32];                 /* 224..255 */
};

_Static_assert(sizeof(struct BiophysicalState) == 256, "BiophysicalState must be 256 bytes");
_Static_assert(__builtin_offsetof(struct BiophysicalState, tau_manifold_hmac) == 132, "offset 132");
_Static_assert(__builtin_offsetof(struct BiophysicalState, gbnf_friction_index) == 168, "offset 168");
_Static_assert(__builtin_offsetof(struct BiophysicalState, ebpf_psi_mem_some_us) == 176, "offset 176");
_Static_assert(__builtin_offsetof(struct BiophysicalState, certx_padding) == 224, "offset 224");

#endif
