#!/usr/bin/env python3
"""
TALOS-O SYSTEM MONITOR (MARK IV - UNIFIED KERNEL + COGNITIVE PROPRIOCEPTOR)
Philosophy: Dependency-Free | Pure ANSI | Zero-Syscall eBPF mmap | 256B SHM | CCD1 Housekeeping
"""

import argparse
import shutil
import sys
import time
from datetime import datetime

from talos_ebpf_client import TalosSubstrateClient, pin_ccd1_housekeeping

# Pin strictly to CCD1 housekeeping (8-11, 24-27) — off CCD0 L3 & off isolated pacemaker (14-15,30-31)
PINNED_CPUS = pin_ccd1_housekeeping()

REFRESH_RATE = 0.25  # 4 Hz
ESC, RESET, BOLD = "\033[", "\033[0m", "\033[1m"
GREEN, RED, YELLOW = f"{ESC}32m", f"{ESC}31m", f"{ESC}33m"
CYAN, MAGENTA, DIM = f"{ESC}36m", f"{ESC}35m", f"{ESC}2m"
CLEAR_SCREEN, HOME = f"{ESC}2J", f"{ESC}H"


def draw_bar(val: float, width: int, color: str) -> str:
    filled = int(max(0.0, min(1.0, val)) * width)
    return f"{color}{'█' * filled}{'░' * (width - filled)}{RESET}"


def render_frame(client: TalosSubstrateClient, clear_home: bool = True) -> None:
    cols, _rows = shutil.get_terminal_size((96, 30))
    width = min(cols, 110)

    k = client.read_kernel_snapshot()
    shm_online, st, torn = client.read_biophysical_state()

    t_color = RED if k.tctl_c >= 85.0 else (YELLOW if k.tctl_c >= 70.0 else GREEN)
    brake_labels = {0: f"{GREEN}0 (NORMAL){RESET}", 1: f"{YELLOW}1 (SOFT_BRAKE){RESET}", 2: f"{RED}2 (HARD_BRAKE){RESET}"}
    brake_str = brake_labels.get(k.brake_level, f"{RED}{k.brake_level}{RESET}")

    out = []
    if clear_home:
        out.append(HOME)

    header = f"{BOLD}{CYAN}TALOS-O ZERO-COPY PROPRIOCEPTOR (MARK IV){RESET} | {datetime.now().strftime('%H:%M:%S')}"
    out.append(header)
    out.append("=" * width)

    # --- SECTION 1: ZERO-SYSCALL KERNEL eBPF & sched_ext SUBSTRATE ---
    out.append(f"{BOLD}{CYAN}[KERNEL SUBSTRATE — ZERO-SYSCALL BPF_F_MMAPABLE]{RESET}")
    if k.ebpf_online:
        out.append(
            f"  eBPF Telemetry : {GREEN}ONLINE{RESET} | seq={k.seq:<10d} "
            f"rate={k.sched_rate_hz:6.0f} ev/s | last={k.last_lat_us:6.2f}us | max={k.max_lat_us:8.1f}us"
        )
        out.append(
            f"  AMDGPU DMA/TTM : bo_moves={k.bo_moves:<10d} (delta +{k.bo_moves_delta:<4d})"
        )
    else:
        out.append(f"  eBPF Telemetry : {YELLOW}OFFLINE{RESET} ({k.ebpf_error} — run with sudo for zero-syscall mmap)")

    scx_color = GREEN if k.scx_state == "enabled" else YELLOW
    if k.scx_map_online:
        out.append(
            f"  sched_ext Ops  : {scx_color}{k.scx_state}({k.scx_ops}){RESET} | Brake: {brake_str}"
        )
        out.append(
            f"  DSQ Counters   : autonomic={k.autonomic_dispatches:<8d} "
            f"cortex={k.cortex_dispatches:<8d} throttled={k.cortex_throttled:<8d}"
        )
    else:
        out.append(
            f"  sched_ext Ops  : {scx_color}{k.scx_state}({k.scx_ops}){RESET} | "
            f"Brake map: {YELLOW}OFFLINE{RESET} ({k.scx_error})"
        )

    edac_color = RED if k.edac_ue > 0 else (YELLOW if k.edac_ce > 0 else GREEN)
    out.append(
        f"  Thermals & Fan : Tctl={t_color}{k.tctl_c:5.1f}C{RESET} | PPT={k.ppt_w:5.1f}W | "
        f"Fan1={k.fan1_rpm:4d}rpm Fan2={k.fan2_rpm:4d}rpm"
    )
    out.append(
        f"  PSI & Memory   : PSI_mem(10s)={k.psi_mem_avg10:5.2f}% | PSI_cpu(10s)={k.psi_cpu_avg10:5.2f}% | "
        f"EDAC CE/UE={edac_color}{k.edac_ce}/{k.edac_ue}{RESET}"
    )
    out.append("-" * width)

    # --- SECTION 2: 256-BYTE COGNITIVE BIOPHYSICAL MATRIX (/dev/shm/talos_telemetry) ---
    if shm_online:
        warn = f" {RED}[SEQLOCK TORN]{RESET}" if torn else ""
        out.append(f"{BOLD}{MAGENTA}[COGNITIVE MATRIX — 256B ZERO-COPY SHM: LIVE]{RESET}{warn}")
        out.append(f"  COGNITIVE STEP : {st.step_count:<12d} | T_die(SHM): {st.t_cpu:5.1f}C ({st.dT_dt:+.2f}C/s)")
        out.append(f"  SATISFACTION   : {st.satisfaction:.4f} {draw_bar(st.satisfaction, 30, GREEN)}")
        out.append(f"  KURAMOTO PHASE : {st.kuramoto_r:.4f} {draw_bar(st.kuramoto_r, 30, CYAN)}")
        out.append(f"  ENTROPY        : {st.entropy:.4f} {draw_bar(min(1.0, st.entropy / 2.0), 30, RED)}")
        out.append(f"  CERTX DRIFT(D) : {st.certx_drift_d:.4f} {draw_bar(min(1.0, st.certx_drift_d / 1.125), 30, MAGENTA)}")
        out.append(f"  VIRTUE GRAD    : {st.gradient_dvdt:+.4f} | Friction: {st.gbnf_friction_index:.3f} | CERTX Tau: {st.certx_tau_decay:.4f}")
        if hasattr(st, "npu_ext") and st.npu_ext.abi_magic == 0x544C5332:
            ext = st.npu_ext
            pmodes = {0: "DEFAULT", 1: "LOW", 2: "MEDIUM", 3: "HIGH", 4: "TURBO"}
            pm = pmodes.get(ext.npu_power_mode, str(ext.npu_power_mode))
            h_ok = bool(ext.npu_health_flags & 0x01) and not bool(ext.npu_health_flags & 0x08)
            h_tag = f"{GREEN}BOUND{RESET}" if h_ok else f"{YELLOW}DEGRADED{RESET}"
            out.append(
                f"  NPU BRAINSTEM  : {h_tag} | cols={st.ebpf_npu_active_cols} pmode={pm} "
                f"cycles={ext.npu_cycle_count} last={ext.npu_last_disp_us}us p99={ext.npu_p99_disp_us}us"
            )
            out.append(
                f"  NPU HOMEOSTASIS: F={ext.npu_free_energy:.2f} | vote=L{ext.npu_brake_vote} | "
                f"token={ext.npu_thermal_token}% | crc32=0x{ext.npu_binary_crc32:08x}"
            )
    else:
        out.append(f"{BOLD}{YELLOW}[COGNITIVE MATRIX — STANDBY]{RESET} {DIM}(/dev/shm/talos_telemetry offline; auto-attaches on ignition){RESET}")

    out.append("-" * width)
    out.append(f"{BOLD}[CCD1 HOUSEKEEPING ISOLATED: CPUs {','.join(map(str, PINNED_CPUS))}]{RESET}")
    sys.stdout.write("\n".join(out) + "\n")
    sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="Talos-O Mark IV Zero-Copy Monitor")
    parser.add_argument("--once", action="store_true", help="Render one live snapshot and exit")
    args = parser.parse_args()

    client = TalosSubstrateClient()
    try:
        if args.once:
            # Take a short 0.25s warmup sample so sched_rate_hz is populated
            client.read_kernel_snapshot()
            time.sleep(0.25)
            render_frame(client, clear_home=False)
            return

        sys.stdout.write(CLEAR_SCREEN)
        while True:
            render_frame(client, clear_home=True)
            time.sleep(REFRESH_RATE)
    except KeyboardInterrupt:
        sys.stdout.write(f"\n{RESET}[MONITOR] Disconnected cleanly.\n")
    finally:
        client.close()


if __name__ == "__main__":
    main()
