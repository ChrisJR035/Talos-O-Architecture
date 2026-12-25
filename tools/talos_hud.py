#!/usr/bin/env python3
"""
TALOS-O SYSTEM HUD (MARK IV - THE UNIFIED PROPRIOCEPTOR)
Philosophy: CCD1 Housekeeping Isolated | Zero-Syscall eBPF & sched_ext mmap | 256B SHM | Async Logs
"""

import argparse
import collections
import os
import subprocess
import sys
import threading
import time
from datetime import datetime

from rich.align import Align
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from talos_ebpf_client import (
    KernelTelemetrySnapshot,
    TalosSubstrateClient,
    pin_ccd1_housekeeping,
)

# Pin UI strictly to CCD1 housekeeping (8-11, 24-27)
PINNED_CPUS = pin_ccd1_housekeeping()

SERVICE_NAME = "talos-omni.service"
VOICE_BUFFER_SIZE = 200

voice_history = collections.deque(maxlen=VOICE_BUFFER_SIZE)
monologue_history = collections.deque(maxlen=VOICE_BUFFER_SIZE)


def _read_monologue() -> None:
    """Asynchronous non-blocking reader for /tmp/talos_monologue.fifo pinned to CCD1 housekeeping."""
    pin_ccd1_housekeeping()
    fifo_path = "/tmp/talos_monologue.fifo"
    if not os.path.exists(fifo_path):
        try:
            os.mkfifo(fifo_path)
        except OSError:
            pass

    while True:
        try:
            fd = os.open(fifo_path, os.O_RDONLY | os.O_NONBLOCK)
            with os.fdopen(fd, "r", encoding="utf-8", errors="replace") as f:
                while True:
                    line = f.readline()
                    if not line:
                        break
                    if line.strip():
                        monologue_history.append(Text(line.strip(), style="bold magenta"))
            time.sleep(0.05)
        except OSError:
            time.sleep(0.15)


def make_layout() -> Layout:
    layout = Layout(name="root")
    layout.split(
        Layout(name="header", size=3),
        Layout(name="main", ratio=1),
        Layout(name="footer", size=3),
    )
    layout["main"].split_row(
        Layout(name="left_col", ratio=1),
        Layout(name="right_col", ratio=2),
    )
    layout["right_col"].split_column(
        Layout(name="voice_feed", ratio=1),
        Layout(name="journal_feed", ratio=1),
    )
    layout["left_col"].split_column(
        Layout(name="kernel_ebpf", ratio=2),
        Layout(name="metrics", ratio=2),
        Layout(name="sat_chart", ratio=1),
        Layout(name="grad_chart", ratio=1),
    )
    return layout


def generate_bar_chart(value: float, title: str, color: str = "green") -> Panel:
    bars = int(max(0.0, min(1.0, value)) * 28)
    visual = "█" * bars + "░" * (28 - bars)
    return Panel(Align.center(Text(visual, style=color)), title=f"[{color}]{title}[/{color}]")


def build_kernel_panel(k: KernelTelemetrySnapshot) -> Panel:
    tbl = Table(box=None, expand=True, show_header=False)
    tbl.add_column("Metric", style="cyan")
    tbl.add_column("Value", justify="right")

    if k.ebpf_online:
        tbl.add_row("eBPF Probe", f"[bold green]LIVE[/] ({k.sched_rate_hz:.0f} ev/s)")
        tbl.add_row("Sched Lat (last/max)", f"{k.last_lat_us:.1f}us / {k.max_lat_us:.0f}us")
        tbl.add_row("AMDGPU bo_moves", f"{k.bo_moves} (+{k.bo_moves_delta})")
    else:
        tbl.add_row("eBPF Probe", f"[yellow]OFFLINE[/] ({k.ebpf_error})")

    scx_style = "bold green" if k.scx_state == "enabled" else "yellow"
    brake_style = "green" if k.brake_level == 0 else ("yellow" if k.brake_level == 1 else "bold red")
    tbl.add_row("sched_ext", f"[{scx_style}]{k.scx_state} ({k.scx_ops})[/]")
    if k.scx_map_online:
        tbl.add_row("Thermal Brake", f"[{brake_style}]L{k.brake_level}[/] (thr={k.cortex_throttled})")
        tbl.add_row("DSQ Auto / Cortex", f"{k.autonomic_dispatches} / {k.cortex_dispatches}")
    else:
        tbl.add_row("Thermal Brake", f"[yellow]OFFLINE[/] ({k.scx_error})")

    t_style = "bold red" if k.tctl_c >= 85.0 else ("yellow" if k.tctl_c >= 70.0 else "green")
    tbl.add_row("Tctl / PPT", f"[{t_style}]{k.tctl_c:.1f}°C[/] / {k.ppt_w:.1f}W")
    tbl.add_row("EC Fans (1/2)", f"{k.fan1_rpm} / {k.fan2_rpm} RPM")
    psi_style = "bold red" if k.psi_mem_avg10 >= 15.0 else ("yellow" if k.psi_mem_avg10 >= 5.0 else "green")
    tbl.add_row("PSI Mem / CPU (10s)", f"[{psi_style}]{k.psi_mem_avg10:.2f}%[/] / {k.psi_cpu_avg10:.2f}%")

    border = "red" if k.brake_level >= 2 else ("green" if k.ebpf_online and k.scx_map_online else "yellow")
    return Panel(tbl, title="Kernel eBPF & sched_ext (0-Syscall)", border_style=border)


def build_biophysical_panel(shm_online: bool, state, torn: bool) -> Panel:
    if not shm_online:
        return Panel(
            Align.center(Text("Organism Standby\n(/dev/shm/talos_telemetry offline)\nAuto-attaches on ignition", style="dim yellow")),
            title="Biophysical State (256B SHM)",
            border_style="yellow",
        )

    tbl = Table(box=None, expand=True, show_header=False)
    tbl.add_column("Metric", style="cyan")
    tbl.add_column("Value", justify="right")

    t_color = "[bold red]" if state.t_cpu >= 85.0 else ("[yellow]" if state.t_cpu >= 70.0 else "[green]")
    f_color = "[bold red]" if state.gbnf_friction_index >= 2.5 else "[white]"

    tbl.add_row("Step", str(state.step_count))
    tbl.add_row("T_die (SHM)", f"{t_color}{state.t_cpu:.1f}°C[/] ({state.dT_dt:+.2f}°C/s)")
    tbl.add_row("Satisfaction", f"{state.satisfaction:.4f}")
    tbl.add_row("Virtue Grad", f"{state.gradient_dvdt:+.4f}")
    tbl.add_row("Kuramoto R", f"{state.kuramoto_r:.4f}")
    tbl.add_row("Entropy", f"{state.entropy:.4f}")
    tbl.add_row("Epistemic Friction", f"{f_color}{state.gbnf_friction_index:.3f}[/]")
    tbl.add_row("CERTX Drift / Tau", f"{state.certx_drift_d:.4f} / {state.certx_tau_decay:.4f}")
    if hasattr(state, "npu_ext") and state.npu_ext.abi_magic == 0x544C5332:
        ext = state.npu_ext
        pmodes = {0: "DEF", 1: "LOW", 2: "MED", 3: "HIGH", 4: "TURBO"}
        pm = pmodes.get(ext.npu_power_mode, str(ext.npu_power_mode))
        h_ok = bool(ext.npu_health_flags & 0x01) and not bool(ext.npu_health_flags & 0x08)
        h_str = "[bold green]BOUND[/]" if h_ok else "[yellow]DEGRADED[/]"
        tok_c = "green" if ext.npu_thermal_token >= 70 else ("yellow" if ext.npu_thermal_token >= 20 else "bold red")
        tbl.add_row("NPU Brainstem", f"{h_str} ({state.ebpf_npu_active_cols}c / {pm})")
        tbl.add_row("NPU Cycles / Lat", f"{ext.npu_cycle_count} ({ext.npu_last_disp_us}us / p99 {ext.npu_p99_disp_us}us)")
        tbl.add_row("NPU Homeostasis", f"F={ext.npu_free_energy:.2f} | L{ext.npu_brake_vote} | [{tok_c}]Tok={ext.npu_thermal_token}%[/]")
        tbl.add_row("NPU Cortex CRC32", f"0x{ext.npu_binary_crc32:08x}")

    title = "Biophysical State [TORN]" if torn else "Biophysical State (256B SHM)"
    return Panel(tbl, title=title, border_style="red" if torn else "cyan")


def run_hud(smoke_test: bool = False) -> None:
    client = TalosSubstrateClient()
    if smoke_test:
        try:
            client.read_kernel_snapshot()
            time.sleep(0.25)
            k = client.read_kernel_snapshot()
            shm_online, st, torn = client.read_biophysical_state()
            console = Console()
            console.print(build_kernel_panel(k))
            console.print(build_biophysical_panel(shm_online, st, torn))
            print(
                f"[SMOKE-TEST PASS] eBPF={'LIVE' if k.ebpf_online else 'OFFLINE'} | "
                f"SCX={k.scx_state}({k.scx_ops}) | SHM={'LIVE' if shm_online else 'STANDBY'} | "
                f"CCD1={PINNED_CPUS}"
            )
        finally:
            client.close()
        return

    layout = make_layout()
    threading.Thread(target=_read_monologue, daemon=True, name="MonologueReader").start()

    log_process = None
    try:
        log_process = subprocess.Popen(
            ["journalctl", "-u", SERVICE_NAME, "-u", "talos-autonomic-guard.service", "-f", "-n", "40"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        if log_process.stdout:
            os.set_blocking(log_process.stdout.fileno(), False)
    except Exception as exc:
        voice_history.append(Text(f"[HUD WARN] journalctl stream unavailable: {exc}", style="yellow"))

    try:
        with Live(layout, refresh_per_second=10, screen=True):
            while True:
                k = client.read_kernel_snapshot()
                shm_online, state, torn = client.read_biophysical_state()

                if log_process and log_process.stdout:
                    while True:
                        line = log_process.stdout.readline()
                        if not line:
                            break
                        line = line.strip()
                        if not line:
                            continue
                        if "HARD_BRAKE" in line or "[CERBERUS]" in line:
                            voice_history.append(Text(line, style="bold red"))
                        elif "[DAEMON]" in line:
                            voice_history.append(Text(line, style="bold cyan"))
                        elif "T_die" in line or "PSI_MEMORY_STALL" in line:
                            voice_history.append(Text(line, style="yellow"))
                        elif "[STEP" in line.upper() or "[EXPANSION]" in line or "[COMPRESSION]" in line:
                            voice_history.append(Text(line, style="dim white"))
                        else:
                            voice_history.append(Text(line, style="green"))

                shm_tag = "[bold green]SHM:LIVE[/]" if shm_online else "[yellow]SHM:STANDBY[/]"
                layout["header"].update(
                    Panel(
                        f"[bold cyan]TALOS-O MARK IV ZERO-COPY HUD[/bold cyan] | "
                        f"{shm_tag} | [green]SCX:{k.scx_ops}[/green] | {datetime.now().strftime('%H:%M:%S')}"
                    )
                )
                layout["footer"].update(
                    Panel(
                        Text(
                            f"CCD1 HOUSEKEEPING ISOLATED (CPUs {','.join(map(str, PINNED_CPUS))}) | Press Ctrl+C to exit",
                            justify="center",
                            style="bold green",
                        )
                    )
                )
                layout["left_col"]["kernel_ebpf"].update(build_kernel_panel(k))
                layout["left_col"]["metrics"].update(build_biophysical_panel(shm_online, state, torn))
                layout["sat_chart"].update(
                    generate_bar_chart(state.satisfaction if shm_online else 0.0, "Satisfaction Gradient", "magenta")
                )
                drift = state.certx_drift_d if shm_online else 0.0
                layout["grad_chart"].update(
                    generate_bar_chart(
                        min(1.0, drift / 1.125),
                        "CERTX Complexity Drift",
                        "red" if drift > 1.125 else "yellow",
                    )
                )

                journal_text = Text()
                for entry in voice_history:
                    journal_text.append(entry)
                    journal_text.append("\n")

                monologue_text = Text()
                for entry in monologue_history:
                    monologue_text.append(entry)
                    monologue_text.append("\n")

                layout["voice_feed"].update(
                    Panel(monologue_text or Text("Awaiting Semantic Exhaust...", style="dim white"),
                          title="INTERNAL MONOLOGUE (Semantic Exhaust)", border_style="magenta")
                )
                layout["journal_feed"].update(
                    Panel(journal_text or Text("Awaiting Daemon & Guard Logs...", style="dim white"),
                          title="SYSTEM & AUTONOMIC LOGS", border_style="cyan")
                )

                time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        if log_process:
            if log_process.stdout:
                log_process.stdout.close()
            log_process.terminate()
        client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Talos-O Mark IV Rich Zero-Copy HUD")
    parser.add_argument("--smoke-test", action="store_true", help="Render live panels once and exit")
    args = parser.parse_args()
    run_hud(smoke_test=args.smoke_test)
