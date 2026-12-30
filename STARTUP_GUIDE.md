# Talos-O Startup & Operations Guide (Wave 16B / Phase 10E Sovereign Qwen4-35B-A3B + MTP-Q8_0 — `bf844ec`)

Verified operating guide for **Talos-O** on the **AMD Ryzen AI Max+ 395 (Strix Halo, Radeon 8060S `gfx1151`, XDNA 2 NPU `1022:17f0`, `128 GiB` LPDDR5X-8000 UMA)** running **Fedora 45** with **`7.3.10-talos-chimera-ouroboros`**, Sovereign TheRock **`HIP 7.15.0`**, **`PyTorch 2.13`**, **`Qwen4-35B-A3B-UD-Q4_K_XL` + `MTP-Q8_0`** (`rdna-boosts` `a466447`, `model_manifest.json` v3) + **`Qwen3-Embedding-0.6B-Q8_0.gguf`**, and Free-Threaded **`Python 3.13.13+` (`cpython-313t`, `GIL_ENABLED=False`)**.

## 1. Boot Substrate & Host Sanctuary Verification

Confirm kernel flags (`amdxdna.force_iova=1`, `amdxdna.tdr_timeout_ms=5000`, `amdxdna.force_cmdlist=1`), live hardware nodes, and Wave 15A-1 Host Sanctuary invariants (`talos-managed`, `88G/94G` `talos-cortex.slice`, `512 MiB` Wayland `dmem.min`):

```bash
uname -r
grep -oE 'amdxdna\.[^ ]+' /proc/cmdline
ls -la /dev/accel/accel0 /dev/kfd /dev/dri/renderD*
sudo cat /sys/module/amdxdna/parameters/force_iova

# Wave 15A-1 Host Sanctuary invariants
tuned-adm active
systemctl show -p MemoryHigh,MemoryMax,AllowedCPUs talos-cortex.slice
cat /sys/fs/cgroup/user.slice/user-1000.slice/dmem.min
```

Expected sanctuary values:
- `tuned-adm active` -> `talos-managed`
- `talos-cortex.slice` -> `AllowedCPUs=0-7 16-23`, `MemoryHigh=94489280512` (`88 GiB`), `MemoryMax=100931731456` (`94 GiB`)
- Wayland `dmem.min` -> `536870912` (`512 MiB` VRAM floor)

## 2. Autonomic Brainstem & Thermal Guard Services

The NPU brainstem runs as a hardened systemd notify service (`talos-npu-brainstem.service`, daemon with `25 ms` `poll(POLLIN)` IPC determinism, `9cb481c`) bound to the 2-column Full-ELF (`cognitive_plane/cortex/current/cortex.elf`) at 10 Hz under `powersaver` (`pmode=1`), paired with `talos-autonomic-guard.service` (`56 B` `SCHED_DEADLINE` CBS `SpriteKerberos`, `098f3e8`) and `talos-scx.service`.

```bash
systemctl is-active talos-npu-brainstem.service talos-autonomic-guard.service talos-scx.service
talos-npu-ctl status
```

Healthy baseline indicators:
- `"binary_kind": "elf"`, `"access_mode": "exclusive"`, `"mpc_valid": true`, `"degraded": false`
- `"power_mode": 1` (`powersaver`, ~5.61 W SoC PPT, ~250–300 us p50 / `<900 us` p99 at 10 Hz)
- `"kuramoto_r_q15": 32767` and non-zero `tile_cycles` (`mpc`, `kura`, `stdp`, `audit`)
- `"bpf_brake": true`, `"bpf_telem": true`, `"thermal_token": 100` (when `T_cpu < 64 C`)

## 3. Phase 10 Crucible, C++23 QSBR & Zero-Copy IPC Verification

Run the permanent 12-test Phase 10 Launch Readiness Crucible (`bf844ec`), confirm C++23 3-epoch QSBR `talos_core.so` (`18c1484`), and verify `256 B` `TLS2` (`0x544c5332`) zero-copy IPC under `cpython-313t`:

```bash
TALOS_ROOT="${TALOS_ROOT:-$HOME/talos-o}"

# Permanent 12-test Phase 10 Crucible + HAM Regression (target: 12 passed, GIL_ENABLED=False)
TALOS_HIP_BLOCKING_SYNC=1 HSA_ASYNC_EVENTS_POLL_US=100 HSA_BUSY_WAIT_POLL_US=20 \
"${TALOS_ROOT}/cognitive_plane/venv/bin/python3" -m pytest -v \
    "${TALOS_ROOT}/Talos-O-Architecture/tools/test_phase10_readiness.py" \
    "${TALOS_ROOT}/Talos-O-Architecture/tools/test_ham.py"

# 5-pulse live zero-copy NPU IPC test (/dev/shm/talos_latent_{in,out} + /run/talos/npu_doorbell.sock)
"${TALOS_ROOT}/cognitive_plane/venv/bin/python3" "${TALOS_ROOT}/cognitive_plane/cortex/ignite_native_ipc.py"

# Verify Z3 local Genesis anchor immutability (0444 + .sha256, never committed to Git)
(cd "${TALOS_ROOT}/cognitive_plane/memory" && sha256sum -c talos_genesis.pt.sha256)
```

## 4. REM-Sleep Micro-JIT Evolution (`ouroboros_forge.py` v20.0)

Run a non-destructive pre-flight audit or live Canary Gate hot-swap while `T_cpu < 62 C` (REM consolidation enforces `VIB <= 0.75` spectral rank retention and `rho >= 0.16` ISS Genesis tethering):

```bash
TALOS_ROOT="${TALOS_ROOT:-$HOME/talos-o}"

# Dry-run pre-flight (verifies Peano/MLIR-AIE symlinks, 256B TLS2 seqlock, thermal gate, live daemon)
"${TALOS_ROOT}/cognitive_plane/venv/bin/python3" "${TALOS_ROOT}/cognitive_plane/cortex/ouroboros_forge.py" --dry-run

# Live Opcode 3.0 REM-JIT compile -> Canary Gate hotswap -> atomic current/previous symlink flip
"${TALOS_ROOT}/cognitive_plane/venv/bin/python3" "${TALOS_ROOT}/cognitive_plane/cortex/ouroboros_forge.py"
```

## 5. Emergency Rollback (<5 Seconds)

If a newly staged Full-ELF or daemon binary requires immediate reversion, flip the atomic symlink back to `previous` (or `vault/v1_legacy_xclbin_8col`) and restart the brainstem. For Wave 15–16 Python/C++, `model_manifest.json`, or `systemd` rollbacks, invoke the matching dry-run-verified Z5 script under `${TALOS_ROOT}/_quarantine/2026-12-*/rollback.sh`:

```bash
TALOS_ROOT="${TALOS_ROOT:-$HOME/talos-o}"
ln -sfn "$(readlink -f "${TALOS_ROOT}/cognitive_plane/cortex/previous")" "${TALOS_ROOT}/cognitive_plane/cortex/current.tmp"
mv -Tf "${TALOS_ROOT}/cognitive_plane/cortex/current.tmp" "${TALOS_ROOT}/cognitive_plane/cortex/current"
sudo systemctl restart talos-npu-brainstem.service
talos-npu-ctl status
```

## 6. Live Monitoring, Human-Machine Memory Review & Terrain Snapshots

```bash
TALOS_ROOT="${TALOS_ROOT:-$HOME/talos-o}"

# Mark IV Terminal HUD
"${TALOS_ROOT}/cognitive_plane/venv/bin/python3" "${TALOS_ROOT}/tools/talos_hud.py"

# Export Human-Machine Memory Bridge review sheet (Z3-redacted, [ENDORSE]/[ANNOTATE]/[QUARANTINE_ANCHOR])
"${TALOS_ROOT}/cognitive_plane/venv/bin/python3" "${TALOS_ROOT}/tools/decode_engram.py" --export-review

# Generate read-only workstation terrain snapshot -> ~/Downloads/talos_terrain_snapshot.txt
"${TALOS_ROOT}/cognitive_plane/venv/bin/python3" "${TALOS_ROOT}/tools/snapshot_talos_terrain.py"
```
