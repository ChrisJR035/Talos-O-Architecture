# Talos-O Startup & Operations Guide (Phase 7 / Stage 7.6)

Verified operating guide for **Talos-O** on the **AMD Ryzen AI Max+ 395 (Strix Halo, Radeon 8060S `gfx1151`, XDNA 2 NPU `1022:17f0`, 128 GiB LPDDR5X-8000 UMA)** running **Fedora 45** with **`7.3.10-talos-chimera-ouroboros`**.

## 1. Boot Substrate Verification

Confirm kernel flags (`amdxdna.force_iova=1`, `amdxdna.tdr_timeout_ms=5000`, `amdxdna.force_cmdlist=1`), explicit NPU IOMMU isolation, and hardware device nodes:

```bash
uname -r
grep -oE 'amdxdna\.[^ ]+' /proc/cmdline
ls -la /dev/accel/accel0 /dev/kfd /dev/dri/renderD*
sudo cat /sys/module/amdxdna/parameters/force_iova
```

## 2. Autonomic Brainstem & Thermal Guard Services

The NPU brainstem runs as a hardened systemd notify service (`talos-npu-brainstem.service`, daemon **v19.2**) bound to the 2-column Full-ELF (`cognitive_plane/cortex/current/cortex.elf`) at 10 Hz under `powersaver` (`pmode=1`), paired with `talos-autonomic-guard.service` and `talos-scx.service`.

```bash
systemctl is-active talos-npu-brainstem.service talos-autonomic-guard.service talos-scx.service
talos-npu-ctl status
```

Healthy baseline indicators:
- `"binary_kind": "elf"`, `"access_mode": "exclusive"`, `"mpc_valid": true`, `"degraded": false`
- `"power_mode": 1` (`powersaver`, ~5.61 W SoC PPT, ~250–300 us p50 / <900 us p99 at 10 Hz)
- `"kuramoto_r_q15": 32767` and non-zero `tile_cycles` (`mpc`, `kura`, `stdp`, `audit`)
- `"bpf_brake": true`, `"bpf_telem": true`, `"thermal_token": 100` (when `T_cpu < 64 C`)

## 3. Zero-Copy IPC & Cognitive Runtime Verification

Verify the 256-byte `TLS2` (`0x544c5332`) shared-memory ABI and zero-copy Python-to-NPU doorbell bridge (`ignite_native_ipc.py`) using the No-GIL cognitive virtual environment (`cpython-313t`):

```bash
# 5-pulse live zero-copy NPU IPC test (/dev/shm/talos_latent_{in,out} + /run/talos/npu_doorbell.sock)
python3 ~/talos-o/cognitive_plane/cortex/ignite_native_ipc.py

# 256-byte TLS2 SHM & ROCm TalosJEPA verification
~/talos-o/cognitive_plane/venv/bin/python3 -c "
import sys; sys.path.insert(0, '$HOME/talos-o/cognitive_plane/cortex')
import talos_cortex
j = talos_cortex.TalosJEPA()
try:
    ov = j.snapshot_npu_overlay()
    assert j.telemetry_state.name == 'VALID' and ov['abi_ok'], ov
    print('[PASS] TLS2 overlay:', ov)
finally:
    j.close()
"
```

## 4. REM-Sleep Micro-JIT Evolution (`ouroboros_forge.py` v20.0)

Run a non-destructive pre-flight audit or live Canary Gate hot-swap while `T_cpu < 62 C`:

```bash
# Dry-run pre-flight (verifies Peano/MLIR-AIE symlinks, 256B TLS2 seqlock, thermal gate, live daemon)
python3 ~/talos-o/cognitive_plane/cortex/ouroboros_forge.py --dry-run

# Live Opcode 3.0 REM-JIT compile -> Canary Gate hotswap -> atomic current/previous symlink flip
python3 ~/talos-o/cognitive_plane/cortex/ouroboros_forge.py
```

## 5. Emergency Rollback (<5 Seconds)

If a newly staged Full-ELF or daemon binary requires immediate reversion, flip the atomic symlink back to `previous` (or `vault/v1_legacy_xclbin_8col`) and restart the brainstem:

```bash
ln -sfn "$(readlink -f ~/talos-o/cognitive_plane/cortex/previous)" ~/talos-o/cognitive_plane/cortex/current.tmp
mv -Tf ~/talos-o/cognitive_plane/cortex/current.tmp ~/talos-o/cognitive_plane/cortex/current
sudo systemctl restart talos-npu-brainstem.service
talos-npu-ctl status
```

## 6. Live Monitoring & Terrain Snapshots

```bash
# Mark IV Terminal HUD
python3 ~/talos-o/tools/talos_hud.py

# Generate read-only workstation terrain snapshot -> ~/Downloads/talos_terrain_snapshot.txt
python3 ~/talos-o/tools/snapshot_talos_terrain.py
```
