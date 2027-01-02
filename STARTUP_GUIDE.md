# Talos-O Startup & Operations Guide (Wave 20C-1 Certified `9c3dcb2`)

Verified operating guide for **Talos-O** on the **AMD Ryzen AI Max+ 395 (Strix Halo, Radeon 8060S `gfx1151`, XDNA 2 NPU `1022:17f0`, `128 GiB` LPDDR5X-8000 UMA)** running **Fedora 45** with **`7.3.10-talos-chimera-ouroboros-dirty`** (`r8003`, Forge v80.0, Clang 23.1.8 ThinLTO+AutoFDO+Propeller+BTF), Sovereign TheRock **`HIP 7.15.0`**, **`PyTorch 2.13`**, **`Qwen4-35B-A3B-UD-Q4_K_XL` + `MTP-Q8_0`** (`rdna-boosts` `a466447`, `model_manifest.json` v3) + **`Qwen3-Embedding-0.6B-Q8_0.gguf`**, hardened Phoenix Protocol v2 P3 (`SYSTEMD_WANTS`), separate-UID TPM 2.0 **`talos-auditd`**, and Free-Threaded **`Python 3.13.13+` (`cpython-313t`, `GIL_ENABLED=False`, `pytest 9.0.3`)**.

## 1. Boot Substrate, Mechanic Handoff & Host Sanctuary Verification

Confirm booted kernel `r8003`, in-tree `amdxdna.*` flags (`force_iova=1`, `tdr_timeout_ms=5000`, `force_cmdlist=1`), persistent `mechanic` boot handoff (`4.2 GHz` Zen 5, `85 W` balanced EC, `2400 MHz` RDNA 3.5 knee, `1600 MHz` FCLK), `SA-010` OpenSSL 3 compatibility pin, and Host Sanctuary invariants:

```bash
TALOS_ROOT="${TALOS_ROOT:-$HOME/talos-o}"
uname -r
grep -oE 'amdxdna\.[^ ]+' /proc/cmdline
ls -la /dev/accel/accel0 /dev/kfd /dev/dri/renderD* /dev/watchdog0

# Forge v80.0 57-point substrate contract & 11-point NPU parity verification
sudo bash "${TALOS_ROOT}/Talos-O-Architecture/sys_builder/kernel/forge_v80/verify/verify_talos_substrate.sh"
bash "${TALOS_ROOT}/sys_builder/npu_v2/verify/verify_npu_substrate.sh"

# Host Sanctuary, mechanic handoff & SA-010 openssl3-libs pin
tuned-adm active
systemctl show --no-pager -p MemoryHigh,MemoryMax,AllowedCPUs talos-cortex.slice
cat /sys/fs/cgroup/user.slice/dmem.min
cat /sys/class/ec_su_axb35/apu/power_mode /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq
cat /sys/kernel/sched_ext/state /sys/kernel/sched_ext/root/ops
dnf repoquery --userinstalled 'openssl3-libs*'
```

Expected baseline values:
- `verify_talos_substrate.sh` -> `PASS=57 FAIL=0` (`CONFIG_KEXEC_FILE=y`, `0` IOMMU `IO_PAGE_FAULT`s)
- `verify_npu_substrate.sh` -> `PASS=11 WARN=2 FAIL=0` (`FW=1.1.2.65`, 2 MiB DMA-BUF PRIME `<= 10 us`)
- `tuned-adm active` -> `talos-managed`; `sched_ext` -> `enabled` / `talos_phronesis` (`DSQ_INTERACTIVE` below `DSQ_AUTONOMIC`)
- `talos-cortex.slice` -> `AllowedCPUs=0-7 16-23`, `MemoryHigh=94489280512` (`88 GiB`), `MemoryMax=100931731456` (`94 GiB`)
- Wayland `dmem.min` -> `drm/0000:c6:00.0/vram 536870912` (`512 MiB` VRAM floor); EC -> `balanced`, CPU max -> `4200000` kHz

## 2. Autonomic Brainstem, Separate-UID `talos-auditd` (TPM 2.0) & Phoenix Protocol v2 Services

The organism runs **five** hardened sanctuary systemd services: `talos-auditd.service` (dedicated OS UID `talos-auditd`, `SupplementaryGroups=tss`, `ProtectHome=yes`, TPM 2.0 `LoadCredentialEncrypted=` HMAC custody + NV monotonic counter `0x01500100` over `SO_PEERCRED` `/run/talos-auditd/auditd.sock`), `talos-npu-brainstem.service` (`25 ms` `poll(POLLIN)` IPC determinism bound to the 2-column Full-ELF `cortex.elf` at 10 Hz under `powersaver`), `talos-autonomic-guard.service` (`56 B` `SCHED_DEADLINE` CBS `SpriteKerberos`), `talos-scx.service`, and `talos-omni.service` carrying both drop-ins (`20-phoenix-hook.conf` with `TALOS_PHOENIX_HOOK=1` and `30-auditd-production.conf` with `TALOS_AUDITD_SOCKET=/run/talos-auditd/auditd.sock` + `TALOS_PRODUCTION=1`). Phoenix P3 GPU wedged events delegate asynchronously via `udev` `SYSTEMD_WANTS` to `talos-phoenix-wedged@%k.service` (`StartLimitBurst=3/60s`, `flock -n`, `O_NOFOLLOW` `json.dumps()`):

```bash
systemctl is-active talos-auditd.service talos-omni.service talos-npu-brainstem.service talos-autonomic-guard.service talos-scx.service
talos-npu-ctl status

# Verify live separate-UID talos-auditd (TPM 2.0 credential + NV counter 0x01500100) & Phoenix Protocol v2 readiness
PYTHONPATH="${TALOS_ROOT}/Talos-O-Architecture/cognitive_plane" "${TALOS_ROOT}/cognitive_plane/venv/bin/python3" -c 'from governance.talos_auditd import AuditdClient; print(AuditdClient("/run/talos-auditd/auditd.sock").health())'
sudo /usr/local/libexec/talos-phoenix-v2.py --status
systemctl --no-pager show talos-omni.service -p DropInPaths -p Environment
```

Healthy baseline indicators:
- `"binary_kind": "elf"`, `"access_mode": "exclusive"`, `"mpc_valid": true`, `"degraded": false`, `"power_mode": 1`
- Phoenix v2 `--status`: `tier3_kfd_canary.decision == "HEALTHY"`, `tier3_mode2_probe.status == "ACCESSIBLE"`, `tier4_kexec_readiness.ok == true` (`manifest_verified == true`), `tier5_watchdog_present == true`
- `talos-omni.service` carries `TALOS_PHOENIX_HOOK=1` (opt-in proactive `.A/.B` NVMe checkpointing only; never triggers Tier 3/4 resets from inside the cognitive daemon)
- `journalctl -u talos-omni.service` logs `Anchored conscience cryptographically_verified against independent trust root.` against `0400` `~/.talos/secrets/genesis_anchor.sha256`, with zero `RUNTIME_GIL` violations
- `talos-auditd` health reports `key_source == "systemd_credential:audit_journal_hmac"` and `counter_backend == "tpm2_nv:0x01500100"`; operator UID is denied direct read/write access to `/var/lib/talos-auditd` (`0700 talos-auditd`) and `/etc/talos/creds` (`0700 root`)

## 3. Standalone Clean-CPU Tier (55/55), Offline Verifier, Phase 10 Crucible & Zero-Copy IPC

Run the zero-Talos-dependency offline constellation verifier (`tools/verify_constellation_offline.py`), the clean-CPU standalone regression tier (`55/55` in `17.87 s` standard / `15.38 s` hard-blocked clean-CPU at `9c3dcb2`, `pytest 9.0.3`, `-W error::RuntimeWarning`, `GIL_ENABLED=False`; clean-CPU hosts install strictly `requirements-cpu-lock.txt` with zero GPU/LLM wheels), the frozen held-out cognitive baseline eval (`3.680 s`, `1.84 ms` BLAS HRR p99), and the permanent 12-test Phase 10 Launch Readiness Crucible:

```bash
TALOS_ROOT="${TALOS_ROOT:-$HOME/talos-o}"

# Zero-Talos-Dependency Offline Constellation & Trust Lock Verifier
python3 "${TALOS_ROOT}/Talos-O-Architecture/tools/verify_constellation_offline.py" --repo-root "${TALOS_ROOT}/Talos-O-Architecture"

# Standalone Clean-CPU Security + Phoenix v2 + HAM + Cognitive Regression Suite (target: 55 passed, 0 XFAIL, GIL_ENABLED=False)
"${TALOS_ROOT}/cognitive_plane/venv/bin/python3" -W error::RuntimeWarning -m pytest -v -o addopts="" \
    "${TALOS_ROOT}/Talos-O-Architecture/tools/test_phoenix_v2.py" \
    "${TALOS_ROOT}/Talos-O-Architecture/tools/test_security_cpu.py" \
    "${TALOS_ROOT}/Talos-O-Architecture/tools/test_ham.py" \
    "${TALOS_ROOT}/Talos-O-Architecture/tools/test_cognitive_baseline.py"

# Frozen Held-Out Cognitive Baseline Scorecard (E1 K8..K96, E2 K96/K192, E3 Parity, E4 Trauma SBC; ~3.7 s, 1.84 ms p99)
"${TALOS_ROOT}/cognitive_plane/venv/bin/python3" "${TALOS_ROOT}/Talos-O-Architecture/tools/eval_cognitive_baseline.py"

# Permanent 12-test Phase 10 Crucible + HAM Regression (target: 12 passed, GIL_ENABLED=False)
TALOS_HIP_BLOCKING_SYNC=1 HSA_ASYNC_EVENTS_POLL_US=100 HSA_BUSY_WAIT_POLL_US=20 \
"${TALOS_ROOT}/cognitive_plane/venv/bin/python3" -m pytest -v \
    "${TALOS_ROOT}/Talos-O-Architecture/tools/test_phase10_readiness.py" \
    "${TALOS_ROOT}/Talos-O-Architecture/tools/test_ham.py"

# 5-pulse live zero-copy NPU IPC test & Z3 local Genesis anchor immutability (0444 + .sha256)
"${TALOS_ROOT}/cognitive_plane/venv/bin/python3" "${TALOS_ROOT}/cognitive_plane/cortex/ignite_native_ipc.py"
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

If a newly staged Full-ELF or daemon binary requires immediate reversion, flip the atomic symlink back to `previous` (or `vault/v1_legacy_xclbin_8col`) and restart the brainstem. For Wave 15–20C-1 Python/C++, `model_manifest.json`, `systemd` drop-in, `talos-auditd` (`rollback_live_auditd.sh`), or documentation rollbacks, invoke the matching dry-run-verified Z5 script under `${TALOS_ROOT}/_quarantine/2026-12-*/rollback.sh` or `${TALOS_ROOT}/_quarantine/2027-01-*/rollback.sh`:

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
