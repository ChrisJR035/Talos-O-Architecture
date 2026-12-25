#!/usr/bin/env python3
"""Read-only Talos-O host vs. GitHub repository terrain snapshotter."""

from __future__ import annotations

import datetime as dt
import os
import platform
import subprocess
from pathlib import Path

HOST_ROOT = Path.home() / "talos-o"
REPO_ROOT = HOST_ROOT / "Talos-O-Architecture"
OUT_PATH = Path.home() / "Downloads" / "talos_terrain_snapshot.txt"

PRUNE_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".cache",
    "venv",
    ".venv",
    "build",
    "_build",
    "build_out",
    "build_out_clang",
    "therock_substrate",
    "compilers",
    "linux-chimera",
    "nogil_src",
    "pytorch_src",
    "xdna-driver",
    "xdna-cerberus",
    "talos-nogil",
    "cortex.mlir.prj",
    "node_modules",
}


def run_cmd(cmd: list[str], cwd: Path | None = None) -> str:
    try:
        res = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        return (res.stdout or res.stderr).strip()
    except Exception as exc:
        return f"[ERR] {exc}"


def walk_pruned(root: Path, max_depth: int = 4) -> list[str]:
    lines: list[str] = []
    if not root.exists():
        return [f"[MISSING] {root}"]

    base_depth = len(root.parts)
    for cur, dirs, files in os.walk(root):
        cur_p = Path(cur)
        depth = len(cur_p.parts) - base_depth
        rel = "." if depth == 0 else str(cur_p.relative_to(root))

        pruned_here = sorted(d for d in dirs if d in PRUNE_DIRS)
        dirs[:] = sorted(d for d in dirs if d not in PRUNE_DIRS)

        indent = "  " * depth
        if depth > 0:
            lines.append(f"{indent}{cur_p.name}/")

        for pd in pruned_here:
            lines.append(f"{indent}  {pd}/  [PRUNED]")

        if depth >= max_depth:
            if dirs or files:
                lines.append(f"{indent}  ... ({len(dirs)} dirs, {len(files)} files)")
            dirs[:] = []
            continue

        for fname in sorted(files):
            fp = cur_p / fname
            try:
                sz = fp.stat().st_size
                size_str = f"{sz / 1024:.1f}K" if sz >= 1024 else f"{sz}B"
            except OSError:
                size_str = "?"
            lines.append(f"{indent}  {fname} ({size_str})")
    return lines


def find_first_party_baks(root: Path) -> list[str]:
    hits: list[str] = []
    for cur, dirs, files in os.walk(root):
        cur_p = Path(cur)
        dirs[:] = [
            d for d in dirs
            if d not in PRUNE_DIRS and d not in {"_quarantine", "Talos-O-Architecture"}
        ]
        for f in sorted(files):
            if f.endswith((".bak", ".orig", ".old", ".tmp")) or ".bak." in f:
                hits.append(str((cur_p / f).relative_to(root)))
    return hits


def main() -> None:
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    fedora = Path("/etc/fedora-release").read_text(encoding="utf-8").strip() if Path("/etc/fedora-release").exists() else "unknown"

    host_top = sorted(p.name for p in HOST_ROOT.iterdir()) if HOST_ROOT.exists() else []
    repo_top = sorted(p.name for p in REPO_ROOT.iterdir() if p.name != ".git") if REPO_ROOT.exists() else []

    host_only = sorted(set(host_top) - set(repo_top) - {"Talos-O-Architecture"})
    repo_only = sorted(set(repo_top) - set(host_top))
    shared = sorted(set(host_top) & set(repo_top))

    sections = [
        "# TALOS-O TERRAIN SNAPSHOT",
        f"Timestamp (UTC): {now}",
        f"Host:            {platform.node()}",
        f"Kernel:          {platform.release()}",
        f"OS:              {fedora}",
        f"Host Root:       {HOST_ROOT}",
        f"Repo Root:       {REPO_ROOT}",
        "",
        "## 1. CANONICAL GIT REPO STATE",
        f"Branch/Status:\n{run_cmd(['git', 'status', '--short', '--branch'], REPO_ROOT)}",
        f"\nRecent Commits:\n{run_cmd(['git', 'log', '-n', '5', '--oneline'], REPO_ROOT)}",
        "",
        "## 2. TOP-LEVEL DIFF (HOST vs REPO)",
        f"Shared ({len(shared)}):    {', '.join(shared) or 'none'}",
        f"Host-Only ({len(host_only)}): {', '.join(host_only) or 'none'}",
        f"Repo-Only ({len(repo_only)}): {', '.join(repo_only) or 'none'}",
        "",
        "## 3. FIRST-PARTY BACKUP / TEMP AUDIT (EXCLUDING VENDOR & _quarantine)",
        *([f"  - {h}" for h in find_first_party_baks(HOST_ROOT)] or ["  (none)"]),
        "",
        "## 4. QUARANTINE LEDGER",
        *walk_pruned(HOST_ROOT / "_quarantine", max_depth=3),
        "",
        "## 5. REPO TREE (Talos-O-Architecture, max_depth=4)",
        *walk_pruned(REPO_ROOT, max_depth=4),
        "",
        "## 6. HOST FIRST-PARTY TREES (cognitive_plane, sys_builder, tools, max_depth=3)",
        "### cognitive_plane/",
        *walk_pruned(HOST_ROOT / "cognitive_plane", max_depth=3),
        "### sys_builder/",
        *walk_pruned(HOST_ROOT / "sys_builder", max_depth=3),
        "### tools/",
        *walk_pruned(HOST_ROOT / "tools", max_depth=3),
    ]

    OUT_PATH.write_text("\n".join(sections) + "\n", encoding="utf-8")
    print(f"[PASS] Wrote terrain snapshot: {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
