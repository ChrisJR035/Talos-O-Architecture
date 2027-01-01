"""
Talos-O Standalone Pytest Session Contract (Wave 20C-1d / P0-5).

Verifies PEP 703 free-threaded execution at BOTH session start and session teardown
(after every test module and transitive C extension has imported):
- On Py_GIL_DISABLED=1 builds (cpython-313t / 3.14t), sys._is_gil_enabled() MUST remain False.
- On standard GIL builds, fails closed unless TALOS_ALLOW_GIL_PYTHON=1 is explicitly set.
"""

from __future__ import annotations

import os
import sys
import sysconfig

import pytest


def _check_runtime_nogil(stage: str) -> None:
    py_gil_disabled = int(sysconfig.get_config_var("Py_GIL_DISABLED") or 0)
    is_gil_enabled_fn = getattr(sys, "_is_gil_enabled", None)
    gil_enabled = bool(is_gil_enabled_fn()) if callable(is_gil_enabled_fn) else True

    if py_gil_disabled == 1:
        assert gil_enabled is False, (
            f"PEP 703 violation at {stage}: Py_GIL_DISABLED==1 build silently re-enabled the GIL "
            f"(sys._is_gil_enabled() is True)."
        )
    elif os.environ.get("TALOS_ALLOW_GIL_PYTHON", "0") != "1":
        pytest.fail(
            f"Standalone Talos-O certification expects a free-threaded Python (Py_GIL_DISABLED=1); "
            f"detected Py_GIL_DISABLED={py_gil_disabled}. Set TALOS_ALLOW_GIL_PYTHON=1 to run "
            f"Tier 1 clean-CPU unit tests on standard GIL Python."
        )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "tier1_cpu: Clean-CPU security, Phoenix v2 & unit tests (no torch/llama_cpp)")
    config.addinivalue_line("markers", "tier2_cognitive: Deterministic CPU cognitive baseline & HRR tests")
    config.addinivalue_line("markers", "tier3_hardware: Whole-organism Strix Halo GPU/NPU hardware crucible")


@pytest.fixture(scope="session", autouse=True)
def verify_runtime_nogil_after_imports():
    """Enforce runtime GIL_ENABLED=False before AND after all test modules & extensions execute."""
    _check_runtime_nogil("session_start")
    yield
    _check_runtime_nogil("session_teardown_post_imports")
