"""Binary hygiene checks for standalone raw-silicon Mach-O outputs and repo CI rules."""

from __future__ import annotations

import pathlib
import subprocess

import pytest

from silicon.arm64 import Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import emit_exit

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BUILD_DIR = REPO_ROOT / "build"
SILICON_BINS = ("silicon_ols", "silicon_eci", "silicon_var")


def test_no_github_workflows() -> None:
    workflows_dir = REPO_ROOT / ".github" / "workflows"
    assert not workflows_dir.exists() or not any(workflows_dir.iterdir())


@pytest.mark.parametrize("name", SILICON_BINS)
def test_silicon_binary_hygiene(name: str) -> None:
    bin_path = BUILD_DIR / name
    assert bin_path.exists(), (
        f"{bin_path} is missing; run `PYTHONPATH=. python3 silicon/build_all.py` first"
    )

    size = bin_path.stat().st_size
    assert size <= 32768, f"{name} is {size} bytes (> 32768)"

    cs = subprocess.run(["codesign", "-v", str(bin_path)], capture_output=True, text=True)
    assert cs.returncode == 0, f"codesign failed for {name}: {cs.stderr}"

    ot = subprocess.run(["otool", "-L", str(bin_path)], capture_output=True, text=True, check=True)
    lib_lines = [line.strip().split(" (", 1)[0] for line in ot.stdout.splitlines()[1:] if line.strip()]
    assert lib_lines == ["/usr/lib/libSystem.B.dylib"], f"Unexpected dylibs in {name}: {lib_lines}"

    dis = subprocess.run(["otool", "-tv", str(bin_path)], capture_output=True, text=True, check=True)
    assert "eor.16b" not in dis.stdout.lower(), f"Apple Silicon false-dependency eor.16b found in {name}"


def test_macho_atomic_replace_no_codesign_sigkill(tmp_path: pathlib.Path) -> None:
    """Re-emitting a signed Mach-O binary to the same path must remain executable (no vnode SIGKILL)."""
    out_bin = tmp_path / "atomic_probe"
    for exit_code in (0, 7, 0):
        asm = Arm64Asm()
        emit_exit(asm, exit_code)
        raw, code_len = asm.assemble()
        emit_macho_arm64(raw, code_len, out_bin, identifier="atomic_probe")
        res = subprocess.run([str(out_bin)], capture_output=True)
        assert res.returncode == exit_code
