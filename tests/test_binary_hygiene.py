"""Binary hygiene checks for standalone raw-silicon Mach-O outputs and repo CI rules."""

from __future__ import annotations

import pathlib
import subprocess

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BUILD_DIR = REPO_ROOT / "build"
SILICON_BINS = ("silicon_ols", "silicon_eci", "silicon_var")


def test_no_github_workflows() -> None:
    workflows_dir = REPO_ROOT / ".github" / "workflows"
    assert not workflows_dir.exists() or not any(workflows_dir.iterdir())


@pytest.mark.parametrize("name", SILICON_BINS)
def test_silicon_binary_hygiene(name: str) -> None:
    bin_path = BUILD_DIR / name
    if not bin_path.exists():
        pytest.skip(f"{bin_path} not built yet")

    size = bin_path.stat().st_size
    assert size <= 32768, f"{name} is {size} bytes (> 32768)"

    cs = subprocess.run(["codesign", "-v", str(bin_path)], capture_output=True, text=True)
    assert cs.returncode == 0, f"codesign failed for {name}: {cs.stderr}"

    ot = subprocess.run(["otool", "-L", str(bin_path)], capture_output=True, text=True, check=True)
    lib_lines = [line.strip().split(" (", 1)[0] for line in ot.stdout.splitlines()[1:] if line.strip()]
    assert lib_lines == ["/usr/lib/libSystem.B.dylib"], f"Unexpected dylibs in {name}: {lib_lines}"

    dis = subprocess.run(["otool", "-tv", str(bin_path)], capture_output=True, text=True, check=True)
    assert "eor.16b" not in dis.stdout.lower(), f"Apple Silicon false-dependency eor.16b found in {name}"
