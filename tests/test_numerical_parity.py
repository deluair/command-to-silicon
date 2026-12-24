"""Exact numerical parity tests: Raw ARM64 machine-code binaries vs NumPy/SciPy & Black-Scholes truth."""

from __future__ import annotations

import json
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
DATA = ROOT / "data"


def _parse_kv(text: str) -> dict[str, float]:
    out = {}
    for line in text.strip().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = float(v.strip())
    return out


def test_silicon_ols_parity() -> None:
    manifest = json.loads((DATA / "manifest.json").read_text())
    ref = manifest["files"][0]["reference_ols"]
    r = subprocess.run(
        [str(BUILD / "silicon_ols"), str(DATA / "portwatch_80k.bin")],
        capture_output=True,
        text=True,
        check=True,
    )
    got = _parse_kv(r.stdout)
    assert int(got["N"]) == 80332
    for i in range(6):
        assert abs(got[f"BETA{i}"] - ref["beta"][i]) < 1e-8
    assert abs(got["R2"] - ref["r2"]) < 1e-8
    assert abs(got["RMSE"] - ref["rmse"]) < 1e-8


def test_silicon_eci_parity() -> None:
    manifest = json.loads((DATA / "manifest.json").read_text())
    ref = manifest["files"][1]["reference_eci"]
    r = subprocess.run(
        [str(BUILD / "silicon_eci"), str(DATA / "maritime_chokepoint_matrix.bin")],
        capture_output=True,
        text=True,
        check=True,
    )
    got = _parse_kv(r.stdout)
    assert int(got["R"]) == 28
    assert int(got["C"]) == 40
    assert int(got["ACTIVE_RCA"]) == ref["active_rca_cells"] == 495
    for i, expected in enumerate(ref["eci_values"]):
        assert abs(got[f"ECI_{i}"] - expected) < 1e-8


def test_silicon_var_1m_parity() -> None:
    # Analytical Black-Scholes GBM truth: S0=100, mu=0.08, sigma=0.25, T=1.0
    r = subprocess.run([str(BUILD / "silicon_var"), "1000000"], capture_output=True, text=True, check=True)
    got = _parse_kv(r.stdout)
    assert int(got["N_PATHS"]) == 1_000_000
    assert abs(got["MEAN_ST"] - 108.328706767) / 108.328706767 < 0.003
    assert abs(got["STD_ST"] - 27.510897597) / 27.510897597 < 0.005
    assert abs(got["VAR_99"] - 41.306251766) / 41.306251766 < 0.01
    assert abs(got["CVAR_99"] - 45.916821541) / 45.916821541 < 0.01
