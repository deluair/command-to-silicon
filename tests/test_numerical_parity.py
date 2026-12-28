"""Exact numerical parity, edge-case, and bounds-safety tests for raw ARM64 & C binaries."""

from __future__ import annotations

import json
import pathlib
import struct
import subprocess

import numpy as np
import pytest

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


def test_silicon_ols_parity_and_c_match() -> None:
    manifest = json.loads((DATA / "manifest.json").read_text())
    ref = manifest["files"][0]["reference_ols"]
    r_sil = subprocess.run(
        [str(BUILD / "silicon_ols"), str(DATA / "portwatch_80k.bin")],
        capture_output=True,
        text=True,
        check=True,
    )
    r_c = subprocess.run(
        [str(BUILD / "c_ols"), str(DATA / "portwatch_80k.bin")],
        capture_output=True,
        text=True,
        check=True,
    )
    got = _parse_kv(r_sil.stdout)
    got_c = _parse_kv(r_c.stdout)
    assert int(got["N"]) == int(got_c["N"]) == 80332
    for i in range(6):
        assert abs(got[f"BETA{i}"] - ref["beta"][i]) < 1e-8
        assert abs(got[f"BETA{i}"] - got_c[f"BETA{i}"]) < 1e-8
    for key, ref_key in (("R2", "r2"), ("RMSE", "rmse"), ("RSS", "rss"), ("TSS", "tss")):
        assert abs(got[key] - ref[ref_key]) < 1e-8
        assert abs(got[key] - got_c[key]) < 1e-8


def test_silicon_eci_parity_and_c_match() -> None:
    manifest = json.loads((DATA / "manifest.json").read_text())
    ref = manifest["files"][1]["reference_eci"]
    r_sil = subprocess.run(
        [str(BUILD / "silicon_eci"), str(DATA / "maritime_chokepoint_matrix.bin")],
        capture_output=True,
        text=True,
        check=True,
    )
    r_c = subprocess.run(
        [str(BUILD / "c_eci"), str(DATA / "maritime_chokepoint_matrix.bin")],
        capture_output=True,
        text=True,
        check=True,
    )
    got = _parse_kv(r_sil.stdout)
    got_c = _parse_kv(r_c.stdout)
    assert int(got["R"]) == int(got_c["R"]) == 28
    assert int(got["C"]) == int(got_c["C"]) == 40
    assert int(got["ACTIVE_RCA"]) == int(got_c["ACTIVE_RCA"]) == ref["active_rca_cells"] == 495
    for i, expected in enumerate(ref["eci_values"]):
        assert abs(got[f"ECI_{i}"] - expected) < 1e-8
        assert abs(got[f"ECI_{i}"] - got_c[f"ECI_{i}"]) < 1e-8


def test_silicon_var_1m_parity_and_bit_exact_c_match() -> None:
    # Analytical Black-Scholes GBM truth: S0=100, mu=0.08, sigma=0.25, T=1.0
    r_sil = subprocess.run(
        [str(BUILD / "silicon_var"), "1000000"], capture_output=True, text=True, check=True
    )
    r_c = subprocess.run([str(BUILD / "c_var"), "1000000"], capture_output=True, text=True, check=True)
    got = _parse_kv(r_sil.stdout)
    got_c = _parse_kv(r_c.stdout)
    assert int(got["N_PATHS"]) == int(got_c["N_PATHS"]) == 1_000_000
    assert abs(got["MEAN_ST"] - 108.328706767) / 108.328706767 < 0.003
    assert abs(got["STD_ST"] - 27.510897597) / 27.510897597 < 0.005
    assert abs(got["VAR_99"] - 41.306251766) / 41.306251766 < 0.01
    assert abs(got["CVAR_99"] - 45.916821541) / 45.916821541 < 0.01
    # Exact bit-for-bit printed match against symmetric C baseline
    for key in ("MEAN_ST", "STD_ST", "VAR_99", "CVAR_99"):
        assert got[key] == got_c[key]


def test_odd_dimensions_tails(tmp_path: pathlib.Path) -> None:
    """Exercise odd-length NEON scalar tails in OLS (N=101), ECI (9x11), and VaR (10001)."""
    rng = np.random.default_rng(12345)

    # 1. Odd-N OLS (N=101, large y scale to also verify >9.22e9 TSS printing)
    n_odd = 101
    X = np.column_stack([np.ones(n_odd), rng.normal(0.0, 2.0, size=(n_odd, 5))])
    true_beta = np.array([1.5, -2.0, 0.75, 3.25, -0.5, 4.0])
    y = X @ true_beta + rng.normal(0.0, 0.1, size=n_odd)
    ols_path = tmp_path / "ols_odd.bin"
    ols_path.write_bytes(
        b"C2SOLS01" + struct.pack("<QQ", n_odd, 6) + np.column_stack([X, y]).astype("<f8").tobytes()
    )
    beta_ref = np.linalg.solve(X.T @ X, X.T @ y)
    rss_ref = float(np.sum((y - X @ beta_ref) ** 2))
    tss_ref = float(np.sum((y - y.mean()) ** 2))

    r_odd_ols = subprocess.run(
        [str(BUILD / "silicon_ols"), str(ols_path)], capture_output=True, text=True, check=True
    )
    got_ols = _parse_kv(r_odd_ols.stdout)
    assert int(got_ols["N"]) == n_odd
    for i in range(6):
        assert abs(got_ols[f"BETA{i}"] - beta_ref[i]) < 1e-8
    assert abs(got_ols["RSS"] - rss_ref) < 1e-8
    assert abs(got_ols["TSS"] - tss_ref) < 1e-8

    # 2. Odd R x C ECI (9 x 11) vs C baseline
    R, C = 9, 11
    M = rng.uniform(0.0, 100.0, size=(R, C))
    eci_path = tmp_path / "eci_odd.bin"
    eci_path.write_bytes(b"C2SECI01" + struct.pack("<QQ", R, C) + M.astype("<f8").tobytes())
    r_eci_sil = subprocess.run(
        [str(BUILD / "silicon_eci"), str(eci_path)], capture_output=True, text=True, check=True
    )
    got_eci_sil = _parse_kv(r_eci_sil.stdout)
    got_eci_c = _parse_kv(
        subprocess.run([str(BUILD / "c_eci"), str(eci_path)], capture_output=True, text=True, check=True)
        .stdout
    )
    assert int(got_eci_sil["ACTIVE_RCA"]) == int(got_eci_c["ACTIVE_RCA"])
    for i in range(R):
        assert abs(got_eci_sil[f"ECI_{i}"] - got_eci_c[f"ECI_{i}"]) < 1e-8

    # 3. Odd N_PATHS VaR (10001) exact match vs C baseline
    got_var_sil = _parse_kv(
        subprocess.run([str(BUILD / "silicon_var"), "10001"], capture_output=True, text=True, check=True)
        .stdout
    )
    got_var_c = _parse_kv(
        subprocess.run([str(BUILD / "c_var"), "10001"], capture_output=True, text=True, check=True).stdout
    )
    assert int(got_var_sil["N_PATHS"]) == int(got_var_c["N_PATHS"]) == 10001
    for key in ("MEAN_ST", "STD_ST", "VAR_99", "CVAR_99"):
        assert got_var_sil[key] == got_var_c[key]


def test_ols_singular_matrix_fails_fast(tmp_path: pathlib.Path) -> None:
    """Collinear/singular normal matrix must exit non-zero (7 in silicon_ols, 6 in c_ols)."""
    n_rows = 16
    X = np.zeros((n_rows, 6), dtype=np.float64)
    X[:, 0] = 1.0
    X[:, 1] = np.arange(n_rows, dtype=np.float64)
    X[:, 2] = 2.0 * X[:, 1]  # exact linear dependence
    y = 3.0 + 4.0 * X[:, 1]
    bad_path = tmp_path / "ols_singular.bin"
    bad_path.write_bytes(
        b"C2SOLS01" + struct.pack("<QQ", n_rows, 6) + np.column_stack([X, y]).astype("<f8").tobytes()
    )
    r_sil = subprocess.run([str(BUILD / "silicon_ols"), str(bad_path)], capture_output=True, text=True)
    r_c = subprocess.run([str(BUILD / "c_ols"), str(bad_path)], capture_output=True, text=True)
    assert r_sil.returncode == 7
    assert r_c.returncode == 6


def test_ols_large_tss_no_overflow(tmp_path: pathlib.Path) -> None:
    """OLS with TSS >> 9.22e9 must print exact large values instead of int64-saturating."""
    rng = np.random.default_rng(7)
    n_rows = 64
    X = np.column_stack([np.ones(n_rows), rng.normal(0.0, 1.0, size=(n_rows, 5))])
    y = 1e7 * (X @ np.array([1.0, 2.0, -1.5, 0.5, -0.8, 1.2]) + rng.normal(0.0, 0.1, size=n_rows))
    big_path = tmp_path / "ols_large.bin"
    big_path.write_bytes(
        b"C2SOLS01" + struct.pack("<QQ", n_rows, 6) + np.column_stack([X, y]).astype("<f8").tobytes()
    )
    tss_ref = float(np.sum((y - y.mean()) ** 2))
    assert tss_ref > 1e14

    r_big = subprocess.run(
        [str(BUILD / "silicon_ols"), str(big_path)], capture_output=True, text=True, check=True
    )
    got = _parse_kv(r_big.stdout)
    assert abs(got["TSS"] - tss_ref) / tss_ref < 1e-12


def test_truncated_and_overflow_headers_guarded(tmp_path: pathlib.Path) -> None:
    """Truncated or overflow-dimension files must exit cleanly (>0), never crash with SIGBUS."""
    # Truncated OLS claiming 10,000 rows but containing only 1 row
    trunc_ols = tmp_path / "trunc_ols.bin"
    trunc_ols.write_bytes(b"C2SOLS01" + struct.pack("<QQ", 10_000, 6) + b"\x00" * 56)
    # Overflow OLS claiming n_rows = 2^60
    ovf_ols = tmp_path / "ovf_ols.bin"
    ovf_ols.write_bytes(b"C2SOLS01" + struct.pack("<QQ", 1 << 60, 6))

    for p in (trunc_ols, ovf_ols):
        for exe in (BUILD / "silicon_ols", BUILD / "c_ols"):
            r = subprocess.run([str(exe), str(p)], capture_output=True)
            assert r.returncode > 0, f"{exe.name} crashed or succeeded on {p.name}: rc={r.returncode}"

    # Truncated ECI claiming 500x500 but containing 8 bytes
    trunc_eci = tmp_path / "trunc_eci.bin"
    trunc_eci.write_bytes(b"C2SECI01" + struct.pack("<QQ", 500, 500) + b"\x00" * 8)
    # Overflow ECI claiming R=2^32, C=2^32
    ovf_eci = tmp_path / "ovf_eci.bin"
    ovf_eci.write_bytes(b"C2SECI01" + struct.pack("<QQ", 1 << 32, 1 << 32))

    for p in (trunc_eci, ovf_eci):
        for exe in (BUILD / "silicon_eci", BUILD / "c_eci"):
            r = subprocess.run([str(exe), str(p)], capture_output=True)
            assert r.returncode > 0, f"{exe.name} crashed or succeeded on {p.name}: rc={r.returncode}"


@pytest.mark.parametrize("bad_arg", ["", "0", "abc", "123abc", "-5", "99999999999999999999"])
def test_var_rejects_invalid_cli_args(bad_arg: str) -> None:
    """Invalid or zero argv[1] must fail fast with exit code 1 in both silicon_var and c_var."""
    for exe in (BUILD / "silicon_var", BUILD / "c_var"):
        r = subprocess.run([str(exe), bad_arg], capture_output=True, text=True)
        assert r.returncode == 1, f"{exe.name} accepted {bad_arg!r} with rc={r.returncode}"
