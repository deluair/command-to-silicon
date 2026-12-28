"""Honest 5-way Apple Silicon hardware benchmark + interleaved A/B symmetric Silicon-vs-C audit.

Measures end-to-end process wall-clock latency (command -> silicon -> stdout),
peak RSS memory (`/usr/bin/time -l`), disk footprint (bytes), and FP64 numerical accuracy,
plus an alternating A/B interleaved Silicon-vs-C parity section (including 224x320 ECI stress).
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
DATA = ROOT / "data"
OUT_JSON = ROOT / "benchmarks" / "results_apple_m5.json"


def parse_kv(stdout: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in stdout.strip().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            try:
                out[k.strip()] = float(v.strip())
            except ValueError:
                pass
    return out


def bench_cmd(cmd: list[str], runs: int = 7, warmup: int = 1, env: dict | None = None) -> dict:
    """Measure end-to-end wall-clock (ms) and peak RSS (MiB) via `/usr/bin/time -l`."""
    run_env = {**os.environ, **(env or {})}
    last_out = ""
    for _ in range(warmup):
        r = subprocess.run(cmd, capture_output=True, text=True, env=run_env, check=True)
        last_out = r.stdout

    times_ms: list[float] = []
    rss_bytes_list: list[int] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        r = subprocess.run(
            ["/usr/bin/time", "-l", *cmd], capture_output=True, text=True, env=run_env, check=True
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt_ms)
        last_out = r.stdout
        m = re.search(r"(\d+)\s+maximum resident set size", r.stderr)
        if m:
            rss_bytes_list.append(int(m.group(1)))

    return {
        "median_ms": round(statistics.median(times_ms), 3),
        "min_ms": round(min(times_ms), 3),
        "max_ms": round(max(times_ms), 3),
        "peak_rss_mb": round(statistics.median(rss_bytes_list) / (1024 * 1024), 2)
        if rss_bytes_list
        else None,
        "runs": runs,
        "parsed": parse_kv(last_out),
    }


def bench_interleaved_ab(
    sil_cmd: list[str],
    c_cmd: list[str],
    trials: int = 21,
    warmup: int = 2,
    compare_keys: list[str] | None = None,
) -> dict:
    """Alternating A/B Silicon-vs-C timing to cancel thermal/turbo drift."""
    sil_out = ""
    c_out = ""
    for _ in range(warmup):
        sil_out = subprocess.run(sil_cmd, capture_output=True, text=True, check=True).stdout
        c_out = subprocess.run(c_cmd, capture_output=True, text=True, check=True).stdout

    sil_ms: list[float] = []
    c_ms: list[float] = []
    for i in range(trials):
        if i % 2 == 0:
            t0 = time.perf_counter()
            sil_out = subprocess.run(sil_cmd, capture_output=True, text=True, check=True).stdout
            sil_ms.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            c_out = subprocess.run(c_cmd, capture_output=True, text=True, check=True).stdout
            c_ms.append((time.perf_counter() - t0) * 1000.0)
        else:
            t0 = time.perf_counter()
            c_out = subprocess.run(c_cmd, capture_output=True, text=True, check=True).stdout
            c_ms.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            sil_out = subprocess.run(sil_cmd, capture_output=True, text=True, check=True).stdout
            sil_ms.append((time.perf_counter() - t0) * 1000.0)

    p_sil = parse_kv(sil_out)
    p_c = parse_kv(c_out)
    keys = compare_keys or [k for k in p_sil if k in p_c]
    max_diff = max((abs(p_sil[k] - p_c[k]) for k in keys), default=0.0)

    sil_med = statistics.median(sil_ms)
    c_med = statistics.median(c_ms)
    return {
        "trials": trials,
        "silicon_median_ms": round(sil_med, 3),
        "c_o3_median_ms": round(c_med, 3),
        "parity_ratio_c_over_sil": round(c_med / sil_med, 3),
        "max_abs_diff_sil_vs_c": max_diff,
    }


def make_1m_ols_file(src_80k: pathlib.Path, dst_1m: pathlib.Path, reps: int = 12) -> int:
    raw = src_80k.read_bytes()
    magic = raw[:8]
    n_rows, k_cols = struct.unpack("<QQ", raw[8:24])
    body = raw[24:]
    total_rows = n_rows * reps
    with open(dst_1m, "wb") as f:
        f.write(magic)
        f.write(struct.pack("<QQ", total_rows, k_cols))
        for _ in range(reps):
            f.write(body)
    return total_rows


def make_tiled_eci_file(
    src_eci: pathlib.Path, dst_eci: pathlib.Path, tile_r: int = 8, tile_c: int = 8
) -> tuple[int, int]:
    """Tile the canonical 28x40 chokepoint matrix into a larger R*tile_r x C*tile_c stress matrix."""
    import numpy as np

    raw = src_eci.read_bytes()
    magic, r, c = struct.unpack("<8sQQ", raw[:24])
    assert magic == b"C2SECI01"
    mat = np.frombuffer(raw[24:], dtype="<f8").reshape(r, c)
    # Apply slight deterministic per-tile scaling so rows/cols remain distinct and well-conditioned
    blocks = []
    for tr in range(tile_r):
        row_blocks = []
        for tc in range(tile_c):
            scale = 1.0 + 0.03 * tr + 0.017 * tc
            row_blocks.append(mat * scale)
        blocks.append(np.hstack(row_blocks))
    tiled = np.vstack(blocks).astype("<f8")
    nr, nc = tiled.shape
    dst_eci.write_bytes(b"C2SECI01" + struct.pack("<QQ", nr, nc) + tiled.tobytes())
    return nr, nc


def python_packages_size_mb(pkg_names: list[str]) -> float:
    """Measure actual on-disk size (MiB) of imported scientific packages + Python stdlib."""
    import importlib
    import sysconfig

    seen_roots: set[pathlib.Path] = set()
    total = 0
    for name in pkg_names:
        mod = importlib.import_module(name)
        mod_file = getattr(mod, "__file__", None)
        if not mod_file:
            continue
        pkg_dir = pathlib.Path(mod_file).resolve().parent
        if pkg_dir in seen_roots:
            continue
        seen_roots.add(pkg_dir)
        for f in pkg_dir.rglob("*"):
            if f.is_file():
                try:
                    total += f.stat().st_size
                except OSError:
                    pass
    stdlib_dir = pathlib.Path(sysconfig.get_path("stdlib"))
    if stdlib_dir.exists():
        for f in stdlib_dir.glob("*.py"):
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return round(total / (1024 * 1024), 2)


def main() -> None:
    manifest = json.loads((DATA / "manifest.json").read_text())
    ref_ols = manifest["files"][0]["reference_ols"]
    ref_eci = manifest["files"][1]["reference_eci"]

    cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    macos = subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()
    py_exe = sys.executable
    py_env = {"PYTHONPATH": str(ROOT)}

    stack_mb = python_packages_size_mb(["numpy", "pandas", "scipy"])

    footprints = {
        "raw_arm64_ols_bytes": (BUILD / "silicon_ols").stat().st_size,
        "raw_arm64_eci_bytes": (BUILD / "silicon_eci").stat().st_size,
        "raw_arm64_var_bytes": (BUILD / "silicon_var").stat().st_size,
        "c_o3_ols_bytes": (BUILD / "c_ols").stat().st_size,
        "c_o3_eci_bytes": (BUILD / "c_eci").stat().st_size,
        "c_o3_var_bytes": (BUILD / "c_var").stat().st_size,
        "python_scientific_venv_mb": stack_mb,
    }

    ols_80k = str(DATA / "portwatch_80k.bin")
    eci_bin = str(DATA / "maritime_chokepoint_matrix.bin")

    tmp_1m = pathlib.Path(tempfile.gettempdir()) / "c2s_portwatch_1m.bin"
    tmp_eci_big = pathlib.Path(tempfile.gettempdir()) / "c2s_eci_224x320.bin"
    n_1m = make_1m_ols_file(DATA / "portwatch_80k.bin", tmp_1m, reps=12)
    nr_big, nc_big = make_tiled_eci_file(DATA / "maritime_chokepoint_matrix.bin", tmp_eci_big, 8, 8)

    try:
        workloads: dict[str, dict] = {}

        # --- Workload 1A: Real IMF PortWatch OLS (80,332 rows x 6) ---
        print("[1/5] Benchmarking OLS (80,332 real IMF PortWatch rows)...", flush=True)
        w1a = {
            "raw_arm64": bench_cmd([str(BUILD / "silicon_ols"), ols_80k], runs=11),
            "c_o3": bench_cmd([str(BUILD / "c_ols"), ols_80k], runs=11),
            "python_numpy": bench_cmd(
                [py_exe, str(ROOT / "baselines/python/bench_numpy.py"), "ols", ols_80k], runs=7, env=py_env
            ),
            "python_pandas_scipy": bench_cmd(
                [py_exe, str(ROOT / "baselines/python/bench_pandas_scipy.py"), "ols", ols_80k],
                runs=5,
                env=py_env,
            ),
            "pure_python": bench_cmd(
                [py_exe, str(ROOT / "baselines/python/bench_pure_python.py"), "ols", ols_80k],
                runs=5,
                env=py_env,
            ),
        }
        for res in w1a.values():
            p = res["parsed"]
            errs = [abs(p[f"BETA{i}"] - ref_ols["beta"][i]) for i in range(6)]
            errs.append(abs(p["R2"] - ref_ols["r2"]))
            errs.append(abs(p["RMSE"] - ref_ols["rmse"]))
            res["max_abs_err"] = max(errs)
            res.pop("parsed", None)
        workloads["ols_80k"] = {"rows": 80332, "results": w1a}

        # --- Workload 1B: 1M-Row Streaming OLS (963,984 rows x 6, 54 MB) ---
        print(f"[2/5] Benchmarking OLS (~1M rows: {n_1m} rows, 54 MB)...", flush=True)
        w1b = {
            "raw_arm64": bench_cmd([str(BUILD / "silicon_ols"), str(tmp_1m)], runs=9),
            "c_o3": bench_cmd([str(BUILD / "c_ols"), str(tmp_1m)], runs=9),
            "python_numpy": bench_cmd(
                [py_exe, str(ROOT / "baselines/python/bench_numpy.py"), "ols", str(tmp_1m)],
                runs=5,
                env=py_env,
            ),
            "python_pandas_scipy": bench_cmd(
                [py_exe, str(ROOT / "baselines/python/bench_pandas_scipy.py"), "ols", str(tmp_1m)],
                runs=3,
                env=py_env,
            ),
            "pure_python": bench_cmd(
                [py_exe, str(ROOT / "baselines/python/bench_pure_python.py"), "ols", str(tmp_1m)],
                runs=3,
                env=py_env,
            ),
        }
        for res in w1b.values():
            p = res["parsed"]
            errs = [abs(p[f"BETA{i}"] - ref_ols["beta"][i]) for i in range(6)]
            errs.append(abs(p["R2"] - ref_ols["r2"]))
            res["max_abs_err"] = max(errs)
            res.pop("parsed", None)
        workloads["ols_1m"] = {"rows": n_1m, "results": w1b}

        # --- Workload 2: Balassa RCA + 80-iter Hidalgo-Hausmann ECI (28 x 40) ---
        print("[3/5] Benchmarking ECI/RCA (28 global chokepoints x 40 vessel-years)...", flush=True)
        w2 = {
            "raw_arm64": bench_cmd([str(BUILD / "silicon_eci"), eci_bin], runs=11),
            "c_o3": bench_cmd([str(BUILD / "c_eci"), eci_bin], runs=11),
            "python_numpy": bench_cmd(
                [py_exe, str(ROOT / "baselines/python/bench_numpy.py"), "eci", eci_bin], runs=7, env=py_env
            ),
            "python_pandas_scipy": bench_cmd(
                [py_exe, str(ROOT / "baselines/python/bench_pandas_scipy.py"), "eci", eci_bin],
                runs=5,
                env=py_env,
            ),
            "pure_python": bench_cmd(
                [py_exe, str(ROOT / "baselines/python/bench_pure_python.py"), "eci", eci_bin],
                runs=7,
                env=py_env,
            ),
        }
        for res in w2.values():
            p = res["parsed"]
            errs = [abs(p[f"ECI_{i}"] - ref_eci["eci_values"][i]) for i in range(28)]
            res["max_abs_err"] = max(errs)
            res["active_rca"] = int(p.get("ACTIVE_RCA", -1))
            res.pop("parsed", None)
        workloads["eci_chokepoints"] = {"shape": [28, 40], "results": w2}

        # --- Workload 3: 10,000,000-Path Monte Carlo 99% VaR / CVaR ---
        print("[4/5] Benchmarking 10M-Path Monte Carlo 99% VaR/CVaR...", flush=True)
        w3 = {
            "raw_arm64": bench_cmd([str(BUILD / "silicon_var"), "10000000"], runs=7),
            "c_o3": bench_cmd([str(BUILD / "c_var"), "10000000"], runs=7),
            "python_numpy": bench_cmd(
                [py_exe, str(ROOT / "baselines/python/bench_numpy.py"), "var", "10000000"], runs=5, env=py_env
            ),
            "python_pandas_scipy": bench_cmd(
                [py_exe, str(ROOT / "baselines/python/bench_pandas_scipy.py"), "var", "10000000"],
                runs=3,
                env=py_env,
            ),
        }
        py_200k = bench_cmd(
            [py_exe, str(ROOT / "baselines/python/bench_pure_python.py"), "var", "200000"], runs=3, env=py_env
        )
        py_200k["note"] = "Measured on 200,000 paths; extrapolated_10m_ms = median_ms * 50"
        py_200k["extrapolated_10m_ms"] = round(py_200k["median_ms"] * 50.0, 1)
        w3["pure_python_200k"] = py_200k

        for res in w3.values():
            p = res["parsed"]
            res["mean_st"] = p.get("MEAN_ST")
            res["var_99"] = p.get("VAR_99")
            res["cvar_99"] = p.get("CVAR_99")
            res.pop("parsed", None)
        workloads["var_10m"] = {
            "paths": 10_000_000,
            "analytical_truth": {
                "mean_st": 108.328706767,
                "std_st": 27.510897597,
                "var_99": 41.306251766,
                "cvar_99": 45.916821541,
            },
            "results": w3,
        }

        # --- Section 5: Interleaved A/B Symmetric Silicon-vs-C Audit ---
        print(
            f"[5/5] Running interleaved A/B symmetric Silicon-vs-C audit (incl. {nr_big}x{nc_big} ECI)...",
            flush=True,
        )
        ols_keys = [f"BETA{i}" for i in range(6)] + ["R2", "RMSE"]
        interleaved_ab = {
            "ols_80k": bench_interleaved_ab(
                [str(BUILD / "silicon_ols"), ols_80k],
                [str(BUILD / "c_ols"), ols_80k],
                trials=25,
                compare_keys=ols_keys,
            ),
            "ols_1m": bench_interleaved_ab(
                [str(BUILD / "silicon_ols"), str(tmp_1m)],
                [str(BUILD / "c_ols"), str(tmp_1m)],
                trials=21,
                compare_keys=ols_keys,
            ),
            "eci_28x40": bench_interleaved_ab(
                [str(BUILD / "silicon_eci"), eci_bin],
                [str(BUILD / "c_eci"), eci_bin],
                trials=25,
                compare_keys=[f"ECI_{i}" for i in range(28)],
            ),
            f"eci_{nr_big}x{nc_big}": bench_interleaved_ab(
                [str(BUILD / "silicon_eci"), str(tmp_eci_big)],
                [str(BUILD / "c_eci"), str(tmp_eci_big)],
                trials=21,
                compare_keys=[f"ECI_{i}" for i in range(nr_big)],
            ),
            "var_10m": bench_interleaved_ab(
                [str(BUILD / "silicon_var"), "10000000"],
                [str(BUILD / "c_var"), "10000000"],
                trials=19,
                compare_keys=["MEAN_ST", "STD_ST", "VAR_99", "CVAR_99"],
            ),
        }
    finally:
        tmp_1m.unlink(missing_ok=True)
        tmp_eci_big.unlink(missing_ok=True)

    speedups = {}
    for wname, wdata in workloads.items():
        r = wdata["results"]
        base = r["raw_arm64"]["median_ms"]
        sp = {}
        for k, v in r.items():
            val = v.get("extrapolated_10m_ms", v["median_ms"])
            sp[k] = round(val / base, 2)
        speedups[wname] = sp

    report = {
        "hardware": {"cpu": cpu, "arch": "arm64", "macos": macos},
        "footprints": footprints,
        "workloads": workloads,
        "speedup_vs_raw_arm64": speedups,
        "interleaved_symmetric_ab": interleaved_ab,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print("\n=== BENCHMARK COMPLETE ===")
    print(
        json.dumps(
            {
                "footprints": footprints,
                "speedup_vs_raw_arm64": speedups,
                "interleaved_symmetric_ab": interleaved_ab,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
