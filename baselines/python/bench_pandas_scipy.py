"""pandas + SciPy baseline for OLS, ECI, and GBM Monte Carlo VaR."""
from __future__ import annotations

import struct
import sys

import numpy as np
import pandas as pd
from scipy import linalg, stats

HIST_BINS = 32768
CHUNK_SIZE = 2_000_000


def run_ols(path: str) -> None:
    with open(path, "rb") as f:
        magic, n_rows, k = struct.unpack("<8sQQ", f.read(24))
        if magic != b"C2SOLS01" or k != 6:
            raise ValueError(f"Invalid C2SOLS01 header: {magic!r}, k={k}")
        raw = np.frombuffer(f.read(), dtype="<f8").reshape(n_rows, k + 1)

    cols = [f"x{i}" for i in range(k)] + ["y"]
    df = pd.DataFrame(raw, columns=cols)
    X = df.iloc[:, :k].to_numpy()
    y = df["y"].to_numpy()

    beta = linalg.solve(X.T @ X, X.T @ y, assume_a="pos")
    resid = y - X @ beta
    rss = float(np.sum(resid * resid))
    y_centered = y - df["y"].mean()
    tss = float(np.sum(y_centered * y_centered))
    r2 = 1.0 - rss / tss
    rmse = float(np.sqrt(rss / n_rows))

    print(f"N={n_rows}")
    for i, b in enumerate(beta):
        print(f"BETA{i}={b:.15f}")
    print(f"R2={r2:.15f}")
    print(f"RMSE={rmse:.15f}")
    print(f"RSS={rss:.15f}")
    print(f"TSS={tss:.15f}")


def run_eci(path: str) -> None:
    with open(path, "rb") as f:
        magic, R, C = struct.unpack("<8sQQ", f.read(24))
        if magic != b"C2SECI01":
            raise ValueError(f"Invalid C2SECI01 header: {magic!r}")
        raw = np.frombuffer(f.read(), dtype="<f8").reshape(R, C)

    df = pd.DataFrame(raw)
    row_sums = df.sum(axis=1)
    col_sums = df.sum(axis=0)
    total = float(df.to_numpy().sum())
    rca = df.div(row_sums, axis=0).div(col_sums / total, axis=1)
    M = (rca >= 1.0).astype(np.float64)
    active_rca = int(M.to_numpy().sum())

    kc = M.sum(axis=1).to_numpy()
    kp = M.sum(axis=0).to_numpy()
    M_arr = M.to_numpy()
    inv_kc = np.where(kc > 0.0, 1.0 / kc, 0.0)
    inv_kp = np.where(kp > 0.0, 1.0 / kp, 0.0)
    M_tilde = (inv_kc[:, None] * M_arr) @ (M_arr.T * inv_kp[:, None])

    v = np.arange(1, R + 1, dtype=np.float64) / R
    v = v - v.mean()
    for _ in range(80):
        w = M_tilde @ v
        w = w - w.mean()
        norm = float(linalg.norm(w))
        if norm > 0.0:
            v = w / norm
    eci = stats.zscore(v, ddof=0)

    print(f"R={R}")
    print(f"C={C}")
    print(f"ACTIVE_RCA={active_rca}")
    for i, val in enumerate(eci):
        print(f"ECI_{i}={val:.15f}")


def run_var(n_paths: int) -> None:
    s0 = 100.0
    mu = 0.08
    sigma = 0.25
    t = 1.0
    drift = (mu - 0.5 * sigma * sigma) * t
    vol = sigma * np.sqrt(t)

    rng = np.random.default_rng(42)
    hist_offset = 200.0
    hist_counts = np.zeros(HIST_BINS, dtype=np.int64)
    hist_loss_sum = np.zeros(HIST_BINS, dtype=np.float64)
    sum_st = 0.0
    sum_st2 = 0.0
    remaining = n_paths

    while remaining > 0:
        batch = min(remaining, CHUNK_SIZE)
        z = stats.norm.rvs(size=batch, random_state=rng)
        st = pd.Series(s0 * np.exp(drift + vol * z))
        sum_st += float(st.sum())
        sum_st2 += float((st * st).sum())
        loss = s0 - st.to_numpy()
        bins = np.floor((loss + hist_offset) * 100.0).astype(np.int64)
        np.clip(bins, 0, HIST_BINS - 1, out=bins)
        hist_counts += np.bincount(bins, minlength=HIST_BINS)
        hist_loss_sum += np.bincount(bins, weights=loss, minlength=HIST_BINS)
        remaining -= batch

    mean_st = sum_st / n_paths
    var_st = max(0.0, (sum_st2 / n_paths) - mean_st * mean_st)
    std_st = float(np.sqrt(var_st))

    tail_target = max(1, n_paths // 100)
    cum = 0
    tail_loss_sum = 0.0
    var_99 = -hist_offset
    for b in range(HIST_BINS - 1, -1, -1):
        cnt = int(hist_counts[b])
        if cnt == 0:
            continue
        if cum + cnt >= tail_target:
            take = tail_target - cum
            tail_loss_sum += float(hist_loss_sum[b]) * (take / cnt)
            var_99 = (b / 100.0) - hist_offset
            cum = tail_target
            break
        tail_loss_sum += float(hist_loss_sum[b])
        cum += cnt
    cvar_99 = tail_loss_sum / tail_target

    print(f"N_PATHS={n_paths}")
    print(f"MEAN_ST={mean_st:.9f}")
    print(f"STD_ST={std_st:.9f}")
    print(f"VAR_99={var_99:.9f}")
    print(f"CVAR_99={cvar_99:.9f}")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: bench_pandas_scipy.py <ols|eci|var> [arg]")
    workload = sys.argv[1]
    if workload == "ols":
        run_ols(sys.argv[2])
    elif workload == "eci":
        run_eci(sys.argv[2])
    elif workload == "var":
        n_paths = int(sys.argv[2]) if len(sys.argv) >= 3 else 10_000_000
        run_var(n_paths)
    else:
        raise SystemExit(f"Unknown workload: {workload}")


if __name__ == "__main__":
    main()
