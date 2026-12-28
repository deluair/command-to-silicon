"""Pure CPython stdlib baseline (struct, math only) for OLS, ECI, and GBM Monte Carlo VaR."""
from __future__ import annotations

import math
import struct
import sys

HIST_BINS = 32768
MASK64 = 0xFFFFFFFFFFFFFFFF
INV_2P53 = 1.0 / 9007199254740992.0


def _solve_linear(xtx: list[list[float]], xty: list[float], k: int) -> list[float]:
    aug = [xtx[i][:] + [xty[i]] for i in range(k)]
    for i in range(k):
        piv = max(range(i, k), key=lambda r: abs(aug[r][i]))
        if abs(aug[piv][i]) == 0.0:
            raise ValueError("Singular normal matrix")
        if piv != i:
            aug[i], aug[piv] = aug[piv], aug[i]
        diag = aug[i][i]
        for j in range(i, k + 1):
            aug[i][j] /= diag
        for r in range(k):
            if r == i:
                continue
            factor = aug[r][i]
            for j in range(i, k + 1):
                aug[r][j] -= factor * aug[i][j]
    return [aug[i][k] for i in range(k)]


def run_ols(path: str) -> None:
    with open(path, "rb") as f:
        magic, n_rows, k = struct.unpack("<8sQQ", f.read(24))
        if magic != b"C2SOLS01" or k != 6:
            raise ValueError(f"Invalid C2SOLS01 header: {magic!r}, k={k}")
        data = struct.unpack(f"<{n_rows * (k + 1)}d", f.read())

    stride = k + 1
    xtx = [[0.0] * k for _ in range(k)]
    xty = [0.0] * k
    sum_y = 0.0
    for i in range(n_rows):
        off = i * stride
        y = data[off + k]
        sum_y += y
        for r in range(k):
            xr = data[off + r]
            xty[r] += xr * y
            for c in range(r, k):
                xtx[r][c] += xr * data[off + c]
    for r in range(k):
        for c in range(r):
            xtx[r][c] = xtx[c][r]

    beta = _solve_linear(xtx, xty, k)
    mean_y = sum_y / n_rows
    rss = math.fsum(
        (data[i * stride + k] - sum(data[i * stride + r] * beta[r] for r in range(k))) ** 2
        for i in range(n_rows)
    )
    tss = math.fsum((data[i * stride + k] - mean_y) ** 2 for i in range(n_rows))
    r2 = 1.0 - rss / tss
    rmse = math.sqrt(rss / n_rows)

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
        raw = struct.unpack(f"<{R * C}d", f.read())

    X = [list(raw[i * C : (i + 1) * C]) for i in range(R)]
    row_sums = [sum(row) for row in X]
    col_sums = [sum(X[i][j] for i in range(R)) for j in range(C)]
    total = sum(row_sums)

    M = [[0.0] * C for _ in range(R)]
    kc = [0.0] * R
    kp = [0.0] * C
    active_rca = 0
    for i in range(R):
        for j in range(C):
            if row_sums[i] > 0.0 and col_sums[j] > 0.0 and total > 0.0:
                rca = (X[i][j] / row_sums[i]) / (col_sums[j] / total)
                if rca >= 1.0:
                    M[i][j] = 1.0
                    kc[i] += 1.0
                    kp[j] += 1.0
                    active_rca += 1

    M_tilde = [[0.0] * R for _ in range(R)]
    for i in range(R):
        if kc[i] <= 0.0:
            continue
        for k in range(R):
            acc = 0.0
            for j in range(C):
                if kp[j] > 0.0:
                    acc += (M[i][j] * M[k][j]) / (kc[i] * kp[j])
            M_tilde[i][k] = acc

    v = [(i + 1) / R for i in range(R)]
    mv = sum(v) / R
    v = [val - mv for val in v]
    for _ in range(80):
        w = [sum(M_tilde[i][k] * v[k] for k in range(R)) for i in range(R)]
        mw = sum(w) / R
        w = [val - mw for val in w]
        norm = math.sqrt(sum(val * val for val in w))
        if norm > 0.0:
            v = [val / norm for val in w]

    mean_e = sum(v) / R
    std_e = math.sqrt(sum((val - mean_e) ** 2 for val in v) / R)

    print(f"R={R}")
    print(f"C={C}")
    print(f"ACTIVE_RCA={active_rca}")
    for i, val in enumerate(v):
        z = (val - mean_e) / std_e if std_e > 0.0 else 0.0
        print(f"ECI_{i}={z:.15f}")


def _rotl64(x: int, k: int) -> int:
    return ((x << k) | (x >> (64 - k))) & MASK64


def run_var(n_paths: int) -> None:
    s0_price = 100.0
    mu = 0.08
    sigma = 0.25
    t = 1.0
    drift = (mu - 0.5 * sigma * sigma) * t
    vol = sigma * math.sqrt(t)

    s0 = 0x9E3779B97F4A7C15
    s1 = 0xBF58476D1CE4E5B9
    s2 = 0x94D049BB133111EB
    s3 = 0x369DEA0F31A53F85

    def next_sym() -> float:
        nonlocal s0, s1, s2, s3
        res = (_rotl64((s0 + s3) & MASK64, 23) + s0) & MASK64
        tt = (s1 << 17) & MASK64
        s2 ^= s0
        s3 ^= s1
        s1 ^= s2
        s0 ^= s3
        s2 ^= tt
        s3 = _rotl64(s3, 45)
        u = (res >> 11) * INV_2P53
        return 2.0 * u - 1.0

    hist_offset = 200.0
    hist_counts = [0] * HIST_BINS
    hist_loss_sum = [0.0] * HIST_BINS
    sum_st = 0.0
    sum_st2 = 0.0
    i = 0
    sqrt = math.sqrt
    log = math.log
    exp = math.exp
    floor = math.floor

    while i < n_paths:
        while True:
            u1 = next_sym()
            u2 = next_sym()
            rad2 = u1 * u1 + u2 * u2
            if 1e-300 < rad2 < 1.0:
                break
        f = sqrt(-2.0 * log(rad2) / rad2)

        st1 = s0_price * exp(drift + vol * (u1 * f))
        sum_st += st1
        sum_st2 += st1 * st1
        loss1 = s0_price - st1
        bin1 = floor((loss1 + hist_offset) * 100.0)
        if bin1 < 0:
            bin1 = 0
        elif bin1 >= HIST_BINS:
            bin1 = HIST_BINS - 1
        hist_counts[bin1] += 1
        hist_loss_sum[bin1] += loss1
        i += 1

        if i < n_paths:
            st2 = s0_price * exp(drift + vol * (u2 * f))
            sum_st += st2
            sum_st2 += st2 * st2
            loss2 = s0_price - st2
            bin2 = floor((loss2 + hist_offset) * 100.0)
            if bin2 < 0:
                bin2 = 0
            elif bin2 >= HIST_BINS:
                bin2 = HIST_BINS - 1
            hist_counts[bin2] += 1
            hist_loss_sum[bin2] += loss2
            i += 1

    mean_st = sum_st / n_paths
    var_st = max(0.0, (sum_st2 / n_paths) - mean_st * mean_st)
    std_st = sqrt(var_st)

    tail_target = max(1, n_paths // 100)
    cum = 0
    tail_loss_sum = 0.0
    var_99 = -hist_offset
    for b in range(HIST_BINS - 1, -1, -1):
        cnt = hist_counts[b]
        if cnt == 0:
            continue
        if cum + cnt >= tail_target:
            take = tail_target - cum
            tail_loss_sum += hist_loss_sum[b] * (take / cnt)
            var_99 = (b / 100.0) - hist_offset
            cum = tail_target
            break
        tail_loss_sum += hist_loss_sum[b]
        cum += cnt
    cvar_99 = tail_loss_sum / tail_target

    print(f"N_PATHS={n_paths}")
    print(f"MEAN_ST={mean_st:.9f}")
    print(f"STD_ST={std_st:.9f}")
    print(f"VAR_99={var_99:.9f}")
    print(f"CVAR_99={cvar_99:.9f}")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: bench_pure_python.py <ols|eci|var> [arg]")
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
