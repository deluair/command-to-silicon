# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib>=3.9",
#     "numpy>=2.0",
# ]
# ///
"""Generate publication-grade editorial charts from live Apple M5 benchmark results."""

from __future__ import annotations

import json
import pathlib

import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES_PATH = ROOT / "benchmarks" / "results_apple_m5.json"
ASSETS = ROOT / "assets"

BG = "#FAF6EE"
INK = "#1E2924"
TEAL = "#0F6B5E"
GOLD = "#C78B2B"
SLATE = "#4C6A78"
CORAL = "#B84A39"
MUTED = "#7D857E"


def main() -> None:
    data = json.loads(RES_PATH.read_text())
    cpu = data["hardware"]["cpu"]
    w = data["workloads"]

    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "axes.edgecolor": "#C9C0B1",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "font.family": "DejaVu Sans",
        }
    )

    # --- Chart 1: 4-Panel End-to-End Wall-Clock Latency (log scale, ms) ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), dpi=160)
    panels = [
        ("ols_80k", "1A. Real IMF PortWatch OLS (80,332 rows × 6)"),
        ("ols_1m", "1B. Streaming OLS (963,984 rows × 6, 54 MB)"),
        ("eci_chokepoints", "2. Global Chokepoint Balassa RCA + ECI (28 × 40)"),
        ("var_10m", "3. 10,000,000-Path Monte Carlo 99% VaR & CVaR"),
    ]
    labels_map = [
        ("raw_arm64", "Raw ARM64\n(16.2 KiB)", TEAL),
        ("c_o3", "C (-O3)\n(clang)", SLATE),
        ("python_numpy", "Python +\nNumPy", GOLD),
        ("python_pandas_scipy", "Python +\nPandas/SciPy", CORAL),
        ("pure_python", "Pure\nPython", MUTED),
    ]

    for ax, (key, title) in zip(axes.flat, panels):
        res = w[key]["results"]
        names, vals, cols = [], [], []
        for k, lbl, col in labels_map:
            if k in res:
                names.append(lbl)
                vals.append(res[k]["median_ms"])
                cols.append(col)
            elif k == "pure_python" and "pure_python_200k" in res:
                names.append("Pure Python\n(est. 10M*)")
                vals.append(res["pure_python_200k"]["extrapolated_10m_ms"])
                cols.append(col)

        x = np.arange(len(names))
        bars = ax.bar(x, vals, color=cols, width=0.58, edgecolor=INK, linewidth=0.6)
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=8.5)
        ax.set_ylabel("End-to-End Wall Time (ms, log)", fontsize=9)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35, color="#9A9182")
        ax.set_axisbelow(True)
        ax.set_ylim(top=max(vals) * 4.0)

        base = vals[0]
        for b, v in zip(bars, vals):
            ratio = v / base
            txt = f"{v:.1f} ms\n(1.0×)" if ratio < 1.02 and b == bars[0] else f"{v:.1f} ms\n({ratio:.1f}×)"
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v * 1.18,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold" if b == bars[0] else "normal",
            )

    fig.suptitle(
        f"Command to Silicon — End-to-End Process Latency on {cpu} (Lower is Better)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "*Pure Python 10M VaR linearly scaled 50× from measured 200k-path run; "
        "all other workloads measured end-to-end including OS launch, I/O, and stdout.",
        ha="center",
        fontsize=8,
        color="#555",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.94])
    fig.savefig(ASSETS / "benchmark_speedup.png", facecolor=BG)
    plt.close(fig)

    # --- Chart 2: Footprint (KB vs MB) & Peak RSS Memory ---
    fp = data["footprints"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)

    # Panel A: Disk footprint (log scale KiB)
    fp_names = [
        "Raw ARM64\n(OLS / ECI / VaR)",
        "C -O3 Binary\n(clang symmetric)",
        "Python Scientific Stack\n(NumPy+Pandas+SciPy)",
    ]
    fp_kb = [
        fp["raw_arm64_ols_bytes"] / 1024.0,
        fp["c_o3_var_bytes"] / 1024.0,
        fp["python_scientific_venv_mb"] * 1024.0,
    ]
    bars1 = ax1.bar(fp_names, fp_kb, color=[TEAL, SLATE, CORAL], width=0.52, edgecolor=INK, linewidth=0.7)
    ax1.set_yscale("log")
    ax1.set_ylabel("Deployable Footprint (KiB, log scale)", fontsize=9.5)
    ax1.set_title(
        "A. Deployable Artifact Size (Zero Dependencies vs Stack)", fontsize=10.5, fontweight="bold"
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_ylim(top=max(fp_kb) * 5.0)
    for b, kb in zip(bars1, fp_kb):
        lbl = f"{kb:.1f} KiB" if kb < 1024 else f"{kb / 1024:.1f} MiB\n({kb / fp_kb[0]:,.0f}×)"
        ax1.text(
            b.get_x() + b.get_width() / 2,
            kb * 1.25,
            lbl,
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )

    # Panel B: Peak RSS RAM on 10M-path Monte Carlo VaR
    var_res = w["var_10m"]["results"]
    rss_names = ["Raw ARM64\n(16.2 KiB)", "C -O3\n(clang)", "Python +\nNumPy", "Python +\nPandas/SciPy"]
    rss_vals = [
        var_res["raw_arm64"]["peak_rss_mb"] or 0.0,
        var_res["c_o3"]["peak_rss_mb"] or 0.0,
        var_res["python_numpy"]["peak_rss_mb"] or 0.0,
        var_res["python_pandas_scipy"]["peak_rss_mb"] or 0.0,
    ]
    bars2 = ax2.bar(
        rss_names, rss_vals, color=[TEAL, SLATE, GOLD, CORAL], width=0.52, edgecolor=INK, linewidth=0.7
    )
    ax2.set_yscale("log")
    ax2.set_ylabel("Peak Resident Memory (MiB, log scale)", fontsize=9.5)
    ax2.set_title("B. Peak RAM on 10,000,000-Path Monte Carlo VaR", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_ylim(top=max(rss_vals) * 4.0)
    for b, mb in zip(bars2, rss_vals):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            mb * 1.2,
            f"{mb:.1f} MiB",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )

    fig.suptitle(
        f"Software Stack Overhead vs Raw ARM64 Silicon on {cpu}", fontsize=13, fontweight="bold", y=0.98
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(ASSETS / "footprint_vs_accuracy.png", facecolor=BG)
    plt.close(fig)
    print("Saved charts to assets/benchmark_speedup.png and assets/footprint_vs_accuracy.png")


if __name__ == "__main__":
    main()
