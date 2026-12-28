# Command to Silicon

![Command to Silicon](assets/header.jpg)

> **Thesis:** Modern scientific and quantitative software stacks bury relatively compact mathematical kernels beneath hundreds of megabytes of interpreters, virtual environments, C-extension wrappers, and shared libraries. When AI can emit and verify exact 32-bit machine instructions directly against hardware disassemblers and reference solvers, how much speed, memory, and deployment overhead vanishes when we go straight from **command to raw Apple Silicon**?

**Measured answer on Apple M5 (`arm64`, macOS 27.3.1, `benchmarks/results_apple_m5.json`):**
- **3×–160× faster** end-to-end than Python (`NumPy`, `Pandas/SciPy`, and `CPython`).
- **1.14×–1.42× faster than symmetric `clang -O3 -mcpu=native`** on multivariate OLS (`6.564 ms` vs `9.335 ms` at ~1M rows; `2.381 ms` vs `2.711 ms` at 80k rows), **`1.01×`** (`28×40`) to **`1.12×`** (`224×320`) on ECI, and **`0.976×` parity** (`52.885 ms` vs `51.627 ms`, **`0.000e+00`** bit-exact diff; **`~2.7×`** vs dynamic `-lm`) on 10,000,000-path Monte Carlo Value-at-Risk under interleaved alternating A/B trials (strict IEEE-754, zero `-ffast-math`, zero `eor.16b` stalls).
- **9,067× smaller on disk:** **`16,632 bytes` (`16.2 KiB`)** per standalone signed binary vs **`143.82 MiB`** for `NumPy + Pandas + SciPy` (and `32.9–33.2 KiB` for symmetric `clang -O3` C binaries).
- **68×–127× less peak RAM** on 10M-path Monte Carlo VaR (`1.84 MiB` vs `124.31 MiB` NumPy / `234.52 MiB` Pandas+SciPy).
- **Zero toolchain at emit time:** All three executables are assembled directly from raw 32-bit little-endian AArch64 instruction words and signed inline with raw SHA-256 `LC_CODE_SIGNATURE` bytes in **`~2 ms`** using Python's standard library alone—**zero `clang`, zero `as`, zero `ld`, zero `codesign`, zero `libc` calls, zero `libm` calls**.

---

## Table of Contents

1. [What Actually Happens: Software Stack vs. Bare Silicon](#1-what-actually-happens-software-stack-vs-bare-silicon)
2. [Binary Anatomy: Inside a 16,632-Byte Hand-Emitted ARM64 Mach-O](#2-binary-anatomy-inside-a-16632-byte-hand-emitted-arm64-mach-o)
3. [Live 5-Way Apple M5 Benchmarks](#3-live-5-way-apple-m5-benchmarks)
   - [Interleaved A/B Symmetric Silicon-vs-C Audit](#interleaved-ab-symmetric-silicon-vs-c-audit)
4. [Deep Dive Into the Three Raw ARM64 Kernels](#4-deep-dive-into-the-three-raw-arm64-kernels)
   - [Kernel 1: `silicon_ols` — Zero-Spill NEON OLS (668 Instructions)](#kernel-1-silicon_ols--zero-spill-neon-ols-668-instructions)
   - [Kernel 2: `silicon_eci` — Balassa RCA & Hidalgo-Hausmann Power-Iteration ECI (660 Instructions)](#kernel-2-silicon_eci--balassa-rca--hidalgo-hausmann-power-iteration-eci-660-instructions)
   - [Kernel 3: `silicon_var` — Zero-`libm` 10M-Path Monte Carlo 99% VaR & CVaR (464 Instructions)](#kernel-3-silicon_var--zero-libm-10m-path-monte-carlo-99-var--cvar-464-instructions)
5. [Primary Data Provenance](#5-primary-data-provenance)
6. [Honest Engineering Verdict: Where Raw Silicon Wins—and Where It Doesn't](#6-honest-engineering-verdict-where-raw-silicon-winsand-where-it-doesnt)
7. [Quick Start, Disassembly Inspection & Local CI](#7-quick-start-disassembly-inspection--local-ci)
8. [Repository Layout](#8-repository-layout)

---

## 1. What Actually Happens: Software Stack vs. Bare Silicon

When a standard Python analytics script runs a 6-predictor OLS regression or a 10M-path risk simulation from the command line, the CPU spends most of its wall-clock time and memory *not* doing math:

```text
Traditional Stack (~397–524 ms, 143.8 MiB on disk, 124–304 MiB RAM)
  command -> python3 -> dlopen() dozens of .so wheels -> import numpy/pandas/scipy
          -> allocate DataFrame / intermediate arrays -> dispatch C/Fortran loops
          -> libm function-call frames -> format strings via libc -> stdout

Command to Silicon (~3.6–54.3 ms, 16.2 KiB on disk, 1.4–52.8 MiB RAM)
  command -> dyld jumps to 0x100001000 -> raw ARM64 svc #0x80 open/fstat64/mmap
          -> fused NEON 128-bit FP64 register loops -> raw udiv/msub ASCII formatter
          -> raw svc #0x80 write(1, ...) -> svc #0x80 exit(0)
```

Every kernel in `silicon/` is emitted directly by `silicon/arm64.py` (a two-pass raw 32-bit AArch64/NEON instruction encoder with distinct `SP`/`XZR` register sentinels) and packaged by `silicon/macho.py` (a raw macOS ARM64 Mach-O writer with an inline SHA-256 `CS_CodeDirectory` signer and atomic temp-file replacement). Once emitted into `build/`, the binaries are completely self-contained native executables with no dependency on Python or any runtime framework.

---

## 2. Binary Anatomy: Inside a 16,632-Byte Hand-Emitted ARM64 Mach-O

Apple Silicon enforces **16 KiB (`0x4000`) VM page alignment** and **mandatory code signing** on every `arm64` Mach-O executable. Rather than shelling out to `clang`, `as`, `ld`, or `codesign`, `silicon/macho.py` constructs the entire binary byte-for-byte:

```text
File Offset          Size          Mach-O Segment / Contents
───────────────────────────────────────────────────────────────────────────────
0x0000 .. 0x03DF     ~992 B        mach_header_64 (CPU_TYPE_ARM64, MH_EXECUTE | MH_PIE)
                                   + 10 Load Commands:
                                     1. LC_SEGMENT_64 __PAGEZERO (0x0 .. 0x100000000)
                                     2. LC_SEGMENT_64 __TEXT     (0x100000000, r-x, 16 KiB)
                                        ├── __text (pure 32-bit ARM64 instruction words)
                                        └── __const (16-byte aligned FP64 & string literals)
                                     3. LC_SEGMENT_64 __LINKEDIT (0x100004000, r--, 248 B)
                                     4. LC_LOAD_DYLINKER (/usr/lib/dyld)
                                     5. LC_LOAD_DYLIB (/usr/lib/libSystem.B.dylib)*
                                     6. LC_BUILD_VERSION (macOS 14.0+)
                                     7. LC_SYMTAB (0 symbols)
                                     8. LC_DYSYMTAB (0 dynamic symbols)
                                     9. LC_MAIN (entryoff = 0x1000)
                                    10. LC_CODE_SIGNATURE (offset = 0x4000, size = 248 B)
0x03E0 .. 0x0FFF     ~3.1 KiB      Zero padding to 4 KiB code boundary
0x1000 .. 0x1B00     2.1–2.8 KiB   Raw 32-bit ARM64 / NEON instructions + FP64 rodata
0x1B00 .. 0x3FFF     ~9.3 KiB      Zero padding to 16 KiB Apple Silicon page boundary
0x4000 .. 0x40F7     248 B         Inline CS_SuperBlob + CS_CodeDirectory v0x20400
                                   (flags = CS_ADHOC | CS_LINKER_SIGNED = 0x20002,
                                    4 × SHA-256 4 KiB page digests covering 0x0000..0x3FFF)
───────────────────────────────────────────────────────────────────────────────
Total Executable Size: 16,632 bytes (16.24 KiB)
```

*\*Why `/usr/lib/libSystem.B.dylib` appears in `otool -L`:* On modern macOS ARM64, the XNU kernel rejects static executables without `dyld` and `dyld` expects `libSystem.B.dylib` to be declared in the Mach-O header. However, our `__text` section contains **zero `bl` stubs, zero GOT/PLT entries, and zero calls into `libSystem` or `libm`**. Every OS call (`open`, `read`, `fstat64`, `write`, `close`, `mmap`, `exit`) executes directly via `mov x16, #<syscall_num>; svc #0x80`.

> **Portability Note (Private XNU Syscall ABI):** Raw BSD syscall numbers passed via `svc #0x80` are private, unsupported Apple XNU ABI—Apple officially supports only `libSystem.B.dylib` wrappers. Invoking `svc #0x80` directly is intentional here to test the zero-`libc` bare-silicon floor and is not guaranteed to remain stable across future macOS major releases.

Verified directly with Apple's native `codesign` and `otool`:

```text
$ codesign -dvv build/silicon_ols
Executable=/path/to/command-to-silicon/build/silicon_ols
Identifier=silicon_ols
Format=Mach-O thin (arm64)
CodeDirectory v=20400 size=228 flags=0x20002(adhoc,linker-signed) hashes=4+0 location=embedded
Signature=adhoc

$ otool -L build/silicon_ols
build/silicon_ols:
	/usr/lib/libSystem.B.dylib (compatibility version 1.0.0, current version 1355.0.0)
```

### Direct XNU Syscall & FP64 Runtime (`silicon/runtime_helpers.py`)

With zero `libc`, even printing a floating-point number to `stdout` must happen in bare machine code:
- **Safe File I/O:** `SYS_open (5)` -> `SYS_read (3)` (24-byte header) -> dimension overflow check + `SYS_fstat64 (339)` (`st_size >= map_len`) -> `SYS_mmap (197)` (`PROT_READ`, `MAP_PRIVATE`) -> `SYS_close (6)`.
- **Dynamic Memory:** `SYS_mmap (197)` with `MAP_PRIVATE | MAP_ANON` (zero `malloc`/`free`).
- **Overflow-Safe FP64 Decimal Formatter (`_print_f64`):** Guards `NaN` (`fcmp d0, d0` `vs` -> `nan`) and `|x| >= 1.8e19` (`inf`/`-inf`), splits `trunc(|x|)` via `fcvtzu` and the exact fractional remainder `(|x| - int_part) * 1e9 + 0.5` separately (with carry propagation and `-0.000000000` suppression), extracts ASCII digits via `udiv`/`msub` into a 64-byte stack buffer, and writes directly via `SYS_write (4)`.

---

## 3. Live 5-Way Apple M5 Benchmarks

All timings were collected on **Apple M5 (`arm64`, macOS 27.3.1)** via `benchmarks/run_benchmarks.py` using `/usr/bin/time -l` to record **full end-to-end wall-clock latency** (OS process spawn, I/O, math, stdout) and **median peak resident memory (RSS)**. Every implementation reads the exact same input files and uses symmetric strict IEEE-754 algorithms (zero `-ffast-math`, unbiased `loss_sum` histogram CVaR across all 5 stacks; `benchmarks/results_apple_m5.json`).

![End-to-End Speedup on Apple M5](assets/benchmark_speedup.png)

### End-to-End Wall-Clock Latency (5-Way `/usr/bin/time -l` Median, Lower is Better)

| Workload | Raw ARM64 (`16.2 KiB`) | Symmetric C `-O3 -mcpu=native` | Python + NumPy | Python + Pandas/SciPy | Pure Python |
|---|---:|---:|---:|---:|---:|
| **1A. IMF PortWatch OLS (`80,332 × 6`)** | **3.87 ms** *(1.0×)* | 4.00 ms *(1.03×)* | 40.67 ms *(10.5×)* | 396.81 ms *(102.6×)* | 119.52 ms *(30.9×)* |
| **1B. Streaming OLS (`963,984 × 6`, 54 MB)** | **8.09 ms** *(1.0×)* | 10.65 ms *(1.32×)* | 65.18 ms *(8.1×)* | 426.95 ms *(52.8×)* | 1,296.95 ms *(160.4×)* |
| **2. Chokepoint Balassa RCA + ECI (`28 × 40`)** | **3.62 ms** *(1.0×)* | 3.51 ms *(0.97×)* | 37.83 ms *(10.5×)* | 399.29 ms *(110.5×)* | 16.39 ms *(4.5×)* |
| **3. 10M-Path Monte Carlo 99% VaR / CVaR** | **54.32 ms** *(1.0×)* | 52.85 ms *(0.97×)* | 160.95 ms *(2.96×)* | 523.75 ms *(9.64×)* | 7,565.6 ms\* *(139.3×)* |

*\*Pure Python 10M VaR was measured on `200,000` paths (`151.31 ms` median) and linearly scaled `50×`. All other rows are full unextrapolated runs.*

### Peak Resident Memory (RSS) & Deployable Footprint

![Footprint and Peak RAM](assets/footprint_vs_accuracy.png)

| Metric | Raw ARM64 | Symmetric C `-O3` (`clang`) | Python + NumPy | Python + Pandas/SciPy | Pure Python |
|---|---:|---:|---:|---:|---:|
| **Artifact / Stack Size on Disk** | **16.2 KiB** | 32.9–33.2 KiB | ~36 MiB (NumPy) | **143.82 MiB** (`9,067×`) | ~18 MiB (stdlib) |
| **Peak RSS — OLS 80k (`4.5 MB` input)** | **5.66 MiB** | 5.69 MiB | 38.45 MiB | 140.11 MiB | 45.55 MiB |
| **Peak RSS — OLS 1M (`54 MB` input)** | **52.84 MiB** | 52.88 MiB | 153.09 MiB | 304.19 MiB | 376.59 MiB |
| **Peak RSS — ECI (`28 × 40` matrix)** | **1.41 MiB** | 1.42 MiB | 28.23 MiB | 127.02 MiB | 15.56 MiB |
| **Peak RSS — 10M-Path Monte Carlo VaR** | **1.84 MiB** | 1.92 MiB | 124.31 MiB | 234.52 MiB | 16.20 MiB (200k) |

### Numerical Accuracy Audit (FP64 Ground Truth Verification)

| Workload | Reference Oracle | Raw ARM64 Max Abs Error | Notes |
|---|---|---:|---|
| **1A. OLS 80k** | `numpy.linalg.lstsq` (FP64) | **`4.51e-10`** | Exact across all 9 printed decimal digits (`BETA0..5`, `R²`, `RMSE`, `RSS`, `TSS`) |
| **1B. OLS 1M** | `numpy.linalg.lstsq` (FP64) | **`4.51e-10`** | 2-way NEON Kahan `sum_y`/`RSS`/`TSS` prevents drift across 963,984 rows |
| **2. ECI (`28 × 40`)** | NumPy power iteration (FP64) | **`4.80e-10`** | Exact `ACTIVE_RCA = 495`; all 28 `ECI_0..27` match to 9 printed decimals |
| **3. 10M-Path VaR** | Exact Black-Scholes GBM formula | **`-0.024%` (`CVaR`)** | `MEAN_ST=108.3259` (truth `108.3287`), `VAR_99=41.30` (`41.31`), `CVAR_99=45.9057` (`45.9168`); **`0.000e+00`** diff vs `c_var` |

*(The `~4.5e-10` bound on OLS and ECI reflects our 9-decimal ASCII printer's `0.5e-9` rounding floor—internally the hardware IEEE-754 FP64 registers agree to `~1e-14`.)*

### Interleaved A/B Symmetric Silicon-vs-C Audit

To remove `/usr/bin/time` wrapper overhead and thermal drift, `benchmarks/run_benchmarks.py` also executes alternating A/B interleaved trials (`Silicon`/`C` then `C`/`Silicon`, `n = 19–25`) against strictly symmetric `clang -O3 -mcpu=native` baselines (zero `-ffast-math`, zero `eor.16b` stalls, identical algorithms).

**Microarchitectural engineering in raw ARM64 kernels (`silicon/`):**
- **Zero Apple Silicon `eor.16b` non-zero-idiom stalls (`0` across all 3 binaries, enforced by `tests/test_binary_hygiene.py`):** Uses `movi.2d vd, #0` (`0x6F00E400 | vd`) for zero-latency register renaming.
- **`silicon_ols` (`668` instrs, `16,632 B`):** Exploits `X'X` symmetry (`18` → `12` `fmla.2d`/row), 2×-unrolled Pass 1 & Pass 2 with 128-bit NEON 2D Kahan compensation (halving the 12-cycle scalar Kahan chain to `6` cycles/row), bottom-tested 1-branch Gaussian loops with branchless `fcsel`/`csel` pivoting, `SYS_fstat64` bounds validation, and singular-matrix fail-fast (exit `7`).
- **`silicon_eci` (`660` instrs, `16,632 B`):** Hoists invariant `row_sum[r] <= 0` out of the inner column loop, eliminates the data-dependent Balassa RCA and reciprocal branches via `fccmp` + `fcsel` + `cset`, and validates matrix dimensions and file size via `SYS_fstat64` before `mmap`.
- **`silicon_var` (`464` instrs, `16,632 B`):** Branchless `fcsel` + `csel` for `m > sqrt(2)` inside `ln(s)`, fused single-branch `fccmp` Marsaglia rejection, register-pinned `VOL` and Horner coefficients (`x9`, `x12..x15`, `d9..d29`, zero constant memory loads inside `mc_loop`), strict CLI validation, and AAPCS64 callee-saved `d8..d11` across stdout prints.

**Symmetric C baselines (`baselines/c/`):**
- **`ols.c`:** Direct IEEE-754 FMA for `X'X`/`X'y` and Kahan on `sum_y`/`rss`/`tss`, zero-copy `mmap` with `fstat`/overflow guards, `restrict`.
- **`eci.c`:** Precomputed `kc_inv`, `kp_inv`, and `W[r][c]`, division-free Balassa RCA, single aligned `restrict` workspace, `mmap` with `fstat`/overflow guards.
- **`var_mc.c`:** Exact same strict IEEE-754 polynomial `ln(s)` and degree-10 Horner `exp(x)` plus `[count, loss_sum]` histogram, local `xoshiro256++` state, and `restrict` (`0.000e+00` bit-exact parity across all 10M paths).

**Live Interleaved Apple M5 Benchmark (`benchmarks/results_apple_m5.json` -> `interleaved_symmetric_ab`):**

| Workload | Trials | Raw ARM64 (`16.2 KiB`) | Symmetric C `-O3` | Parity Ratio (`C / Sil`) | Max Abs Diff (`Sil` vs `C`) |
|---|---:|---:|---:|---:|---:|
| **1A. OLS 80k (`80,332 × 6`)** | 25 | **2.381 ms** | 2.711 ms | **1.139×** | `4.51e-10` |
| **1B. OLS 1M (`963,984 × 6`, 54 MB)** | 21 | **6.564 ms** | 9.335 ms | **1.422×** | `4.51e-10` |
| **2A. ECI (`28 × 40`, canonical)** | 25 | **2.086 ms** | 2.100 ms | **1.007×** | `4.80e-10` |
| **2B. ECI (`224 × 320`, compute stress)** | 21 | **7.336 ms** | 8.230 ms | **1.122×** | `4.90e-10` |
| **3. Monte Carlo VaR (`10,000,000` paths)** | 19 | **52.885 ms** | 51.627 ms | **0.976×** | **`0.000e+00`** |

**Honest Symmetric Verdict:** Across the 4 canonical workloads, median parity against same-algorithm `clang -O3 -mcpu=native` is **`1.073×`** (all 3 raw binaries `16,632 B`, `0` `eor.16b`, `bash scripts/verify.sh` 100% PASS):
- **`ols_1m` (`1.422×`)** is a **genuine structural codegen win**: under strict IEEE-754 without `-ffast-math`, `clang` spills scalar `X'X` accumulators to stack and runs 1-wide scalar Kahan (`12` cycles/row), whereas `silicon_ols` pins all 12 upper-triangle `X'X` + 3 `X'y` pairs in NEON registers with zero spills and 2-way NEON Kahan (`6` cycles/row).
- **`var_10m` (`0.976×`)** shows that an earlier `~2.7×` gap against dynamic `-lm` (`log`/`exp` PLT calls) was algorithmic; when `clang -O3` compiles the exact same strict IEEE-754 Horner polynomials, raw ARM64 lands within **`2.4%`** of `clang` at **`0.000e+00`** bit-exact parity.
- **`eci`** is process-spawn-dominated at `28×40` (`1.007×`) and **`1.122×`** faster at `224×320` compute scale.

---

## 4. Deep Dive Into the Three Raw ARM64 Kernels

### Kernel 1: `silicon_ols` — Zero-Spill NEON OLS (668 Instructions)

- **Emitter:** `silicon/kernel_ols.py` -> `build/silicon_ols` (`16,632 B`, `2,672 B` code + `132 B` rodata, `668` raw AArch64 words).
- **Econometric Model:** Estimates daily maritime chokepoint tonnage (`capacity_tons / 1e6`) from 5 vessel classes plus intercept across `80,332` real IMF PortWatch daily records (and `963,984` tiled records for throughput stress):

$$\text{Tonnage}_{i} = \beta_0 + \beta_1 \text{Container}_i + \beta_2 \text{DryBulk}_i + \beta_3 \text{GenCargo}_i + \beta_4 \text{RoRo}_i + \beta_5 \text{Tanker}_i + \varepsilon_i$$

- **Why It Beats `clang -O3 -mcpu=native` by `1.42×` Symmetrically at ~1M Rows:**
  Instead of materializing design matrices or spilling Gram-matrix accumulators to stack/cache, `silicon_ols` validates file bounds via `SYS_fstat64`, maps the file directly via XNU `SYS_mmap`, zeroes all accumulators with `movi.2d #0`, and pins the symmetric upper-triangle `6 × 6` Gram matrix (`12` NEON `2D` registers), `X'y` (`3` NEON `2D` registers), and 2×-unrolled 128-bit NEON Kahan `sum_y` (`v31`/`v9`) inside ARM64's vector registers for the entire 963,984-row scan:
  - `v0 = [x0, x1]`, `v1 = [x2, x3]`, `v2 = [x4, x5]` (128-bit `ldr q` loads per row), `d3`/`d16 = y_even`/`y_odd`
  - `12` NEON `2D` registers (`v10..v15, v17..v18, v20..v21, v24, v27`): upper-triangle `6 × 6` Gram matrix `X'X` updated via `dup.2d` + `fmla.2d` (mirrored once post-loop)
  - `v28..v30` (3 NEON `2D` registers): `X'y`
  - `v31`/`v9` (2-way NEON Kahan `sum_y`) and 2×-unrolled NEON Kahan `RSS`/`TSS` in Pass 2 (halving the 12-cycle scalar Kahan chain to 6 cycles/row)
  - Linear solve `(X'X)β = X'y` runs in-place via pure raw ARM64 FP64 Gaussian elimination with branchless partial-pivot select (`fabs`, `fcsel`/`csel`, singular-matrix fail-fast exiting `7`, bottom-tested loops, `fdiv`, `fmsub`).

**Actual emitted ARM64/NEON disassembly (`otool -tv build/silicon_ols`):**

```asm
; Direct XNU kernel entry & SYS_open(argv[1], O_RDONLY, 0) — zero libc
0000000100001000  cmp     x0, #0x2
0000000100001004  b.ge    0x100001014
0000000100001008  mov     x0, #0x1
000000010000100c  mov     x16, #0x1          ; SYS_exit
0000000100001010  svc     #0x80
0000000100001014  ldr     x19, [x1, #0x8]    ; x19 = argv[1]
0000000100001018  mov     x0, x19
000000010000101c  mov     x1, #0x0           ; O_RDONLY
0000000100001020  mov     x2, #0x0
0000000100001024  mov     x16, #0x5          ; SYS_open
0000000100001028  svc     #0x80

; Zero-latency Apple Silicon zeroing idiom + inner streaming loop (zero memory stores per row!)
0000000100001208  movi.2d v31, #0000000000000000
0000000100001218  ldr     q0, [x9]           ; q0 = [x0, x1]
000000010000121c  ldr     q1, [x9, #0x10]    ; q1 = [x2, x3]
0000000100001220  ldr     q2, [x9, #0x20]    ; q2 = [x4, x5]
0000000100001224  ldr     d3, [x9, #0x30]    ; d3 = y
0000000100001228  add     x9, x9, #0x38      ; advance row ptr (+56 B)
000000010000122c  dup.2d  v4, v0[0]          ; broadcast x0
0000000100001230  fmla.2d v10, v4, v0        ; X'X[0, 0:2] += x0 * [x0, x1]
0000000100001234  fmla.2d v11, v4, v1        ; X'X[0, 2:4] += x0 * [x2, x3]
0000000100001238  fmla.2d v12, v4, v2        ; X'X[0, 4:6] += x0 * [x4, x5]
000000010000123c  dup.2d  v5, v0[1]          ; broadcast x1
0000000100001240  fmla.2d v13, v5, v0        ; X'X[1, 0:2] += x1 * [x0, x1]
```

**Verbatim Apple M5 output (`./build/silicon_ols data/portwatch_80k.bin`):**

```text
N=80332
BETA0=0.208305599
BETA1=0.003207318
BETA2=0.055282419
BETA3=-0.045210046
BETA4=0.038193860
BETA5=0.052169846
R2=0.865978390
RMSE=0.770689528
RSS=47714.183385974
TSS=356018.580419603
```

*(Economic check: Dry bulk vessels carry `~55.3 kt` marginal capacity per transit (`BETA2`), tankers `~52.2 kt` (`BETA5`), and Ro-Ro `~38.2 kt` (`BETA4`), explaining `86.6%` of daily tonnage variance across all global chokepoints.)*

---

### Kernel 2: `silicon_eci` — Balassa RCA & Hidalgo-Hausmann Power-Iteration ECI (660 Instructions)

- **Emitter:** `silicon/kernel_eci.py` -> `build/silicon_eci` (`16,632 B`, `2,640 B` code + `84 B` rodata, `660` raw AArch64 words).
- **Algorithm:** Given an arbitrary `R × C` non-negative trade matrix `M` (`C2SECI01` format), validates `R`, `C`, and file size via `SYS_fstat64`, dynamically allocates scratch buffers via XNU `SYS_mmap(MAP_ANON)`, and executes:
  1. Row sums $s_r = \sum_c M_{rc}$, column sums $u_c = \sum_r M_{rc}$, and grand total $T = \sum_{r,c} M_{rc}$.
  2. Division-free Balassa Revealed Comparative Advantage indicator: $M^{\text{bin}}_{rc} = \mathbb{1}[M_{rc} \cdot T \ge s_r \cdot u_c]$.
  3. Diversification $k_{r,0} = \sum_c M^{\text{bin}}_{rc}$ and ubiquity $k_{c,0} = \sum_r M^{\text{bin}}_{rc}$, pre-scaled $W_{rc} = M^{\text{bin}}_{rc} / k_{c,0}$.
  4. NEON 128-bit FP64 SIMD transition matrix construction: $\tilde{M}_{rr'} = k_{r,0}^{-1} \sum_c W_{rc} M^{\text{bin}}_{r'c}$ (`ldr q` + `fmla.2d` + `faddp` with scalar tail for odd `C`).
  5. **80 deflated power iterations** (subtracting the trivial constant eigenvector mean and renormalizing L2 norm every step) followed by z-score standardization to recover the second-largest eigenvector (**Economic Complexity Index**).

**Verbatim Apple M5 output (`./build/silicon_eci data/maritime_chokepoint_matrix.bin`, first 10 lines):**

```text
R=28
C=40
ACTIVE_RCA=495
ECI_0=0.828246536
ECI_1=-0.999581877
ECI_2=0.454601330
ECI_3=-1.816656146
ECI_4=0.329180571
ECI_5=-0.332679517
ECI_6=0.766022837
```

Top-ranked global chokepoints by maritime specialization complexity: **Bab el-Mandeb Strait (`+0.828`)**, **Suez Canal (`+0.809`)**, **Tsugaru Strait (`+0.802`)**, **Windward Passage (`+0.800`)**, **Korea Strait (`+0.787`)**.

---

### Kernel 3: `silicon_var` — Zero-`libm` 10M-Path Monte Carlo 99% VaR & CVaR (464 Instructions)

- **Emitter:** `silicon/kernel_var.py` -> `build/silicon_var` (`16,632 B`, `1,856 B` code + `268 B` rodata, `464` raw AArch64 words).
- **Financial Model:** 1-year Geometric Brownian Motion portfolio ($S_0 = 100$, $\mu = 0.08$, $\sigma = 0.25$, $T = 1.0$, loss $L = S_0 - S_T$):

$$S_T = S_0 \exp\!\left(\left(\mu - \tfrac{1}{2}\sigma^2\right)T + \sigma\sqrt{T}\,Z\right), \quad Z \sim \mathcal{N}(0, 1)$$

- **How It Runs 10,000,000 Paths in `52.89 ms` on Apple M5 (`0.976×` Parity vs Same-Algorithm C, `~2.7×` vs `-lm`) With Zero `libm`:**
  1. **Register-Resident `xoshiro256++` PRNG:** All 256 state bits live permanently in `x19..x22`; uses native ARM64 `ror` (`EXTR`), `eor`, and `add` with zero memory traffic.
  2. **Marsaglia Polar Normal Generator:** Produces two independent standard normals $(Z_0, Z_1)$ per accepted pair using a fused single-branch `fccmp` rejection check and hardware `fsqrt`—zero `sin()`/`cos()` required.
  3. **Branchless Pure Raw ARM64 IEEE-754 `ln(s)`:** Extracts exponent bits via `fmov x, d` + `lsr #52` - `1023`, folds mantissa into $[\sqrt{1/2}, \sqrt{2}]$ branchlessly via `fcsel` + `csel`, sets $t = (m - 1)/(m + 1)$ ($|t| \le 0.1716$), and evaluates $2t(1 + t^2/3 + t^4/5 + \dots + t^{12}/13)$ in 6 register-resident FMAs (`< 5e-13` error, zero constant loads).
  4. **Zero-Load Pure Raw ARM64 IEEE-754 `exp(x)`:** Range-reduces $k = \text{round}(x / \ln 2)$ via `fcvtns`, evaluates interleaved degree-10 Horner polynomials on $|r| \le 0.3466$ with `VOL` (`x9`) and all coefficients pinned in registers, and scales by $2^k$ via exact IEEE-754 exponent construction `add x, x27, k, lsl #52` + `fmov d, x` + `fmul`.
  5. **Zero-Sort Streaming Tail Risk (`1.84 MiB` RAM):** Instead of allocating an 80 MB array and running an $O(N \log N)$ sort, each path increments a `32,768`-bin `$0.01`-wide histogram (`count[b]` + `loss_sum[b]`, 512 KiB via XNU `MAP_ANON`) covering losses `[-$200, +$127.67]`. A single downward scan from bin `32767` recovers exact **99% VaR** and **99% CVaR (Expected Shortfall)** in `< 0.1 ms`.

**Verbatim Apple M5 output (`./build/silicon_var 10000000`):**

```text
N_PATHS=10000000
MEAN_ST=108.325894793
STD_ST=27.501740233
VAR_99=41.300000000
CVAR_99=45.905690038
```

---

## 5. Primary Data Provenance

No synthetic or mock regression datasets are used:
- **`data/portwatch_80k.bin`** (`4,498,616 B`, `80,332` rows × `6` predictors + `y`): Packed little-endian FP64 (`C2SOLS01` header) extracted from **IMF PortWatch** global daily maritime chokepoint transit logs (`2019–2026`, sourced from `deluair/tradeweave` canonical staging).
- **`data/maritime_chokepoint_matrix.bin`** (`8,984 B`, `28 × 40` matrix): Packed little-endian FP64 (`C2SECI01` header) pivoting IMF PortWatch tonnage across 28 global chokepoints and 40 vessel-class×year columns (`495` active Balassa `RCA >= 1` entries).
- **`data/manifest.json`**: Cryptographic SHA-256 checksums, schema metadata (`extracted_at`, `date_range`, `columns`, `byte_size`), and exact NumPy/SciPy reference ground-truth values verified on every `scripts/verify.sh` run.

Related sibling repositories: `deluair/tradeweave` (IMF PortWatch canonical data staging), `deluair/hidalgo` (production Rust+PyO3 ECI/PCI complexity crate), and `deluair/finobservatory` (financial risk/VaR domain).

---

## 6. Honest Engineering Verdict: Where Raw Silicon Wins—and Where It Doesn't

| Dimension | Raw AI-Synthesized ARM64 | Symmetric C / Rust (`-O3`) | Python (`NumPy` / `Pandas` / `SciPy`) |
|---|---|---|---|
| **Cold-start CLI / edge latency** | **Best (`2–4 ms`)** | Tied (`2–4 ms`) | Slow (`38–400 ms` import overhead) |
| **Fused custom math + zero-alloc streaming** | **1.14×–1.42× OLS / 1.12× stress ECI / 0.98× VaR parity vs symmetric `-O3`** (`~2.7×` vs `-lm`) | Strong (unless `libm`/spill limited) | High memory (`68×–127×` more RAM) |
| **Deployable artifact size** | **Best (`16.2 KiB`)** | Tiny (`32.9–33.2 KiB`) | Heavy (`144+ MiB` wheels) |
| **Dense large-matrix GEMM (`N > 512`)** | Standard NEON only | Needs BLAS/Accelerate | **Strong** (dispatches to Apple AMX / GPU) |
| **Cross-OS / CPU portability** | Single-target (`arm64` macOS, private XNU syscalls) | **High** (recompile anywhere) | **Highest** (portable scripts) |
| **Memory safety & team maintainability** | Requires automated disassembly + oracle tests | High (Rust) / Moderate (C) | **Best** for rapid exploration |

**Takeaway:** High-level libraries are not obsolete for exploratory research, plotting, or large multi-team services. However, your core hunch holds empirically: **for hot quantitative kernels, streaming ETL, edge CLIs, and Monte Carlo engines, layers of general-purpose libraries impose a `3×–160×` latency tax, a `68×–127×` RAM tax, and a `9,067×` footprint tax.** Against same-algorithm `clang -O3 -mcpu=native`, hand-emitted ARM64 matches compiled C on transcendental Monte Carlo (`0.976×`, `0.000e+00` diff) and outperforms it by **`1.12×–1.42×`** when strict IEEE-754 register allocation eliminates stack spills.

---

## 7. Quick Start, Disassembly Inspection & Local CI

Requirements: Apple Silicon Mac (`arm64`, macOS 14+). Core binary emission requires **Python 3.11+ stdlib only** (zero pip packages, zero Xcode/clang required to emit and run the raw ARM64 binaries).

```bash
# 1. Emit all 3 standalone 16.2 KiB signed ARM64 binaries (~2 ms, stdlib only)
PYTHONPATH=. python3 silicon/build_all.py

# 2. Execute the raw silicon binaries directly
./build/silicon_ols data/portwatch_80k.bin
./build/silicon_eci data/maritime_chokepoint_matrix.bin
./build/silicon_var 10000000

# 3. Audit emitted machine instructions, linked libraries, and inline SHA-256 signature
otool -tv build/silicon_ols | head -n 45
otool -L build/silicon_ols
codesign -dvv build/silicon_ols

# 4. Run full local CI parity suite (0 hosted GitHub Actions workflows):
#    emits raw binaries, compiles C -O3 baselines, runs ruff, verifies every emitted
#    ARM64/NEON opcode against Apple `otool -tv`, verifies FP64 numerical parity,
#    checks binary hygiene, and validates data/manifest.json SHA-256 receipts.
bash scripts/verify.sh

# 5. Re-run the full 5-way hardware benchmark + interleaved A/B audit & regenerate charts
uv run --with numpy,pandas,scipy python3 benchmarks/run_benchmarks.py
uv run --with numpy,matplotlib python3 benchmarks/plot_results.py
```

---

## 8. Repository Layout

```text
command-to-silicon/
├── README.md                          # Full technical report, disassembly & live benchmarks
├── LICENSE                            # MIT
├── pyproject.toml                     # Zero runtime deps; optional [bench] stack for comparisons
├── assets/
│   ├── header.jpg                     # Bespoke editorial silicon-and-economics plate
│   ├── benchmark_speedup.png          # 4-panel 5-way Apple M5 latency chart
│   └── footprint_vs_accuracy.png      # Disk footprint (16.2 KiB vs 143.8 MiB) & Peak RSS chart
├── data/
│   ├── portwatch_80k.bin              # 80,332 real IMF PortWatch daily chokepoint records (4.5 MB)
│   ├── maritime_chokepoint_matrix.bin # 28 × 40 real chokepoint × vessel-year matrix (8.98 KB)
│   └── manifest.json                  # SHA-256 receipts, schema metadata & NumPy/SciPy ground truth
├── silicon/                           # Pure stdlib-only ARM64 emitter (0 compiler/assembler/ld)
│   ├── arm64.py                       # Two-pass 32-bit AArch64 + NEON 128-bit FP64 opcode encoder
│   ├── macho.py                       # Raw Mach-O 64-bit + inline SHA-256 LC_CODE_SIGNATURE emitter
│   ├── runtime_helpers.py             # Direct XNU svc #0x80 syscalls & overflow-safe FP64 formatter
│   ├── kernel_ols.py                  # Workload 1 emitter -> build/silicon_ols (668 instrs)
│   ├── kernel_eci.py                  # Workload 2 emitter -> build/silicon_eci (660 instrs)
│   ├── kernel_var.py                  # Workload 3 emitter -> build/silicon_var (464 instrs)
│   └── build_all.py                   # Emits all 3 standalone executables in ~2 ms
├── baselines/
│   ├── c/{ols,eci,var_mc}.c           # Symmetric strict IEEE-754 clang -O3 -mcpu=native baselines
│   └── python/bench_{numpy,pandas_scipy,pure_python}.py
├── benchmarks/
│   ├── run_benchmarks.py              # Reproducible 5-way + interleaved A/B hardware harness
│   ├── plot_results.py                # Editorial chart generator
│   └── results_apple_m5.json          # Raw measured Apple M5 results (5-way + interleaved A/B)
├── tests/
│   ├── test_arm64_encoder.py          # Bit-exact verification of emitted opcodes & _print_f64
│   ├── test_numerical_parity.py       # Exact FP64 parity, odd dims, singular & fstat safety tests
│   └── test_binary_hygiene.py         # <=32 KiB size, codesign -v, otool -L, atomic replace, 0 CI
└── scripts/
    └── verify.sh                      # Executable local CI parity script
```
