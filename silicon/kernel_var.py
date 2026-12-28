"""Workload 3: Raw ARM64 Monte Carlo 1-Year GBM Value-at-Risk & Expected Shortfall (CVaR).

Emits a standalone macOS Apple Silicon Mach-O executable (`build/silicon_var`) directly from
raw 32-bit AArch64 machine-code words with ZERO compiler, ZERO assembler, ZERO linker,
ZERO libc, and ZERO libm:
  - Pure ARM64 ASCII decimal CLI parser (`argc`/`argv` from LC_MAIN; default N_PATHS=10,000,000)
  - Pure register-resident xoshiro256++ PRNG (`x19..x22`)
  - Marsaglia Polar normal generator (2 normals per accepted pair, zero sin/cos)
  - Pure IEEE-754 bit-manipulation + Horner `ln(s)` (< 1e-12) and interleaved `exp(x)` (< 1e-12)
  - Exact streaming 99% VaR & CVaR via 32,768-bin ($0.01 width) XNU `mmap` histogram
  - Direct XNU `svc #0x80` stdout formatting and exit
"""

from __future__ import annotations

import math
import pathlib
import struct

from silicon.arm64 import XZR, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    emit_exit,
    emit_mmap_anon,
    emit_print_f64_subroutine,
    emit_print_newline,
    emit_print_u64_subroutine,
    emit_write_literal,
)

# Financial model parameters (1-year Geometric Brownian Motion)
S0 = 100.0
MU = 0.08
SIGMA = 0.25
T = 1.0
DRIFT = (MU - 0.5 * SIGMA * SIGMA) * T  # 0.04875
VOL = SIGMA * math.sqrt(T)  # 0.25

# Default simulation paths & streaming histogram geometry
DEFAULT_N_PATHS = 10_000_000
MAX_N_PATHS = 1_000_000_000_000_000  # 1e15 upper cap to guard CLI integer overflow
HIST_BINS = 32_768  # 32,768 bins * 16 bytes = 512 KiB
HIST_BYTES = HIST_BINS * 16  # [uint64 count, float64 loss_sum] per bin
HIST_OFFSET = 200.0  # Loss range [-$200.00, +$127.67] at $0.01 width
HIST_SCALE = 100.0

# Deterministic non-zero SplitMix64 seed for xoshiro256++
SEED_S0 = 0x9E3779B97F4A7C15
SEED_S1 = 0xBF58476D1CE4E5B9
SEED_S2 = 0x94D049BB133111EB
SEED_S3 = 0x369DEA0F31A53F85


def _emit_xoshiro256pp(asm: Arm64Asm, dst: int, tmp: int) -> None:
    """Inline 10-instruction xoshiro256++ step using state registers x19..x22."""
    asm.add(dst, 19, 22)  # dst = s0 + s3
    asm.ror_imm(dst, dst, 41)  # dst = rotl(s0 + s3, 23)  [64 - 23 = 41]
    asm.add(dst, dst, 19)  # dst = result = rotl(s0 + s3, 23) + s0
    asm.lsl_imm(tmp, 20, 17)  # tmp = t = s1 << 17
    asm.eor_reg(21, 21, 19)  # s2 ^= s0
    asm.eor_reg(22, 22, 20)  # s3 ^= s1
    asm.eor_reg(20, 20, 21)  # s1 ^= s2
    asm.eor_reg(19, 19, 22)  # s0 ^= s3
    asm.eor_reg(21, 21, tmp)  # s2 ^= t
    asm.ror_imm(22, 22, 19)  # s3 = rotl(s3, 45)        [64 - 45 = 19]


def _emit_hist_update(asm: Arm64Asm, st_fp_reg: int) -> None:
    """Update sum_S (d30), sum_S2 (d31), and histogram bin for terminal price in st_fp_reg.

    Clobbers x2-x4, d2-d3. Preserves d0, d1, d9..d31 and x10..x15, x19..x28.
    """
    asm.fadd_d(30, 30, st_fp_reg)  # sum_S += S_T
    asm.fmadd_d(31, st_fp_reg, st_fp_reg, 31)  # sum_S2 += S_T * S_T

    asm.fsub_d(2, 18, st_fp_reg)  # d2 = L = S0 - S_T  (d18 = 100.0)
    asm.fadd_d(3, 2, 19)  # d3 = L + 200.0     (d19 = 200.0)
    asm.fmul_d(3, 3, 18)  # d3 = (L + 200.0) * 100.0
    asm.fcvtms_x_d(2, 3)  # x2 = floor((L + 200.0) * 100.0)

    # Branchless clamp x2 to [0, 32767] (x28 = 32767)
    asm.cmp_imm(2, 0)
    asm.csel(2, XZR, 2, "lt")
    asm.cmp(2, 28)
    asm.csel(2, 28, 2, "gt")

    # Bin address = hist_base (x25) + (b << 4)
    asm.add(3, 25, 2, shift_lsl=4)
    asm.ldr(4, 3, 0)
    asm.add_imm(4, 4, 1)
    asm.str(4, 3, 0)
    asm.ldr_d(3, 3, 8)
    asm.fadd_d(3, 3, 2)
    asm.str_d(3, 3, 8)


def build_var_binary(out_path: pathlib.Path) -> dict:
    """Assemble and emit the signed standalone ARM64 Mach-O GBM VaR/CVaR executable."""
    asm = Arm64Asm()

    # ---------------- FP64 Rodata Constants ----------------
    ln2 = math.log(2.0)
    asm.add_f64_const("c_two_m52", math.ldexp(1.0, -52))
    asm.add_f64_const("c_neg_one", -1.0)
    asm.add_f64_const("c_one", 1.0)
    asm.add_f64_const("c_half", 0.5)
    asm.add_f64_const("c_min_s", 1e-300)
    asm.add_f64_const("c_sqrt2", math.sqrt(2.0))
    asm.add_f64_const("c_ln2", ln2)
    asm.add_f64_const("c_inv_ln2", 1.0 / ln2)
    asm.add_f64_const("c_drift", DRIFT)
    asm.add_f64_const("c_100", S0)
    asm.add_f64_const("c_200", HIST_OFFSET)

    # ln(m) = 2*t*(1 + t^2/3 + t^4/5 + ... + t^12/13) coefficients (error < 5e-13)
    asm.add_f64_const("c_ln3", 1.0 / 3.0)
    asm.add_f64_const("c_ln5", 1.0 / 5.0)
    asm.add_f64_const("c_ln7", 1.0 / 7.0)
    asm.add_f64_const("c_ln9", 1.0 / 9.0)
    asm.add_f64_const("c_ln11", 1.0 / 11.0)
    asm.add_f64_const("c_ln13", 1.0 / 13.0)

    # exp(r) degree-10 Horner coefficients (rel error < 3e-13 on |r| <= ln(2)/2)
    asm.add_f64_const("c_exp3", 1.0 / 6.0)
    asm.add_f64_const("c_exp4", 1.0 / 24.0)
    asm.add_f64_const("c_exp5", 1.0 / 120.0)
    asm.add_f64_const("c_exp6", 1.0 / 720.0)

    # ---------------- 1. Parse CLI argc (x0) / argv (x1) ----------------
    asm.mov_imm64(23, DEFAULT_N_PATHS)
    asm.cmp_imm(0, 2)
    asm.b_cond("lt", "cli_done")

    asm.ldr(2, 1, 8)  # x2 = argv[1]
    asm.cbz(2, "cli_err")
    asm.ldrb(4, 2, 0)
    asm.cbz(4, "cli_err")  # reject empty string
    asm.movz(5, 0)  # accumulator = 0
    asm.movz(3, 10)  # radix = 10
    asm.mov_imm64(6, MAX_N_PATHS // 10)  # overflow guard

    asm.label("cli_loop")
    asm.ldrb(4, 2, 0)
    asm.cbz(4, "cli_end")
    asm.cmp_imm(4, 48)  # < '0'
    asm.b_cond("lt", "cli_err")
    asm.cmp_imm(4, 57)  # > '9'
    asm.b_cond("gt", "cli_err")
    asm.cmp(5, 6)
    asm.b_cond("hi", "cli_err")
    asm.sub_imm(4, 4, 48)
    asm.madd(5, 5, 3, 4)  # acc = acc * 10 + digit
    asm.add_imm(2, 2, 1)
    asm.b("cli_loop")

    asm.label("cli_end")
    asm.cbz(5, "cli_err")  # reject zero paths (matching baselines/c/var_mc.c)
    asm.mov(23, 5)
    asm.b("cli_done")

    asm.label("cli_err")
    emit_exit(asm, 1)

    asm.label("cli_done")

    # ---------------- 2. Allocate 512 KiB Streaming Histogram via XNU mmap ----------------
    asm.mov_imm64(1, HIST_BYTES)
    emit_mmap_anon(asm, 1, 25)  # x25 = hist_base (zero-initialized by XNU)
    asm.b_cond("cc", "mmap_ok")
    emit_exit(asm, 3)
    asm.label("mmap_ok")

    # ---------------- 3. Initialize PRNG State, Constants & Accumulators ----------------
    asm.mov_imm64(19, SEED_S0)
    asm.mov_imm64(20, SEED_S1)
    asm.mov_imm64(21, SEED_S2)
    asm.mov_imm64(22, SEED_S3)

    asm.mov(24, 23)  # x24 = remaining paths
    asm.mov_imm64(26, 0x000FFFFFFFFFFFFF)  # IEEE-754 mantissa mask
    asm.mov_imm64(27, 0x3FF0000000000000)  # IEEE-754 exponent 1.0 bits
    asm.mov_imm64(28, HIST_BINS - 1)  # 32767 max bin index
    asm.mov_imm64(10, 1000)  # exp k_int upper clamp
    asm.neg(11, 10)  # exp k_int lower clamp (-1000)
    # Pin VOL and high-order exp Horner FP64 bit-patterns in integer regs x9, x12..x15 (zero hot-loop loads!)
    asm.mov_imm64(9, struct.unpack("<Q", struct.pack("<d", VOL))[0])
    asm.mov_imm64(12, struct.unpack("<Q", struct.pack("<d", 1.0 / 3628800.0))[0])
    asm.mov_imm64(13, struct.unpack("<Q", struct.pack("<d", 1.0 / 362880.0))[0])
    asm.mov_imm64(14, struct.unpack("<Q", struct.pack("<d", 1.0 / 40320.0))[0])
    asm.mov_imm64(15, struct.unpack("<Q", struct.pack("<d", 1.0 / 5040.0))[0])

    # Load ALL hot-loop FP64 constants once into d9..d29 (zero constant memory loads in mc_loop!)
    asm.ldr_d_lit(9, "c_two_m52")
    asm.ldr_d_lit(10, "c_neg_one")
    asm.ldr_d_lit(11, "c_one")
    asm.ldr_d_lit(12, "c_half")
    asm.ldr_d_lit(13, "c_min_s")
    asm.ldr_d_lit(14, "c_sqrt2")
    asm.ldr_d_lit(15, "c_ln2")
    asm.ldr_d_lit(16, "c_inv_ln2")
    asm.ldr_d_lit(17, "c_drift")
    asm.ldr_d_lit(18, "c_100")
    asm.ldr_d_lit(19, "c_200")
    asm.ldr_d_lit(20, "c_ln3")
    asm.ldr_d_lit(21, "c_ln5")
    asm.ldr_d_lit(22, "c_ln7")
    asm.ldr_d_lit(23, "c_ln9")
    asm.ldr_d_lit(24, "c_ln11")
    asm.ldr_d_lit(25, "c_ln13")
    asm.ldr_d_lit(26, "c_exp3")
    asm.ldr_d_lit(27, "c_exp4")
    asm.ldr_d_lit(28, "c_exp5")
    asm.ldr_d_lit(29, "c_exp6")

    # Zero path accumulators sum_S (d30) and sum_S2 (d31)
    asm.fmov_d_x(30, XZR)
    asm.fmov_d_x(31, XZR)

    # ---------------- 4. Hot Monte Carlo Loop (2 paths per accepted Marsaglia pair) ----------------
    asm.label("mc_loop")

    # Draw u1 in [-1.0, 1.0) -> d0
    _emit_xoshiro256pp(asm, 0, 1)
    asm.lsr_imm(0, 0, 11)
    asm.ucvtf_d_x(0, 0)
    asm.fmadd_d(0, 0, 9, 10)  # u1 = val * 2^-52 - 1.0

    # Draw u2 in [-1.0, 1.0) -> d1
    _emit_xoshiro256pp(asm, 0, 1)
    asm.lsr_imm(0, 0, 11)
    asm.ucvtf_d_x(1, 0)
    asm.fmadd_d(1, 1, 9, 10)  # u2 = val * 2^-52 - 1.0

    # s = u1^2 + u2^2 -> d2; fused 1-branch reject if s <= 1e-300 or s >= 1.0 or NaN
    asm.fmul_d(2, 0, 0)
    asm.fmadd_d(2, 1, 1, 2)
    asm.fcmp_d(2, 13)
    asm.fccmp_d(2, 11, 0x2, "gt")
    asm.b_cond("hs", "mc_loop")

    # --- Pure Raw ARM64 IEEE-754 ln(s) ---
    asm.fmov_x_d(0, 2)  # raw bits of s
    asm.lsr_imm(1, 0, 52)
    asm.sub_imm(1, 1, 1023)  # x1 = signed exponent e
    asm.and_reg(0, 0, 26)
    asm.orr_reg(0, 0, 27)
    asm.fmov_d_x(3, 0)  # d3 = mantissa m in [1.0, 2.0)

    # Branchless fold m > sqrt(2) -> m *= 0.5, e += 1 (eliminates 58.6%/41.4% mispredict!)
    asm.fmul_d(4, 3, 12)
    asm.add_imm(2, 1, 1)
    asm.fcmp_d(3, 14)
    asm.fcsel_d(3, 4, 3, "gt")
    asm.csel(1, 2, 1, "gt")

    asm.scvtf_d_x(4, 1)  # d4 = (double)e
    asm.fsub_d(5, 3, 11)  # d5 = m - 1.0
    asm.fadd_d(6, 3, 11)  # d6 = m + 1.0
    asm.fdiv_d(5, 5, 6)  # d5 = t = (m - 1) / (m + 1), |t| <= 0.1716
    asm.fmul_d(6, 5, 5)  # d6 = t^2

    # Register-resident Horner evaluation of 1 + t^2/3 + ... + t^12/13 -> d7 (0 memory loads!)
    asm.fmadd_d(7, 25, 6, 24)  # c_ln13 * t^2 + c_ln11
    asm.fmadd_d(7, 7, 6, 23)  # + 1/9
    asm.fmadd_d(7, 7, 6, 22)  # + 1/7
    asm.fmadd_d(7, 7, 6, 21)  # + 1/5
    asm.fmadd_d(7, 7, 6, 20)  # + 1/3
    asm.fmadd_d(7, 7, 6, 11)  # + 1.0

    asm.fadd_d(5, 5, 5)  # 2 * t
    asm.fmul_d(7, 7, 5)  # ln(m) = 2 * t * p
    asm.fmadd_d(7, 4, 15, 7)  # ln(s) = ln(m) + e * ln(2)

    # factor = sqrt(-2.0 * ln(s) / s) -> d7
    asm.fmov_d_imm8(8, 0x80)  # d8 = -2.0
    asm.fmul_d(7, 7, 8)
    asm.fdiv_d(7, 7, 2)
    asm.fsqrt_d(7, 7)

    # Two independent N(0,1) variates -> GBM log-returns x0 (d0), x1 (d1)
    asm.fmov_d_x(8, 9)  # d8 = VOL = SIGMA * sqrt(T) (pinned in x9, zero memory load)
    asm.fmul_d(0, 0, 7)  # z0 = u1 * factor
    asm.fmul_d(1, 1, 7)  # z1 = u2 * factor
    asm.fmadd_d(0, 0, 8, 17)  # x0 = drift + vol * z0
    asm.fmadd_d(1, 1, 8, 17)  # x1 = drift + vol * z1

    # --- Interleaved Pure Raw ARM64 IEEE-754 exp(x0) & exp(x1) ---
    asm.fmul_d(2, 0, 16)  # x0 / ln(2)
    asm.fmul_d(3, 1, 16)  # x1 / ln(2)
    asm.fcvtns_x_d(0, 2)  # x0 = k0_int = round(x0 / ln(2))
    asm.fcvtns_x_d(1, 3)  # x1 = k1_int = round(x1 / ln(2))

    # Clamp k0_int, k1_int to [-1000, 1000]
    asm.cmp(0, 10)
    asm.csel(0, 10, 0, "gt")
    asm.cmp(0, 11)
    asm.csel(0, 11, 0, "lt")
    asm.cmp(1, 10)
    asm.csel(1, 10, 1, "gt")
    asm.cmp(1, 11)
    asm.csel(1, 11, 1, "lt")

    asm.scvtf_d_x(2, 0)  # d2 = (double)k0
    asm.scvtf_d_x(3, 1)  # d3 = (double)k1
    asm.fmsub_d(4, 2, 15, 0)  # d4 = r0 = x0 - k0 * ln(2)
    asm.fmsub_d(5, 3, 15, 1)  # d5 = r1 = x1 - k1 * ln(2)

    # Interleaved degree-10 Horner polynomials for exp(r0) -> d6, exp(r1) -> d7 (0 memory loads!)
    asm.fmov_d_x(6, 12)  # c_exp10 = 1/10!
    asm.fmov_d_x(8, 13)  # c_exp9  = 1/9!
    asm.fmadd_d(7, 6, 5, 8)  # d7 = c_exp10 * r1 + c_exp9
    asm.fmadd_d(6, 6, 4, 8)  # d6 = c_exp10 * r0 + c_exp9
    asm.fmov_d_x(8, 14)  # c_exp8  = 1/8!
    asm.fmadd_d(6, 6, 4, 8)
    asm.fmadd_d(7, 7, 5, 8)
    asm.fmov_d_x(8, 15)  # c_exp7  = 1/7!
    asm.fmadd_d(6, 6, 4, 8)
    asm.fmadd_d(7, 7, 5, 8)
    asm.fmadd_d(6, 6, 4, 29)  # + 1/6!
    asm.fmadd_d(7, 7, 5, 29)
    asm.fmadd_d(6, 6, 4, 28)  # + 1/5!
    asm.fmadd_d(7, 7, 5, 28)
    asm.fmadd_d(6, 6, 4, 27)  # + 1/4!
    asm.fmadd_d(7, 7, 5, 27)
    asm.fmadd_d(6, 6, 4, 26)  # + 1/3!
    asm.fmadd_d(7, 7, 5, 26)
    asm.fmadd_d(6, 6, 4, 12)  # + 1/2!
    asm.fmadd_d(7, 7, 5, 12)
    asm.fmadd_d(6, 6, 4, 11)  # + 1
    asm.fmadd_d(7, 7, 5, 11)
    asm.fmadd_d(6, 6, 4, 11)  # + 1
    asm.fmadd_d(7, 7, 5, 11)

    # Multiply by exact IEEE-754 2^k (single shifted add using x27 = 1023<<52) and S0 (d18 = 100.0)
    asm.add(0, 27, 0, shift_lsl=52)
    asm.fmov_d_x(2, 0)  # d2 = 2^k0
    asm.add(1, 27, 1, shift_lsl=52)
    asm.fmov_d_x(3, 1)  # d3 = 2^k1
    asm.fmul_d(6, 6, 2)  # exp(x0)
    asm.fmul_d(7, 7, 3)  # exp(x1)
    asm.fmul_d(0, 6, 18)  # d0 = S_T0 = S0 * exp(x0)
    asm.fmul_d(1, 7, 18)  # d1 = S_T1 = S0 * exp(x1)

    # Record path 0, exit early if odd N_PATHS reached 1; otherwise record path 1 and step by 2
    _emit_hist_update(asm, 0)
    asm.cmp_imm(24, 1)
    asm.b_cond("eq", "sim_done")

    _emit_hist_update(asm, 1)
    asm.subs_imm(24, 24, 2)
    asm.b_cond("ne", "mc_loop")

    asm.label("sim_done")

    # ---------------- 5. Compute MEAN_ST (d8) & STD_ST (d9) [AAPCS64 callee-saved] ----------------
    asm.ucvtf_d_x(12, 23)  # d12 = (double)N_PATHS
    asm.fdiv_d(8, 30, 12)  # d8 = mean_S = sum_S / N_PATHS
    asm.fdiv_d(13, 31, 12)  # d13 = sum_S2 / N_PATHS
    asm.fmsub_d(13, 8, 8, 13)  # d13 = var_S = E[S^2] - E[S]^2
    asm.fcmp_d_zero(13)
    asm.b_cond("ge", "var_nonneg")
    asm.fmov_d_x(13, XZR)
    asm.label("var_nonneg")
    asm.fsqrt_d(9, 13)  # d9 = std_S = sqrt(var_S)

    # ---------------- 6. Scan Histogram Downward for Exact 99% VaR (d10) & CVaR (d11) ----------------
    # tail_target = max(1, N_PATHS // 100) -> x3
    asm.movz(4, 100)
    asm.udiv(3, 23, 4)
    asm.cbnz(3, "tail_nonzero")
    asm.movz(3, 1)
    asm.label("tail_nonzero")

    asm.mov(1, 28)  # x1 = b = 32767 (highest loss bin)
    asm.movz(2, 0)  # x2 = cum_count = 0
    asm.fmov_d_x(4, XZR)  # d4 = acc_tail_loss_sum = 0.0

    asm.label("scan_loop")
    asm.add(4, 25, 1, shift_lsl=4)  # x4 = &hist[b]
    asm.ldr(5, 4, 0)  # x5 = count[b]
    asm.cbz(5, "scan_next")

    asm.add(6, 2, 5)  # x6 = cum_count + count[b]
    asm.cmp(6, 3)  # reached tail_target?
    asm.b_cond("hs", "scan_found")

    # Entire bin belongs to the 1% tail
    asm.mov(2, 6)
    asm.ldr_d(5, 4, 8)  # d5 = loss_sum[b]
    asm.fadd_d(4, 4, 5)
    asm.label("scan_next")
    asm.cbz(1, "scan_fallback")
    asm.sub_imm(1, 1, 1)
    asm.b("scan_loop")

    asm.label("scan_found")
    # Partial bin share = loss_sum[b] * (need / count[b]) where need = tail_target - cum_count
    asm.sub(7, 3, 2)  # x7 = need (1..count[b])
    asm.ucvtf_d_x(6, 7)  # d6 = (double)need
    asm.ucvtf_d_x(7, 5)  # d7 = (double)count[b]
    asm.fdiv_d(6, 6, 7)  # d6 = fraction of boundary bin in tail
    asm.ldr_d(5, 4, 8)  # d5 = loss_sum[b]
    asm.fmadd_d(4, 5, 6, 4)  # d4 = total_tail_loss_sum

    asm.label("scan_fallback")
    # VAR_99 = (b / 100.0) - 200.0 -> d10  (d18 = 100.0, d19 = 200.0)
    asm.ucvtf_d_x(6, 1)
    asm.fdiv_d(6, 6, 18)
    asm.fsub_d(10, 6, 19)

    # CVAR_99 = total_tail_loss_sum / tail_target -> d11
    asm.ucvtf_d_x(7, 3)
    asm.fdiv_d(11, 4, 7)

    # ---------------- 7. Print Parseable Results & Exit (d8..d11 callee-saved) ----------------
    emit_write_literal(asm, "lbl_npaths", b"N_PATHS=")
    asm.mov(0, 23)
    asm.bl("_print_u64")
    emit_print_newline(asm, "nl_1")

    emit_write_literal(asm, "lbl_mean", b"MEAN_ST=")
    asm.fmov_d(0, 8)
    asm.bl("_print_f64")
    emit_print_newline(asm, "nl_2")

    emit_write_literal(asm, "lbl_std", b"STD_ST=")
    asm.fmov_d(0, 9)
    asm.bl("_print_f64")
    emit_print_newline(asm, "nl_3")

    emit_write_literal(asm, "lbl_var", b"VAR_99=")
    asm.fmov_d(0, 10)
    asm.bl("_print_f64")
    emit_print_newline(asm, "nl_4")

    emit_write_literal(asm, "lbl_cvar", b"CVAR_99=")
    asm.fmov_d(0, 11)
    asm.bl("_print_f64")
    emit_print_newline(asm, "nl_5")

    emit_exit(asm, 0)

    # ---------------- 8. Standalone Formatting Subroutines ----------------
    emit_print_u64_subroutine(asm, "_print_u64")
    emit_print_f64_subroutine(asm, "_print_f64")

    machine_bytes, code_len = asm.assemble()
    return emit_macho_arm64(
        machine_bytes,
        code_len,
        out_path,
        identifier="silicon_var",
    )


if __name__ == "__main__":
    root = pathlib.Path(__file__).resolve().parent.parent
    meta = build_var_binary(root / "build" / "silicon_var")
    print(
        f"Built {meta['binary']} ({meta['total_bytes']} bytes, "
        f"{meta['instruction_count']} instructions, sha256={meta['sha256'][:12]}...)"
    )
