"""Workload 1: Raw ARM64 NEON 128-bit FP64 SIMD OLS regression executable emitter.

Emits `build/silicon_ols`: a standalone signed macOS ARM64 Mach-O binary built
directly from raw 32-bit AArch64 machine-code words (zero clang, zero as, zero ld,
zero libc calls — direct XNU `svc #0x80` syscalls).

Algorithm (6 regressors + y, 56 bytes/row `C2SOLS01` binary):
  1. Direct XNU `open` + `read` (24-byte header) + `fstat64` size/overflow guard
     + `mmap(PROT_READ)` + `close`.
  2. Pass 1: Fused 2x-unrolled NEON 128-bit FP64 SIMD (`ldr_q`, `dup_2d_elem`, `fmla_2d`)
     accumulating the symmetric upper-triangle 6x6 Gram matrix `X'X` (12 vector regs
     `v10..v15, v17..v18, v20..v21, v24, v27`), `X'y` (`v28..v30`), and 2-way NEON Kahan
     `sum_y` (`v31`/`v9`) completely in hardware vector registers (zero loop spills).
  3. 6x6 Gaussian elimination with partial pivoting (`fabs_d`, branchless `fcsel`/`csel`,
     zero-pivot singular-matrix guard exiting with code 7, `fdiv_d`, `fmsub_d`) and
     back-substitution in raw ARM64 FP64 -> `beta[0..5]`.
  4. Pass 2: Fused 2x-unrolled NEON SIMD residuals with 2-way Kahan `RSS`/`TSS`,
     computing `R2` and `RMSE`.
  5. Raw `SYS_write` formatted output via `_print_u64` and `_print_f64`.
"""

from __future__ import annotations

import json
import pathlib
import struct
import subprocess
import time

from silicon.arm64 import SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    MAP_PRIVATE,
    PROT_READ,
    STAT64_SIZE,
    STAT64_ST_SIZE_OFF,
    SYS_CLOSE,
    SYS_FSTAT64,
    SYS_MMAP,
    SYS_OPEN,
    SYS_READ,
    emit_exit,
    emit_mmap_anon,
    emit_print_f64_subroutine,
    emit_print_u64_subroutine,
    emit_write_literal,
)

# Scratchpad byte offsets (all 16-byte aligned, inside a single 16 KiB RW mmap page)
OFF_XTX = 0  # 6x6 float64 = 288 B (18x 16 B)
OFF_XTY = 288  # 6 float64   = 48 B  (3x 16 B)
OFF_SUMY = 336  # 1 float64   = 8 B
OFF_AUG = 352  # 6x8 float64 = 384 B (padded stride=8 doubles=64 B/row for shift indexing)
OFF_BETA = 768  # 6 float64   = 48 B  (3x 16 B)
OFF_R2 = 832  # 1 float64
OFF_RMSE = 840  # 1 float64
OFF_RSS = 848  # 1 float64
OFF_TSS = 856  # 1 float64

MAGIC_C2SOLS01 = struct.unpack("<Q", b"C2SOLS01")[0]
MAX_OLS_ROWS = 1 << 50  # prevents 24 + n_rows * 56 from overflowing 64-bit integers


def _emit_io_setup(asm: Arm64Asm) -> None:
    """Parse argv[1], validate C2SOLS01 header, mmap file RO, allocate scratchpad.

    Post-conditions (callee-saved registers):
      x19 = argv[1]
      x20 = scratchpad base (16 KiB RW)
      x21 = n_rows
      x22 = k_cols (verified == 6)
      x23 = file mmap base
      x24 = data start (x23 + 24)
      x25 = file map_len (24 + n_rows * 56)
    """
    # Check argc >= 2
    asm.cmp_imm(0, 2)
    asm.b_cond("ge", "_argc_ok")
    emit_exit(asm, 1)
    asm.label("_argc_ok")
    asm.ldr(19, 1, 8)  # x19 = argv[1]

    # SYS_open(x19, O_RDONLY=0, 0) -> x20 = fd
    asm.mov(0, 19)
    asm.movz(1, 0)
    asm.movz(2, 0)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    asm.b_cond("cc", "_open_ok")
    emit_exit(asm, 2)
    asm.label("_open_ok")
    asm.mov(20, 0)

    # SYS_read(fd, sp, 24) into 32-byte aligned stack buffer
    asm.sub_imm(SP, SP, 32)
    asm.mov(0, 20)
    asm.mov(1, SP)
    asm.movz(2, 24)
    asm.movz(16, SYS_READ)
    asm.svc(0x80)
    asm.b_cond("cc", "_read_ok")
    emit_exit(asm, 2)
    asm.label("_read_ok")
    asm.cmp_imm(0, 24)
    asm.b_cond("eq", "_read_len_ok")
    emit_exit(asm, 2)
    asm.label("_read_len_ok")

    # Validate magic == "C2SOLS01", load n_rows (x21) and k_cols (x22)
    asm.ldr(9, SP, 0)
    asm.mov_imm64(10, MAGIC_C2SOLS01)
    asm.cmp(9, 10)
    asm.b_cond("eq", "_magic_ok")
    emit_exit(asm, 4)
    asm.label("_magic_ok")

    asm.ldr(21, SP, 8)
    asm.ldr(22, SP, 16)
    asm.add_imm(SP, SP, 32)

    # Validate k_cols == 6, 0 < n_rows <= MAX_OLS_ROWS
    asm.cmp_imm(22, 6)
    asm.b_cond("eq", "_k_ok")
    emit_exit(asm, 5)
    asm.label("_k_ok")
    asm.cbnz(21, "_n_ok")
    emit_exit(asm, 5)
    asm.label("_n_ok")
    asm.mov_imm64(9, MAX_OLS_ROWS)
    asm.cmp(21, 9)
    asm.b_cond("ls", "_n_bound_ok")
    emit_exit(asm, 5)
    asm.label("_n_bound_ok")

    # map_len = 24 + n_rows * 56; validate file size via SYS_fstat64 before mmap
    asm.movz(9, 56)
    asm.mul(25, 21, 9)
    asm.add_imm(25, 25, 24)

    asm.sub_imm(SP, SP, STAT64_SIZE)
    asm.mov(0, 20)
    asm.mov(1, SP)
    asm.movz(16, SYS_FSTAT64)
    asm.svc(0x80)
    asm.b_cond("cc", "_fstat_ok")
    asm.add_imm(SP, SP, STAT64_SIZE)
    emit_exit(asm, 2)
    asm.label("_fstat_ok")
    asm.ldr(9, SP, STAT64_ST_SIZE_OFF)  # x9 = st_size
    asm.add_imm(SP, SP, STAT64_SIZE)
    asm.cmp_imm(9, 0)
    asm.b_cond("ge", "_st_nonneg")
    emit_exit(asm, 5)
    asm.label("_st_nonneg")
    asm.cmp(9, 25)
    asm.b_cond("hs", "_st_size_ok")
    emit_exit(asm, 5)
    asm.label("_st_size_ok")

    # SYS_mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, 0)
    asm.movz(0, 0)
    asm.mov(1, 25)
    asm.movz(2, PROT_READ)
    asm.movz(3, MAP_PRIVATE)
    asm.mov(4, 20)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    asm.b_cond("cc", "_mmap_ok")
    emit_exit(asm, 3)
    asm.label("_mmap_ok")
    asm.mov(23, 0)
    asm.add_imm(24, 23, 24)

    # SYS_close(fd)
    asm.mov(0, 20)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)

    # Allocate 16 KiB RW scratchpad -> x20
    asm.movz(1, 16384)
    emit_mmap_anon(asm, 1, 20)
    asm.b_cond("cc", "_scratch_ok")
    emit_exit(asm, 6)
    asm.label("_scratch_ok")


def _emit_pass1_gram(asm: Arm64Asm) -> None:
    """Pass 1: Fused NEON 128-bit FP64 SIMD X'X (symmetric upper-tri), X'y, and 2-way Kahan sum_y."""
    # Zero accumulators via movi.2d #0 (Apple Silicon zero-idiom, no false read dependency)
    for reg in (9, 10, 11, 12, 13, 14, 15, 17, 18, 20, 21, 24, 27, 28, 29, 30, 31):
        asm.movi_2d_zero(reg)

    asm.mov(9, 24)  # ptr = data_ptr
    asm.lsr_imm(10, 21, 1)  # pair_count = n_rows >> 1
    asm.cbz(10, "_pass1_tail")

    def _emit_row_gram(y_reg: int) -> None:
        asm.ldr_q(0, 9, 0)  # v0 = [x0, x1]
        asm.ldr_q(1, 9, 16)  # v1 = [x2, x3]
        asm.ldr_q(2, 9, 32)  # v2 = [x4, x5]
        asm.ldr_d(y_reg, 9, 48)  # d{y_reg} = y
        asm.add_imm(9, 9, 56)  # ptr += 56

        # Symmetric upper-triangle pairs of X'X (12 fmla.2d instead of 18)
        asm.dup_2d_elem0(4, 0)  # x0
        asm.fmla_2d(10, 4, 0)  # [00, 01]
        asm.fmla_2d(11, 4, 1)  # [02, 03]
        asm.fmla_2d(12, 4, 2)  # [04, 05]

        asm.dup_2d_elem1(5, 0)  # x1
        asm.fmla_2d(13, 5, 0)  # [10, 11]
        asm.fmla_2d(14, 5, 1)  # [12, 13]
        asm.fmla_2d(15, 5, 2)  # [14, 15]

        asm.dup_2d_elem0(4, 1)  # x2
        asm.fmla_2d(17, 4, 1)  # [22, 23]
        asm.fmla_2d(18, 4, 2)  # [24, 25]

        asm.dup_2d_elem1(5, 1)  # x3
        asm.fmla_2d(20, 5, 1)  # [32, 33]
        asm.fmla_2d(21, 5, 2)  # [34, 35]

        asm.dup_2d_elem0(4, 2)  # x4
        asm.fmla_2d(24, 4, 2)  # [44, 45]

        asm.dup_2d_elem1(5, 2)  # x5
        asm.fmla_2d(27, 5, 2)  # [54, 55]

        # X'y (v28..v30)
        asm.dup_2d_elem0(6, y_reg)
        asm.fmla_2d(28, 6, 0)
        asm.fmla_2d(29, 6, 1)
        asm.fmla_2d(30, 6, 2)

    # 2x unrolled main loop: halves Kahan serial latency via 128-bit NEON 2D Kahan on v31/v9
    asm.label("_pass1_loop")
    _emit_row_gram(3)  # row even -> y in d3
    _emit_row_gram(16)  # row odd  -> y in d16
    asm.ins_d_from_d0(3, 1, 16)  # v3 = [y_even, y_odd]

    asm.fsub_2d(7, 3, 9)  # v7 = v3 - comp
    asm.fadd_2d(8, 31, 7)  # v8 = sum + v7
    asm.fsub_2d(9, 8, 31)  # comp = (v8 - sum) - v7
    asm.fsub_2d(9, 9, 7)
    asm.mov_v16b(31, 8)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_pass1_loop")

    asm.label("_pass1_tail")
    asm.faddp_d(31, 31)  # d31 = sum_y_even + sum_y_odd
    asm.movz(10, 1)
    asm.and_reg(10, 21, 10)
    asm.cbz(10, "_pass1_store")
    _emit_row_gram(3)
    asm.fadd_d(31, 31, 3)

    asm.label("_pass1_store")
    # Store upper-triangle Q-registers of X'X into OFF_XTX
    for q_reg, q_idx in (
        (10, 0),
        (11, 1),
        (12, 2),
        (13, 3),
        (14, 4),
        (15, 5),
        (17, 7),
        (18, 8),
        (20, 10),
        (21, 11),
        (24, 14),
        (27, 17),
    ):
        asm.str_q(q_reg, 20, OFF_XTX + q_idx * 16)

    # Mirror strictly lower-triangle entries X'X[r][c] = X'X[c][r]
    for r, c in (
        (2, 0),
        (2, 1),
        (3, 0),
        (3, 1),
        (4, 0),
        (4, 1),
        (4, 2),
        (4, 3),
        (5, 0),
        (5, 1),
        (5, 2),
        (5, 3),
    ):
        asm.ldr_d(0, 20, OFF_XTX + (c * 6 + r) * 8)
        asm.str_d(0, 20, OFF_XTX + (r * 6 + c) * 8)

    for idx in range(3):
        asm.str_q(28 + idx, 20, OFF_XTY + idx * 16)
    asm.str_d(31, 20, OFF_SUMY)

    # Populate augmented matrix aug[6][8] (stride 64 B/row): [X'X | X'y]
    for row in range(6):
        row_off = OFF_AUG + row * 64
        xtx_off = OFF_XTX + row * 48
        asm.ldr_q(0, 20, xtx_off)
        asm.ldr_q(1, 20, xtx_off + 16)
        asm.ldr_q(2, 20, xtx_off + 32)
        asm.str_q(0, 20, row_off)
        asm.str_q(1, 20, row_off + 16)
        asm.str_q(2, 20, row_off + 32)
        asm.ldr_d(0, 20, OFF_XTY + row * 8)
        asm.str_d(0, 20, row_off + 48)


def _emit_gaussian_solve(asm: Arm64Asm) -> None:
    """Solve 6x6 (X'X) beta = X'y via Gaussian elimination with partial pivoting."""
    asm.add_imm(8, 20, OFF_AUG)  # x8 = &aug[0][0] (row stride = 8 doubles)
    asm.movz(9, 0)  # x9 = pivot column k = 0..5

    asm.label("_gauss_k_loop")
    # 1. Partial pivot search: find row piv in [k..5] maximizing |aug[r][k]|
    asm.mov(10, 9)  # x10 = piv = k
    asm.add(12, 9, 9, shift_lsl=3)
    asm.ldr_d_reg_lsl3(0, 8, 12)
    asm.fabs_d(0, 0)  # d0 = best_abs = |aug[k][k]|

    asm.add_imm(11, 9, 1)  # x11 = r = k + 1
    asm.cmp_imm(11, 6)
    asm.b_cond("ge", "_piv_done")
    asm.label("_piv_loop")
    asm.add(12, 9, 11, shift_lsl=3)
    asm.ldr_d_reg_lsl3(1, 8, 12)
    asm.fabs_d(1, 1)
    asm.fcmp_d(1, 0)
    asm.fcsel_d(0, 1, 0, "gt")
    asm.csel(10, 11, 10, "gt")
    asm.add_imm(11, 11, 1)
    asm.cmp_imm(11, 6)
    asm.b_cond("lt", "_piv_loop")
    asm.label("_piv_done")

    # Singular / NaN normal-matrix guard: require |pivot| > 0.0 (exit 7 otherwise)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_piv_nonzero")
    emit_exit(asm, 7)
    asm.label("_piv_nonzero")

    # 2. Swap row k and row piv if piv != k (bottom-tested 1-branch loop)
    asm.cmp(10, 9)
    asm.b_cond("eq", "_swap_done")
    asm.movz(11, 0)  # x11 = col c = 0..6
    asm.label("_swap_loop")
    asm.add(12, 11, 9, shift_lsl=3)
    asm.add(13, 11, 10, shift_lsl=3)
    asm.ldr_d_reg_lsl3(0, 8, 12)
    asm.ldr_d_reg_lsl3(1, 8, 13)
    asm.str_d_reg_lsl3(1, 8, 12)
    asm.str_d_reg_lsl3(0, 8, 13)
    asm.add_imm(11, 11, 1)
    asm.cmp_imm(11, 7)
    asm.b_cond("lt", "_swap_loop")
    asm.label("_swap_done")

    # 3. Forward elimination for rows r = k + 1 .. 5 (bottom-tested loops)
    asm.add(12, 9, 9, shift_lsl=3)
    asm.ldr_d_reg_lsl3(2, 8, 12)  # d2 = aug[k][k]

    asm.add_imm(11, 9, 1)  # x11 = r = k + 1
    asm.cmp_imm(11, 6)
    asm.b_cond("ge", "_elim_done")
    asm.label("_elim_row_loop")
    asm.add(12, 9, 11, shift_lsl=3)
    asm.ldr_d_reg_lsl3(3, 8, 12)
    asm.fdiv_d(3, 3, 2)  # d3 = factor = aug[r][k] / aug[k][k]

    asm.add_imm(14, 9, 1)  # x14 = col c = k + 1 .. 6 (always < 7 since k < 5)
    asm.label("_elim_col_loop")
    asm.add(12, 14, 11, shift_lsl=3)
    asm.add(13, 14, 9, shift_lsl=3)
    asm.ldr_d_reg_lsl3(4, 8, 12)
    asm.ldr_d_reg_lsl3(5, 8, 13)
    asm.fmsub_d(4, 3, 5, 4)  # aug[r][c] -= factor * aug[k][c]
    asm.str_d_reg_lsl3(4, 8, 12)
    asm.add_imm(14, 14, 1)
    asm.cmp_imm(14, 7)
    asm.b_cond("lt", "_elim_col_loop")

    asm.add_imm(11, 11, 1)
    asm.cmp_imm(11, 6)
    asm.b_cond("lt", "_elim_row_loop")
    asm.label("_elim_done")

    asm.add_imm(9, 9, 1)
    asm.cmp_imm(9, 6)
    asm.b_cond("lt", "_gauss_k_loop")

    # 4. Back-substitution: i = 5 down to 0 -> beta[0..5]
    asm.add_imm(15, 20, OFF_BETA)  # x15 = &beta[0]
    asm.movz(9, 5)  # x9 = i = 5
    asm.label("_backsub_i_loop")
    asm.movz(12, 6)
    asm.add(12, 12, 9, shift_lsl=3)
    asm.ldr_d_reg_lsl3(0, 8, 12)  # d0 = aug[i][6]

    asm.add_imm(11, 9, 1)  # x11 = j = i + 1 .. 5
    asm.cmp_imm(11, 6)
    asm.b_cond("ge", "_backsub_j_done")
    asm.label("_backsub_j_loop")
    asm.add(12, 11, 9, shift_lsl=3)
    asm.ldr_d_reg_lsl3(1, 8, 12)  # d1 = aug[i][j]
    asm.ldr_d_reg_lsl3(2, 15, 11)  # d2 = beta[j]
    asm.fmsub_d(0, 1, 2, 0)  # d0 -= aug[i][j] * beta[j]
    asm.add_imm(11, 11, 1)
    asm.cmp_imm(11, 6)
    asm.b_cond("lt", "_backsub_j_loop")
    asm.label("_backsub_j_done")

    asm.add(12, 9, 9, shift_lsl=3)
    asm.ldr_d_reg_lsl3(1, 8, 12)  # d1 = aug[i][i]
    asm.fdiv_d(0, 0, 1)  # d0 /= aug[i][i]
    asm.str_d_reg_lsl3(0, 15, 9)  # beta[i] = d0

    asm.subs_imm(9, 9, 1)
    asm.b_cond("ge", "_backsub_i_loop")


def _emit_pass2_residuals(asm: Arm64Asm) -> None:
    """Pass 2: Fused NEON SIMD residuals computing RSS, TSS, R2, and RMSE."""
    asm.add_f64_const("_const_one", 1.0)

    asm.ucvtf_d_x(13, 21)  # d13 = (double) n_rows
    asm.ldr_d(14, 20, OFF_SUMY)  # d14 = sum_y
    asm.fdiv_d(14, 14, 13)  # d14 = y_mean = sum_y / n_rows

    asm.ldr_q(10, 20, OFF_BETA)  # v10 = [b0, b1]
    asm.ldr_q(11, 20, OFF_BETA + 16)  # v11 = [b2, b3]
    asm.ldr_q(12, 20, OFF_BETA + 32)  # v12 = [b4, b5]

    asm.movi_2d_zero(15)  # v15 = [rss0, rss1]
    asm.movi_2d_zero(16)  # v16 = [tss0, tss1]
    asm.movi_2d_zero(19)  # v19 = Kahan comp for rss
    asm.movi_2d_zero(20)  # v20 = Kahan comp for tss

    asm.mov(9, 24)  # ptr = data_ptr
    asm.lsr_imm(10, 21, 1)  # pair_count = n_rows >> 1
    asm.cbz(10, "_pass2_tail")

    def _emit_row_sq(err2_reg: int, dy2_reg: int) -> None:
        asm.ldr_q(0, 9, 0)
        asm.ldr_q(1, 9, 16)
        asm.ldr_q(2, 9, 32)
        asm.ldr_d(3, 9, 48)
        asm.add_imm(9, 9, 56)

        asm.fmul_2d(4, 0, 10)  # [x0*b0, x1*b1]
        asm.fmla_2d(4, 1, 11)  # + [x2*b2, x3*b3]
        asm.fmla_2d(4, 2, 12)  # + [x4*b4, x5*b5]
        asm.faddp_d(4, 4)  # d4 = yhat
        asm.fsub_d(err2_reg, 3, 4)  # err = y - yhat
        asm.fmul_d(err2_reg, err2_reg, err2_reg)  # err^2
        asm.fsub_d(dy2_reg, 3, 14)  # dy = y - y_mean
        asm.fmul_d(dy2_reg, dy2_reg, dy2_reg)  # dy^2

    asm.label("_pass2_loop")
    _emit_row_sq(5, 6)  # row even -> d5 = err_a^2, d6 = dy_a^2
    _emit_row_sq(21, 22)  # row odd  -> d21 = err_b^2, d22 = dy_b^2
    asm.ins_d_from_d0(5, 1, 21)  # v5 = [err_a^2, err_b^2]
    asm.ins_d_from_d0(6, 1, 22)  # v6 = [dy_a^2, dy_b^2]

    # 128-bit NEON 2D Kahan update for RSS (v15, comp v19)
    asm.fsub_2d(7, 5, 19)
    asm.fadd_2d(8, 15, 7)
    asm.fsub_2d(19, 8, 15)
    asm.fsub_2d(19, 19, 7)
    asm.mov_v16b(15, 8)

    # 128-bit NEON 2D Kahan update for TSS (v16, comp v20)
    asm.fsub_2d(7, 6, 20)
    asm.fadd_2d(8, 16, 7)
    asm.fsub_2d(20, 8, 16)
    asm.fsub_2d(20, 20, 7)
    asm.mov_v16b(16, 8)

    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_pass2_loop")

    asm.label("_pass2_tail")
    asm.faddp_d(15, 15)  # d15 = rss0 + rss1
    asm.faddp_d(16, 16)  # d16 = tss0 + tss1
    asm.movz(10, 1)
    asm.and_reg(10, 21, 10)
    asm.cbz(10, "_pass2_done")
    _emit_row_sq(5, 6)
    asm.fadd_d(15, 15, 5)
    asm.fadd_d(16, 16, 6)
    asm.label("_pass2_done")

    # R2 = 1.0 - rss / tss; RMSE = sqrt(rss / n_rows)
    asm.ldr_d_lit(17, "_const_one")
    asm.fdiv_d(18, 15, 16)
    asm.fsub_d(17, 17, 18)
    asm.fdiv_d(18, 15, 13)
    asm.fsqrt_d(18, 18)

    asm.str_d(17, 20, OFF_R2)
    asm.str_d(18, 20, OFF_RMSE)
    asm.str_d(15, 20, OFF_RSS)
    asm.str_d(16, 20, OFF_TSS)


def _emit_print_results(asm: Arm64Asm) -> None:
    """Print N, BETA0..BETA5, R2, RMSE, RSS, TSS to stdout via raw SYS_write."""
    emit_write_literal(asm, "_lbl_n", b"N=")
    asm.mov(0, 21)
    asm.bl("_print_u64")

    for idx in range(6):
        emit_write_literal(asm, f"_lbl_b{idx}", f"\nBETA{idx}=".encode("ascii"))
        asm.ldr_d(0, 20, OFF_BETA + idx * 8)
        asm.bl("_print_f64")

    for name, off in (
        ("R2", OFF_R2),
        ("RMSE", OFF_RMSE),
        ("RSS", OFF_RSS),
        ("TSS", OFF_TSS),
    ):
        emit_write_literal(asm, f"_lbl_{name}", f"\n{name}=".encode("ascii"))
        asm.ldr_d(0, 20, off)
        asm.bl("_print_f64")

    emit_write_literal(asm, "_lbl_end_nl", b"\n")
    emit_exit(asm, 0)


def build_ols_binary(out_path: pathlib.Path) -> dict:
    """Assemble and emit the standalone signed ARM64 Mach-O binary `silicon_ols`."""
    asm = Arm64Asm()
    _emit_io_setup(asm)
    _emit_pass1_gram(asm)
    _emit_gaussian_solve(asm)
    _emit_pass2_residuals(asm)
    _emit_print_results(asm)

    emit_print_u64_subroutine(asm, "_print_u64")
    emit_print_f64_subroutine(asm, "_print_f64")

    machine_bytes, code_len = asm.assemble()
    return emit_macho_arm64(machine_bytes, code_len, out_path, identifier="silicon_ols")


def _verify_against_manifest(bin_path: pathlib.Path, repo_root: pathlib.Path) -> None:
    """Run emitted binary on portwatch_80k.bin and verify every metric against manifest.json."""
    data_path = repo_root / "data" / "portwatch_80k.bin"
    manifest_path = repo_root / "data" / "manifest.json"
    if not data_path.exists() or not manifest_path.exists():
        return

    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(bin_path), str(data_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    parsed: dict[str, float] = {}
    for line in proc.stdout.strip().splitlines():
        k, v = line.split("=", 1)
        parsed[k] = float(v)

    manifest = json.loads(manifest_path.read_text())
    ref_entry = next(f for f in manifest["files"] if f["file"] == "data/portwatch_80k.bin")
    ref = ref_entry["reference_ols"]

    assert int(parsed["N"]) == ref_entry["rows"], f"N mismatch: {parsed['N']} vs {ref_entry['rows']}"
    expected = {
        **{f"BETA{i}": ref["beta"][i] for i in range(6)},
        "R2": ref["r2"],
        "RMSE": ref["rmse"],
        "RSS": ref["rss"],
        "TSS": ref["tss"],
    }
    max_err = 0.0
    for key, exp_val in expected.items():
        err = abs(parsed[key] - exp_val)
        if err > max_err:
            max_err = err
        assert err < 1e-8, f"{key} error {err:.3e} >= 1e-8 (got {parsed[key]}, ref {exp_val})"

    print(proc.stdout.strip())
    print(f"VERIFIED portwatch_80k.bin: max_abs_err={max_err:.3e} (<1e-8), runtime={elapsed_ms:.3f} ms")


if __name__ == "__main__":
    root = pathlib.Path(__file__).resolve().parent.parent
    out = root / "build" / "silicon_ols"
    meta = build_ols_binary(out)
    print(json.dumps(meta, indent=2))
    _verify_against_manifest(out, root)
