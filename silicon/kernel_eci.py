"""Raw ARM64 NEON 128-bit FP64 SIMD Hidalgo-Hausmann ECI kernel emitter.

Emits a standalone ~16-20 KB signed macOS arm64 Mach-O executable (`build/silicon_eci`)
with zero clang, zero assembler, zero linker, zero libc, and zero libm:
  - Direct XNU `svc #0x80` syscalls for open/read/mmap/close/write/exit
  - Dynamic anonymous `SYS_mmap(MAP_ANON)` workspace for arbitrary R x C matrices
  - 128-bit NEON FP64 SIMD (`ldr_q_post`, `fmul_2d`, `fmla_2d`, `faddp_d`, `fsub_2d`, `fdiv_2d`)
    for row/col sums, pre-scaled W, transition matrix M_tilde, deflated power iteration
    (80 iterations), and final ECI z-score standardization
"""

from __future__ import annotations

import pathlib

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
    SYS_WRITE,
    emit_exit,
    emit_mmap_anon,
    emit_print_f64_subroutine,
    emit_print_u64_subroutine,
)

MAGIC_C2SECI01 = int.from_bytes(b"C2SECI01", "little")
POWER_ITERATIONS = 80
MAX_ECI_DIM = 1 << 24  # guarantees R*C, R*R, and workspace bytes cannot overflow 64-bit integers

# Fixed 128-byte stack frame layout in main (SP stays constant across main):
SLOT_ROW_SUM = 0
SLOT_COL_SUM = 8
SLOT_M_BIN = 16
SLOT_W = 24
SLOT_KC0 = 32
SLOT_KP0 = 40
SLOT_KC_INV = 48
SLOT_KP_INV = 56
SLOT_M_TILDE = 64
SLOT_V = 72
SLOT_V_NEXT = 80
SLOT_TOTAL = 88
SLOT_R_F64 = 96
SLOT_C_BYTES = 104
SLOT_R_BYTES = 112
STACK_FRAME_SIZE = 128


def _emit_write_rodata(asm: Arm64Asm, label: str, byte_len: int) -> None:
    """Emit raw SYS_write(1, label, byte_len) referencing an already-registered rodata label."""
    asm.movz(0, 1)
    asm.adr(1, label)
    asm.mov_imm64(2, byte_len)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)


def _emit_alloc_slot(asm: Arm64Asm, cursor_reg: int, mask_reg: int, size_reg: int, slot_off: int) -> None:
    """Align cursor_reg up to 16 bytes, store pointer at [SP, #slot_off], advance by size_reg."""
    asm.add_imm(cursor_reg, cursor_reg, 15)
    asm.and_reg(cursor_reg, cursor_reg, mask_reg)
    asm.str(cursor_reg, SP, slot_off)
    asm.add(cursor_reg, cursor_reg, size_reg)


def _emit_reciprocal_loop(
    asm: Arm64Asm,
    prefix: str,
    src_slot: int,
    dst_slot: int,
    len_reg: int,
) -> None:
    """Compute dst[i] = (src[i] > 0.0) ? (1.0 / src[i]) : 0.0 branchlessly."""
    asm.ldr(1, SP, src_slot)
    asm.ldr(2, SP, dst_slot)
    asm.mov(3, len_reg)
    asm.ldr_d_lit(11, "const_one_f64")
    asm.ldr_d_lit(12, "const_zero_f64")

    loop_lbl = f"{prefix}_loop"
    asm.label(loop_lbl)
    asm.ldr_d_post(0, 1, 8)
    asm.fdiv_d(1, 11, 0)
    asm.fcmp_d_zero(0)
    asm.fcsel_d(0, 1, 12, "gt")
    asm.str_d_post(0, 2, 8)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", loop_lbl)


def _emit_deflate_norm_subroutine(asm: Arm64Asm, fn_label: str = "_deflate_norm") -> None:
    """Leaf NEON FP64 subroutine: v <- (v - mean(v)) / norm2(v - mean(v)) in-place.

    Args: x0 = vec pointer (float64[R]), x1 = R (> 0).
    Preserves: x0, x1, x19-x28, SP, FP, LR. Clobbers: x2-x4, v0-v3, d8-d10.
    """
    asm.label(fn_label)

    # Pass 1: NEON sum(v) -> mean in d9, broadcast to v3
    asm.mov(2, 0)
    asm.movi_2d_zero(0)
    asm.lsr_imm(3, 1, 1)
    asm.cbz(3, f"{fn_label}_sum_tail")
    asm.label(f"{fn_label}_sum_loop")
    asm.ldr_q_post(1, 2, 16)
    asm.fadd_2d(0, 0, 1)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", f"{fn_label}_sum_loop")

    asm.label(f"{fn_label}_sum_tail")
    asm.faddp_d(0, 0)
    asm.movz(4, 1)
    asm.and_reg(4, 1, 4)
    asm.cbz(4, f"{fn_label}_sum_done")
    asm.ldr_d(1, 2, 0)
    asm.fadd_d(0, 0, 1)

    asm.label(f"{fn_label}_sum_done")
    asm.ucvtf_d_x(8, 1)  # d8 = float64(R)
    asm.fdiv_d(9, 0, 8)  # d9 = mean
    asm.dup_2d_elem0(3, 9)  # v3 = [mean, mean]

    # Pass 2: v[i] -= mean and accumulate sum_sq = sum(v[i]^2) in v0
    asm.mov(2, 0)
    asm.movi_2d_zero(0)
    asm.lsr_imm(3, 1, 1)
    asm.cbz(3, f"{fn_label}_sub_tail")
    asm.label(f"{fn_label}_sub_loop")
    asm.ldr_q(1, 2, 0)
    asm.fsub_2d(1, 1, 3)
    asm.str_q_post(1, 2, 16)
    asm.fmla_2d(0, 1, 1)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", f"{fn_label}_sub_loop")

    asm.label(f"{fn_label}_sub_tail")
    asm.faddp_d(0, 0)
    asm.movz(4, 1)
    asm.and_reg(4, 1, 4)
    asm.cbz(4, f"{fn_label}_sub_done")
    asm.ldr_d(1, 2, 0)
    asm.fsub_d(1, 1, 9)
    asm.str_d(1, 2, 0)
    asm.fmadd_d(0, 1, 1, 0)

    asm.label(f"{fn_label}_sub_done")
    asm.fsqrt_d(10, 0)  # d10 = L2 norm
    asm.fcmp_d_zero(10)
    asm.b_cond("le", f"{fn_label}_done")
    asm.dup_2d_elem0(3, 10)  # v3 = [norm, norm]

    # Pass 3: v[i] /= norm via NEON fdiv_2d
    asm.mov(2, 0)
    asm.lsr_imm(3, 1, 1)
    asm.cbz(3, f"{fn_label}_div_tail")
    asm.label(f"{fn_label}_div_loop")
    asm.ldr_q(1, 2, 0)
    asm.fdiv_2d(1, 1, 3)
    asm.str_q_post(1, 2, 16)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", f"{fn_label}_div_loop")

    asm.label(f"{fn_label}_div_tail")
    asm.movz(4, 1)
    asm.and_reg(4, 1, 4)
    asm.cbz(4, f"{fn_label}_done")
    asm.ldr_d(1, 2, 0)
    asm.fdiv_d(1, 1, 10)
    asm.str_d(1, 2, 0)

    asm.label(f"{fn_label}_done")
    asm.ret()


def build_eci_binary(out_path: pathlib.Path) -> dict:
    """Assemble and sign the standalone ARM64 NEON Hidalgo-Hausmann ECI binary."""
    asm = Arm64Asm()

    # Immutable constants and stdout formatting strings in __TEXT,__const
    asm.add_f64_const("const_zero_f64", 0.0)
    asm.add_f64_const("const_one_f64", 1.0)
    asm.add_rodata("str_r", b"R=", align=4)
    asm.add_rodata("str_c", b"C=", align=4)
    asm.add_rodata("str_active", b"ACTIVE_RCA=", align=4)
    asm.add_rodata("str_eci", b"ECI_", align=4)
    asm.add_rodata("str_eq", b"=", align=4)
    asm.add_rodata("str_nl", b"\n", align=4)

    # =========================================================================
    # 1. Entry (LC_MAIN: x0 = argc, x1 = argv)
    # =========================================================================
    asm.cmp_imm(0, 2)
    asm.b_cond("ge", "args_ok")
    emit_exit(asm, 1)
    asm.label("args_ok")
    asm.ldr(19, 1, 8)  # x19 = argv[1]
    asm.sub_imm(SP, SP, STACK_FRAME_SIZE)

    # =========================================================================
    # 2. Raw XNU file I/O: open, read 24-byte C2SECI01 header, mmap input, close
    # =========================================================================
    asm.mov(0, 19)
    asm.movz(1, 0)  # O_RDONLY
    asm.movz(2, 0)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    asm.b_cond("cc", "open_ok")
    emit_exit(asm, 2)
    asm.label("open_ok")
    asm.mov(20, 0)  # x20 = fd

    # Read 24-byte header into [SP, #0..23]
    asm.mov(0, 20)
    asm.mov(1, SP)
    asm.movz(2, 24)
    asm.movz(16, SYS_READ)
    asm.svc(0x80)
    asm.b_cond("cc", "read_ok")
    emit_exit(asm, 3)
    asm.label("read_ok")
    asm.cmp_imm(0, 24)
    asm.b_cond("eq", "read_len_ok")
    emit_exit(asm, 3)
    asm.label("read_len_ok")

    # Verify magic == b"C2SECI01" and R > 0, C > 0
    asm.ldr(9, SP, 0)
    asm.mov_imm64(10, MAGIC_C2SECI01)
    asm.cmp(9, 10)
    asm.b_cond("eq", "magic_ok")
    emit_exit(asm, 4)
    asm.label("magic_ok")

    asm.ldr(21, SP, 8)  # x21 = R
    asm.ldr(22, SP, 16)  # x22 = C
    asm.cbnz(21, "r_ok")
    emit_exit(asm, 4)
    asm.label("r_ok")
    asm.cbnz(22, "c_ok")
    emit_exit(asm, 4)
    asm.label("c_ok")
    asm.mov_imm64(9, MAX_ECI_DIM)
    asm.cmp(21, 9)
    asm.b_cond("ls", "r_bound_ok")
    emit_exit(asm, 4)
    asm.label("r_bound_ok")
    asm.cmp(22, 9)
    asm.b_cond("ls", "c_bound_ok")
    emit_exit(asm, 4)
    asm.label("c_bound_ok")

    # map_len = 24 + R * C * 8; validate file size via SYS_fstat64 before mmap
    asm.mul(26, 21, 22)
    asm.lsl_imm(26, 26, 3)
    asm.add_imm(26, 26, 24)

    asm.sub_imm(SP, SP, STAT64_SIZE)
    asm.mov(0, 20)
    asm.mov(1, SP)
    asm.movz(16, SYS_FSTAT64)
    asm.svc(0x80)
    asm.b_cond("cc", "fstat_ok")
    asm.add_imm(SP, SP, STAT64_SIZE)
    emit_exit(asm, 3)
    asm.label("fstat_ok")
    asm.ldr(9, SP, STAT64_ST_SIZE_OFF)  # x9 = st_size
    asm.add_imm(SP, SP, STAT64_SIZE)
    asm.cmp_imm(9, 0)
    asm.b_cond("ge", "st_nonneg")
    emit_exit(asm, 4)
    asm.label("st_nonneg")
    asm.cmp(9, 26)
    asm.b_cond("hs", "st_size_ok")
    emit_exit(asm, 4)
    asm.label("st_size_ok")

    # SYS_mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, 0)
    asm.movz(0, 0)
    asm.mov(1, 26)
    asm.movz(2, PROT_READ)
    asm.movz(3, MAP_PRIVATE)
    asm.mov(4, 20)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    asm.b_cond("cc", "mmap_in_ok")
    emit_exit(asm, 5)
    asm.label("mmap_in_ok")
    asm.add_imm(23, 0, 24)  # x23 = M (R x C row-major float64)

    asm.mov(0, 20)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)

    # =========================================================================
    # 3. Dynamic anonymous RW workspace allocation via SYS_mmap(MAP_ANON)
    #    Size: (2*R*C + R*R + 8*R + 4*C + 64) * 8 bytes (zero-filled by XNU)
    # =========================================================================
    asm.mul(9, 21, 22)  # R * C
    asm.lsl_imm(9, 9, 1)  # 2 * R * C
    asm.mul(10, 21, 21)  # R * R
    asm.add(9, 9, 10)  # 2*R*C + R*R
    asm.add(9, 9, 21, shift_lsl=3)  # + 8*R
    asm.add(9, 9, 22, shift_lsl=2)  # + 4*C
    asm.add_imm(9, 9, 64)  # + 64
    asm.lsl_imm(9, 9, 3)  # * 8 bytes
    emit_mmap_anon(asm, 9, 24)
    asm.b_cond("cc", "mmap_ws_ok")
    emit_exit(asm, 6)
    asm.label("mmap_ws_ok")

    # Precompute byte strides and float64(R)
    asm.lsl_imm(11, 21, 3)  # x11 = R_bytes
    asm.lsl_imm(12, 22, 3)  # x12 = C_bytes
    asm.mul(13, 21, 22)
    asm.lsl_imm(13, 13, 3)  # x13 = R * C * 8
    asm.mul(14, 21, 21)
    asm.lsl_imm(14, 14, 3)  # x14 = R * R * 8
    asm.str(12, SP, SLOT_C_BYTES)
    asm.str(11, SP, SLOT_R_BYTES)
    asm.ucvtf_d_x(0, 21)
    asm.str_d(0, SP, SLOT_R_F64)

    # Partition workspace into 16-byte-aligned arrays
    asm.mov(9, 24)  # x9 = workspace cursor
    asm.movn(10, 15)  # x10 = ~0xF (16-byte alignment mask)
    _emit_alloc_slot(asm, 9, 10, 11, SLOT_ROW_SUM)
    _emit_alloc_slot(asm, 9, 10, 12, SLOT_COL_SUM)
    _emit_alloc_slot(asm, 9, 10, 13, SLOT_M_BIN)
    _emit_alloc_slot(asm, 9, 10, 13, SLOT_W)
    _emit_alloc_slot(asm, 9, 10, 11, SLOT_KC0)
    _emit_alloc_slot(asm, 9, 10, 12, SLOT_KP0)
    _emit_alloc_slot(asm, 9, 10, 11, SLOT_KC_INV)
    _emit_alloc_slot(asm, 9, 10, 12, SLOT_KP_INV)
    _emit_alloc_slot(asm, 9, 10, 14, SLOT_M_TILDE)
    _emit_alloc_slot(asm, 9, 10, 11, SLOT_V)
    _emit_alloc_slot(asm, 9, 10, 11, SLOT_V_NEXT)

    # =========================================================================
    # 4. Compute row_sum[R], col_sum[C], and grand total (NEON 2D SIMD)
    # =========================================================================
    asm.movi_2d_zero(10)  # d10 = total = 0.0
    asm.movz(0, 0)  # x0 = r = 0
    asm.mov(1, 23)  # x1 = &M[r, 0]
    asm.ldr(2, SP, SLOT_ROW_SUM)  # x2 = &row_sum[r]
    asm.ldr(3, SP, SLOT_COL_SUM)  # x3 = &col_sum[0]
    asm.ldr(7, SP, SLOT_C_BYTES)  # x7 = C_bytes

    asm.label("sum_r_loop")
    asm.movi_2d_zero(0)  # v0 = [0.0, 0.0] row accumulator
    asm.mov(4, 1)  # x4 = &M[r, c]
    asm.mov(5, 3)  # x5 = &col_sum[c]
    asm.lsr_imm(6, 22, 1)  # x6 = C >> 1
    asm.cbz(6, "sum_c_tail")

    asm.label("sum_c_neon")
    asm.ldr_q_post(1, 4, 16)  # v1 = M[r, c..c+1]
    asm.ldr_q(2, 5, 0)  # v2 = col_sum[c..c+1]
    asm.fadd_2d(0, 0, 1)
    asm.fadd_2d(2, 2, 1)
    asm.str_q_post(2, 5, 16)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "sum_c_neon")

    asm.label("sum_c_tail")
    asm.faddp_d(0, 0)  # d0 = v0[0] + v0[1]
    asm.movz(8, 1)
    asm.and_reg(8, 22, 8)
    asm.cbz(8, "sum_r_store")
    asm.ldr_d(1, 4, 0)
    asm.ldr_d(2, 5, 0)
    asm.fadd_d(0, 0, 1)
    asm.fadd_d(2, 2, 1)
    asm.str_d(2, 5, 0)

    asm.label("sum_r_store")
    asm.str_d_post(0, 2, 8)  # row_sum[r] = d0
    asm.fadd_d(10, 10, 0)  # total += row_sum[r]
    asm.add(1, 1, 7)  # &M[r+1, 0]
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 21)
    asm.b_cond("lt", "sum_r_loop")

    asm.str_d(10, SP, SLOT_TOTAL)

    # =========================================================================
    # 5. Binary Balassa RCA: M_bin[r, c], active_rca (x25), kc0[R], kp0[C]
    #    M_bin[r, c] = 1.0 iff row_sum[r]>0 && col_sum[c]>0
    #                          && M[r,c]*total >= row_sum[r]*col_sum[c]
    # =========================================================================
    asm.movz(25, 0)  # x25 = active_rca = 0
    asm.ldr_d(10, SP, SLOT_TOTAL)  # d10 = total
    asm.ldr_d_lit(11, "const_one_f64")  # d11 = 1.0
    asm.ldr_d_lit(12, "const_zero_f64")  # d12 = 0.0

    asm.movz(0, 0)  # x0 = r = 0
    asm.mov(1, 23)  # x1 = sequential M cursor
    asm.ldr(2, SP, SLOT_M_BIN)  # x2 = sequential M_bin cursor
    asm.ldr(3, SP, SLOT_ROW_SUM)  # x3 = &row_sum[r]
    asm.ldr(4, SP, SLOT_COL_SUM)  # x4 = &col_sum[0]
    asm.ldr(5, SP, SLOT_KC0)  # x5 = &kc0[r]
    asm.ldr(6, SP, SLOT_KP0)  # x6 = &kp0[0]

    asm.label("rca_r_loop")
    asm.ldr_d_post(1, 3, 8)  # d1 = row_sum[r]
    asm.movi_2d_zero(3)  # d3 = kc0[r] accumulator = 0.0
    asm.fcmp_d_zero(1)
    asm.b_cond("gt", "rca_row_pos")
    # Row sum <= 0: M_bin row stays 0 (XNU MAP_ANON zero-initialized), skip C cells
    asm.ldr(8, SP, SLOT_C_BYTES)
    asm.add(1, 1, 8)
    asm.add(2, 2, 8)
    asm.b("rca_r_next")

    asm.label("rca_row_pos")
    asm.movz(7, 0)  # x7 = c = 0

    asm.label("rca_c_loop")
    asm.ldr_d_post(0, 1, 8)  # d0 = M[r, c]
    asm.ldr_d_reg_lsl3(2, 4, 7)  # d2 = col_sum[c]
    asm.fmul_d(4, 0, 10)  # d4 = M[r, c] * total
    asm.fmul_d(5, 1, 2)  # d5 = row_sum[r] * col_sum[c]
    # Branchless predicate: col_sum[c] > 0.0 && M[r,c]*total >= row_sum[r]*col_sum[c]
    # If col_sum[c] <= 0.0, fccmp sets NZCV=0b1000 (N=1,V=0 -> ge is false).
    asm.fcmp_d_zero(2)
    asm.fccmp_d(4, 5, 0x8, "gt")
    asm.fcsel_d(6, 11, 12, "ge")  # d6 = active ? 1.0 : 0.0
    asm.cset(8, "ge")  # x8 = active ? 1 : 0
    asm.str_d_post(6, 2, 8)  # M_bin[r, c] = d6
    asm.add(25, 25, 8)  # active_rca += x8
    asm.fadd_d(3, 3, 6)  # kc0[r] += d6
    asm.ldr_d_reg_lsl3(7, 6, 7)  # d7 = kp0[c]
    asm.fadd_d(7, 7, 6)  # kp0[c] += d6
    asm.str_d_reg_lsl3(7, 6, 7)
    asm.add_imm(7, 7, 1)
    asm.cmp(7, 22)
    asm.b_cond("lt", "rca_c_loop")

    asm.label("rca_r_next")
    asm.str_d_post(3, 5, 8)  # kc0[r] = d3
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 21)
    asm.b_cond("lt", "rca_r_loop")

    # =========================================================================
    # 6. Compute kc_inv[R] and kp_inv[C]
    # =========================================================================
    _emit_reciprocal_loop(asm, "kcinv", SLOT_KC0, SLOT_KC_INV, 21)
    _emit_reciprocal_loop(asm, "kpinv", SLOT_KP0, SLOT_KP_INV, 22)

    # =========================================================================
    # 7. Pre-scale W[r, c] = M_bin[r, c] * kp_inv[c] (NEON 128-bit FP64 SIMD)
    # =========================================================================
    asm.ldr(4, SP, SLOT_M_BIN)  # x4 = sequential M_bin cursor
    asm.ldr(5, SP, SLOT_W)  # x5 = sequential W cursor
    asm.ldr(8, SP, SLOT_KP_INV)  # x8 = &kp_inv[0]
    asm.mov(0, 21)  # x0 = row countdown = R

    asm.label("w_r_loop")
    asm.mov(6, 8)  # x6 = &kp_inv[0]
    asm.lsr_imm(7, 22, 1)  # x7 = C >> 1
    asm.cbz(7, "w_c_tail")

    asm.label("w_c_neon")
    asm.ldr_q_post(0, 4, 16)  # v0 = M_bin[r, c..c+1]
    asm.ldr_q_post(1, 6, 16)  # v1 = kp_inv[c..c+1]
    asm.fmul_2d(0, 0, 1)
    asm.str_q_post(0, 5, 16)  # W[r, c..c+1] = v0
    asm.subs_imm(7, 7, 1)
    asm.b_cond("ne", "w_c_neon")

    asm.label("w_c_tail")
    asm.movz(9, 1)
    asm.and_reg(9, 22, 9)
    asm.cbz(9, "w_r_next")
    asm.ldr_d_post(0, 4, 8)
    asm.ldr_d_post(1, 6, 8)
    asm.fmul_d(0, 0, 1)
    asm.str_d_post(0, 5, 8)

    asm.label("w_r_next")
    asm.subs_imm(0, 0, 1)
    asm.b_cond("ne", "w_r_loop")

    # =========================================================================
    # 8. Build transition matrix M_tilde[r, r2] = kc_inv[r] * dot(W[r], M_bin[r2])
    #    Inner c loop: NEON 128-bit FP64 SIMD (ldr_q_post + fmla_2d + faddp_d)
    # =========================================================================
    asm.ldr(19, SP, SLOT_W)  # x19 = &W[r, 0]
    asm.ldr(20, SP, SLOT_M_BIN)  # x20 = &M_bin[0, 0]
    asm.ldr(24, SP, SLOT_KC_INV)  # x24 = &kc_inv[r]
    asm.ldr(26, SP, SLOT_M_TILDE)  # x26 = sequential M_tilde cursor
    asm.ldr(27, SP, SLOT_C_BYTES)  # x27 = C_bytes
    asm.movz(0, 0)  # x0 = r = 0

    asm.label("mt_r_loop")
    asm.ldr_d_post(8, 24, 8)  # d8 = kc_inv[r]
    asm.mov(2, 20)  # x2 = &M_bin[r2, 0]
    asm.movz(1, 0)  # x1 = r2 = 0

    asm.label("mt_r2_loop")
    asm.mov(3, 19)  # x3 = &W[r, 0]
    asm.mov(4, 2)  # x4 = &M_bin[r2, 0]
    asm.movi_2d_zero(0)  # v0 = [0.0, 0.0]
    asm.lsr_imm(5, 22, 1)  # x5 = C >> 1
    asm.cbz(5, "mt_c_tail")

    asm.label("mt_c_neon")
    asm.ldr_q_post(1, 3, 16)  # v1 = W[r, c..c+1]
    asm.ldr_q_post(2, 4, 16)  # v2 = M_bin[r2, c..c+1]
    asm.fmla_2d(0, 1, 2)  # v0 += v1 * v2
    asm.subs_imm(5, 5, 1)
    asm.b_cond("ne", "mt_c_neon")

    asm.label("mt_c_tail")
    asm.faddp_d(0, 0)  # d0 = v0[0] + v0[1]
    asm.movz(6, 1)
    asm.and_reg(6, 22, 6)
    asm.cbz(6, "mt_store")
    asm.ldr_d(1, 3, 0)
    asm.ldr_d(2, 4, 0)
    asm.fmadd_d(0, 1, 2, 0)  # d0 += d1 * d2

    asm.label("mt_store")
    asm.fmul_d(0, 0, 8)  # d0 = kc_inv[r] * dot
    asm.str_d_post(0, 26, 8)  # M_tilde[r, r2] = d0
    asm.add(2, 2, 27)  # &M_bin[r2+1, 0]
    asm.add_imm(1, 1, 1)
    asm.cmp(1, 21)
    asm.b_cond("lt", "mt_r2_loop")

    asm.add(19, 19, 27)  # &W[r+1, 0]
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 21)
    asm.b_cond("lt", "mt_r_loop")

    # =========================================================================
    # 9. Initialize v[i] = (i + 1.0) / R, deflate mean, and normalize L2
    # =========================================================================
    asm.ldr(19, SP, SLOT_V)  # x19 = &v[0]
    asm.ldr_d(8, SP, SLOT_R_F64)  # d8 = float64(R)
    asm.movz(0, 0)  # x0 = i = 0

    asm.label("init_v_loop")
    asm.add_imm(1, 0, 1)  # x1 = i + 1
    asm.ucvtf_d_x(0, 1)  # d0 = float64(i + 1)
    asm.fdiv_d(0, 0, 8)  # d0 = (i + 1.0) / R
    asm.str_d_reg_lsl3(0, 19, 0)  # v[i] = d0
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 21)
    asm.b_cond("lt", "init_v_loop")

    asm.mov(0, 19)
    asm.mov(1, 21)
    asm.bl("_deflate_norm")

    # =========================================================================
    # 10. 80 iterations of deflated power iteration: v_next = M_tilde @ v (NEON)
    # =========================================================================
    asm.ldr(20, SP, SLOT_V_NEXT)  # x20 = &v_next[0]
    asm.ldr(24, SP, SLOT_M_TILDE)  # x24 = &M_tilde[0, 0]
    asm.ldr(26, SP, SLOT_R_BYTES)  # x26 = R_bytes
    asm.movz(27, POWER_ITERATIONS)  # x27 = 80 iterations

    asm.label("pi_iter_loop")
    asm.mov(28, 24)  # x28 = &M_tilde[r, 0]
    asm.mov(8, 20)  # x8 = &v_next[r]
    asm.movz(0, 0)  # x0 = r = 0

    asm.label("pi_row_loop")
    asm.mov(2, 28)  # x2 = &M_tilde[r, r2]
    asm.mov(3, 19)  # x3 = &v[r2]
    asm.movi_2d_zero(0)  # v0 = [0.0, 0.0]
    asm.lsr_imm(4, 21, 1)  # x4 = R >> 1
    asm.cbz(4, "pi_tail")

    asm.label("pi_neon")
    asm.ldr_q_post(1, 2, 16)  # v1 = M_tilde[r, r2..r2+1]
    asm.ldr_q_post(2, 3, 16)  # v2 = v[r2..r2+1]
    asm.fmla_2d(0, 1, 2)  # v0 += v1 * v2
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", "pi_neon")

    asm.label("pi_tail")
    asm.faddp_d(0, 0)
    asm.movz(5, 1)
    asm.and_reg(5, 21, 5)
    asm.cbz(5, "pi_store")
    asm.ldr_d(1, 2, 0)
    asm.ldr_d(2, 3, 0)
    asm.fmadd_d(0, 1, 2, 0)

    asm.label("pi_store")
    asm.str_d_post(0, 8, 8)  # v_next[r] = d0
    asm.add(28, 28, 26)  # &M_tilde[r+1, 0]
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 21)
    asm.b_cond("lt", "pi_row_loop")

    # Deflate mean and normalize L2 of v_next, then swap v <-> v_next
    asm.mov(0, 20)
    asm.mov(1, 21)
    asm.bl("_deflate_norm")
    asm.mov(0, 19)
    asm.mov(19, 20)
    asm.mov(20, 0)

    asm.subs_imm(27, 27, 1)
    asm.b_cond("ne", "pi_iter_loop")

    # =========================================================================
    # 11. Final standardization: eci[i] = (v[i] - mean(v)) / std(v)
    #     where std(v) = sqrt(sum((v[i] - mean)^2) / R) (NumPy v.std())
    # =========================================================================
    # Pass 1: mean = sum(v) / R
    asm.mov(2, 19)
    asm.movi_2d_zero(0)
    asm.lsr_imm(3, 21, 1)
    asm.cbz(3, "std_sum_tail")
    asm.label("std_sum_loop")
    asm.ldr_q_post(1, 2, 16)
    asm.fadd_2d(0, 0, 1)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "std_sum_loop")
    asm.label("std_sum_tail")
    asm.faddp_d(0, 0)
    asm.movz(4, 1)
    asm.and_reg(4, 21, 4)
    asm.cbz(4, "std_sum_done")
    asm.ldr_d(1, 2, 0)
    asm.fadd_d(0, 0, 1)
    asm.label("std_sum_done")
    asm.ldr_d(8, SP, SLOT_R_F64)  # d8 = float64(R)
    asm.fdiv_d(9, 0, 8)  # d9 = mean
    asm.dup_2d_elem0(3, 9)  # v3 = [mean, mean]

    # Pass 2: v[i] -= mean, accumulate sum_sq
    asm.mov(2, 19)
    asm.movi_2d_zero(0)
    asm.lsr_imm(3, 21, 1)
    asm.cbz(3, "std_var_tail")
    asm.label("std_var_loop")
    asm.ldr_q(1, 2, 0)
    asm.fsub_2d(1, 1, 3)
    asm.str_q_post(1, 2, 16)
    asm.fmla_2d(0, 1, 1)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "std_var_loop")
    asm.label("std_var_tail")
    asm.faddp_d(0, 0)
    asm.movz(4, 1)
    asm.and_reg(4, 21, 4)
    asm.cbz(4, "std_var_done")
    asm.ldr_d(1, 2, 0)
    asm.fsub_d(1, 1, 9)
    asm.str_d(1, 2, 0)
    asm.fmadd_d(0, 1, 1, 0)

    asm.label("std_var_done")
    asm.fdiv_d(0, 0, 8)  # var = sum_sq / R
    asm.fsqrt_d(10, 0)  # d10 = std
    asm.fcmp_d_zero(10)
    asm.b_cond("le", "std_done")
    asm.dup_2d_elem0(3, 10)  # v3 = [std, std]

    # Pass 3: v[i] /= std
    asm.mov(2, 19)
    asm.lsr_imm(3, 21, 1)
    asm.cbz(3, "std_div_tail")
    asm.label("std_div_loop")
    asm.ldr_q(1, 2, 0)
    asm.fdiv_2d(1, 1, 3)
    asm.str_q_post(1, 2, 16)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "std_div_loop")
    asm.label("std_div_tail")
    asm.movz(4, 1)
    asm.and_reg(4, 21, 4)
    asm.cbz(4, "std_done")
    asm.ldr_d(1, 2, 0)
    asm.fdiv_d(1, 1, 10)
    asm.str_d(1, 2, 0)
    asm.label("std_done")

    # =========================================================================
    # 12. Print parseable stdout via _print_u64 and _print_f64
    # =========================================================================
    _emit_write_rodata(asm, "str_r", 2)
    asm.mov(0, 21)
    asm.bl("_print_u64")
    _emit_write_rodata(asm, "str_nl", 1)

    _emit_write_rodata(asm, "str_c", 2)
    asm.mov(0, 22)
    asm.bl("_print_u64")
    _emit_write_rodata(asm, "str_nl", 1)

    _emit_write_rodata(asm, "str_active", 11)
    asm.mov(0, 25)
    asm.bl("_print_u64")
    _emit_write_rodata(asm, "str_nl", 1)

    # Loop i = 0..R-1 printing "ECI_<i>=<eci[i]>\n"
    asm.movz(20, 0)  # x20 = i (callee-saved across print calls)
    asm.label("print_eci_loop")
    _emit_write_rodata(asm, "str_eci", 4)
    asm.mov(0, 20)
    asm.bl("_print_u64")
    _emit_write_rodata(asm, "str_eq", 1)
    asm.ldr_d_reg_lsl3(0, 19, 20)  # d0 = eci[i]
    asm.bl("_print_f64")
    _emit_write_rodata(asm, "str_nl", 1)
    asm.add_imm(20, 20, 1)
    asm.cmp(20, 21)
    asm.b_cond("lt", "print_eci_loop")

    emit_exit(asm, 0)

    # =========================================================================
    # Subroutines
    # =========================================================================
    _emit_deflate_norm_subroutine(asm, "_deflate_norm")
    emit_print_u64_subroutine(asm, "_print_u64")
    emit_print_f64_subroutine(asm, "_print_f64")

    machine_bytes, code_len = asm.assemble()
    return emit_macho_arm64(machine_bytes, code_len, out_path, identifier="silicon_eci")


if __name__ == "__main__":
    default_out = pathlib.Path(__file__).resolve().parent.parent / "build" / "silicon_eci"
    meta = build_eci_binary(default_out)
    print(
        f"Built {meta['binary']}: {meta['total_bytes']} bytes "
        f"({meta['instruction_count']} instructions, {meta['code_bytes']} B code, "
        f"{meta['rodata_bytes']} B rodata)"
    )
