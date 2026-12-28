"""Reusable raw ARM64 machine-code runtime routines (zero libc, zero printf, zero libm).

All OS interaction uses direct XNU kernel traps (`svc #0x80`):
  - SYS_exit (1), SYS_read (3), SYS_write (4), SYS_open (5), SYS_close (6),
    SYS_mmap (197), SYS_fstat64 (339)

Portability note: Raw BSD syscall numbers via `svc #0x80` are private, unsupported
Apple XNU ABI (Apple officially supports only `libSystem.B.dylib` wrappers). This is
intentional for a zero-`libc` bare-silicon experiment and is not guaranteed stable
across future macOS major releases.
"""

from __future__ import annotations

from silicon.arm64 import FP, LR, SP, Arm64Asm

# macOS arm64 XNU BSD syscall numbers (passed in X16 before `svc #0x80`)
SYS_EXIT = 1
SYS_READ = 3
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MMAP = 197
SYS_FSTAT64 = 339  # struct stat (144 B); st_size is int64 at byte offset 96

# macOS arm64 struct stat layout for SYS_fstat64
STAT64_SIZE = 144
STAT64_ST_SIZE_OFF = 96

# mmap flags on macOS arm64
PROT_READ = 1
PROT_WRITE = 2
MAP_PRIVATE = 0x0002
MAP_ANON = 0x1000


def emit_exit(asm: Arm64Asm, code: int = 0) -> None:
    asm.movz(0, code)
    asm.movz(16, SYS_EXIT)
    asm.svc(0x80)


def emit_write_literal(asm: Arm64Asm, label: str, text: bytes) -> None:
    """Emit raw SYS_write(1, text, len(text)) using rodata literal."""
    asm.add_rodata(label, text, align=4)
    asm.movz(0, 1)
    asm.adr(1, label)
    asm.mov_imm64(2, len(text))
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)


def emit_mmap_anon(asm: Arm64Asm, size_reg: int, dst_reg: int) -> None:
    """Allocate anonymous RW virtual memory directly from XNU via SYS_mmap (no malloc!).

    Clobbers x0-x5, x16. Result pointer placed in dst_reg.
    """
    asm.movz(0, 0)  # addr = NULL
    if size_reg != 1:
        asm.mov(1, size_reg)  # len
    asm.movz(2, PROT_READ | PROT_WRITE)  # prot = PROT_READ | PROT_WRITE
    asm.movz(3, MAP_PRIVATE | MAP_ANON)  # flags = MAP_PRIVATE | MAP_ANON
    asm.movn(4, 0)  # fd = -1
    asm.movz(5, 0)  # offset = 0
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    if dst_reg != 0:
        asm.mov(dst_reg, 0)


def emit_print_f64_subroutine(asm: Arm64Asm, fn_label: str = "_print_f64") -> None:
    """Emit standalone raw ARM64 subroutine printing D0 as `[-]INT.FFFFFFFFF` (9 decimals) to stdout.

    Zero libc, zero snprintf! Splits `floor(|x|)` and fractional part separately so exact
    decimal formatting covers `|x| < 1.8e19`, emits `nan` / `inf` / `-inf` for non-finite
    or out-of-range values, and suppresses `-0.000000000` after rounding.
    Preserves callee-saved registers x19-x28, d8-d15, FP/LR; clobbers x0-x16, d0-d3.
    """
    scale_lbl = f"{fn_label}_scale1e9"
    half_lbl = f"{fn_label}_half"
    max_lbl = f"{fn_label}_max_u64"
    nan_lbl = f"{fn_label}_str_nan"
    inf_lbl = f"{fn_label}_str_inf"
    ninf_lbl = f"{fn_label}_str_ninf"

    asm.add_f64_const(scale_lbl, 1_000_000_000.0)
    asm.add_f64_const(half_lbl, 0.5)
    # 1.8e19 < 2^64 - 1, ensuring fcvtzu + carry never overflows uint64
    asm.add_f64_const(max_lbl, 18_000_000_000_000_000_000.0)
    asm.add_rodata(nan_lbl, b"nan", align=4)
    asm.add_rodata(inf_lbl, b"inf", align=4)
    asm.add_rodata(ninf_lbl, b"-inf", align=4)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 64)  # 64-byte stack string buffer at SP

    # 1. NaN guard: fcmp d0, d0 sets V=1 (vs) iff d0 is NaN
    asm.fcmp_d(0, 0)
    asm.b_cond("vs", f"{fn_label}_nan")

    # 2. Handle sign: if d0 < 0.0, set x9 = 1 and negate d0 (-0.0 compares equal to 0.0 -> ge)
    asm.movz(9, 0)
    asm.fcmp_d_zero(0)
    non_neg = f"{fn_label}_nonneg"
    asm.b_cond("ge", non_neg)
    asm.movz(9, 1)
    asm.fneg_d(0, 0)
    asm.label(non_neg)

    # 3. Infinity / uint64 overflow guard (|d0| >= 1.8e19 -> print inf / -inf)
    asm.ldr_d_lit(1, max_lbl)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", f"{fn_label}_inf")

    # 4. Split integer part (x11 = trunc(|d0|)) and fractional part (d0 - (double)x11)
    asm.fcvtzu_x_d(11, 0)  # x11 = uint64 integer part (exact up to 1.8e19)
    asm.ucvtf_d_x(3, 11)  # d3 = (double)x11 (exact for all IEEE-754 doubles < 1.8e19)
    asm.fsub_d(0, 0, 3)  # d0 = exact fractional part in [0.0, 1.0)
    asm.ldr_d_lit(1, scale_lbl)
    asm.ldr_d_lit(2, half_lbl)
    asm.fmadd_d(0, 0, 1, 2)  # d0 = frac * 1e9 + 0.5
    asm.fcvtzu_x_d(12, 0)  # x12 = rounded fractional digits in [0, 1_000_000_000]

    # Propagate carry if fractional part rounded up to 1_000_000_000
    asm.mov_imm64(13, 1_000_000_000)
    asm.cmp(12, 13)
    no_carry = f"{fn_label}_no_carry"
    asm.b_cond("lt", no_carry)
    asm.sub(12, 12, 13)
    asm.add_imm(11, 11, 1)
    asm.label(no_carry)

    # Suppress "-0.000000000" when both integer and rounded fractional parts are zero
    asm.orr_reg(6, 11, 12)
    keep_sign = f"{fn_label}_keep_sign"
    asm.cbnz(6, keep_sign)
    asm.movz(9, 0)
    asm.label(keep_sign)

    # Write backwards from SP + 63
    asm.add_imm(14, SP, 63)  # x14 = cursor (end of buffer)
    asm.movz(15, 10)  # divisor 10

    # Emit exactly 9 fractional digits
    asm.movz(8, 9)
    frac_loop = f"{fn_label}_frac_loop"
    asm.label(frac_loop)
    asm.udiv(6, 12, 15)  # q = frac / 10
    asm.msub(7, 6, 15, 12)  # r = frac - q * 10
    asm.add_imm(7, 7, 48)  # ASCII '0' + r
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(12, 6)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", frac_loop)

    # Decimal point '.' (ASCII 46)
    asm.movz(7, 46)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)

    # Emit integer digits (at least one '0')
    int_loop = f"{fn_label}_int_loop"
    asm.label(int_loop)
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(11, 6)
    asm.cbnz(11, int_loop)

    # Optional minus sign '-' (ASCII 45)
    no_minus = f"{fn_label}_no_minus"
    asm.cbz(9, no_minus)
    asm.movz(7, 45)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.label(no_minus)

    # SYS_write(1, x14, (SP + 63) - x14)
    asm.add_imm(2, SP, 63)
    asm.sub(2, 2, 14)
    asm.mov(1, 14)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b(f"{fn_label}_ret")

    # Non-finite / overflow handlers
    asm.label(f"{fn_label}_nan")
    asm.movz(0, 1)
    asm.adr(1, nan_lbl)
    asm.movz(2, 3)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b(f"{fn_label}_ret")

    asm.label(f"{fn_label}_inf")
    asm.cbnz(9, f"{fn_label}_ninf")
    asm.movz(0, 1)
    asm.adr(1, inf_lbl)
    asm.movz(2, 3)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b(f"{fn_label}_ret")

    asm.label(f"{fn_label}_ninf")
    asm.movz(0, 1)
    asm.adr(1, ninf_lbl)
    asm.movz(2, 4)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)

    asm.label(f"{fn_label}_ret")
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_print_u64_subroutine(asm: Arm64Asm, fn_label: str = "_print_u64") -> None:
    """Emit standalone raw ARM64 subroutine printing unsigned X0 in decimal to stdout."""
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 32)
    asm.mov(11, 0)
    asm.add_imm(14, SP, 31)
    asm.movz(15, 10)
    loop = f"{fn_label}_loop"
    asm.label(loop)
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(11, 6)
    asm.cbnz(11, loop)
    asm.add_imm(2, SP, 31)
    asm.sub(2, 2, 14)
    asm.mov(1, 14)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 32)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_print_newline(asm: Arm64Asm, lbl: str | None = None) -> None:
    name = lbl or f"_nl_{asm.pc_offset}"
    emit_write_literal(asm, name, b"\n")
