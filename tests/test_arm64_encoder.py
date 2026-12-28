"""Hardware verification tests for raw ARM64 & NEON 128-bit FP64 machine-code encoding."""

from __future__ import annotations

import pathlib
import subprocess

import pytest

from silicon.arm64 import FP, LR, SP, XZR, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    emit_exit,
    emit_print_f64_subroutine,
    emit_print_newline,
)


def test_arm64_encoder_disassembles_cleanly(tmp_path: pathlib.Path) -> None:
    asm = Arm64Asm()
    asm.add_f64_const("lit_d", 3.141592653589793)
    asm.add_f64x2_const("lit_q", 1.0, 2.0)
    asm.add_rodata("lit_str", b"hi\n", align=4)

    # Integer moves, immediates & ALU
    asm.movz(0, 42)
    asm.movk(0, 0x1234, 16)
    asm.movn(1, 0)
    asm.mov_imm64(2, 0x1234_5678_9ABC_DEF0)
    asm.mov(3, 2)
    asm.mov(4, SP)
    asm.mov(5, XZR)
    asm.add_imm(6, SP, 16)
    asm.sub_imm(7, SP, 16)
    asm.subs_imm(8, 6, 8)
    asm.cmp_imm(6, 0)
    asm.add(1, 0, 0, shift_lsl=2)
    asm.sub(2, 1, 0)
    asm.subs(3, 2, 1)
    asm.cmp(2, 1)
    asm.mul(3, 1, 2)
    asm.madd(4, 1, 2, 3)
    asm.msub(5, 1, 2, 3)
    asm.udiv(4, 3, 2)
    asm.sdiv(5, 3, 2)
    asm.and_reg(6, 4, 5)
    asm.orr_reg(7, 4, 5)
    asm.eor_reg(8, 4, 5, shift_lsl=1)
    asm.lsl_imm(9, 8, 3)
    asm.lsr_imm(10, 9, 2)
    asm.ror_imm(5, 4, 7)
    asm.neg(11, 10)
    asm.csel(1, 2, 1, "gt")
    asm.cset(8, "ge")

    # Memory ops (integer, FP64 scalar, NEON Q)
    asm.ldr(12, SP, 8)
    asm.str(12, SP, 8)
    asm.ldr_reg_lsl3(12, 6, 7)
    asm.str_reg_lsl3(12, 6, 7)
    asm.ldrb(13, 6, 1)
    asm.strb(13, 6, 1)
    asm.strb_post(13, 6, 1)
    asm.stp_pre(FP, LR, SP, -16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ldr_d(0, 6, 8)
    asm.str_d(0, 6, 8)
    asm.ldr_d_post(1, 6, 8)
    asm.str_d_post(1, 6, 8)
    asm.ldr_d_reg_lsl3(2, 6, 7)
    asm.str_d_reg_lsl3(2, 6, 7)
    asm.ldr_q(0, 6, 0)
    asm.str_q(0, 6, 16)
    asm.ldr_q_post(1, 6, 16)
    asm.str_q_post(1, 6, 16)

    # Scalar FP64 & conversions
    asm.fmov_d_x(0, 1)
    asm.fmov_x_d(1, 0)
    asm.fmov_d(2, 0)
    asm.fmov_d_imm8(7, 0x80)
    asm.scvtf_d_x(3, 1)
    asm.ucvtf_d_x(4, 1)
    asm.fcvtzs_x_d(2, 3)
    asm.fcvtzu_x_d(3, 4)
    asm.fcvtns_x_d(4, 3)
    asm.fcvtms_x_d(2, 3)
    asm.fadd_d(5, 3, 4)
    asm.fsub_d(6, 5, 4)
    asm.fmul_d(7, 5, 6)
    asm.fdiv_d(8, 7, 6)
    asm.fmadd_d(9, 5, 6, 7)
    asm.fmsub_d(10, 5, 6, 7)
    asm.fsqrt_d(11, 10)
    asm.fabs_d(12, 11)
    asm.fneg_d(13, 12)
    asm.fcmp_d(0, 1)
    asm.fcmp_d_zero(0)
    asm.fccmp_d(1, 2, 0x2, "gt")
    asm.fcsel_d(3, 4, 3, "gt")

    # NEON 128-bit FP64 SIMD
    asm.movi_2d_zero(7)
    asm.mov_v16b(8, 0)
    asm.dup_2d_elem0(1, 0)
    asm.dup_2d_elem1(2, 0)
    asm.fadd_2d(2, 0, 1)
    asm.fsub_2d(3, 2, 1)
    asm.fmul_2d(3, 2, 1)
    asm.fdiv_2d(4, 3, 1)
    asm.fmla_2d(4, 2, 3)
    asm.fsqrt_2d(5, 4)
    asm.faddp_d(6, 5)
    asm.ins_d_from_d0(5, 1, 6)
    asm.umov_x_d1(14, 5)

    # PC-relative & control flow
    asm.adr(15, "lit_str")
    asm.ldr_d_lit(14, "lit_d")
    asm.ldr_q_lit(15, "lit_q")
    asm.cbz(0, "target_lbl")
    asm.cbnz(1, "target_lbl")
    asm.b_cond("ne", "target_lbl")
    asm.bl("helper_fn")
    asm.b("target_lbl")
    asm.label("helper_fn")
    asm.nop()
    asm.ret()
    asm.label("target_lbl")
    asm.movz(0, 0)
    asm.movz(16, 1)
    asm.svc(0x80)

    raw, code_len = asm.assemble()
    out_bin = tmp_path / "arm64_probe"
    emit_macho_arm64(raw, code_len, out_bin, identifier="arm64_probe")

    proc = subprocess.run(["otool", "-tv", str(out_bin)], capture_output=True, text=True, check=True)
    disasm = proc.stdout.lower()

    assert "unknown" not in disasm
    assert ".long" not in disasm
    assert "udf" not in disasm

    expected_fragments = [
        "mov\tx0, #0x2a",
        "movk\tx0, #0x1234, lsl #16",
        "mov\tx4, sp",
        "mov\tx5, xzr",
        "add\tx1, x0, x0, lsl #2",
        "sub\tx2, x1, x0",
        "mul\tx3, x1, x2",
        "madd\tx4, x1, x2, x3",
        "msub\tx5, x1, x2, x3",
        "udiv\tx4, x3, x2",
        "sdiv\tx5, x3, x2",
        "ror\tx5, x4, #0x7",
        "ldr\tq0, [x6]",
        "movi.2d\tv7, #0000000000000000",
        "mov.16b\tv8, v0",
        "dup.2d\tv1, v0[0]",
        "dup.2d\tv2, v0[1]",
        "fadd.2d\tv2, v0, v1",
        "fsub.2d\tv3, v2, v1",
        "fmul.2d\tv3, v2, v1",
        "fdiv.2d\tv4, v3, v1",
        "fmla.2d\tv4, v2, v3",
        "fsqrt.2d\tv5, v4",
        "faddp.2d\td6, v5",
        "fccmp\td1, d2, #0x2, gt",
        "fcsel\td3, d4, d3, gt",
        "csel\tx1, x2, x1, gt",
        "cset\tx8, ge",
        "fcvtzs\tx2, d3",
        "fcvtzu\tx3, d4",
        "fcvtns\tx4, d3",
        "fcvtms\tx2, d3",
        "fmov\td7, #-2.00000000",
        "svc\t#0x80",
    ]
    for frag in expected_fragments:
        assert frag in disasm, f"Missing expected disassembly '{frag}' in:\n{proc.stdout}"


def test_sp_xzr_disambiguation(tmp_path: pathlib.Path) -> None:
    """Verify XZR and SP never alias to each other and invalid slots raise ValueError."""
    assert SP != XZR
    asm = Arm64Asm()
    asm.mov(5, XZR)  # must emit ORR x5, xzr, xzr -> mov x5, xzr
    asm.mov(6, SP)  # must emit ADD x6, sp, #0 -> mov x6, sp
    asm.mov(XZR, 5)  # must emit ORR xzr, xzr, x5 (never touches SP)
    asm.movz(0, 0)
    asm.movz(16, 1)
    asm.svc(0x80)

    assert asm.words[0] == 0xAA1F03E5
    assert asm.words[1] == 0x910003E6
    assert asm.words[2] == 0xAA0503FF

    raw, code_len = asm.assemble()
    out_bin = tmp_path / "sp_xzr_probe"
    emit_macho_arm64(raw, code_len, out_bin, identifier="sp_xzr_probe")
    disasm = subprocess.run(
        ["otool", "-tv", str(out_bin)], capture_output=True, text=True, check=True
    ).stdout.lower()
    assert "mov\tx5, xzr" in disasm
    assert "mov\tx6, sp" in disasm
    assert "mov\tx5, sp" not in disasm

    # Negative validation tests
    bad = Arm64Asm()
    with pytest.raises(ValueError):
        bad.mov(SP, XZR)
    with pytest.raises(ValueError):
        bad.mov(XZR, SP)
    with pytest.raises(ValueError):
        bad.mov(5, 31)
    with pytest.raises(ValueError):
        bad.add(SP, 0, 1)
    with pytest.raises(ValueError):
        bad.cmp_imm(XZR, 0)
    with pytest.raises(ValueError):
        bad.ldr(0, XZR, 0)
    with pytest.raises(ValueError):
        bad.dup_2d_elem(0, 1, 2)
    with pytest.raises(ValueError):
        bad.movz(0, 1, shift=8)


def test_print_f64_large_magnitude_and_special_values(tmp_path: pathlib.Path) -> None:
    """Execute emitted _print_f64 on Apple Silicon across normal, huge, negative-zero, NaN, and Inf."""
    cases = [
        ("zero", 0.0, "0.000000000"),
        ("neg_zero", -0.0, "0.000000000"),
        ("tiny_neg", -1e-12, "0.000000000"),
        ("carry_up", 1.9999999999, "2.000000000"),
        ("neg_carry", -1.9999999999, "-2.000000000"),
        ("normal_neg", -123.456789123, "-123.456789123"),
        ("tss_665e14", 665_000_000_000_000.125, "665000000000000.125000000"),
        ("huge_neg_1e17", -100_000_000_000_000_000.0, "-100000000000000000.000000000"),
        ("nan_val", float("nan"), "nan"),
        ("pos_inf", float("inf"), "inf"),
        ("neg_inf", float("-inf"), "-inf"),
        ("ovf_pos", 1e25, "inf"),
        ("ovf_neg", -1e25, "-inf"),
    ]
    asm = Arm64Asm()
    for idx, (name, val, _) in enumerate(cases):
        asm.add_f64_const(f"c_{name}", val)
        asm.ldr_d_lit(0, f"c_{name}")
        asm.bl("_print_f64")
        emit_print_newline(asm, f"nl_{idx}")
    emit_exit(asm, 0)
    emit_print_f64_subroutine(asm, "_print_f64")

    raw, code_len = asm.assemble()
    out_bin = tmp_path / "print_f64_probe"
    emit_macho_arm64(raw, code_len, out_bin, identifier="print_f64_probe")

    proc = subprocess.run([str(out_bin)], capture_output=True, text=True, check=True)
    got_lines = proc.stdout.splitlines()
    expected_lines = [exp for _, _, exp in cases]
    assert got_lines == expected_lines
