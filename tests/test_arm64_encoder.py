"""Hardware verification tests for raw ARM64 & NEON 128-bit FP64 machine-code encoding."""

from __future__ import annotations

import pathlib
import subprocess

from silicon.arm64 import Arm64Asm
from silicon.macho import emit_macho_arm64


def test_arm64_encoder_disassembles_cleanly(tmp_path: pathlib.Path) -> None:
    asm = Arm64Asm()
    asm.movz(0, 42)
    asm.add(1, 0, 0)
    asm.sub(2, 1, 0)
    asm.mul(3, 1, 2)
    asm.udiv(4, 3, 2)
    asm.ror_imm(5, 4, 7)
    asm.ldr_q(0, 6, 0)
    asm.movi_2d_zero(7)
    asm.mov_v16b(8, 0)
    asm.dup_2d_elem0(1, 0)
    asm.fadd_2d(2, 0, 1)
    asm.fmul_2d(3, 2, 1)
    asm.fmla_2d(4, 2, 3)
    asm.fsqrt_2d(5, 4)
    asm.faddp_d(6, 5)
    asm.fcmp_d(0, 1)
    asm.fccmp_d(1, 2, 0x2, "gt")
    asm.fcsel_d(3, 4, 3, "gt")
    asm.csel(1, 2, 1, "gt")
    asm.cset(8, "ge")
    asm.fcvtms_x_d(2, 3)
    asm.fmov_d_imm8(7, 0x80)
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
        "add\tx1, x0, x0",
        "sub\tx2, x1, x0",
        "mul\tx3, x1, x2",
        "udiv\tx4, x3, x2",
        "ror\tx5, x4, #0x7",
        "ldr\tq0, [x6]",
        "movi.2d\tv7, #0000000000000000",
        "mov.16b\tv8, v0",
        "dup.2d\tv1, v0[0]",
        "fadd.2d\tv2, v0, v1",
        "fmul.2d\tv3, v2, v1",
        "fmla.2d\tv4, v2, v3",
        "fsqrt.2d\tv5, v4",
        "faddp.2d\td6, v5",
        "fccmp\td1, d2, #0x2, gt",
        "fcsel\td3, d4, d3, gt",
        "csel\tx1, x2, x1, gt",
        "cset\tx8, ge",
        "fcvtms\tx2, d3",
        "fmov\td7, #-2.00000000",
        "svc\t#0x80",
    ]
    for frag in expected_fragments:
        assert frag in disasm, f"Missing expected disassembly '{frag}' in:\n{proc.stdout}"
