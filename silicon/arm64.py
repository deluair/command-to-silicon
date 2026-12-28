"""Pure raw ARM64 (AArch64) & NEON 128-bit FP64 SIMD machine-code instruction encoder.

Zero external compiler, zero assembler, zero linker: emits raw 32-bit little-endian
AArch64 instruction words directly with two-pass branch/ADR label resolution.
"""

from __future__ import annotations

import struct
from typing import Callable


class _SpecialReg:
    """Distinct sentinel for AArch64 register 31 (SP vs XZR) to prevent silent aliasing."""

    __slots__ = ("name", "index")

    def __init__(self, name: str, index: int = 31) -> None:
        self.name = name
        self.index = index

    def __repr__(self) -> str:
        return self.name


RegGP = int | _SpecialReg

# Register constants (distinct objects so SP != XZR)
XZR = _SpecialReg("XZR", 31)
SP = _SpecialReg("SP", 31)
FP = 29
LR = 30

# Condition codes (ARM64)
COND = {
    "eq": 0x0,
    "ne": 0x1,
    "cs": 0x2,
    "hs": 0x2,
    "cc": 0x3,
    "lo": 0x3,
    "mi": 0x4,
    "pl": 0x5,
    "vs": 0x6,
    "vc": 0x7,
    "hi": 0x8,
    "ls": 0x9,
    "ge": 0xA,
    "lt": 0xB,
    "gt": 0xC,
    "le": 0xD,
    "al": 0xE,
}


def _check_gp(r: RegGP) -> int:
    """Validate general-purpose integer register (X0..X30 or XZR); reject SP and raw 31."""
    if r is XZR:
        return 31
    if r is SP:
        raise ValueError("SP is not valid in a general-purpose/XZR operand slot")
    if isinstance(r, bool) or not isinstance(r, int):
        raise ValueError(f"Invalid general-purpose register {r!r}")
    if r == 31:
        raise ValueError("Ambiguous register 31; pass XZR or SP explicitly")
    if not (0 <= r <= 30):
        raise ValueError(f"Invalid general-purpose register index {r}")
    return r


def _check_sp(r: RegGP) -> int:
    """Validate base/stack-pointer register (X0..X30 or SP); reject XZR and raw 31."""
    if r is SP:
        return 31
    if r is XZR:
        raise ValueError("XZR is not valid in a stack-pointer/base operand slot")
    if isinstance(r, bool) or not isinstance(r, int):
        raise ValueError(f"Invalid base/SP register {r!r}")
    if r == 31:
        raise ValueError("Ambiguous register 31; pass SP explicitly")
    if not (0 <= r <= 30):
        raise ValueError(f"Invalid base/SP register index {r}")
    return r


def _check_vec(r: int) -> int:
    """Validate FP64/NEON register index (V0..V31 / D0..D31 / Q0..Q31)."""
    if isinstance(r, bool) or not isinstance(r, int) or not (0 <= r <= 31):
        raise ValueError(f"Invalid FP/NEON register index {r!r}")
    return r


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


class Arm64Asm:
    """Two-pass raw 32-bit AArch64 machine-code builder."""

    def __init__(self) -> None:
        self.words: list[int] = []
        self.labels: dict[str, int] = {}
        self._fixups: list[tuple[int, str, Callable[[int], int]]] = []
        self.rodata: bytearray = bytearray()
        self._rodata_labels: dict[str, int] = {}

    @property
    def pc_offset(self) -> int:
        return len(self.words) * 4

    def emit(self, word: int) -> None:
        self.words.append(word & 0xFFFFFFFF)

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate label: {name}")
        self.labels[name] = len(self.words) * 4

    def add_rodata(self, name: str, data: bytes, align: int = 8) -> str:
        """Append immutable data (strings, FP64 constants) placed immediately after code."""
        if name in self._rodata_labels:
            raise ValueError(f"Duplicate rodata label: {name}")
        _require(align > 0 and (align & (align - 1)) == 0, f"align must be power of two, got {align}")
        pad = (align - (len(self.rodata) % align)) % align
        self.rodata.extend(b"\x00" * pad)
        self._rodata_labels[name] = len(self.rodata)
        self.rodata.extend(data)
        return name

    def add_f64_const(self, name: str, val: float) -> str:
        return self.add_rodata(name, struct.pack("<d", val), align=8)

    def add_f64x2_const(self, name: str, v0: float, v1: float | None = None) -> str:
        if v1 is None:
            v1 = v0
        return self.add_rodata(name, struct.pack("<dd", v0, v1), align=16)

    def add_u64_const(self, name: str, val: int) -> str:
        return self.add_rodata(name, struct.pack("<Q", val & 0xFFFFFFFFFFFFFFFF), align=8)

    # ---------------- Integer Moves & Immediates ----------------

    def movz(self, rd: RegGP, imm16: int, shift: int = 0) -> None:
        _require(shift in (0, 16, 32, 48), f"Invalid shift {shift}; expected 0, 16, 32, or 48")
        _require(0 <= imm16 <= 0xFFFF, f"imm16 out of range: {imm16}")
        hw = shift // 16
        self.emit(0xD2800000 | (hw << 21) | (imm16 << 5) | _check_gp(rd))

    def movk(self, rd: RegGP, imm16: int, shift: int = 0) -> None:
        _require(shift in (0, 16, 32, 48), f"Invalid shift {shift}; expected 0, 16, 32, or 48")
        _require(0 <= imm16 <= 0xFFFF, f"imm16 out of range: {imm16}")
        hw = shift // 16
        self.emit(0xF2800000 | (hw << 21) | (imm16 << 5) | _check_gp(rd))

    def movn(self, rd: RegGP, imm16: int, shift: int = 0) -> None:
        _require(shift in (0, 16, 32, 48), f"Invalid shift {shift}; expected 0, 16, 32, or 48")
        _require(0 <= imm16 <= 0xFFFF, f"imm16 out of range: {imm16}")
        hw = shift // 16
        self.emit(0x92800000 | (hw << 21) | (imm16 << 5) | _check_gp(rd))

    def mov_imm64(self, rd: RegGP, val: int) -> None:
        """Load any 64-bit integer constant in 1-4 instructions."""
        u = val & 0xFFFFFFFFFFFFFFFF
        if u == 0:
            self.movz(rd, 0, 0)
            return
        chunks = [(u >> s) & 0xFFFF for s in (0, 16, 32, 48)]
        first = True
        for idx, c in enumerate(chunks):
            if c != 0:
                if first:
                    self.movz(rd, c, idx * 16)
                    first = False
                else:
                    self.movk(rd, c, idx * 16)

    def mov(self, rd: RegGP, rm: RegGP) -> None:
        """64-bit register move (ORR Xd, XZR, Xm; or ADD Xd, Xm, #0 if SP involved)."""
        if rd is SP or rm is SP:
            if rd is XZR or rm is XZR:
                raise ValueError("Cannot mov directly between SP and XZR")
            self.add_imm(rd, rm, 0)
        else:
            self.emit(0xAA0003E0 | (_check_gp(rm) << 16) | _check_gp(rd))

    # ---------------- Integer ALU & Shifts ----------------

    def add_imm(self, rd: RegGP, rn: RegGP, imm12: int, shift12: bool = False) -> None:
        _require(0 <= imm12 < 4096, f"imm12 out of range: {imm12}")
        sh = 1 if shift12 else 0
        self.emit(0x91000000 | (sh << 22) | (imm12 << 10) | (_check_sp(rn) << 5) | _check_sp(rd))

    def sub_imm(self, rd: RegGP, rn: RegGP, imm12: int, shift12: bool = False) -> None:
        _require(0 <= imm12 < 4096, f"imm12 out of range: {imm12}")
        sh = 1 if shift12 else 0
        self.emit(0xD1000000 | (sh << 22) | (imm12 << 10) | (_check_sp(rn) << 5) | _check_sp(rd))

    def subs_imm(self, rd: RegGP, rn: RegGP, imm12: int) -> None:
        _require(0 <= imm12 < 4096, f"imm12 out of range: {imm12}")
        self.emit(0xF1000000 | (imm12 << 10) | (_check_sp(rn) << 5) | _check_gp(rd))

    def cmp_imm(self, rn: RegGP, imm12: int) -> None:
        self.subs_imm(XZR, rn, imm12)

    def add(self, rd: RegGP, rn: RegGP, rm: RegGP, shift_lsl: int = 0) -> None:
        _require(0 <= shift_lsl < 64, f"shift_lsl out of range: {shift_lsl}")
        w = 0x8B000000 | (_check_gp(rm) << 16) | (shift_lsl << 10) | (_check_gp(rn) << 5) | _check_gp(rd)
        self.emit(w)

    def sub(self, rd: RegGP, rn: RegGP, rm: RegGP, shift_lsl: int = 0) -> None:
        _require(0 <= shift_lsl < 64, f"shift_lsl out of range: {shift_lsl}")
        w = 0xCB000000 | (_check_gp(rm) << 16) | (shift_lsl << 10) | (_check_gp(rn) << 5) | _check_gp(rd)
        self.emit(w)

    def subs(self, rd: RegGP, rn: RegGP, rm: RegGP) -> None:
        self.emit(0xEB000000 | (_check_gp(rm) << 16) | (_check_gp(rn) << 5) | _check_gp(rd))

    def cmp(self, rn: RegGP, rm: RegGP) -> None:
        self.subs(XZR, rn, rm)

    def mul(self, rd: RegGP, rn: RegGP, rm: RegGP) -> None:
        # MADD Xd, Xn, Xm, XZR
        self.emit(0x9B007C00 | (_check_gp(rm) << 16) | (_check_gp(rn) << 5) | _check_gp(rd))

    def madd(self, rd: RegGP, rn: RegGP, rm: RegGP, ra: RegGP) -> None:
        w = (
            0x9B000000
            | (_check_gp(rm) << 16)
            | (_check_gp(ra) << 10)
            | (_check_gp(rn) << 5)
            | _check_gp(rd)
        )
        self.emit(w)

    def msub(self, rd: RegGP, rn: RegGP, rm: RegGP, ra: RegGP) -> None:
        w = (
            0x9B008000
            | (_check_gp(rm) << 16)
            | (_check_gp(ra) << 10)
            | (_check_gp(rn) << 5)
            | _check_gp(rd)
        )
        self.emit(w)

    def udiv(self, rd: RegGP, rn: RegGP, rm: RegGP) -> None:
        self.emit(0x9AC00800 | (_check_gp(rm) << 16) | (_check_gp(rn) << 5) | _check_gp(rd))

    def sdiv(self, rd: RegGP, rn: RegGP, rm: RegGP) -> None:
        self.emit(0x9AC00C00 | (_check_gp(rm) << 16) | (_check_gp(rn) << 5) | _check_gp(rd))

    def and_reg(self, rd: RegGP, rn: RegGP, rm: RegGP) -> None:
        self.emit(0x8A000000 | (_check_gp(rm) << 16) | (_check_gp(rn) << 5) | _check_gp(rd))

    def orr_reg(self, rd: RegGP, rn: RegGP, rm: RegGP) -> None:
        self.emit(0xAA000000 | (_check_gp(rm) << 16) | (_check_gp(rn) << 5) | _check_gp(rd))

    def eor_reg(self, rd: RegGP, rn: RegGP, rm: RegGP, shift_lsl: int = 0) -> None:
        _require(0 <= shift_lsl < 64, f"shift_lsl out of range: {shift_lsl}")
        w = 0xCA000000 | (_check_gp(rm) << 16) | (shift_lsl << 10) | (_check_gp(rn) << 5) | _check_gp(rd)
        self.emit(w)

    def lsl_imm(self, rd: RegGP, rn: RegGP, shift: int) -> None:
        # UBFM Xd, Xn, #(-shift mod 64), #(63 - shift)
        _require(1 <= shift <= 63, f"lsl shift out of range: {shift}")
        immr = (-shift) & 63
        imms = 63 - shift
        self.emit(0xD3400000 | (immr << 16) | (imms << 10) | (_check_gp(rn) << 5) | _check_gp(rd))

    def lsr_imm(self, rd: RegGP, rn: RegGP, shift: int) -> None:
        # UBFM Xd, Xn, #shift, #63
        _require(1 <= shift <= 63, f"lsr shift out of range: {shift}")
        self.emit(0xD340FC00 | (shift << 16) | (_check_gp(rn) << 5) | _check_gp(rd))

    def ror_imm(self, rd: RegGP, rn: RegGP, shift: int) -> None:
        # EXTR Xd, Xn, Xn, #shift
        _require(0 <= shift <= 63, f"ror shift out of range: {shift}")
        rn_idx = _check_gp(rn)
        self.emit(0x93C00000 | (rn_idx << 16) | (shift << 10) | (rn_idx << 5) | _check_gp(rd))

    def neg(self, rd: RegGP, rm: RegGP) -> None:
        self.sub(rd, XZR, rm)

    def csel(self, rd: RegGP, rn: RegGP, rm: RegGP, cond: str) -> None:
        """CSEL Xd, Xn, Xm, cond (branchless conditional select)."""
        cc = COND[cond.lower()]
        self.emit(0x9A800000 | (_check_gp(rm) << 16) | (cc << 12) | (_check_gp(rn) << 5) | _check_gp(rd))

    def cset(self, rd: RegGP, cond: str) -> None:
        """CSET Xd, cond (CSINC Xd, XZR, XZR, invert(cond))."""
        inv_cc = COND[cond.lower()] ^ 1
        self.emit(0x9A9F07E0 | (inv_cc << 12) | _check_gp(rd))

    # ---------------- Memory (Integer, FP64 Scalar, NEON 128-bit Q) ----------------

    def ldr(self, rt: RegGP, rn: RegGP, imm_bytes: int = 0) -> None:
        _require(
            imm_bytes >= 0 and imm_bytes % 8 == 0 and (imm_bytes // 8) < 4096,
            f"ldr imm_bytes out of range or misaligned: {imm_bytes}",
        )
        self.emit(0xF9400000 | ((imm_bytes // 8) << 10) | (_check_sp(rn) << 5) | _check_gp(rt))

    def str(self, rt: RegGP, rn: RegGP, imm_bytes: int = 0) -> None:
        _require(
            imm_bytes >= 0 and imm_bytes % 8 == 0 and (imm_bytes // 8) < 4096,
            f"str imm_bytes out of range or misaligned: {imm_bytes}",
        )
        self.emit(0xF9000000 | ((imm_bytes // 8) << 10) | (_check_sp(rn) << 5) | _check_gp(rt))

    def ldr_reg_lsl3(self, rt: RegGP, rn: RegGP, rm: RegGP) -> None:
        """LDR Xt, [Xn, Xm, LSL #3]"""
        self.emit(0xF8607800 | (_check_gp(rm) << 16) | (_check_sp(rn) << 5) | _check_gp(rt))

    def str_reg_lsl3(self, rt: RegGP, rn: RegGP, rm: RegGP) -> None:
        """STR Xt, [Xn, Xm, LSL #3]"""
        self.emit(0xF8207800 | (_check_gp(rm) << 16) | (_check_sp(rn) << 5) | _check_gp(rt))

    def ldrb(self, rt: RegGP, rn: RegGP, imm_bytes: int = 0) -> None:
        _require(0 <= imm_bytes < 4096, f"ldrb imm_bytes out of range: {imm_bytes}")
        self.emit(0x39400000 | (imm_bytes << 10) | (_check_sp(rn) << 5) | _check_gp(rt))

    def strb(self, rt: RegGP, rn: RegGP, imm_bytes: int = 0) -> None:
        _require(0 <= imm_bytes < 4096, f"strb imm_bytes out of range: {imm_bytes}")
        self.emit(0x39000000 | (imm_bytes << 10) | (_check_sp(rn) << 5) | _check_gp(rt))

    def strb_post(self, rt: RegGP, rn: RegGP, simm9: int) -> None:
        _require(-256 <= simm9 <= 255, f"strb_post simm9 out of range: {simm9}")
        self.emit(0x38000400 | ((simm9 & 0x1FF) << 12) | (_check_sp(rn) << 5) | _check_gp(rt))

    def stp_pre(self, rt1: RegGP, rt2: RegGP, rn: RegGP, simm_bytes: int) -> None:
        _require(
            simm_bytes % 8 == 0 and -512 <= simm_bytes <= 504,
            f"stp_pre simm_bytes out of range or misaligned: {simm_bytes}",
        )
        imm7 = (simm_bytes // 8) & 0x7F
        w = 0xA9800000 | (imm7 << 15) | (_check_gp(rt2) << 10) | (_check_sp(rn) << 5) | _check_gp(rt1)
        self.emit(w)

    def ldp_post(self, rt1: RegGP, rt2: RegGP, rn: RegGP, simm_bytes: int) -> None:
        _require(
            simm_bytes % 8 == 0 and -512 <= simm_bytes <= 504,
            f"ldp_post simm_bytes out of range or misaligned: {simm_bytes}",
        )
        imm7 = (simm_bytes // 8) & 0x7F
        w = 0xA8C00000 | (imm7 << 15) | (_check_gp(rt2) << 10) | (_check_sp(rn) << 5) | _check_gp(rt1)
        self.emit(w)

    def ldr_d(self, dt: int, rn: RegGP, imm_bytes: int = 0) -> None:
        """LDR Dt, [Xn, #imm] (64-bit FP64 scalar load)."""
        _require(
            imm_bytes >= 0 and imm_bytes % 8 == 0 and (imm_bytes // 8) < 4096,
            f"ldr_d imm_bytes out of range or misaligned: {imm_bytes}",
        )
        self.emit(0xFD400000 | ((imm_bytes // 8) << 10) | (_check_sp(rn) << 5) | _check_vec(dt))

    def str_d(self, dt: int, rn: RegGP, imm_bytes: int = 0) -> None:
        """STR Dt, [Xn, #imm] (64-bit FP64 scalar store)."""
        _require(
            imm_bytes >= 0 and imm_bytes % 8 == 0 and (imm_bytes // 8) < 4096,
            f"str_d imm_bytes out of range or misaligned: {imm_bytes}",
        )
        self.emit(0xFD000000 | ((imm_bytes // 8) << 10) | (_check_sp(rn) << 5) | _check_vec(dt))

    def ldr_d_post(self, dt: int, rn: RegGP, simm9: int) -> None:
        """LDR Dt, [Xn], #simm9"""
        _require(-256 <= simm9 <= 255, f"ldr_d_post simm9 out of range: {simm9}")
        self.emit(0xFC400400 | ((simm9 & 0x1FF) << 12) | (_check_sp(rn) << 5) | _check_vec(dt))

    def str_d_post(self, dt: int, rn: RegGP, simm9: int) -> None:
        """STR Dt, [Xn], #simm9"""
        _require(-256 <= simm9 <= 255, f"str_d_post simm9 out of range: {simm9}")
        self.emit(0xFC000400 | ((simm9 & 0x1FF) << 12) | (_check_sp(rn) << 5) | _check_vec(dt))

    def ldr_d_reg_lsl3(self, dt: int, rn: RegGP, rm: RegGP) -> None:
        """LDR Dt, [Xn, Xm, LSL #3]"""
        self.emit(0xFC607800 | (_check_gp(rm) << 16) | (_check_sp(rn) << 5) | _check_vec(dt))

    def str_d_reg_lsl3(self, dt: int, rn: RegGP, rm: RegGP) -> None:
        """STR Dt, [Xn, Xm, LSL #3]"""
        self.emit(0xFC207800 | (_check_gp(rm) << 16) | (_check_sp(rn) << 5) | _check_vec(dt))

    def ldr_q(self, qt: int, rn: RegGP, imm_bytes: int = 0) -> None:
        """LDR Qt, [Xn, #imm] (128-bit NEON vector load, 2x FP64)."""
        _require(
            imm_bytes >= 0 and imm_bytes % 16 == 0 and (imm_bytes // 16) < 4096,
            f"ldr_q imm_bytes out of range or misaligned: {imm_bytes}",
        )
        self.emit(0x3DC00000 | ((imm_bytes // 16) << 10) | (_check_sp(rn) << 5) | _check_vec(qt))

    def str_q(self, qt: int, rn: RegGP, imm_bytes: int = 0) -> None:
        """STR Qt, [Xn, #imm] (128-bit NEON vector store, 2x FP64)."""
        _require(
            imm_bytes >= 0 and imm_bytes % 16 == 0 and (imm_bytes // 16) < 4096,
            f"str_q imm_bytes out of range or misaligned: {imm_bytes}",
        )
        self.emit(0x3D800000 | ((imm_bytes // 16) << 10) | (_check_sp(rn) << 5) | _check_vec(qt))

    def ldr_q_post(self, qt: int, rn: RegGP, simm9: int) -> None:
        """LDR Qt, [Xn], #simm9 (post-increment 128-bit NEON load)."""
        _require(-256 <= simm9 <= 255, f"ldr_q_post simm9 out of range: {simm9}")
        self.emit(0x3CC00400 | ((simm9 & 0x1FF) << 12) | (_check_sp(rn) << 5) | _check_vec(qt))

    def str_q_post(self, qt: int, rn: RegGP, simm9: int) -> None:
        """STR Qt, [Xn], #simm9 (post-increment 128-bit NEON store)."""
        _require(-256 <= simm9 <= 255, f"str_q_post simm9 out of range: {simm9}")
        self.emit(0x3C800400 | ((simm9 & 0x1FF) << 12) | (_check_sp(rn) << 5) | _check_vec(qt))

    # ---------------- Scalar FP64 (IEEE-754 double) ----------------

    def fmov_d_x(self, dd: int, xn: RegGP) -> None:
        """FMOV Dd, Xn (raw 64-bit bit-copy X -> D)."""
        self.emit(0x9E670000 | (_check_gp(xn) << 5) | _check_vec(dd))

    def fmov_x_d(self, xd: RegGP, dn: int) -> None:
        """FMOV Xd, Dn (raw 64-bit bit-copy D -> X)."""
        self.emit(0x9E660000 | (_check_vec(dn) << 5) | _check_gp(xd))

    def fmov_d(self, dd: int, dn: int) -> None:
        self.emit(0x1E604000 | (_check_vec(dn) << 5) | _check_vec(dd))

    def fmov_d_imm8(self, dd: int, imm8: int) -> None:
        """FMOV Dd, #imm (8-bit encoded FP64 immediate; e.g. 0x80=-2.0, 0x50=0.25)."""
        _require(0 <= imm8 <= 0xFF, f"imm8 out of range: {imm8}")
        self.emit(0x1E601000 | (imm8 << 13) | _check_vec(dd))

    def scvtf_d_x(self, dd: int, xn: RegGP) -> None:
        """SCVTF Dd, Xn (signed 64-bit int -> FP64)."""
        self.emit(0x9E620000 | (_check_gp(xn) << 5) | _check_vec(dd))

    def ucvtf_d_x(self, dd: int, xn: RegGP) -> None:
        """UCVTF Dd, Xn (unsigned 64-bit int -> FP64)."""
        self.emit(0x9E630000 | (_check_gp(xn) << 5) | _check_vec(dd))

    def fcvtzs_x_d(self, xd: RegGP, dn: int) -> None:
        """FCVTZS Xd, Dn (FP64 -> signed 64-bit int toward zero)."""
        self.emit(0x9E780000 | (_check_vec(dn) << 5) | _check_gp(xd))

    def fcvtzu_x_d(self, xd: RegGP, dn: int) -> None:
        """FCVTZU Xd, Dn (FP64 -> unsigned 64-bit int toward zero)."""
        self.emit(0x9E790000 | (_check_vec(dn) << 5) | _check_gp(xd))

    def fcvtns_x_d(self, xd: RegGP, dn: int) -> None:
        """FCVTNS Xd, Dn (FP64 -> signed 64-bit int, round to nearest)."""
        self.emit(0x9E600000 | (_check_vec(dn) << 5) | _check_gp(xd))

    def fcvtms_x_d(self, xd: RegGP, dn: int) -> None:
        """FCVTMS Xd, Dn (FP64 -> signed 64-bit int toward -infinity / floor)."""
        self.emit(0x9E700000 | (_check_vec(dn) << 5) | _check_gp(xd))

    def fadd_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E602800 | (_check_vec(dm) << 16) | (_check_vec(dn) << 5) | _check_vec(dd))

    def fsub_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E603800 | (_check_vec(dm) << 16) | (_check_vec(dn) << 5) | _check_vec(dd))

    def fmul_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E600800 | (_check_vec(dm) << 16) | (_check_vec(dn) << 5) | _check_vec(dd))

    def fdiv_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E601800 | (_check_vec(dm) << 16) | (_check_vec(dn) << 5) | _check_vec(dd))

    def fmadd_d(self, dd: int, dn: int, dm: int, da: int) -> None:
        """Dd = Da + Dn * Dm (fused multiply-add, single rounding)."""
        w = (
            0x1F400000
            | (_check_vec(dm) << 16)
            | (_check_vec(da) << 10)
            | (_check_vec(dn) << 5)
            | _check_vec(dd)
        )
        self.emit(w)

    def fmsub_d(self, dd: int, dn: int, dm: int, da: int) -> None:
        """Dd = Da - Dn * Dm (fused multiply-subtract)."""
        w = (
            0x1F408000
            | (_check_vec(dm) << 16)
            | (_check_vec(da) << 10)
            | (_check_vec(dn) << 5)
            | _check_vec(dd)
        )
        self.emit(w)

    def fsqrt_d(self, dd: int, dn: int) -> None:
        self.emit(0x1E61C000 | (_check_vec(dn) << 5) | _check_vec(dd))

    def fabs_d(self, dd: int, dn: int) -> None:
        self.emit(0x1E60C000 | (_check_vec(dn) << 5) | _check_vec(dd))

    def fneg_d(self, dd: int, dn: int) -> None:
        self.emit(0x1E614000 | (_check_vec(dn) << 5) | _check_vec(dd))

    def fcmp_d(self, dn: int, dm: int) -> None:
        self.emit(0x1E602000 | (_check_vec(dm) << 16) | (_check_vec(dn) << 5))

    def fcmp_d_zero(self, dn: int) -> None:
        self.emit(0x1E602008 | (_check_vec(dn) << 5))

    def fccmp_d(self, dn: int, dm: int, nzcv: int, cond: str) -> None:
        """FCCMP Dn, Dm, #nzcv, cond (conditional FP64 compare)."""
        _require(0 <= nzcv <= 0xF, f"nzcv out of range: {nzcv}")
        cc = COND[cond.lower()]
        self.emit(0x1E600400 | (_check_vec(dm) << 16) | (cc << 12) | (_check_vec(dn) << 5) | nzcv)

    def fcsel_d(self, dd: int, dn: int, dm: int, cond: str) -> None:
        """FCSEL Dd, Dn, Dm, cond (branchless FP64 conditional select)."""
        cc = COND[cond.lower()]
        self.emit(0x1E600C00 | (_check_vec(dm) << 16) | (cc << 12) | (_check_vec(dn) << 5) | _check_vec(dd))

    # ---------------- NEON 128-bit FP64 SIMD (2x double per vector register) ----------------

    def movi_2d_zero(self, vd: int) -> None:
        """MOVI Vd.2D, #0 (Apple Silicon zero-latency register-rename zeroing idiom)."""
        self.emit(0x6F00E400 | _check_vec(vd))

    def mov_v16b(self, vd: int, vn: int) -> None:
        """MOV Vd.16B, Vn.16B (ORR Vd.16B, Vn.16B, Vn.16B)."""
        r = _check_vec(vn)
        self.emit(0x4EA01C00 | (r << 16) | (r << 5) | _check_vec(vd))

    def eor_v16b(self, vd: int, vn: int, vm: int) -> None:
        """EOR Vd.16B, Vn.16B, Vm.16B (use movi_2d_zero for zeroing on Apple Silicon)."""
        self.emit(0x6E201C00 | (_check_vec(vm) << 16) | (_check_vec(vn) << 5) | _check_vec(vd))

    def dup_2d_elem(self, vd: int, vn: int, lane: int) -> None:
        """DUP Vd.2D, Vn.D[lane] (broadcast lane 0 or 1 of Vn.2D into both FP64 NEON lanes)."""
        _require(lane in (0, 1), f"dup_2d_elem lane must be 0 or 1, got {lane}")
        imm5 = 0b01000 | (lane << 4)
        self.emit(0x4E000400 | (imm5 << 16) | (_check_vec(vn) << 5) | _check_vec(vd))

    def dup_2d_elem0(self, vd: int, vn: int) -> None:
        """DUP Vd.2D, Vn.D[0] (broadcast scalar D lane 0 into both FP64 NEON lanes)."""
        self.dup_2d_elem(vd, vn, 0)

    def dup_2d_elem1(self, vd: int, vn: int) -> None:
        """DUP Vd.2D, Vn.D[1] (broadcast lane 1 into both FP64 NEON lanes)."""
        self.dup_2d_elem(vd, vn, 1)

    def fadd_2d(self, vd: int, vn: int, vm: int) -> None:
        """FADD Vd.2D, Vn.2D, Vm.2D"""
        self.emit(0x4E60D400 | (_check_vec(vm) << 16) | (_check_vec(vn) << 5) | _check_vec(vd))

    def fsub_2d(self, vd: int, vn: int, vm: int) -> None:
        """FSUB Vd.2D, Vn.2D, Vm.2D"""
        self.emit(0x4EE0D400 | (_check_vec(vm) << 16) | (_check_vec(vn) << 5) | _check_vec(vd))

    def fmul_2d(self, vd: int, vn: int, vm: int) -> None:
        """FMUL Vd.2D, Vn.2D, Vm.2D"""
        self.emit(0x6E60DC00 | (_check_vec(vm) << 16) | (_check_vec(vn) << 5) | _check_vec(vd))

    def fdiv_2d(self, vd: int, vn: int, vm: int) -> None:
        """FDIV Vd.2D, Vn.2D, Vm.2D"""
        self.emit(0x6E60FC00 | (_check_vec(vm) << 16) | (_check_vec(vn) << 5) | _check_vec(vd))

    def fmla_2d(self, vd: int, vn: int, vm: int) -> None:
        """FMLA Vd.2D, Vn.2D, Vm.2D (2-wide FP64 SIMD fused multiply-accumulate)."""
        self.emit(0x4E60CC00 | (_check_vec(vm) << 16) | (_check_vec(vn) << 5) | _check_vec(vd))

    def fsqrt_2d(self, vd: int, vn: int) -> None:
        """FSQRT Vd.2D, Vn.2D"""
        self.emit(0x6EE1F800 | (_check_vec(vn) << 5) | _check_vec(vd))

    def faddp_d(self, dd: int, vn: int) -> None:
        """FADDP Dd, Vn.2D (horizontal sum of 2 FP64 SIMD lanes -> scalar Dd)."""
        self.emit(0x7E70D800 | (_check_vec(vn) << 5) | _check_vec(dd))

    def ins_d_from_d0(self, vd: int, lane: int, vn: int) -> None:
        """INS Vd.D[lane], Vn.D[0]"""
        _require(lane in (0, 1), f"ins_d_from_d0 lane must be 0 or 1, got {lane}")
        imm5 = 0b01000 | (lane << 4)
        self.emit(0x6E000400 | (imm5 << 16) | (_check_vec(vn) << 5) | _check_vec(vd))

    def umov_x_d1(self, xd: RegGP, vn: int) -> None:
        """UMOV Xd, Vn.D[1] (extract lane 1 of NEON 2D register to Xd)."""
        self.emit(0x4E183C00 | (_check_vec(vn) << 5) | _check_gp(xd))

    # ---------------- PC-Relative Addressing & Control Flow ----------------

    def adr(self, rd: RegGP, label_name: str) -> None:
        rd_idx = _check_gp(rd)
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            if not (-(1 << 20) <= rel_bytes < (1 << 20)):
                raise ValueError(f"ADR target {label_name} out of range: {rel_bytes}")
            immlo = rel_bytes & 3
            immhi = (rel_bytes >> 2) & 0x7FFFF
            return 0x10000000 | (immlo << 29) | (immhi << 5) | rd_idx

        self._fixups.append((idx, label_name, _patch))

    def ldr_d_lit(self, dt: int, label_name: str) -> None:
        """LDR Dt, label (PC-relative 64-bit FP64 literal load from rodata)."""
        dt_idx = _check_vec(dt)
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            _require(
                rel_bytes % 4 == 0 and -(1 << 20) <= rel_bytes < (1 << 20),
                f"LDR D literal {label_name} out of range/misaligned: {rel_bytes}",
            )
            imm19 = (rel_bytes >> 2) & 0x7FFFF
            return 0x5C000000 | (imm19 << 5) | dt_idx

        self._fixups.append((idx, label_name, _patch))

    def ldr_q_lit(self, qt: int, label_name: str) -> None:
        """LDR Qt, label (PC-relative 128-bit NEON literal load from rodata)."""
        qt_idx = _check_vec(qt)
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            _require(
                rel_bytes % 4 == 0 and -(1 << 20) <= rel_bytes < (1 << 20),
                f"LDR Q literal {label_name} out of range/misaligned: {rel_bytes}",
            )
            imm19 = (rel_bytes >> 2) & 0x7FFFF
            return 0x9C000000 | (imm19 << 5) | qt_idx

        self._fixups.append((idx, label_name, _patch))

    def b(self, label_name: str) -> None:
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            _require(
                rel_bytes % 4 == 0 and -(1 << 27) <= rel_bytes < (1 << 27),
                f"B target {label_name} out of 26-bit range/misaligned: {rel_bytes}",
            )
            imm26 = (rel_bytes >> 2) & 0x3FFFFFF
            return 0x14000000 | imm26

        self._fixups.append((idx, label_name, _patch))

    def bl(self, label_name: str) -> None:
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            _require(
                rel_bytes % 4 == 0 and -(1 << 27) <= rel_bytes < (1 << 27),
                f"BL target {label_name} out of 26-bit range/misaligned: {rel_bytes}",
            )
            imm26 = (rel_bytes >> 2) & 0x3FFFFFF
            return 0x94000000 | imm26

        self._fixups.append((idx, label_name, _patch))

    def b_cond(self, cond: str, label_name: str) -> None:
        cc = COND[cond.lower()]
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            _require(
                rel_bytes % 4 == 0 and -(1 << 20) <= rel_bytes < (1 << 20),
                f"B.{cond} target {label_name} out of range/misaligned: {rel_bytes}",
            )
            imm19 = (rel_bytes >> 2) & 0x7FFFF
            return 0x54000000 | (imm19 << 5) | cc

        self._fixups.append((idx, label_name, _patch))

    def cbz(self, rt: RegGP, label_name: str) -> None:
        rt_idx = _check_gp(rt)
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            _require(
                rel_bytes % 4 == 0 and -(1 << 20) <= rel_bytes < (1 << 20),
                f"CBZ target {label_name} out of range/misaligned: {rel_bytes}",
            )
            imm19 = (rel_bytes >> 2) & 0x7FFFF
            return 0xB4000000 | (imm19 << 5) | rt_idx

        self._fixups.append((idx, label_name, _patch))

    def cbnz(self, rt: RegGP, label_name: str) -> None:
        rt_idx = _check_gp(rt)
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            _require(
                rel_bytes % 4 == 0 and -(1 << 20) <= rel_bytes < (1 << 20),
                f"CBNZ target {label_name} out of range/misaligned: {rel_bytes}",
            )
            imm19 = (rel_bytes >> 2) & 0x7FFFF
            return 0xB5000000 | (imm19 << 5) | rt_idx

        self._fixups.append((idx, label_name, _patch))

    def ret(self, rn: RegGP = LR) -> None:
        self.emit(0xD65F0000 | (_check_gp(rn) << 5))

    def svc(self, imm16: int = 0x80) -> None:
        _require(0 <= imm16 <= 0xFFFF, f"svc imm16 out of range: {imm16}")
        self.emit(0xD4000001 | (imm16 << 5))

    def nop(self) -> None:
        self.emit(0xD503201F)

    # ---------------- Finalize Pass ----------------

    def assemble(self) -> tuple[bytes, int]:
        """Resolve all labels/rodata offsets and return (machine_code_plus_rodata, code_byte_len)."""
        # Align rodata to 16 bytes after code
        while (len(self.words) * 4) % 16 != 0:
            self.nop()
        code_len = len(self.words) * 4
        all_labels = dict(self.labels)
        for name, ro_off in self._rodata_labels.items():
            all_labels[name] = code_len + ro_off

        resolved = list(self.words)
        for idx, target, patch_fn in self._fixups:
            if target not in all_labels:
                raise KeyError(f"Unresolved label: {target}")
            rel_bytes = all_labels[target] - (idx * 4)
            resolved[idx] = patch_fn(rel_bytes) & 0xFFFFFFFF

        raw_code = b"".join(struct.pack("<I", w) for w in resolved)
        return raw_code + bytes(self.rodata), code_len
