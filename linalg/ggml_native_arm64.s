//go:build arm64

#include "textflag.h"

// Base ARMv8.0-A AdvSIMD encodings without Go arm64 assembler mnemonics
// (verified against clang/objdump):
#define FADD_4S(rd, rn, rm)  WORD $(0x4E20D400 | ((rm)<<16) | ((rn)<<5) | (rd))
#define FMUL_4S(rd, rn, rm)  WORD $(0x6E20DC00 | ((rm)<<16) | ((rn)<<5) | (rd))
#define USHL_4S(rd, rn, rm)  WORD $(0x6EA04400 | ((rm)<<16) | ((rn)<<5) | (rd))
#define TBL_16B(rd, rn, rm)  WORD $(0x4E000000 | ((rm)<<16) | ((rn)<<5) | (rd))
#define USHR4_16B(rd, rn)    WORD $(0x6F0C0400 | ((rn)<<5) | (rd))
#define USHR2_16B(rd, rn)    WORD $(0x6F0E0400 | ((rn)<<5) | (rd))
#define SHL2_16B(rd, rn)     WORD $(0x4F0A5400 | ((rn)<<5) | (rd))
#define ZIP1_16B(rd, rn, rm) WORD $(0x4E003800 | ((rm)<<16) | ((rn)<<5) | (rd))
#define ZIP2_16B(rd, rn, rm) WORD $(0x4E007800 | ((rm)<<16) | ((rn)<<5) | (rd))
#define ZIP1_8H(rd, rn, rm)  WORD $(0x4E403800 | ((rm)<<16) | ((rn)<<5) | (rd))
#define ZIP2_8H(rd, rn, rm)  WORD $(0x4E407800 | ((rm)<<16) | ((rn)<<5) | (rd))
#define EXT8_16B(rd, rn, rm) WORD $(0x6E004000 | ((rm)<<16) | ((rn)<<5) | (rd))
#define EXT4_16B(rd, rn, rm) WORD $(0x6E002000 | ((rm)<<16) | ((rn)<<5) | (rd))
#define DUP0_4S(rd, rn)      WORD $(0x4E040400 | ((rn)<<5) | (rd))
#define SXTL_8H(rd, rn)      WORD $(0x0F08A400 | ((rn)<<5) | (rd))
#define SXTL2_8H(rd, rn)     WORD $(0x4F08A400 | ((rn)<<5) | (rd))
#define SXTL_4S(rd, rn)      WORD $(0x0F10A400 | ((rn)<<5) | (rd))
#define SXTL2_4S(rd, rn)     WORD $(0x4F10A400 | ((rn)<<5) | (rd))
#define SCVTF_4S(rd, rn)     WORD $(0x4E21D800 | ((rn)<<5) | (rd))
#define FCVTL_4S(rd, rn)     WORD $(0x0E217800 | ((rn)<<5) | (rd))

DATA ggmlArmSignLo<>+0(SB)/4, $31
DATA ggmlArmSignLo<>+4(SB)/4, $30
DATA ggmlArmSignLo<>+8(SB)/4, $29
DATA ggmlArmSignLo<>+12(SB)/4, $28
GLOBL ggmlArmSignLo<>(SB), RODATA|NOPTR, $16

DATA ggmlArmSignHi<>+0(SB)/4, $27
DATA ggmlArmSignHi<>+4(SB)/4, $26
DATA ggmlArmSignHi<>+8(SB)/4, $25
DATA ggmlArmSignHi<>+12(SB)/4, $24
GLOBL ggmlArmSignHi<>(SB), RODATA|NOPTR, $16

DATA ggmlArmSignBit<>+0(SB)/4, $0x80000000
DATA ggmlArmSignBit<>+4(SB)/4, $0x80000000
DATA ggmlArmSignBit<>+8(SB)/4, $0x80000000
DATA ggmlArmSignBit<>+12(SB)/4, $0x80000000
GLOBL ggmlArmSignBit<>(SB), RODATA|NOPTR, $16

DATA ggmlArmMask0F<>+0(SB)/8, $0x0f0f0f0f0f0f0f0f
DATA ggmlArmMask0F<>+8(SB)/8, $0x0f0f0f0f0f0f0f0f
GLOBL ggmlArmMask0F<>(SB), RODATA|NOPTR, $16

DATA ggmlArmMask0C<>+0(SB)/8, $0x0c0c0c0c0c0c0c0c
DATA ggmlArmMask0C<>+8(SB)/8, $0x0c0c0c0c0c0c0c0c
GLOBL ggmlArmMask0C<>(SB), RODATA|NOPTR, $16

DATA ggmlArmLaneOff<>+0(SB)/8, $0x0302010003020100
DATA ggmlArmLaneOff<>+8(SB)/8, $0x0302010003020100
GLOBL ggmlArmLaneOff<>(SB), RODATA|NOPTR, $16

DATA ggmlArmExp0<>+0(SB)/8, $0x0101010100000000
DATA ggmlArmExp0<>+8(SB)/8, $0x0303030302020202
GLOBL ggmlArmExp0<>(SB), RODATA|NOPTR, $16

DATA ggmlArmExp1<>+0(SB)/8, $0x0505050504040404
DATA ggmlArmExp1<>+8(SB)/8, $0x0707070706060606
GLOBL ggmlArmExp1<>(SB), RODATA|NOPTR, $16

DATA ggmlArmExp2<>+0(SB)/8, $0x0909090908080808
DATA ggmlArmExp2<>+8(SB)/8, $0x0b0b0b0b0a0a0a0a
GLOBL ggmlArmExp2<>(SB), RODATA|NOPTR, $16

DATA ggmlArmExp3<>+0(SB)/8, $0x0d0d0d0d0c0c0c0c
DATA ggmlArmExp3<>+8(SB)/8, $0x0f0f0f0f0e0e0e0e
GLOBL ggmlArmExp3<>(SB), RODATA|NOPTR, $16

// REDUCE_V0V1_TO_F0 reduces V0=[l0,l1,l2,l3], V1=[l4,l5,l6,l7] to
// F0 = ((l0+l4)+(l2+l6)) + ((l1+l5)+(l3+l7)), bit-identical to dotLanes8Scalar.
#define REDUCE_V0V1_TO_F0() \
	FADD_4S(0, 0, 1); \
	EXT8_16B(1, 0, 0); \
	FADD_4S(0, 0, 1); \
	EXT4_16B(1, 0, 0); \
	FADDS F1, F0, F0

// SIGNED_GRID_DOT_8: given 8 int8 grid values at (R3 + R9<<3), scale vector in Vdb,
// sign byte in R10, activation pointer R1 (post-incremented by 32), accumulates into V0/V1.
// Clobbers V4, V5, V6, V7, V8.
#define SIGNED_GRID_DOT_8(VDB) \
	ADD    R9<<3, R3, R11; \
	FMOVD  (R11), F4; \
	SXTL_8H(4, 4); \
	SXTL_4S(5, 4); \
	SXTL2_4S(6, 4); \
	SCVTF_4S(5, 5); \
	SCVTF_4S(6, 6); \
	FMUL_4S(5, 5, VDB); \
	FMUL_4S(6, 6, VDB); \
	VDUP   R10, V7.S4; \
	USHL_4S(8, 7, 24); \
	VAND   V26.B16, V8.B16, V8.B16; \
	VEOR   V8.B16, V5.B16, V5.B16; \
	USHL_4S(8, 7, 25); \
	VAND   V26.B16, V8.B16, V8.B16; \
	VEOR   V8.B16, V6.B16, V6.B16; \
	VLD1.P 32(R1), [V7.S4, V8.S4]; \
	FMUL_4S(5, 5, 7); \
	FMUL_4S(6, 6, 8); \
	FADD_4S(0, 0, 5); \
	FADD_4S(1, 1, 6)

// func dotLanes8NEON(w, a *float32, n int) float32
TEXT ·dotLanes8NEON(SB), NOSPLIT, $0-28
	MOVD  w+0(FP), R0
	MOVD  a+8(FP), R1
	MOVD  n+16(FP), R2
	VMOVI $0, V0.B16
	VMOVI $0, V1.B16
	LSR   $3, R2, R2
	CBZ   R2, done

loop:
	VLD1.P 32(R0), [V2.S4, V3.S4]
	VLD1.P 32(R1), [V4.S4, V5.S4]
	FMUL_4S(2, 2, 4)
	FMUL_4S(3, 3, 5)
	FADD_4S(0, 0, 2)
	FADD_4S(1, 1, 3)
	SUBS   $1, R2, R2
	BNE    loop

done:
	REDUCE_V0V1_TO_F0()
	FMOVS F0, ret+24(FP)
	RET

// func dotIQ2SNEON(raw *byte, a *float32, nblk int, grid *int8) float32
// Block (82 B, 256 elems): d(f16) [0:2], qs[32] [2:34], signs[32] [34:66], qh[8] [66:74], scales[8] [74:82].
TEXT ·dotIQ2SNEON(SB), NOSPLIT, $0-36
	MOVD  raw+0(FP), R0
	MOVD  a+8(FP), R1
	MOVD  nblk+16(FP), R2
	MOVD  grid+24(FP), R3
	VMOVI $0, V0.B16
	VMOVI $0, V1.B16
	CMP   $0, R2
	BLE   done

	MOVD  $ggmlArmSignLo<>(SB), R12
	VLD1  (R12), [V24.S4]
	MOVD  $ggmlArmSignHi<>(SB), R12
	VLD1  (R12), [V25.S4]
	MOVD  $ggmlArmSignBit<>(SB), R12
	VLD1  (R12), [V26.S4]
	FMOVS $0.5, F27
	FMOVS $0.25, F28

blk_loop:
	MOVHU    (R0), R4
	VMOV     R4, V29.H[0]
	FCVTL_4S(29, 29) // F29 = d

	MOVD  $0, R5 // ib = 0..7
sub_loop:
	ADD   $74, R0, R12
	MOVBU (R12)(R5), R6 // scales[ib]
	AND   $0x0F, R6, R7
	LSR   $4, R6, R6

	// db0 = (d * (0.5 + float32(sc_lo))) * 0.25 -> V20
	UCVTFWS R7, F20
	FADDS   F27, F20, F20
	FMULS   F29, F20, F20
	FMULS   F28, F20, F20
	DUP0_4S(20, 20)

	// db1 = (d * (0.5 + float32(sc_hi))) * 0.25 -> V21
	UCVTFWS R6, F21
	FADDS   F27, F21, F21
	FMULS   F29, F21, F21
	FMULS   F28, F21, F21
	DUP0_4S(21, 21)

	ADD   $66, R0, R12
	MOVBU (R12)(R5), R8 // qh[ib]
	LSL   $2, R5, R13   // k = 4*ib
	ADD   R13, R0, R14  // R0 + k

	// l = 0 (db0)
	MOVBU 2(R14), R9
	AND   $3, R8, R12
	ORR   R12<<8, R9, R9
	MOVBU 34(R14), R10
	SIGNED_GRID_DOT_8(20)

	// l = 1 (db0)
	MOVBU 3(R14), R9
	UBFX  $2, R8, $2, R12
	ORR   R12<<8, R9, R9
	MOVBU 35(R14), R10
	SIGNED_GRID_DOT_8(20)

	// l = 2 (db1)
	MOVBU 4(R14), R9
	UBFX  $4, R8, $2, R12
	ORR   R12<<8, R9, R9
	MOVBU 36(R14), R10
	SIGNED_GRID_DOT_8(21)

	// l = 3 (db1)
	MOVBU 5(R14), R9
	LSR   $6, R8, R12
	ORR   R12<<8, R9, R9
	MOVBU 37(R14), R10
	SIGNED_GRID_DOT_8(21)

	ADD   $1, R5, R5
	CMP   $8, R5
	BLT   sub_loop

	ADD   $82, R0, R0
	SUBS  $1, R2, R2
	BNE   blk_loop

done:
	REDUCE_V0V1_TO_F0()
	FMOVS F0, ret+32(FP)
	RET

// func dotIQ2XXSNEON(raw *byte, a *float32, nblk int, grid *int8, ksigns *byte) float32
// Block (66 B, 256 elems): d(f16) [0:2], 8 sub-blocks of 8 B (q[4] + aux u32).
TEXT ·dotIQ2XXSNEON(SB), NOSPLIT, $0-44
	MOVD  raw+0(FP), R0
	MOVD  a+8(FP), R1
	MOVD  nblk+16(FP), R2
	MOVD  grid+24(FP), R3
	MOVD  ksigns+32(FP), R4
	VMOVI $0, V0.B16
	VMOVI $0, V1.B16
	CMP   $0, R2
	BLE   done

	MOVD  $ggmlArmSignLo<>(SB), R12
	VLD1  (R12), [V24.S4]
	MOVD  $ggmlArmSignHi<>(SB), R12
	VLD1  (R12), [V25.S4]
	MOVD  $ggmlArmSignBit<>(SB), R12
	VLD1  (R12), [V26.S4]
	FMOVS $0.5, F27
	FMOVS $0.25, F28

blk_loop:
	MOVHU    (R0), R5
	VMOV     R5, V29.H[0]
	FCVTL_4S(29, 29) // F29 = d
	ADD      $2, R0, R0

	MOVD  $8, R5
sub_loop:
	MOVWU 4(R0), R6 // aux
	LSR   $28, R6, R7
	UCVTFWS R7, F20
	FADDS   F27, F20, F20
	FMULS   F29, F20, F20
	FMULS   F28, F20, F20
	DUP0_4S(20, 20)

	// l = 0
	MOVBU 0(R0), R9
	AND   $127, R6, R12
	MOVBU (R4)(R12), R10
	SIGNED_GRID_DOT_8(20)

	// l = 1
	MOVBU 1(R0), R9
	UBFX  $7, R6, $7, R12
	MOVBU (R4)(R12), R10
	SIGNED_GRID_DOT_8(20)

	// l = 2
	MOVBU 2(R0), R9
	UBFX  $14, R6, $7, R12
	MOVBU (R4)(R12), R10
	SIGNED_GRID_DOT_8(20)

	// l = 3
	MOVBU 3(R0), R9
	UBFX  $21, R6, $7, R12
	MOVBU (R4)(R12), R10
	SIGNED_GRID_DOT_8(20)

	ADD   $8, R0, R0
	SUBS  $1, R5, R5
	BNE   sub_loop

	SUBS  $1, R2, R2
	BNE   blk_loop

done:
	REDUCE_V0V1_TO_F0()
	FMOVS F0, ret+40(FP)
	RET

// func dotIQ2XSNEON(raw *byte, a *float32, nblk int, grid *int8, ksigns *byte) float32
// Block (74 B, 256 elems): d(f16) [0:2], qs[32] u16 [2:66], scales[8] [66:74].
TEXT ·dotIQ2XSNEON(SB), NOSPLIT, $0-44
	MOVD  raw+0(FP), R0
	MOVD  a+8(FP), R1
	MOVD  nblk+16(FP), R2
	MOVD  grid+24(FP), R3
	MOVD  ksigns+32(FP), R4
	VMOVI $0, V0.B16
	VMOVI $0, V1.B16
	CMP   $0, R2
	BLE   done

	MOVD  $ggmlArmSignLo<>(SB), R12
	VLD1  (R12), [V24.S4]
	MOVD  $ggmlArmSignHi<>(SB), R12
	VLD1  (R12), [V25.S4]
	MOVD  $ggmlArmSignBit<>(SB), R12
	VLD1  (R12), [V26.S4]
	FMOVS $0.5, F27
	FMOVS $0.25, F28

blk_loop:
	MOVHU    (R0), R5
	VMOV     R5, V29.H[0]
	FCVTL_4S(29, 29) // F29 = d

	MOVD  $0, R5 // ib = 0..7
sub_loop:
	ADD   $66, R0, R12
	MOVBU (R12)(R5), R6
	AND   $0x0F, R6, R7
	LSR   $4, R6, R6

	UCVTFWS R7, F20
	FADDS   F27, F20, F20
	FMULS   F29, F20, F20
	FMULS   F28, F20, F20
	DUP0_4S(20, 20)

	UCVTFWS R6, F21
	FADDS   F27, F21, F21
	FMULS   F29, F21, F21
	FMULS   F28, F21, F21
	DUP0_4S(21, 21)

	ADD   $2, R0, R14
	ADD   R5<<3, R14, R14 // &qs[4*ib]

	// l = 0 (db0)
	MOVHU 0(R14), R8
	AND   $511, R8, R9
	LSR   $9, R8, R12
	MOVBU (R4)(R12), R10
	SIGNED_GRID_DOT_8(20)

	// l = 1 (db0)
	MOVHU 2(R14), R8
	AND   $511, R8, R9
	LSR   $9, R8, R12
	MOVBU (R4)(R12), R10
	SIGNED_GRID_DOT_8(20)

	// l = 2 (db1)
	MOVHU 4(R14), R8
	AND   $511, R8, R9
	LSR   $9, R8, R12
	MOVBU (R4)(R12), R10
	SIGNED_GRID_DOT_8(21)

	// l = 3 (db1)
	MOVHU 6(R14), R8
	AND   $511, R8, R9
	LSR   $9, R8, R12
	MOVBU (R4)(R12), R10
	SIGNED_GRID_DOT_8(21)

	ADD   $1, R5, R5
	CMP   $8, R5
	BLT   sub_loop

	ADD   $74, R0, R0
	SUBS  $1, R2, R2
	BNE   blk_loop

done:
	REDUCE_V0V1_TO_F0()
	FMOVS F0, ret+40(FP)
	RET

// IQ1_DOT_8: grid at (R3 + R9<<3), VDL = dl, V21 = delta, R1 post-incremented by 32.
#define IQ1_DOT_8(VDL) \
	ADD    R9<<3, R3, R11; \
	FMOVD  (R11), F4; \
	SXTL_8H(4, 4); \
	SXTL_4S(5, 4); \
	SXTL2_4S(6, 4); \
	SCVTF_4S(5, 5); \
	SCVTF_4S(6, 6); \
	FADD_4S(5, 5, 21); \
	FADD_4S(6, 6, 21); \
	FMUL_4S(5, 5, VDL); \
	FMUL_4S(6, 6, VDL); \
	VLD1.P 32(R1), [V7.S4, V8.S4]; \
	FMUL_4S(5, 5, 7); \
	FMUL_4S(6, 6, 8); \
	FADD_4S(0, 0, 5); \
	FADD_4S(1, 1, 6)

// IQ3_SIGNED_DOT_8: given two 4-int8 grid entries at (R3 + R9<<2) and (R3 + R13<<2),
// scale vector in VDB, sign byte in R10, activation pointer R1 (post-incremented by 32),
// accumulates 8 elements into V0/V1. Exact 4-byte loads prevent over-read at the end of grid.
// Clobbers R11, R12, V4..V8.
#define IQ3_SIGNED_DOT_8(VDB) \
	ADD    R9<<2, R3, R11; \
	FMOVS  (R11), F4; \
	ADD    R13<<2, R3, R12; \
	MOVWU  (R12), R12; \
	VMOV   R12, V4.S[1]; \
	SXTL_8H(4, 4); \
	SXTL_4S(5, 4); \
	SXTL2_4S(6, 4); \
	SCVTF_4S(5, 5); \
	SCVTF_4S(6, 6); \
	FMUL_4S(5, 5, VDB); \
	FMUL_4S(6, 6, VDB); \
	VDUP   R10, V7.S4; \
	USHL_4S(8, 7, 24); \
	VAND   V26.B16, V8.B16, V8.B16; \
	VEOR   V8.B16, V5.B16, V5.B16; \
	USHL_4S(8, 7, 25); \
	VAND   V26.B16, V8.B16, V8.B16; \
	VEOR   V8.B16, V6.B16, V6.B16; \
	VLD1.P 32(R1), [V7.S4, V8.S4]; \
	FMUL_4S(5, 5, 7); \
	FMUL_4S(6, 6, 8); \
	FADD_4S(0, 0, 5); \
	FADD_4S(1, 1, 6)

// NIBBLE_LUT_DOT_32: given 16 nibble bytes in V3.B16 (lo -> 0..15, hi -> 16..31),
// 16-entry int8 LUT in V24.B16, 0x0F mask in V25.B16, broadcast scale in V20,
// activation pointer R1 (post-incremented by 128), accumulates 32 elems into V0/V1.
// Clobbers V4..V9.
#define NIBBLE_LUT_DOT_32() \
	VAND    V25.B16, V3.B16, V4.B16; \
	TBL_16B(4, 24, 4); \
	SXTL_8H(9, 4); \
	SXTL_4S(5, 9); \
	SXTL2_4S(6, 9); \
	SCVTF_4S(5, 5); \
	SCVTF_4S(6, 6); \
	FMUL_4S(5, 5, 20); \
	FMUL_4S(6, 6, 20); \
	VLD1.P  32(R1), [V7.S4, V8.S4]; \
	FMUL_4S(5, 5, 7); \
	FMUL_4S(6, 6, 8); \
	FADD_4S(0, 0, 5); \
	FADD_4S(1, 1, 6); \
	SXTL2_8H(9, 4); \
	SXTL_4S(5, 9); \
	SXTL2_4S(6, 9); \
	SCVTF_4S(5, 5); \
	SCVTF_4S(6, 6); \
	FMUL_4S(5, 5, 20); \
	FMUL_4S(6, 6, 20); \
	VLD1.P  32(R1), [V7.S4, V8.S4]; \
	FMUL_4S(5, 5, 7); \
	FMUL_4S(6, 6, 8); \
	FADD_4S(0, 0, 5); \
	FADD_4S(1, 1, 6); \
	USHR4_16B(4, 3); \
	TBL_16B(4, 24, 4); \
	SXTL_8H(9, 4); \
	SXTL_4S(5, 9); \
	SXTL2_4S(6, 9); \
	SCVTF_4S(5, 5); \
	SCVTF_4S(6, 6); \
	FMUL_4S(5, 5, 20); \
	FMUL_4S(6, 6, 20); \
	VLD1.P  32(R1), [V7.S4, V8.S4]; \
	FMUL_4S(5, 5, 7); \
	FMUL_4S(6, 6, 8); \
	FADD_4S(0, 0, 5); \
	FADD_4S(1, 1, 6); \
	SXTL2_8H(9, 4); \
	SXTL_4S(5, 9); \
	SXTL2_4S(6, 9); \
	SCVTF_4S(5, 5); \
	SCVTF_4S(6, 6); \
	FMUL_4S(5, 5, 20); \
	FMUL_4S(6, 6, 20); \
	VLD1.P  32(R1), [V7.S4, V8.S4]; \
	FMUL_4S(5, 5, 7); \
	FMUL_4S(6, 6, 8); \
	FADD_4S(0, 0, 5); \
	FADD_4S(1, 1, 6)

// func dotIQ1SNEON(raw *byte, a *float32, nblk int, grid *int8) float32
// Block (50 B, 256 elems): d(f16) [0:2], qs[32] [2:34], qh[8] u16 [34:50].
TEXT ·dotIQ1SNEON(SB), NOSPLIT, $0-36
	MOVD  raw+0(FP), R0
	MOVD  a+8(FP), R1
	MOVD  nblk+16(FP), R2
	MOVD  grid+24(FP), R3
	VMOVI $0, V0.B16
	VMOVI $0, V1.B16
	CMP   $0, R2
	BLE   done

	MOVW  $0x3e000000, R15 // float32(0.125)

blk_loop:
	MOVHU    (R0), R4
	VMOV     R4, V29.H[0]
	FCVTL_4S(29, 29) // F29 = d

	MOVD  $0, R5 // ib = 0..7
sub_loop:
	ADD   $34, R0, R12
	MOVHU (R12)(R5<<1), R6 // qh[ib]

	// dl = d * float32(2*((qh>>12)&7)+1) -> V20
	UBFX    $12, R6, $3, R7
	ADD     R7, R7, R7
	ADD     $1, R7, R7
	UCVTFWS R7, F20
	FMULS   F29, F20, F20
	DUP0_4S(20, 20)

	// delta = (qh & 0x8000) ? -0.125 : +0.125 -> V21
	AND   $0x8000, R6, R7
	LSL   $16, R7, R7
	ORR   R15, R7, R7
	VDUP  R7, V21.S4

	ADD   R5<<2, R0, R14 // R0 + 4*ib

	// l = 0
	MOVBU 2(R14), R9
	AND   $7, R6, R12
	ORR   R12<<8, R9, R9
	IQ1_DOT_8(20)

	// l = 1
	MOVBU 3(R14), R9
	UBFX  $3, R6, $3, R12
	ORR   R12<<8, R9, R9
	IQ1_DOT_8(20)

	// l = 2
	MOVBU 4(R14), R9
	UBFX  $6, R6, $3, R12
	ORR   R12<<8, R9, R9
	IQ1_DOT_8(20)

	// l = 3
	MOVBU 5(R14), R9
	UBFX  $9, R6, $3, R12
	ORR   R12<<8, R9, R9
	IQ1_DOT_8(20)

	ADD   $1, R5, R5
	CMP   $8, R5
	BLT   sub_loop

	ADD   $50, R0, R0
	SUBS  $1, R2, R2
	BNE   blk_loop

done:
	REDUCE_V0V1_TO_F0()
	FMOVS F0, ret+32(FP)
	RET

// func dotIQ1MNEON(raw *byte, a *float32, nblk int, grid *int8) float32
// Block (56 B, 256 elems): qs[32] [0:32], qh[16] [32:48], scales[8] (4x u16 LE) [48:56].
TEXT ·dotIQ1MNEON(SB), NOSPLIT, $0-36
	MOVD  raw+0(FP), R0
	MOVD  a+8(FP), R1
	MOVD  nblk+16(FP), R2
	MOVD  grid+24(FP), R3
	VMOVI $0, V0.B16
	VMOVI $0, V1.B16
	CMP   $0, R2
	BLE   done

	MOVW  $0x3e000000, R15 // float32(0.125)

blk_loop:
	MOVD  48(R0), R13 // four u16 scales packed in 64 bits
	UBFX  $12, R13, $4, R4
	LSR   $24, R13, R12
	AND   $0x00F0, R12, R12
	ORR   R12, R4, R4
	LSR   $36, R13, R12
	AND   $0x0F00, R12, R12
	ORR   R12, R4, R4
	LSR   $48, R13, R12
	AND   $0xF000, R12, R12
	ORR   R12, R4, R4
	VMOV  R4, V29.H[0]
	FCVTL_4S(29, 29) // F29 = d

	MOVD  $0, R5 // ib = 0..7
sub_loop:
	// dl0 = d * float32(2*(R13&7)+1) -> V20
	AND     $7, R13, R7
	ADD     R7, R7, R7
	ADD     $1, R7, R7
	UCVTFWS R7, F20
	FMULS   F29, F20, F20
	DUP0_4S(20, 20)

	// dl1 = d * float32(2*((R13>>3)&7)+1) -> V22
	UBFX    $3, R13, $3, R7
	ADD     R7, R7, R7
	ADD     $1, R7, R7
	UCVTFWS R7, F22
	FMULS   F29, F22, F22
	DUP0_4S(22, 22)

	// Advance R13 by 6 (even ib) or 10 (odd ib, skipping top nibble of u16).
	AND   $1, R5, R12
	MOVD  $6, R7
	ADD   R12<<2, R7, R7
	LSR   R7, R13, R13

	ADD   $32, R0, R12
	MOVHU (R12)(R5<<1), R6 // qh[2*ib : 2*ib+2]
	ADD   R5<<2, R0, R14   // &qs[4*ib]

	// l = 0 (dl0)
	MOVBU 0(R14), R9
	AND   $7, R6, R12
	ORR   R12<<8, R9, R9
	AND   $8, R6, R7
	LSL   $28, R7, R7
	ORR   R15, R7, R7
	VDUP  R7, V21.S4
	IQ1_DOT_8(20)

	// l = 1 (dl0)
	MOVBU 1(R14), R9
	UBFX  $4, R6, $3, R12
	ORR   R12<<8, R9, R9
	AND   $0x80, R6, R7
	LSL   $24, R7, R7
	ORR   R15, R7, R7
	VDUP  R7, V21.S4
	IQ1_DOT_8(20)

	// l = 2 (dl1)
	MOVBU 2(R14), R9
	UBFX  $8, R6, $3, R12
	ORR   R12<<8, R9, R9
	AND   $0x800, R6, R7
	LSL   $20, R7, R7
	ORR   R15, R7, R7
	VDUP  R7, V21.S4
	IQ1_DOT_8(22)

	// l = 3 (dl1)
	MOVBU 3(R14), R9
	UBFX  $12, R6, $3, R12
	ORR   R12<<8, R9, R9
	AND   $0x8000, R6, R7
	LSL   $16, R7, R7
	ORR   R15, R7, R7
	VDUP  R7, V21.S4
	IQ1_DOT_8(22)

	ADD   $1, R5, R5
	CMP   $8, R5
	BLT   sub_loop

	ADD   $56, R0, R0
	SUBS  $1, R2, R2
	BNE   blk_loop

done:
	REDUCE_V0V1_TO_F0()
	FMOVS F0, ret+32(FP)
	RET

// func dotIQ3XXSNEON(raw *byte, a *float32, nblk int, grid *int8, ksigns *byte) float32
// Block (98 B, 256 elems): d(f16) [0:2], qs[64] [2:66], aux[8] u32 [66:98].
TEXT ·dotIQ3XXSNEON(SB), NOSPLIT, $0-44
	MOVD  raw+0(FP), R0
	MOVD  a+8(FP), R1
	MOVD  nblk+16(FP), R2
	MOVD  grid+24(FP), R3
	MOVD  ksigns+32(FP), R4
	VMOVI $0, V0.B16
	VMOVI $0, V1.B16
	CMP   $0, R2
	BLE   done

	MOVD  $ggmlArmSignLo<>(SB), R12
	VLD1  (R12), [V24.S4]
	MOVD  $ggmlArmSignHi<>(SB), R12
	VLD1  (R12), [V25.S4]
	MOVD  $ggmlArmSignBit<>(SB), R12
	VLD1  (R12), [V26.S4]
	FMOVS $0.5, F27

blk_loop:
	MOVHU (R0), R5
	VMOV  R5, V29.H[0]
	FCVTL_4S(29, 29) // F29 = d

	MOVD  $0, R5 // ib = 0..7
sub_loop:
	ADD     $66, R0, R12
	MOVWU   (R12)(R5<<2), R6 // aux
	LSR     $28, R6, R7
	UCVTFWS R7, F20
	FADDS   F27, F20, F20
	FMULS   F29, F20, F20
	FMULS   F27, F20, F20
	DUP0_4S(20, 20) // db = d * (0.5 + sc) * 0.5

	ADD   $2, R0, R14
	ADD   R5<<3, R14, R14 // &qs[8*ib]

	// l = 0
	MOVBU 0(R14), R9
	MOVBU 1(R14), R13
	AND   $127, R6, R12
	MOVBU (R4)(R12), R10
	IQ3_SIGNED_DOT_8(20)

	// l = 1
	MOVBU 2(R14), R9
	MOVBU 3(R14), R13
	UBFX  $7, R6, $7, R12
	MOVBU (R4)(R12), R10
	IQ3_SIGNED_DOT_8(20)

	// l = 2
	MOVBU 4(R14), R9
	MOVBU 5(R14), R13
	UBFX  $14, R6, $7, R12
	MOVBU (R4)(R12), R10
	IQ3_SIGNED_DOT_8(20)

	// l = 3
	MOVBU 6(R14), R9
	MOVBU 7(R14), R13
	UBFX  $21, R6, $7, R12
	MOVBU (R4)(R12), R10
	IQ3_SIGNED_DOT_8(20)

	ADD   $1, R5, R5
	CMP   $8, R5
	BLT   sub_loop

	ADD   $98, R0, R0
	SUBS  $1, R2, R2
	BNE   blk_loop

done:
	REDUCE_V0V1_TO_F0()
	FMOVS F0, ret+40(FP)
	RET

// func dotIQ3SNEON(raw *byte, a *float32, nblk int, grid *int8) float32
// Block (110 B, 256 elems): d(f16) [0:2], qs[64] [2:66], qh[8] [66:74], signs[32] [74:106], scales[4] [106:110].
TEXT ·dotIQ3SNEON(SB), NOSPLIT, $0-36
	MOVD  raw+0(FP), R0
	MOVD  a+8(FP), R1
	MOVD  nblk+16(FP), R2
	MOVD  grid+24(FP), R3
	VMOVI $0, V0.B16
	VMOVI $0, V1.B16
	CMP   $0, R2
	BLE   done

	MOVD  $ggmlArmSignLo<>(SB), R12
	VLD1  (R12), [V24.S4]
	MOVD  $ggmlArmSignHi<>(SB), R12
	VLD1  (R12), [V25.S4]
	MOVD  $ggmlArmSignBit<>(SB), R12
	VLD1  (R12), [V26.S4]

blk_loop:
	MOVHU (R0), R4
	VMOV  R4, V29.H[0]
	FCVTL_4S(29, 29) // F29 = d

	MOVD  $0, R5 // ib = 0..7
sub_loop:
	ADD     $106, R0, R12
	LSR     $1, R5, R7
	MOVBU   (R12)(R7), R6 // scales[ib/2]
	AND     $1, R5, R7
	LSL     $2, R7, R7
	LSR     R7, R6, R6
	AND     $0x0F, R6, R6
	ADD     R6, R6, R6
	ADD     $1, R6, R6 // 1 + 2*sc
	UCVTFWS R6, F20
	FMULS   F29, F20, F20
	DUP0_4S(20, 20) // db = d * float32(1+2*sc)

	ADD   $66, R0, R12
	MOVBU (R12)(R5), R8 // qh[ib]
	ADD   $2, R0, R14
	ADD   R5<<3, R14, R14 // &qs[8*ib]
	ADD   $74, R0, R15
	ADD   R5<<2, R15, R15 // &signs[4*ib]

	// l = 0
	MOVBU 0(R14), R9
	AND   $1, R8, R12
	ORR   R12<<8, R9, R9
	MOVBU 1(R14), R13
	UBFX  $1, R8, $1, R12
	ORR   R12<<8, R13, R13
	MOVBU 0(R15), R10
	IQ3_SIGNED_DOT_8(20)

	// l = 1
	MOVBU 2(R14), R9
	UBFX  $2, R8, $1, R12
	ORR   R12<<8, R9, R9
	MOVBU 3(R14), R13
	UBFX  $3, R8, $1, R12
	ORR   R12<<8, R13, R13
	MOVBU 1(R15), R10
	IQ3_SIGNED_DOT_8(20)

	// l = 2
	MOVBU 4(R14), R9
	UBFX  $4, R8, $1, R12
	ORR   R12<<8, R9, R9
	MOVBU 5(R14), R13
	UBFX  $5, R8, $1, R12
	ORR   R12<<8, R13, R13
	MOVBU 2(R15), R10
	IQ3_SIGNED_DOT_8(20)

	// l = 3
	MOVBU 6(R14), R9
	UBFX  $6, R8, $1, R12
	ORR   R12<<8, R9, R9
	MOVBU 7(R14), R13
	LSR   $7, R8, R12
	ORR   R12<<8, R13, R13
	MOVBU 3(R15), R10
	IQ3_SIGNED_DOT_8(20)

	ADD   $1, R5, R5
	CMP   $8, R5
	BLT   sub_loop

	ADD   $110, R0, R0
	SUBS  $1, R2, R2
	BNE   blk_loop

done:
	REDUCE_V0V1_TO_F0()
	FMOVS F0, ret+32(FP)
	RET

// func dotIQ4NLNEON(raw *byte, a *float32, nblk int, kv *int8) float32
// Block (18 B, 32 elems): d(f16) [0:2], qs[16] [2:18] (lo -> 0..15, hi -> 16..31).
TEXT ·dotIQ4NLNEON(SB), NOSPLIT, $0-36
	MOVD  raw+0(FP), R0
	MOVD  a+8(FP), R1
	MOVD  nblk+16(FP), R2
	MOVD  kv+24(FP), R3
	VMOVI $0, V0.B16
	VMOVI $0, V1.B16
	CMP   $0, R2
	BLE   done

	VLD1  (R3), [V24.B16] // KValuesIQ4NL[0..15]
	MOVD  $ggmlArmMask0F<>(SB), R12
	VLD1  (R12), [V25.B16]

blk_loop:
	MOVHU (R0), R4
	VMOV  R4, V20.H[0]
	FCVTL_4S(20, 20)
	DUP0_4S(20, 20) // V20 = d

	ADD   $2, R0, R12
	VLD1  (R12), [V3.B16] // 16 bytes of nibbles
	NIBBLE_LUT_DOT_32()

	ADD   $18, R0, R0
	SUBS  $1, R2, R2
	BNE   blk_loop

done:
	REDUCE_V0V1_TO_F0()
	FMOVS F0, ret+32(FP)
	RET

// func dotIQ4XSNEON(raw *byte, a *float32, nblk int, kv *int8) float32
// Block (136 B, 256 elems): d(f16) [0:2], scales_h(u16) [2:4], scales_l[4] [4:8], qs[128] [8:136].
TEXT ·dotIQ4XSNEON(SB), NOSPLIT, $0-36
	MOVD  raw+0(FP), R0
	MOVD  a+8(FP), R1
	MOVD  nblk+16(FP), R2
	MOVD  kv+24(FP), R3
	VMOVI $0, V0.B16
	VMOVI $0, V1.B16
	CMP   $0, R2
	BLE   done

	VLD1  (R3), [V24.B16] // KValuesIQ4NL[0..15]
	MOVD  $ggmlArmMask0F<>(SB), R12
	VLD1  (R12), [V25.B16]

blk_loop:
	MOVHU (R0), R4
	VMOV  R4, V29.H[0]
	FCVTL_4S(29, 29) // F29 = d
	MOVHU 2(R0), R6  // scales_h

	MOVD  $0, R5 // ib = 0..7
sub_loop:
	ADD     $4, R0, R12
	LSR     $1, R5, R7
	MOVBU   (R12)(R7), R8 // scales_l[ib/2]
	AND     $1, R5, R7
	LSL     $2, R7, R7
	LSR     R7, R8, R8
	AND     $0x0F, R8, R8
	AND     $3, R6, R7
	ORR     R7<<4, R8, R8
	LSR     $2, R6, R6
	SUB     $32, R8, R8
	SCVTFWS R8, F20
	FMULS   F29, F20, F20
	DUP0_4S(20, 20) // dl = d * float32(ls-32)

	ADD   $8, R0, R12
	ADD   R5<<4, R12, R12
	VLD1  (R12), [V3.B16] // qs[16*ib : 16*ib+16]
	NIBBLE_LUT_DOT_32()

	ADD   $1, R5, R5
	CMP   $8, R5
	BLT   sub_loop

	ADD   $136, R0, R0
	SUBS  $1, R2, R2
	BNE   blk_loop

done:
	REDUCE_V0V1_TO_F0()
	FMOVS F0, ret+32(FP)
	RET
// Block (36 B, 64 elems): scales[4] ue4m3 [0:4], 4 sub-blocks of 8 B [4:36].
TEXT ·dotNVFP4NEON(SB), NOSPLIT, $0-44
	MOVD  raw+0(FP), R0
	MOVD  a+8(FP), R1
	MOVD  nblk+16(FP), R2
	MOVD  e2m1+24(FP), R3
	MOVD  scaleTab+32(FP), R4
	VMOVI $0, V0.B16
	VMOVI $0, V1.B16
	CMP   $0, R2
	BLE   done

	VLD1  (R3), [V24.B16] // E2M1Doubled[0..15]
	MOVD  $ggmlArmMask0F<>(SB), R12
	VLD1  (R12), [V25.B16]

blk_loop:
	MOVD  $0, R5 // s = 0..3
sub_loop:
	MOVBU (R0)(R5), R6
	MOVWU (R4)(R6<<2), R7
	VDUP  R7, V20.S4 // d

	ADD   $4, R0, R12
	ADD   R5<<3, R12, R12
	FMOVD (R12), F3 // 8 bytes of nibbles

	// Low nibbles -> out[0..7]
	VAND    V25.B16, V3.B16, V4.B16
	TBL_16B(4, 24, 4)
	SXTL_8H(4, 4)
	SXTL_4S(5, 4)
	SXTL2_4S(6, 4)
	SCVTF_4S(5, 5)
	SCVTF_4S(6, 6)
	FMUL_4S(5, 5, 20)
	FMUL_4S(6, 6, 20)
	VLD1.P  32(R1), [V7.S4, V8.S4]
	FMUL_4S(5, 5, 7)
	FMUL_4S(6, 6, 8)
	FADD_4S(0, 0, 5)
	FADD_4S(1, 1, 6)

	// High nibbles -> out[8..15]
	USHR4_16B(4, 3)
	TBL_16B(4, 24, 4)
	SXTL_8H(4, 4)
	SXTL_4S(5, 4)
	SXTL2_4S(6, 4)
	SCVTF_4S(5, 5)
	SCVTF_4S(6, 6)
	FMUL_4S(5, 5, 20)
	FMUL_4S(6, 6, 20)
	VLD1.P  32(R1), [V7.S4, V8.S4]
	FMUL_4S(5, 5, 7)
	FMUL_4S(6, 6, 8)
	FADD_4S(0, 0, 5)
	FADD_4S(1, 1, 6)

	ADD   $1, R5, R5
	CMP   $4, R5
	BLT   sub_loop

	ADD   $36, R0, R0
	SUBS  $1, R2, R2
	BNE   blk_loop

done:
	REDUCE_V0V1_TO_F0()
	FMOVS F0, ret+40(FP)
	RET

// func dotMXFP4NEON(raw *byte, a *float32, nblk int, e2m1 *int8, scaleTab *float32) float32
// Block (17 B, 32 elems): scale e8m0 [0], qs[16] [1:17] (lo -> 0..15, hi -> 16..31).
TEXT ·dotMXFP4NEON(SB), NOSPLIT, $0-44
	MOVD  raw+0(FP), R0
	MOVD  a+8(FP), R1
	MOVD  nblk+16(FP), R2
	MOVD  e2m1+24(FP), R3
	MOVD  scaleTab+32(FP), R4
	VMOVI $0, V0.B16
	VMOVI $0, V1.B16
	CMP   $0, R2
	BLE   done

	VLD1  (R3), [V24.B16] // E2M1Doubled[0..15]
	MOVD  $ggmlArmMask0F<>(SB), R12
	VLD1  (R12), [V25.B16]

blk_loop:
	MOVBU (R0), R6
	MOVWU (R4)(R6<<2), R7
	VDUP  R7, V20.S4 // d

	ADD   $1, R0, R12
	VLD1  (R12), [V3.B16] // 16 bytes of nibbles

	// Low nibbles -> out[0..15]
	VAND    V25.B16, V3.B16, V4.B16
	TBL_16B(4, 24, 4)

	SXTL_8H(9, 4)
	SXTL_4S(5, 9)
	SXTL2_4S(6, 9)
	SCVTF_4S(5, 5)
	SCVTF_4S(6, 6)
	FMUL_4S(5, 5, 20)
	FMUL_4S(6, 6, 20)
	VLD1.P  32(R1), [V7.S4, V8.S4]
	FMUL_4S(5, 5, 7)
	FMUL_4S(6, 6, 8)
	FADD_4S(0, 0, 5)
	FADD_4S(1, 1, 6)

	SXTL2_8H(9, 4)
	SXTL_4S(5, 9)
	SXTL2_4S(6, 9)
	SCVTF_4S(5, 5)
	SCVTF_4S(6, 6)
	FMUL_4S(5, 5, 20)
	FMUL_4S(6, 6, 20)
	VLD1.P  32(R1), [V7.S4, V8.S4]
	FMUL_4S(5, 5, 7)
	FMUL_4S(6, 6, 8)
	FADD_4S(0, 0, 5)
	FADD_4S(1, 1, 6)

	// High nibbles -> out[16..31]
	USHR4_16B(4, 3)
	TBL_16B(4, 24, 4)

	SXTL_8H(9, 4)
	SXTL_4S(5, 9)
	SXTL2_4S(6, 9)
	SCVTF_4S(5, 5)
	SCVTF_4S(6, 6)
	FMUL_4S(5, 5, 20)
	FMUL_4S(6, 6, 20)
	VLD1.P  32(R1), [V7.S4, V8.S4]
	FMUL_4S(5, 5, 7)
	FMUL_4S(6, 6, 8)
	FADD_4S(0, 0, 5)
	FADD_4S(1, 1, 6)

	SXTL2_8H(9, 4)
	SXTL_4S(5, 9)
	SXTL2_4S(6, 9)
	SCVTF_4S(5, 5)
	SCVTF_4S(6, 6)
	FMUL_4S(5, 5, 20)
	FMUL_4S(6, 6, 20)
	VLD1.P  32(R1), [V7.S4, V8.S4]
	FMUL_4S(5, 5, 7)
	FMUL_4S(6, 6, 8)
	FADD_4S(0, 0, 5)
	FADD_4S(1, 1, 6)

	ADD   $17, R0, R0
	SUBS  $1, R2, R2
	BNE   blk_loop

done:
	REDUCE_V0V1_TO_F0()
	FMOVS F0, ret+40(FP)
	RET

// Q2_DOT_16: given 16 element byte-offsets ({0,4,8,12}) in VQ, V24=q2_0Values, V20=d,
// V26=[0,1,2,3]*4, V27..V30=Exp0..Exp3, R1 post-incremented by 64, accumulates 16 elems into V0/V1.
#define Q2_DOT_16(VQ) \
	TBL_16B(12, VQ, 27); \
	TBL_16B(13, VQ, 28); \
	VADD   V26.B16, V12.B16, V12.B16; \
	VADD   V26.B16, V13.B16, V13.B16; \
	TBL_16B(12, 24, 12); \
	TBL_16B(13, 24, 13); \
	FMUL_4S(12, 12, 20); \
	FMUL_4S(13, 13, 20); \
	VLD1.P 32(R1), [V14.S4, V15.S4]; \
	FMUL_4S(12, 12, 14); \
	FMUL_4S(13, 13, 15); \
	FADD_4S(0, 0, 12); \
	FADD_4S(1, 1, 13); \
	TBL_16B(12, VQ, 29); \
	TBL_16B(13, VQ, 30); \
	VADD   V26.B16, V12.B16, V12.B16; \
	VADD   V26.B16, V13.B16, V13.B16; \
	TBL_16B(12, 24, 12); \
	TBL_16B(13, 24, 13); \
	FMUL_4S(12, 12, 20); \
	FMUL_4S(13, 13, 20); \
	VLD1.P 32(R1), [V14.S4, V15.S4]; \
	FMUL_4S(12, 12, 14); \
	FMUL_4S(13, 13, 15); \
	FADD_4S(0, 0, 12); \
	FADD_4S(1, 1, 13)

// func dotQ2_0NEON(raw *byte, a *float32, nblk int, q2vals *float32) float32
// Block (18 B, 64 elems): d(f16) [0:2], qs[16] [2:18] (4x 2-bit codes/byte).
// Pure NEON: unpacks 16 bytes -> 4x16 byte-offsets via ZIP1/ZIP2, then TBL lookup into live q2_0Values.
TEXT ·dotQ2_0NEON(SB), NOSPLIT, $0-36
	MOVD  raw+0(FP), R0
	MOVD  a+8(FP), R1
	MOVD  nblk+16(FP), R2
	MOVD  q2vals+24(FP), R3
	VMOVI $0, V0.B16
	VMOVI $0, V1.B16
	CMP   $0, R2
	BLE   done

	VLD1  (R3), [V24.B16] // q2_0Values[0..3]
	MOVD  $ggmlArmMask0C<>(SB), R12
	VLD1  (R12), [V25.B16]
	MOVD  $ggmlArmLaneOff<>(SB), R12
	VLD1  (R12), [V26.B16]
	MOVD  $ggmlArmExp0<>(SB), R12
	VLD1  (R12), [V27.B16]
	MOVD  $ggmlArmExp1<>(SB), R12
	VLD1  (R12), [V28.B16]
	MOVD  $ggmlArmExp2<>(SB), R12
	VLD1  (R12), [V29.B16]
	MOVD  $ggmlArmExp3<>(SB), R12
	VLD1  (R12), [V30.B16]

blk_loop:
	MOVHU    (R0), R4
	VMOV     R4, V20.H[0]
	FCVTL_4S(20, 20)
	DUP0_4S(20, 20) // V20 = d

	ADD   $2, R0, R12
	VLD1  (R12), [V3.B16] // 16 bytes = 64 2-bit codes

	// Extract 4 planes already scaled by 4 (values in {0, 4, 8, 12}):
	SHL2_16B(4, 3)
	VAND      V25.B16, V4.B16, V4.B16 // p0 = (q & 3) << 2
	VAND      V25.B16, V3.B16, V5.B16 // p1 = ((q >> 2) & 3) << 2
	USHR2_16B(6, 3)
	VAND      V25.B16, V6.B16, V6.B16 // p2 = ((q >> 4) & 3) << 2
	USHR4_16B(7, 3)
	VAND      V25.B16, V7.B16, V7.B16 // p3 = (q >> 6) << 2

	// Interleave planes into exact element order 0..63 in V8, V9, V10, V11:
	ZIP1_16B(16, 4, 5) // t0
	ZIP2_16B(17, 4, 5) // t1
	ZIP1_16B(18, 6, 7) // t2
	ZIP2_16B(19, 6, 7) // t3
	ZIP1_8H(8, 16, 18) // elems 0..15
	ZIP2_8H(9, 16, 18) // elems 16..31
	ZIP1_8H(10, 17, 19) // elems 32..47
	ZIP2_8H(11, 17, 19) // elems 48..63

	Q2_DOT_16(8)
	Q2_DOT_16(9)
	Q2_DOT_16(10)
	Q2_DOT_16(11)

	ADD   $18, R0, R0
	SUBS  $1, R2, R2
	BNE   blk_loop

done:
	REDUCE_V0V1_TO_F0()
	FMOVS F0, ret+32(FP)
	RET
