//go:build amd64

#include "textflag.h"

// Read-only SIMD constants for the native GGUF AVX2 kernels.
DATA ggmlSignShifts<>+0(SB)/4, $31
DATA ggmlSignShifts<>+4(SB)/4, $30
DATA ggmlSignShifts<>+8(SB)/4, $29
DATA ggmlSignShifts<>+12(SB)/4, $28
DATA ggmlSignShifts<>+16(SB)/4, $27
DATA ggmlSignShifts<>+20(SB)/4, $26
DATA ggmlSignShifts<>+24(SB)/4, $25
DATA ggmlSignShifts<>+28(SB)/4, $24
GLOBL ggmlSignShifts<>(SB), RODATA|NOPTR, $32

DATA ggmlSignBit<>+0(SB)/4, $0x80000000
DATA ggmlSignBit<>+4(SB)/4, $0x80000000
DATA ggmlSignBit<>+8(SB)/4, $0x80000000
DATA ggmlSignBit<>+12(SB)/4, $0x80000000
DATA ggmlSignBit<>+16(SB)/4, $0x80000000
DATA ggmlSignBit<>+20(SB)/4, $0x80000000
DATA ggmlSignBit<>+24(SB)/4, $0x80000000
DATA ggmlSignBit<>+28(SB)/4, $0x80000000
GLOBL ggmlSignBit<>(SB), RODATA|NOPTR, $32

DATA ggmlQ2Shifts<>+0(SB)/4, $0
DATA ggmlQ2Shifts<>+4(SB)/4, $2
DATA ggmlQ2Shifts<>+8(SB)/4, $4
DATA ggmlQ2Shifts<>+12(SB)/4, $6
DATA ggmlQ2Shifts<>+16(SB)/4, $8
DATA ggmlQ2Shifts<>+20(SB)/4, $10
DATA ggmlQ2Shifts<>+24(SB)/4, $12
DATA ggmlQ2Shifts<>+28(SB)/4, $14
GLOBL ggmlQ2Shifts<>(SB), RODATA|NOPTR, $32

DATA ggmlMask3<>+0(SB)/4, $3
DATA ggmlMask3<>+4(SB)/4, $3
DATA ggmlMask3<>+8(SB)/4, $3
DATA ggmlMask3<>+12(SB)/4, $3
DATA ggmlMask3<>+16(SB)/4, $3
DATA ggmlMask3<>+20(SB)/4, $3
DATA ggmlMask3<>+24(SB)/4, $3
DATA ggmlMask3<>+28(SB)/4, $3
GLOBL ggmlMask3<>(SB), RODATA|NOPTR, $32

DATA ggmlMask0F<>+0(SB)/8, $0x0f0f0f0f0f0f0f0f
DATA ggmlMask0F<>+8(SB)/8, $0x0f0f0f0f0f0f0f0f
GLOBL ggmlMask0F<>(SB), RODATA|NOPTR, $16

DATA ggmlHalf<>+0(SB)/4, $0x3f000000    // 0.5
GLOBL ggmlHalf<>(SB), RODATA|NOPTR, $4

DATA ggmlQuarter<>+0(SB)/4, $0x3e800000 // 0.25
GLOBL ggmlQuarter<>(SB), RODATA|NOPTR, $4

// REDUCE_Y0_TO_X0 reduces Y0 = [l0,l1,l2,l3,l4,l5,l6,l7] to
// X0[0] = ((l0+l4)+(l2+l6)) + ((l1+l5)+(l3+l7)), bit-identical to dotLanes8Scalar.
#define REDUCE_Y0_TO_X0() \
	VEXTRACTF128 $1, Y0, X1; \
	VADDPS       X1, X0, X0; \
	VMOVHLPS     X0, X0, X1; \
	VADDPS       X1, X0, X0; \
	VSHUFPS      $1, X0, X0, X1; \
	VADDSS       X1, X0, X0

// NIBBLE_LUT_DOT_32: given 16 nibble bytes in X3 (lo -> 0..15, hi -> 16..31),
// 16-entry int8 LUT in X12, 0x0F mask in X13, broadcast scale in Y2,
// activation pointer DI (reads 0..124), accumulates 32 elems into Y0.
// Clobbers X4, X5, Y5.
#define NIBBLE_LUT_DOT_32() \
	VPAND     X13, X3, X4; \
	VPSHUFB   X4, X12, X4; \
	VPMOVSXBD X4, Y5; \
	VCVTDQ2PS Y5, Y5; \
	VMULPS    Y2, Y5, Y5; \
	VMULPS    0(DI), Y5, Y5; \
	VADDPS    Y5, Y0, Y0; \
	VPSRLDQ   $8, X4, X5; \
	VPMOVSXBD X5, Y5; \
	VCVTDQ2PS Y5, Y5; \
	VMULPS    Y2, Y5, Y5; \
	VMULPS    32(DI), Y5, Y5; \
	VADDPS    Y5, Y0, Y0; \
	VPSRLW    $4, X3, X4; \
	VPAND     X13, X4, X4; \
	VPSHUFB   X4, X12, X4; \
	VPMOVSXBD X4, Y5; \
	VCVTDQ2PS Y5, Y5; \
	VMULPS    Y2, Y5, Y5; \
	VMULPS    64(DI), Y5, Y5; \
	VADDPS    Y5, Y0, Y0; \
	VPSRLDQ   $8, X4, X5; \
	VPMOVSXBD X5, Y5; \
	VCVTDQ2PS Y5, Y5; \
	VMULPS    Y2, Y5, Y5; \
	VMULPS    96(DI), Y5, Y5; \
	VADDPS    Y5, Y0, Y0

// func dotLanes8AVX2(w, a *float32, n int) float32
// Bit-identical to dotLanes8Scalar: VMULPS + VADDPS (no FMA) in 8 lanes, then exact tree reduction.
TEXT ·dotLanes8AVX2(SB), NOSPLIT, $0-28
	MOVQ    w+0(FP), SI
	MOVQ    a+8(FP), DI
	MOVQ    n+16(FP), CX
	VXORPS  Y0, Y0, Y0
	SHRQ    $3, CX
	JZ      done

loop:
	VMOVUPS (SI), Y1
	VMULPS  (DI), Y1, Y1
	VADDPS  Y1, Y0, Y0
	ADDQ    $32, SI
	ADDQ    $32, DI
	DECQ    CX
	JNZ     loop

done:
	REDUCE_Y0_TO_X0()
	VMOVSS  X0, ret+24(FP)
	VZEROUPPER
	RET

// func dotIQ2SAVX2(raw *byte, a *float32, nblk int, grid *int8) float32
// Block layout (82 B, 256 elems): d(f16) [0:2], qs[32] [2:34], signs[32] [34:66], qh[8] [66:74], scales[8] [74:82].
TEXT ·dotIQ2SAVX2(SB), NOSPLIT, $0-36
	MOVQ    raw+0(FP), SI
	MOVQ    a+8(FP), DI
	MOVQ    nblk+16(FP), CX
	MOVQ    grid+24(FP), BX
	VXORPS  Y0, Y0, Y0
	TESTQ   CX, CX
	JLE     done

	VMOVDQU ggmlSignShifts<>(SB), Y14
	VMOVDQU ggmlSignBit<>(SB), Y15
	VMOVSS  ggmlHalf<>(SB), X12
	VMOVSS  ggmlQuarter<>(SB), X13

blk_loop:
	MOVWLZX   (SI), AX
	VMOVD     AX, X1
	VCVTPH2PS X1, X11 // X11 = d

	XORQ    R8, R8 // ib = 0..7
sub_loop:
	MOVBLZX 74(SI)(R8*1), R9 // scales[ib]
	MOVL    R9, R10
	ANDL    $0x0F, R10
	SHRL    $4, R9

	// db0 = (d * (0.5 + float32(sc_lo))) * 0.25 -> Y9
	VCVTSI2SSL R10, X2, X2
	VADDSS     X12, X2, X2
	VMULSS     X11, X2, X2
	VMULSS     X13, X2, X2
	VBROADCASTSS X2, Y9

	// db1 = (d * (0.5 + float32(sc_hi))) * 0.25 -> Y10
	VCVTSI2SSL R9, X2, X2
	VADDSS     X12, X2, X2
	VMULSS     X11, X2, X2
	VMULSS     X13, X2, X2
	VBROADCASTSS X2, Y10

	MOVBLZX 66(SI)(R8*1), R11 // qh[ib]
	LEAQ    (R8*4), R12       // k = 4*ib

	// l = 0 (db0, qh >> 0)
	MOVBLZX 2(SI)(R12*1), AX
	MOVL    R11, DX
	ANDL    $3, DX
	SHLL    $8, DX
	ORL     DX, AX
	VMOVQ   (BX)(AX*8), X4
	VPMOVSXBD X4, Y4
	VCVTDQ2PS Y4, Y4
	VMULPS  Y9, Y4, Y4
	MOVBLZX 34(SI)(R12*1), AX
	VMOVD   AX, X5
	VPBROADCASTD X5, Y5
	VPSLLVD Y14, Y5, Y5
	VPAND   Y15, Y5, Y5
	VXORPS  Y5, Y4, Y4
	VMULPS  0(DI), Y4, Y4
	VADDPS  Y4, Y0, Y0

	// l = 1 (db0, qh >> 2)
	MOVBLZX 3(SI)(R12*1), AX
	MOVL    R11, DX
	SHRL    $2, DX
	ANDL    $3, DX
	SHLL    $8, DX
	ORL     DX, AX
	VMOVQ   (BX)(AX*8), X4
	VPMOVSXBD X4, Y4
	VCVTDQ2PS Y4, Y4
	VMULPS  Y9, Y4, Y4
	MOVBLZX 35(SI)(R12*1), AX
	VMOVD   AX, X5
	VPBROADCASTD X5, Y5
	VPSLLVD Y14, Y5, Y5
	VPAND   Y15, Y5, Y5
	VXORPS  Y5, Y4, Y4
	VMULPS  32(DI), Y4, Y4
	VADDPS  Y4, Y0, Y0

	// l = 2 (db1, qh >> 4)
	MOVBLZX 4(SI)(R12*1), AX
	MOVL    R11, DX
	SHRL    $4, DX
	ANDL    $3, DX
	SHLL    $8, DX
	ORL     DX, AX
	VMOVQ   (BX)(AX*8), X4
	VPMOVSXBD X4, Y4
	VCVTDQ2PS Y4, Y4
	VMULPS  Y10, Y4, Y4
	MOVBLZX 36(SI)(R12*1), AX
	VMOVD   AX, X5
	VPBROADCASTD X5, Y5
	VPSLLVD Y14, Y5, Y5
	VPAND   Y15, Y5, Y5
	VXORPS  Y5, Y4, Y4
	VMULPS  64(DI), Y4, Y4
	VADDPS  Y4, Y0, Y0

	// l = 3 (db1, qh >> 6)
	MOVBLZX 5(SI)(R12*1), AX
	MOVL    R11, DX
	SHRL    $6, DX
	SHLL    $8, DX
	ORL     DX, AX
	VMOVQ   (BX)(AX*8), X4
	VPMOVSXBD X4, Y4
	VCVTDQ2PS Y4, Y4
	VMULPS  Y10, Y4, Y4
	MOVBLZX 37(SI)(R12*1), AX
	VMOVD   AX, X5
	VPBROADCASTD X5, Y5
	VPSLLVD Y14, Y5, Y5
	VPAND   Y15, Y5, Y5
	VXORPS  Y5, Y4, Y4
	VMULPS  96(DI), Y4, Y4
	VADDPS  Y4, Y0, Y0

	ADDQ    $128, DI
	INCQ    R8
	CMPQ    R8, $8
	JL      sub_loop

	ADDQ    $82, SI
	DECQ    CX
	JNZ     blk_loop

done:
	REDUCE_Y0_TO_X0()
	VMOVSS  X0, ret+32(FP)
	VZEROUPPER
	RET

// func dotIQ2XXSAVX2(raw *byte, a *float32, nblk int, grid *int8, ksigns *byte) float32
// Block layout (66 B, 256 elems): d(f16) [0:2], 8 sub-blocks of 8 B (q[4] grid idx + aux u32).
TEXT ·dotIQ2XXSAVX2(SB), NOSPLIT, $0-44
	MOVQ    raw+0(FP), SI
	MOVQ    a+8(FP), DI
	MOVQ    nblk+16(FP), CX
	MOVQ    grid+24(FP), BX
	MOVQ    ksigns+32(FP), R13
	VXORPS  Y0, Y0, Y0
	TESTQ   CX, CX
	JLE     done

	VMOVDQU ggmlSignShifts<>(SB), Y14
	VMOVDQU ggmlSignBit<>(SB), Y15
	VMOVSS  ggmlHalf<>(SB), X12
	VMOVSS  ggmlQuarter<>(SB), X13

blk_loop:
	MOVWLZX   (SI), AX
	VMOVD     AX, X1
	VCVTPH2PS X1, X11 // X11 = d
	ADDQ      $2, SI

	MOVQ    $8, R8
sub_loop:
	MOVL    4(SI), R9 // aux
	MOVL    R9, R10
	SHRL    $28, R10
	VCVTSI2SSL R10, X2, X2
	VADDSS     X12, X2, X2
	VMULSS     X11, X2, X2
	VMULSS     X13, X2, X2
	VBROADCASTSS X2, Y9 // db

	// l = 0
	MOVBLZX 0(SI), AX
	VMOVQ   (BX)(AX*8), X4
	VPMOVSXBD X4, Y4
	VCVTDQ2PS Y4, Y4
	VMULPS  Y9, Y4, Y4
	MOVL    R9, DX
	ANDL    $127, DX
	MOVBLZX (R13)(DX*1), AX
	VMOVD   AX, X5
	VPBROADCASTD X5, Y5
	VPSLLVD Y14, Y5, Y5
	VPAND   Y15, Y5, Y5
	VXORPS  Y5, Y4, Y4
	VMULPS  0(DI), Y4, Y4
	VADDPS  Y4, Y0, Y0

	// l = 1
	MOVBLZX 1(SI), AX
	VMOVQ   (BX)(AX*8), X4
	VPMOVSXBD X4, Y4
	VCVTDQ2PS Y4, Y4
	VMULPS  Y9, Y4, Y4
	MOVL    R9, DX
	SHRL    $7, DX
	ANDL    $127, DX
	MOVBLZX (R13)(DX*1), AX
	VMOVD   AX, X5
	VPBROADCASTD X5, Y5
	VPSLLVD Y14, Y5, Y5
	VPAND   Y15, Y5, Y5
	VXORPS  Y5, Y4, Y4
	VMULPS  32(DI), Y4, Y4
	VADDPS  Y4, Y0, Y0

	// l = 2
	MOVBLZX 2(SI), AX
	VMOVQ   (BX)(AX*8), X4
	VPMOVSXBD X4, Y4
	VCVTDQ2PS Y4, Y4
	VMULPS  Y9, Y4, Y4
	MOVL    R9, DX
	SHRL    $14, DX
	ANDL    $127, DX
	MOVBLZX (R13)(DX*1), AX
	VMOVD   AX, X5
	VPBROADCASTD X5, Y5
	VPSLLVD Y14, Y5, Y5
	VPAND   Y15, Y5, Y5
	VXORPS  Y5, Y4, Y4
	VMULPS  64(DI), Y4, Y4
	VADDPS  Y4, Y0, Y0

	// l = 3
	MOVBLZX 3(SI), AX
	VMOVQ   (BX)(AX*8), X4
	VPMOVSXBD X4, Y4
	VCVTDQ2PS Y4, Y4
	VMULPS  Y9, Y4, Y4
	MOVL    R9, DX
	SHRL    $21, DX
	ANDL    $127, DX
	MOVBLZX (R13)(DX*1), AX
	VMOVD   AX, X5
	VPBROADCASTD X5, Y5
	VPSLLVD Y14, Y5, Y5
	VPAND   Y15, Y5, Y5
	VXORPS  Y5, Y4, Y4
	VMULPS  96(DI), Y4, Y4
	VADDPS  Y4, Y0, Y0

	ADDQ    $8, SI
	ADDQ    $128, DI
	DECQ    R8
	JNZ     sub_loop

	DECQ    CX
	JNZ     blk_loop

done:
	REDUCE_Y0_TO_X0()
	VMOVSS  X0, ret+40(FP)
	VZEROUPPER
	RET

// func dotIQ2XSAVX2(raw *byte, a *float32, nblk int, grid *int8, ksigns *byte) float32
// Block layout (74 B, 256 elems): d(f16) [0:2], qs[32] u16 [2:66], scales[8] [66:74].
TEXT ·dotIQ2XSAVX2(SB), NOSPLIT, $0-44
	MOVQ    raw+0(FP), SI
	MOVQ    a+8(FP), DI
	MOVQ    nblk+16(FP), CX
	MOVQ    grid+24(FP), BX
	MOVQ    ksigns+32(FP), R13
	VXORPS  Y0, Y0, Y0
	TESTQ   CX, CX
	JLE     done

	VMOVDQU ggmlSignShifts<>(SB), Y14
	VMOVDQU ggmlSignBit<>(SB), Y15
	VMOVSS  ggmlHalf<>(SB), X12
	VMOVSS  ggmlQuarter<>(SB), X13

blk_loop:
	MOVWLZX   (SI), AX
	VMOVD     AX, X1
	VCVTPH2PS X1, X11 // X11 = d

	XORQ    R8, R8 // ib = 0..7
sub_loop:
	MOVBLZX 66(SI)(R8*1), R9
	MOVL    R9, R10
	ANDL    $0x0F, R10
	SHRL    $4, R9

	VCVTSI2SSL R10, X2, X2
	VADDSS     X12, X2, X2
	VMULSS     X11, X2, X2
	VMULSS     X13, X2, X2
	VBROADCASTSS X2, Y9 // db0

	VCVTSI2SSL R9, X2, X2
	VADDSS     X12, X2, X2
	VMULSS     X11, X2, X2
	VMULSS     X13, X2, X2
	VBROADCASTSS X2, Y10 // db1

	LEAQ    2(SI)(R8*8), R12 // &qs[4*ib]

	// l = 0 (db0)
	MOVWLZX 0(R12), DX
	MOVL    DX, AX
	ANDL    $511, AX
	SHRL    $9, DX
	VMOVQ   (BX)(AX*8), X4
	VPMOVSXBD X4, Y4
	VCVTDQ2PS Y4, Y4
	VMULPS  Y9, Y4, Y4
	MOVBLZX (R13)(DX*1), AX
	VMOVD   AX, X5
	VPBROADCASTD X5, Y5
	VPSLLVD Y14, Y5, Y5
	VPAND   Y15, Y5, Y5
	VXORPS  Y5, Y4, Y4
	VMULPS  0(DI), Y4, Y4
	VADDPS  Y4, Y0, Y0

	// l = 1 (db0)
	MOVWLZX 2(R12), DX
	MOVL    DX, AX
	ANDL    $511, AX
	SHRL    $9, DX
	VMOVQ   (BX)(AX*8), X4
	VPMOVSXBD X4, Y4
	VCVTDQ2PS Y4, Y4
	VMULPS  Y9, Y4, Y4
	MOVBLZX (R13)(DX*1), AX
	VMOVD   AX, X5
	VPBROADCASTD X5, Y5
	VPSLLVD Y14, Y5, Y5
	VPAND   Y15, Y5, Y5
	VXORPS  Y5, Y4, Y4
	VMULPS  32(DI), Y4, Y4
	VADDPS  Y4, Y0, Y0

	// l = 2 (db1)
	MOVWLZX 4(R12), DX
	MOVL    DX, AX
	ANDL    $511, AX
	SHRL    $9, DX
	VMOVQ   (BX)(AX*8), X4
	VPMOVSXBD X4, Y4
	VCVTDQ2PS Y4, Y4
	VMULPS  Y10, Y4, Y4
	MOVBLZX (R13)(DX*1), AX
	VMOVD   AX, X5
	VPBROADCASTD X5, Y5
	VPSLLVD Y14, Y5, Y5
	VPAND   Y15, Y5, Y5
	VXORPS  Y5, Y4, Y4
	VMULPS  64(DI), Y4, Y4
	VADDPS  Y4, Y0, Y0

	// l = 3 (db1)
	MOVWLZX 6(R12), DX
	MOVL    DX, AX
	ANDL    $511, AX
	SHRL    $9, DX
	VMOVQ   (BX)(AX*8), X4
	VPMOVSXBD X4, Y4
	VCVTDQ2PS Y4, Y4
	VMULPS  Y10, Y4, Y4
	MOVBLZX (R13)(DX*1), AX
	VMOVD   AX, X5
	VPBROADCASTD X5, Y5
	VPSLLVD Y14, Y5, Y5
	VPAND   Y15, Y5, Y5
	VXORPS  Y5, Y4, Y4
	VMULPS  96(DI), Y4, Y4
	VADDPS  Y4, Y0, Y0

	ADDQ    $128, DI
	INCQ    R8
	CMPQ    R8, $8
	JL      sub_loop

	ADDQ    $74, SI
	DECQ    CX
	JNZ     blk_loop

done:
	REDUCE_Y0_TO_X0()
	VMOVSS  X0, ret+40(FP)
	VZEROUPPER
	RET

// func dotIQ1SAVX2(raw *byte, a *float32, nblk int, grid *int8) float32
// Block layout (50 B, 256 elems): d(f16) [0:2], qs[32] [2:34], qh[8] u16 [34:50].
TEXT ·dotIQ1SAVX2(SB), NOSPLIT, $0-36
	MOVQ    raw+0(FP), SI
	MOVQ    a+8(FP), DI
	MOVQ    nblk+16(FP), CX
	MOVQ    grid+24(FP), BX
	VXORPS  Y0, Y0, Y0
	TESTQ   CX, CX
	JLE     done

blk_loop:
	MOVWLZX   (SI), AX
	VMOVD     AX, X1
	VCVTPH2PS X1, X11 // X11 = d

	XORQ    R8, R8 // ib = 0..7
sub_loop:
	MOVWLZX 34(SI)(R8*2), R9 // qh[ib]

	// dl = d * float32(2*((qh>>12)&7)+1) -> Y9
	MOVL    R9, R10
	SHRL    $12, R10
	ANDL    $7, R10
	LEAL    1(R10*2), R10
	VCVTSI2SSL R10, X2, X2
	VMULSS     X11, X2, X2
	VBROADCASTSS X2, Y9

	// delta = (qh & 0x8000 != 0) ? -0.125 : +0.125 -> Y10
	MOVL    R9, R10
	ANDL    $0x8000, R10
	SHLL    $16, R10
	ORL     $0x3e000000, R10 // float32(0.125) | sign
	VMOVD   R10, X3
	VBROADCASTSS X3, Y10

	LEAQ    (R8*4), R12 // 4*ib

	// l = 0
	MOVBLZX 2(SI)(R12*1), AX
	MOVL    R9, DX
	ANDL    $7, DX
	SHLL    $8, DX
	ORL     DX, AX
	VMOVQ   (BX)(AX*8), X4
	VPMOVSXBD X4, Y4
	VCVTDQ2PS Y4, Y4
	VADDPS  Y10, Y4, Y4
	VMULPS  Y9, Y4, Y4
	VMULPS  0(DI), Y4, Y4
	VADDPS  Y4, Y0, Y0

	// l = 1
	MOVBLZX 3(SI)(R12*1), AX
	MOVL    R9, DX
	SHRL    $3, DX
	ANDL    $7, DX
	SHLL    $8, DX
	ORL     DX, AX
	VMOVQ   (BX)(AX*8), X4
	VPMOVSXBD X4, Y4
	VCVTDQ2PS Y4, Y4
	VADDPS  Y10, Y4, Y4
	VMULPS  Y9, Y4, Y4
	VMULPS  32(DI), Y4, Y4
	VADDPS  Y4, Y0, Y0

	// l = 2
	MOVBLZX 4(SI)(R12*1), AX
	MOVL    R9, DX
	SHRL    $6, DX
	ANDL    $7, DX
	SHLL    $8, DX
	ORL     DX, AX
	VMOVQ   (BX)(AX*8), X4
	VPMOVSXBD X4, Y4
	VCVTDQ2PS Y4, Y4
	VADDPS  Y10, Y4, Y4
	VMULPS  Y9, Y4, Y4
	VMULPS  64(DI), Y4, Y4
	VADDPS  Y4, Y0, Y0

	// l = 3
	MOVBLZX 5(SI)(R12*1), AX
	MOVL    R9, DX
	SHRL    $9, DX
	ANDL    $7, DX
	SHLL    $8, DX
	ORL     DX, AX
	VMOVQ   (BX)(AX*8), X4
	VPMOVSXBD X4, Y4
	VCVTDQ2PS Y4, Y4
	VADDPS  Y10, Y4, Y4
	VMULPS  Y9, Y4, Y4
	VMULPS  96(DI), Y4, Y4
	VADDPS  Y4, Y0, Y0

	ADDQ    $128, DI
	INCQ    R8
	CMPQ    R8, $8
	JL      sub_loop

	ADDQ    $50, SI
	DECQ    CX
	JNZ     blk_loop

done:
	REDUCE_Y0_TO_X0()
	VMOVSS  X0, ret+32(FP)
	VZEROUPPER
	RET

// func dotIQ1MAVX2(raw *byte, a *float32, nblk int, grid *int8) float32
// Block layout (56 B, 256 elems): qs[32] [0:32], qh[16] [32:48], scales[8] (4x u16 LE) [48:56].
TEXT ·dotIQ1MAVX2(SB), NOSPLIT, $0-36
	MOVQ    raw+0(FP), SI
	MOVQ    a+8(FP), DI
	MOVQ    nblk+16(FP), CX
	MOVQ    grid+24(FP), BX
	VXORPS  Y0, Y0, Y0
	TESTQ   CX, CX
	JLE     done

blk_loop:
	// Assemble f16 super-scale d from the top nibbles of the four u16 scales at 48(SI).
	MOVQ      48(SI), R13
	MOVQ      R13, AX
	SHRQ      $12, AX
	ANDL      $0x000F, AX
	MOVQ      R13, DX
	SHRQ      $24, DX
	ANDL      $0x00F0, DX
	ORL       DX, AX
	MOVQ      R13, DX
	SHRQ      $36, DX
	ANDL      $0x0F00, DX
	ORL       DX, AX
	MOVQ      R13, DX
	SHRQ      $48, DX
	ANDL      $0xF000, DX
	ORL       DX, AX
	VMOVD     AX, X1
	VCVTPH2PS X1, X15 // X15 = d

	XORQ    R8, R8 // ib = 0..7
sub_loop:
	MOVQ    R8, R10
	SHRQ    $1, R10
	MOVWLZX 48(SI)(R10*2), R10
	TESTQ   $1, R8
	JZ      sc_even
	SHRL    $6, R10
sc_even:
	// dl0 = d * float32(2*(sc&7)+1) -> Y9
	MOVL         R10, R11
	ANDL         $7, R11
	LEAL         1(R11*2), R11
	VCVTSI2SSL   R11, X2, X2
	VMULSS       X15, X2, X2
	VBROADCASTSS X2, Y9

	// dl1 = d * float32(2*((sc>>3)&7)+1) -> Y10
	SHRL         $3, R10
	ANDL         $7, R10
	LEAL         1(R10*2), R10
	VCVTSI2SSL   R10, X2, X2
	VMULSS       X15, X2, X2
	VBROADCASTSS X2, Y10

	MOVWLZX 32(SI)(R8*2), R9 // qh[2*ib : 2*ib+2]
	LEAQ    (SI)(R8*4), R12  // &qs[4*ib]

	// l = 0 (dl0)
	MOVBLZX      0(R12), AX
	MOVL         R9, DX
	ANDL         $7, DX
	SHLL         $8, DX
	ORL          DX, AX
	MOVL         R9, DX
	ANDL         $8, DX
	SHLL         $28, DX
	ORL          $0x3e000000, DX
	VMOVD        DX, X3
	VBROADCASTSS X3, Y11
	VMOVQ        (BX)(AX*8), X4
	VPMOVSXBD    X4, Y4
	VCVTDQ2PS    Y4, Y4
	VADDPS       Y11, Y4, Y4
	VMULPS       Y9, Y4, Y4
	VMULPS       0(DI), Y4, Y4
	VADDPS       Y4, Y0, Y0

	// l = 1 (dl0)
	MOVBLZX      1(R12), AX
	MOVL         R9, DX
	SHRL         $4, DX
	ANDL         $7, DX
	SHLL         $8, DX
	ORL          DX, AX
	MOVL         R9, DX
	ANDL         $0x80, DX
	SHLL         $24, DX
	ORL          $0x3e000000, DX
	VMOVD        DX, X3
	VBROADCASTSS X3, Y11
	VMOVQ        (BX)(AX*8), X4
	VPMOVSXBD    X4, Y4
	VCVTDQ2PS    Y4, Y4
	VADDPS       Y11, Y4, Y4
	VMULPS       Y9, Y4, Y4
	VMULPS       32(DI), Y4, Y4
	VADDPS       Y4, Y0, Y0

	// l = 2 (dl1)
	MOVBLZX      2(R12), AX
	MOVL         R9, DX
	SHRL         $8, DX
	ANDL         $7, DX
	SHLL         $8, DX
	ORL          DX, AX
	MOVL         R9, DX
	ANDL         $0x800, DX
	SHLL         $20, DX
	ORL          $0x3e000000, DX
	VMOVD        DX, X3
	VBROADCASTSS X3, Y11
	VMOVQ        (BX)(AX*8), X4
	VPMOVSXBD    X4, Y4
	VCVTDQ2PS    Y4, Y4
	VADDPS       Y11, Y4, Y4
	VMULPS       Y10, Y4, Y4
	VMULPS       64(DI), Y4, Y4
	VADDPS       Y4, Y0, Y0

	// l = 3 (dl1)
	MOVBLZX      3(R12), AX
	MOVL         R9, DX
	SHRL         $12, DX
	ANDL         $7, DX
	SHLL         $8, DX
	ORL          DX, AX
	MOVL         R9, DX
	ANDL         $0x8000, DX
	SHLL         $16, DX
	ORL          $0x3e000000, DX
	VMOVD        DX, X3
	VBROADCASTSS X3, Y11
	VMOVQ        (BX)(AX*8), X4
	VPMOVSXBD    X4, Y4
	VCVTDQ2PS    Y4, Y4
	VADDPS       Y11, Y4, Y4
	VMULPS       Y10, Y4, Y4
	VMULPS       96(DI), Y4, Y4
	VADDPS       Y4, Y0, Y0

	ADDQ    $128, DI
	INCQ    R8
	CMPQ    R8, $8
	JL      sub_loop

	ADDQ    $56, SI
	DECQ    CX
	JNZ     blk_loop

done:
	REDUCE_Y0_TO_X0()
	VMOVSS  X0, ret+32(FP)
	VZEROUPPER
	RET

// func dotIQ3XXSAVX2(raw *byte, a *float32, nblk int, grid *int8, ksigns *byte) float32
// Block layout (98 B, 256 elems): d(f16) [0:2], qs[64] [2:66], aux[8] u32 [66:98].
TEXT ·dotIQ3XXSAVX2(SB), NOSPLIT, $0-44
	MOVQ    raw+0(FP), SI
	MOVQ    a+8(FP), DI
	MOVQ    nblk+16(FP), CX
	MOVQ    grid+24(FP), BX
	MOVQ    ksigns+32(FP), R13
	VXORPS  Y0, Y0, Y0
	TESTQ   CX, CX
	JLE     done

	VMOVDQU ggmlSignShifts<>(SB), Y14
	VMOVDQU ggmlSignBit<>(SB), Y15
	VMOVSS  ggmlHalf<>(SB), X12

blk_loop:
	MOVWLZX   (SI), AX
	VMOVD     AX, X1
	VCVTPH2PS X1, X11 // X11 = d

	XORQ    R8, R8 // ib = 0..7
sub_loop:
	MOVL         66(SI)(R8*4), R9 // aux
	MOVL         R9, R10
	SHRL         $28, R10
	VCVTSI2SSL   R10, X2, X2
	VADDSS       X12, X2, X2
	VMULSS       X11, X2, X2
	VMULSS       X12, X2, X2
	VBROADCASTSS X2, Y9 // db = d * (0.5 + sc) * 0.5

	LEAQ    2(SI)(R8*8), R12 // &qs[8*ib]

	// l = 0
	MOVBLZX      0(R12), AX
	MOVBLZX      1(R12), DX
	MOVL         (BX)(AX*4), AX
	MOVL         (BX)(DX*4), DX
	SHLQ         $32, DX
	ORQ          DX, AX
	VMOVQ        AX, X4
	VPMOVSXBD    X4, Y4
	VCVTDQ2PS    Y4, Y4
	VMULPS       Y9, Y4, Y4
	MOVL         R9, DX
	ANDL         $127, DX
	MOVBLZX      (R13)(DX*1), AX
	VMOVD        AX, X5
	VPBROADCASTD X5, Y5
	VPSLLVD      Y14, Y5, Y5
	VPAND        Y15, Y5, Y5
	VXORPS       Y5, Y4, Y4
	VMULPS       0(DI), Y4, Y4
	VADDPS       Y4, Y0, Y0

	// l = 1
	MOVBLZX      2(R12), AX
	MOVBLZX      3(R12), DX
	MOVL         (BX)(AX*4), AX
	MOVL         (BX)(DX*4), DX
	SHLQ         $32, DX
	ORQ          DX, AX
	VMOVQ        AX, X4
	VPMOVSXBD    X4, Y4
	VCVTDQ2PS    Y4, Y4
	VMULPS       Y9, Y4, Y4
	MOVL         R9, DX
	SHRL         $7, DX
	ANDL         $127, DX
	MOVBLZX      (R13)(DX*1), AX
	VMOVD        AX, X5
	VPBROADCASTD X5, Y5
	VPSLLVD      Y14, Y5, Y5
	VPAND        Y15, Y5, Y5
	VXORPS       Y5, Y4, Y4
	VMULPS       32(DI), Y4, Y4
	VADDPS       Y4, Y0, Y0

	// l = 2
	MOVBLZX      4(R12), AX
	MOVBLZX      5(R12), DX
	MOVL         (BX)(AX*4), AX
	MOVL         (BX)(DX*4), DX
	SHLQ         $32, DX
	ORQ          DX, AX
	VMOVQ        AX, X4
	VPMOVSXBD    X4, Y4
	VCVTDQ2PS    Y4, Y4
	VMULPS       Y9, Y4, Y4
	MOVL         R9, DX
	SHRL         $14, DX
	ANDL         $127, DX
	MOVBLZX      (R13)(DX*1), AX
	VMOVD        AX, X5
	VPBROADCASTD X5, Y5
	VPSLLVD      Y14, Y5, Y5
	VPAND        Y15, Y5, Y5
	VXORPS       Y5, Y4, Y4
	VMULPS       64(DI), Y4, Y4
	VADDPS       Y4, Y0, Y0

	// l = 3
	MOVBLZX      6(R12), AX
	MOVBLZX      7(R12), DX
	MOVL         (BX)(AX*4), AX
	MOVL         (BX)(DX*4), DX
	SHLQ         $32, DX
	ORQ          DX, AX
	VMOVQ        AX, X4
	VPMOVSXBD    X4, Y4
	VCVTDQ2PS    Y4, Y4
	VMULPS       Y9, Y4, Y4
	MOVL         R9, DX
	SHRL         $21, DX
	ANDL         $127, DX
	MOVBLZX      (R13)(DX*1), AX
	VMOVD        AX, X5
	VPBROADCASTD X5, Y5
	VPSLLVD      Y14, Y5, Y5
	VPAND        Y15, Y5, Y5
	VXORPS       Y5, Y4, Y4
	VMULPS       96(DI), Y4, Y4
	VADDPS       Y4, Y0, Y0

	ADDQ    $128, DI
	INCQ    R8
	CMPQ    R8, $8
	JL      sub_loop

	ADDQ    $98, SI
	DECQ    CX
	JNZ     blk_loop

done:
	REDUCE_Y0_TO_X0()
	VMOVSS  X0, ret+40(FP)
	VZEROUPPER
	RET

// func dotIQ3SAVX2(raw *byte, a *float32, nblk int, grid *int8) float32
// Block layout (110 B, 256 elems): d(f16) [0:2], qs[64] [2:66], qh[8] [66:74], signs[32] [74:106], scales[4] [106:110].
TEXT ·dotIQ3SAVX2(SB), NOSPLIT, $0-36
	MOVQ    raw+0(FP), SI
	MOVQ    a+8(FP), DI
	MOVQ    nblk+16(FP), CX
	MOVQ    grid+24(FP), BX
	VXORPS  Y0, Y0, Y0
	TESTQ   CX, CX
	JLE     done

	VMOVDQU ggmlSignShifts<>(SB), Y14
	VMOVDQU ggmlSignBit<>(SB), Y15

blk_loop:
	MOVWLZX   (SI), AX
	VMOVD     AX, X1
	VCVTPH2PS X1, X11 // X11 = d

	XORQ    R8, R8 // ib = 0..7
sub_loop:
	MOVQ    R8, R10
	SHRQ    $1, R10
	MOVBLZX 106(SI)(R10*1), R10
	TESTQ   $1, R8
	JZ      sc_even
	SHRL    $4, R10
sc_even:
	ANDL         $0x0F, R10
	LEAL         1(R10*2), R10 // 1 + 2*sc
	VCVTSI2SSL   R10, X2, X2
	VMULSS       X11, X2, X2
	VBROADCASTSS X2, Y9 // db

	MOVBLZX 66(SI)(R8*1), R11 // qh[ib]
	LEAQ    2(SI)(R8*8), R12  // &qs[8*ib]
	LEAQ    74(SI)(R8*4), R13 // &signs[4*ib]

	// l = 0
	MOVBLZX      0(R12), AX
	MOVL         R11, R9
	ANDL         $1, R9
	SHLL         $8, R9
	ORL          R9, AX
	MOVBLZX      1(R12), DX
	MOVL         R11, R9
	SHRL         $1, R9
	ANDL         $1, R9
	SHLL         $8, R9
	ORL          R9, DX
	MOVL         (BX)(AX*4), AX
	MOVL         (BX)(DX*4), DX
	SHLQ         $32, DX
	ORQ          DX, AX
	VMOVQ        AX, X4
	VPMOVSXBD    X4, Y4
	VCVTDQ2PS    Y4, Y4
	VMULPS       Y9, Y4, Y4
	MOVBLZX      0(R13), AX
	VMOVD        AX, X5
	VPBROADCASTD X5, Y5
	VPSLLVD      Y14, Y5, Y5
	VPAND        Y15, Y5, Y5
	VXORPS       Y5, Y4, Y4
	VMULPS       0(DI), Y4, Y4
	VADDPS       Y4, Y0, Y0

	// l = 1
	MOVBLZX      2(R12), AX
	MOVL         R11, R9
	SHRL         $2, R9
	ANDL         $1, R9
	SHLL         $8, R9
	ORL          R9, AX
	MOVBLZX      3(R12), DX
	MOVL         R11, R9
	SHRL         $3, R9
	ANDL         $1, R9
	SHLL         $8, R9
	ORL          R9, DX
	MOVL         (BX)(AX*4), AX
	MOVL         (BX)(DX*4), DX
	SHLQ         $32, DX
	ORQ          DX, AX
	VMOVQ        AX, X4
	VPMOVSXBD    X4, Y4
	VCVTDQ2PS    Y4, Y4
	VMULPS       Y9, Y4, Y4
	MOVBLZX      1(R13), AX
	VMOVD        AX, X5
	VPBROADCASTD X5, Y5
	VPSLLVD      Y14, Y5, Y5
	VPAND        Y15, Y5, Y5
	VXORPS       Y5, Y4, Y4
	VMULPS       32(DI), Y4, Y4
	VADDPS       Y4, Y0, Y0

	// l = 2
	MOVBLZX      4(R12), AX
	MOVL         R11, R9
	SHRL         $4, R9
	ANDL         $1, R9
	SHLL         $8, R9
	ORL          R9, AX
	MOVBLZX      5(R12), DX
	MOVL         R11, R9
	SHRL         $5, R9
	ANDL         $1, R9
	SHLL         $8, R9
	ORL          R9, DX
	MOVL         (BX)(AX*4), AX
	MOVL         (BX)(DX*4), DX
	SHLQ         $32, DX
	ORQ          DX, AX
	VMOVQ        AX, X4
	VPMOVSXBD    X4, Y4
	VCVTDQ2PS    Y4, Y4
	VMULPS       Y9, Y4, Y4
	MOVBLZX      2(R13), AX
	VMOVD        AX, X5
	VPBROADCASTD X5, Y5
	VPSLLVD      Y14, Y5, Y5
	VPAND        Y15, Y5, Y5
	VXORPS       Y5, Y4, Y4
	VMULPS       64(DI), Y4, Y4
	VADDPS       Y4, Y0, Y0

	// l = 3
	MOVBLZX      6(R12), AX
	MOVL         R11, R9
	SHRL         $6, R9
	ANDL         $1, R9
	SHLL         $8, R9
	ORL          R9, AX
	MOVBLZX      7(R12), DX
	MOVL         R11, R9
	SHRL         $7, R9
	SHLL         $8, R9
	ORL          R9, DX
	MOVL         (BX)(AX*4), AX
	MOVL         (BX)(DX*4), DX
	SHLQ         $32, DX
	ORQ          DX, AX
	VMOVQ        AX, X4
	VPMOVSXBD    X4, Y4
	VCVTDQ2PS    Y4, Y4
	VMULPS       Y9, Y4, Y4
	MOVBLZX      3(R13), AX
	VMOVD        AX, X5
	VPBROADCASTD X5, Y5
	VPSLLVD      Y14, Y5, Y5
	VPAND        Y15, Y5, Y5
	VXORPS       Y5, Y4, Y4
	VMULPS       96(DI), Y4, Y4
	VADDPS       Y4, Y0, Y0

	ADDQ    $128, DI
	INCQ    R8
	CMPQ    R8, $8
	JL      sub_loop

	ADDQ    $110, SI
	DECQ    CX
	JNZ     blk_loop

done:
	REDUCE_Y0_TO_X0()
	VMOVSS  X0, ret+32(FP)
	VZEROUPPER
	RET

// func dotIQ4NLAVX2(raw *byte, a *float32, nblk int, kv *int8) float32
// Block layout (18 B, 32 elems): d(f16) [0:2], qs[16] [2:18] (lo -> 0..15, hi -> 16..31).
TEXT ·dotIQ4NLAVX2(SB), NOSPLIT, $0-36
	MOVQ    raw+0(FP), SI
	MOVQ    a+8(FP), DI
	MOVQ    nblk+16(FP), CX
	MOVQ    kv+24(FP), BX
	VXORPS  Y0, Y0, Y0
	TESTQ   CX, CX
	JLE     done

	VMOVDQU (BX), X12            // KValuesIQ4NL[0..15]
	VMOVDQU ggmlMask0F<>(SB), X13 // 16x 0x0F

blk_loop:
	MOVWLZX      (SI), AX
	VMOVD        AX, X1
	VCVTPH2PS    X1, X1
	VBROADCASTSS X1, Y2  // d
	VMOVDQU      2(SI), X3 // 16 bytes of nibbles
	NIBBLE_LUT_DOT_32()

	ADDQ    $18, SI
	ADDQ    $128, DI
	DECQ    CX
	JNZ     blk_loop

done:
	REDUCE_Y0_TO_X0()
	VMOVSS  X0, ret+32(FP)
	VZEROUPPER
	RET

// func dotIQ4XSAVX2(raw *byte, a *float32, nblk int, kv *int8) float32
// Block layout (136 B, 256 elems): d(f16) [0:2], scales_h(u16) [2:4], scales_l[4] [4:8], qs[128] [8:136].
TEXT ·dotIQ4XSAVX2(SB), NOSPLIT, $0-36
	MOVQ    raw+0(FP), SI
	MOVQ    a+8(FP), DI
	MOVQ    nblk+16(FP), CX
	MOVQ    kv+24(FP), BX
	VXORPS  Y0, Y0, Y0
	TESTQ   CX, CX
	JLE     done

	VMOVDQU (BX), X12            // KValuesIQ4NL[0..15]
	VMOVDQU ggmlMask0F<>(SB), X13 // 16x 0x0F

blk_loop:
	MOVWLZX   (SI), AX
	VMOVD     AX, X1
	VCVTPH2PS X1, X11   // X11 = d
	MOVWLZX   2(SI), R11 // scales_h

	XORQ    R8, R8 // ib = 0..7
sub_loop:
	MOVQ    R8, R10
	SHRQ    $1, R10
	MOVBLZX 4(SI)(R10*1), R10
	TESTQ   $1, R8
	JZ      sc_even
	SHRL    $4, R10
sc_even:
	ANDL         $0x0F, R10
	MOVL         R11, R12
	ANDL         $3, R12
	SHLL         $4, R12
	ORL          R12, R10
	SHRL         $2, R11
	SUBL         $32, R10
	VCVTSI2SSL   R10, X2, X2
	VMULSS       X11, X2, X2
	VBROADCASTSS X2, Y2 // dl = d * float32(ls-32)

	MOVQ    R8, R12
	SHLQ    $4, R12
	VMOVDQU 8(SI)(R12*1), X3 // qs[16*ib : 16*ib+16]
	NIBBLE_LUT_DOT_32()

	ADDQ    $128, DI
	INCQ    R8
	CMPQ    R8, $8
	JL      sub_loop

	ADDQ    $136, SI
	DECQ    CX
	JNZ     blk_loop

done:
	REDUCE_Y0_TO_X0()
	VMOVSS  X0, ret+32(FP)
	VZEROUPPER
	RET

// func dotNVFP4AVX2(raw *byte, a *float32, nblk int, e2m1 *int8, scaleTab *float32) float32
// Block layout (36 B, 64 elems): scales[4] ue4m3 [0:4], 4 sub-blocks of 8 B [4:36].
TEXT ·dotNVFP4AVX2(SB), NOSPLIT, $0-44
	MOVQ    raw+0(FP), SI
	MOVQ    a+8(FP), DI
	MOVQ    nblk+16(FP), CX
	MOVQ    e2m1+24(FP), BX
	MOVQ    scaleTab+32(FP), R13
	VXORPS  Y0, Y0, Y0
	TESTQ   CX, CX
	JLE     done

	VMOVDQU (BX), X12            // E2M1Doubled[0..15]
	VMOVDQU ggmlMask0F<>(SB), X13 // 16x 0x0F

blk_loop:
	XORQ    R8, R8 // s = 0..3
sub_loop:
	MOVBLZX (SI)(R8*1), AX
	VBROADCASTSS (R13)(AX*4), Y2 // d

	VMOVQ   4(SI)(R8*8), X3 // 8 bytes of nibbles

	// Low nibbles -> out[0..7]
	VPAND   X13, X3, X4
	VPSHUFB X4, X12, X4
	VPMOVSXBD X4, Y4
	VCVTDQ2PS Y4, Y4
	VMULPS  Y2, Y4, Y4
	VMULPS  0(DI), Y4, Y4
	VADDPS  Y4, Y0, Y0

	// High nibbles -> out[8..15]
	VPSRLW  $4, X3, X4
	VPAND   X13, X4, X4
	VPSHUFB X4, X12, X4
	VPMOVSXBD X4, Y4
	VCVTDQ2PS Y4, Y4
	VMULPS  Y2, Y4, Y4
	VMULPS  32(DI), Y4, Y4
	VADDPS  Y4, Y0, Y0

	ADDQ    $64, DI
	INCQ    R8
	CMPQ    R8, $4
	JL      sub_loop

	ADDQ    $36, SI
	DECQ    CX
	JNZ     blk_loop

done:
	REDUCE_Y0_TO_X0()
	VMOVSS  X0, ret+40(FP)
	VZEROUPPER
	RET

// func dotMXFP4AVX2(raw *byte, a *float32, nblk int, e2m1 *int8, scaleTab *float32) float32
// Block layout (17 B, 32 elems): scale e8m0 [0], qs[16] [1:17] (lo -> 0..15, hi -> 16..31).
TEXT ·dotMXFP4AVX2(SB), NOSPLIT, $0-44
	MOVQ    raw+0(FP), SI
	MOVQ    a+8(FP), DI
	MOVQ    nblk+16(FP), CX
	MOVQ    e2m1+24(FP), BX
	MOVQ    scaleTab+32(FP), R13
	VXORPS  Y0, Y0, Y0
	TESTQ   CX, CX
	JLE     done

	VMOVDQU (BX), X12            // E2M1Doubled[0..15]
	VMOVDQU ggmlMask0F<>(SB), X13 // 16x 0x0F

blk_loop:
	MOVBLZX (SI), AX
	VBROADCASTSS (R13)(AX*4), Y2 // d
	VMOVDQU 1(SI), X3            // 16 bytes of nibbles

	// Low nibbles -> out[0..15]
	VPAND   X13, X3, X4
	VPSHUFB X4, X12, X4

	VPMOVSXBD X4, Y5
	VCVTDQ2PS Y5, Y5
	VMULPS  Y2, Y5, Y5
	VMULPS  0(DI), Y5, Y5
	VADDPS  Y5, Y0, Y0

	VPSRLDQ $8, X4, X5
	VPMOVSXBD X5, Y5
	VCVTDQ2PS Y5, Y5
	VMULPS  Y2, Y5, Y5
	VMULPS  32(DI), Y5, Y5
	VADDPS  Y5, Y0, Y0

	// High nibbles -> out[16..31]
	VPSRLW  $4, X3, X4
	VPAND   X13, X4, X4
	VPSHUFB X4, X12, X4

	VPMOVSXBD X4, Y5
	VCVTDQ2PS Y5, Y5
	VMULPS  Y2, Y5, Y5
	VMULPS  64(DI), Y5, Y5
	VADDPS  Y5, Y0, Y0

	VPSRLDQ $8, X4, X5
	VPMOVSXBD X5, Y5
	VCVTDQ2PS Y5, Y5
	VMULPS  Y2, Y5, Y5
	VMULPS  96(DI), Y5, Y5
	VADDPS  Y5, Y0, Y0

	ADDQ    $17, SI
	ADDQ    $128, DI
	DECQ    CX
	JNZ     blk_loop

done:
	REDUCE_Y0_TO_X0()
	VMOVSS  X0, ret+40(FP)
	VZEROUPPER
	RET

// func dotQ2_0AVX2(raw *byte, a *float32, nblk int, q2vals *float32) float32
// Block layout (18 B, 64 elems): d(f16) [0:2], qs[16] [2:18] (4x 2-bit codes/byte).
TEXT ·dotQ2_0AVX2(SB), NOSPLIT, $0-36
	MOVQ    raw+0(FP), SI
	MOVQ    a+8(FP), DI
	MOVQ    nblk+16(FP), CX
	MOVQ    q2vals+24(FP), BX
	VXORPS  Y0, Y0, Y0
	TESTQ   CX, CX
	JLE     done

	VBROADCASTF128 (BX), Y12 // q2_0Values[0..3] in both lanes
	VMOVDQU ggmlQ2Shifts<>(SB), Y14
	VMOVDQU ggmlMask3<>(SB), Y15

blk_loop:
	MOVWLZX   (SI), AX
	VMOVD     AX, X1
	VCVTPH2PS X1, X1
	VBROADCASTSS X1, Y2 // d

	XORQ    R8, R8 // 8 pairs of 2 bytes = 16 bytes = 64 elems
grp_loop:
	MOVWLZX 2(SI)(R8*2), AX
	VMOVD   AX, X3
	VPBROADCASTD X3, Y3
	VPSRLVD Y14, Y3, Y3
	VPAND   Y15, Y3, Y3
	VPERMD  Y12, Y3, Y4 // Y4 = q2_0Values[code]
	VMULPS  Y2, Y4, Y4
	VMULPS  (DI), Y4, Y4
	VADDPS  Y4, Y0, Y0

	ADDQ    $32, DI
	INCQ    R8
	CMPQ    R8, $8
	JL      grp_loop

	ADDQ    $18, SI
	DECQ    CX
	JNZ     blk_loop

done:
	REDUCE_Y0_TO_X0()
	VMOVSS  X0, ret+32(FP)
	VZEROUPPER
	RET
