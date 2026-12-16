// AVX2 W4A8 prefill tile, eight activation rows against one weight row already unpacked by
// unpackW4A8RowI16AVX2 (dot_w4a8_tile_amd64.s). It is dotW4A8Tile4RowW16AVX2 with twice the rows, so
// each group's weight loads, scale broadcast and loop overhead are shared by eight rows instead of four.
//
// Register budget (15 of 16 YMM, no spills):
//   Y0/Y1     the group's 32 unpacked int16 weights
//   Y2        the group's broadcast f32 scale
//   Y3/Y4     per-row widened activations
//   Y5/Y6     per-row VPMADDWD products
//   Y7..Y14   the eight f32 accumulators, live across all groups
//   Y15       epilogue scratch
//
// BIT-IDENTICAL BY CONSTRUCTION to dotW4A8Tile4RowW16AVX2 and so to dotW4A8FoldAVX2: each row's
// per-group body (VPMOVSXBW, VPMADDWD low and high, VPADDD, VCVTDQ2PS, VFMADD231PS by the broadcast
// scale, ascending group) and its horizontal epilogue (VEXTRACTF128 / VADDPS / VHADDPS / VHADDPS) are
// the 4-row tile's, instruction for instruction.

#include "textflag.h"

// func dotW4A8Tile8RowW16AVX2(act *int8, actStride int, w16 *int16, scales *float32, dst *float32, nGroups int)
TEXT ·dotW4A8Tile8RowW16AVX2(SB), NOSPLIT, $0-48
	MOVQ act+0(FP), SI
	MOVQ actStride+8(FP), DX
	MOVQ w16+16(FP), DI
	MOVQ scales+24(FP), BX
	MOVQ nGroups+40(FP), CX
	LEAQ (SI)(DX*1), R8
	LEAQ (R8)(DX*1), R9
	LEAQ (R9)(DX*1), R10
	LEAQ (R10)(DX*1), R11
	LEAQ (R11)(DX*1), R12
	LEAQ (R12)(DX*1), R13
	LEAQ (R13)(DX*1), AX
	MOVQ dst+32(FP), DX

	VXORPS Y7, Y7, Y7
	VXORPS Y8, Y8, Y8
	VXORPS Y9, Y9, Y9
	VXORPS Y10, Y10, Y10
	VXORPS Y11, Y11, Y11
	VXORPS Y12, Y12, Y12
	VXORPS Y13, Y13, Y13
	VXORPS Y14, Y14, Y14

w16x8loop:
	VMOVDQU      (DI), Y0
	VMOVDQU      32(DI), Y1
	VBROADCASTSS (BX), Y2

	VPMOVSXBW   (SI), Y3
	VPMOVSXBW   16(SI), Y4
	VPMADDWD    Y3, Y0, Y5
	VPMADDWD    Y4, Y1, Y6
	VPADDD      Y6, Y5, Y5
	VCVTDQ2PS   Y5, Y5
	VFMADD231PS Y2, Y5, Y7

	VPMOVSXBW   (R8), Y3
	VPMOVSXBW   16(R8), Y4
	VPMADDWD    Y3, Y0, Y5
	VPMADDWD    Y4, Y1, Y6
	VPADDD      Y6, Y5, Y5
	VCVTDQ2PS   Y5, Y5
	VFMADD231PS Y2, Y5, Y8

	VPMOVSXBW   (R9), Y3
	VPMOVSXBW   16(R9), Y4
	VPMADDWD    Y3, Y0, Y5
	VPMADDWD    Y4, Y1, Y6
	VPADDD      Y6, Y5, Y5
	VCVTDQ2PS   Y5, Y5
	VFMADD231PS Y2, Y5, Y9

	VPMOVSXBW   (R10), Y3
	VPMOVSXBW   16(R10), Y4
	VPMADDWD    Y3, Y0, Y5
	VPMADDWD    Y4, Y1, Y6
	VPADDD      Y6, Y5, Y5
	VCVTDQ2PS   Y5, Y5
	VFMADD231PS Y2, Y5, Y10

	VPMOVSXBW   (R11), Y3
	VPMOVSXBW   16(R11), Y4
	VPMADDWD    Y3, Y0, Y5
	VPMADDWD    Y4, Y1, Y6
	VPADDD      Y6, Y5, Y5
	VCVTDQ2PS   Y5, Y5
	VFMADD231PS Y2, Y5, Y11

	VPMOVSXBW   (R12), Y3
	VPMOVSXBW   16(R12), Y4
	VPMADDWD    Y3, Y0, Y5
	VPMADDWD    Y4, Y1, Y6
	VPADDD      Y6, Y5, Y5
	VCVTDQ2PS   Y5, Y5
	VFMADD231PS Y2, Y5, Y12

	VPMOVSXBW   (R13), Y3
	VPMOVSXBW   16(R13), Y4
	VPMADDWD    Y3, Y0, Y5
	VPMADDWD    Y4, Y1, Y6
	VPADDD      Y6, Y5, Y5
	VCVTDQ2PS   Y5, Y5
	VFMADD231PS Y2, Y5, Y13

	VPMOVSXBW   (AX), Y3
	VPMOVSXBW   16(AX), Y4
	VPMADDWD    Y3, Y0, Y5
	VPMADDWD    Y4, Y1, Y6
	VPADDD      Y6, Y5, Y5
	VCVTDQ2PS   Y5, Y5
	VFMADD231PS Y2, Y5, Y14

	ADDQ $64, DI
	ADDQ $4, BX
	ADDQ $32, SI
	ADDQ $32, R8
	ADDQ $32, R9
	ADDQ $32, R10
	ADDQ $32, R11
	ADDQ $32, R12
	ADDQ $32, R13
	ADDQ $32, AX
	SUBQ $1, CX
	JNZ  w16x8loop

	VEXTRACTF128 $1, Y7, X15
	VADDPS       X15, X7, X7
	VHADDPS      X7, X7, X7
	VHADDPS      X7, X7, X7
	MOVSS        X7, (DX)

	VEXTRACTF128 $1, Y8, X15
	VADDPS       X15, X8, X8
	VHADDPS      X8, X8, X8
	VHADDPS      X8, X8, X8
	MOVSS        X8, 4(DX)

	VEXTRACTF128 $1, Y9, X15
	VADDPS       X15, X9, X9
	VHADDPS      X9, X9, X9
	VHADDPS      X9, X9, X9
	MOVSS        X9, 8(DX)

	VEXTRACTF128 $1, Y10, X15
	VADDPS       X15, X10, X10
	VHADDPS      X10, X10, X10
	VHADDPS      X10, X10, X10
	MOVSS        X10, 12(DX)

	VEXTRACTF128 $1, Y11, X15
	VADDPS       X15, X11, X11
	VHADDPS      X11, X11, X11
	VHADDPS      X11, X11, X11
	MOVSS        X11, 16(DX)

	VEXTRACTF128 $1, Y12, X15
	VADDPS       X15, X12, X12
	VHADDPS      X12, X12, X12
	VHADDPS      X12, X12, X12
	MOVSS        X12, 20(DX)

	VEXTRACTF128 $1, Y13, X15
	VADDPS       X15, X13, X13
	VHADDPS      X13, X13, X13
	VHADDPS      X13, X13, X13
	MOVSS        X13, 24(DX)

	VEXTRACTF128 $1, Y14, X15
	VADDPS       X15, X14, X14
	VHADDPS      X14, X14, X14
	VHADDPS      X14, X14, X14
	MOVSS        X14, 28(DX)

	VZEROUPPER
	RET
