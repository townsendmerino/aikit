// AVX2 W4A8 prefill tile, split into a per-column int16 weight unpack and a
// four-activation-row inner product: unpackW4A8RowI16AVX2 writes a canonical
// int4 weight row's centred, sign-extended weights to an int16 scratch once per
// panel pass, and dotW4A8Tile4RowW16AVX2 runs four activation rows against it.
//
// AVX2 has 16 YMM registers where NEON has 32, so the arm64 4x4 tile (16 live
// f32 accumulators) does not fit. Blocking four activation rows against one
// unpacked weight row fits all 16 YMM registers without spills:
//   Y3/Y4          the group's 32 unpacked int16 weights
//   Y11            the group's broadcast f32 scale
//   Y8/Y9/Y10/Y13  the four f32 accumulators, live across all groups
//   Y5/Y6/Y7/Y12   per-row widen and VPMADDWD scratch
//
// Each activation row widens straight from memory via VPMOVSXBW m128 -> YMM
// (one uop on Zen 3 where VMOVDQU + VPMOVSXBW XMM -> YMM is two), and the
// nibble unpack (10 instructions per group) is amortized across the whole
// activation panel instead of paid every four rows.
//
// BIT-IDENTICAL BY CONSTRUCTION to dotW4A8FoldAVX2: unpackW4A8RowI16AVX2 runs
// the fold's exact nibble-unpack sequence (VPAND, VPSRLW, VPAND, VPUNPCKL/HBW,
// VPSUBB 8, VPMOVSXBW to int16) into 64 bytes per 32-element group (low 16
// weights then high 16), and each row's per-group body (VPMADDWD low, VPMADDWD
// high, VPADDD, VCVTDQ2PS, VFMADD231PS by the broadcast group scale, ascending
// group) and horizontal epilogue reduce (VEXTRACTF128 / VADDPS / VHADDPS /
// VHADDPS) match dotW4A8FoldAVX2 instruction for instruction.

#include "textflag.h"

DATA w16mask0F<>+0(SB)/8, $0x0F0F0F0F0F0F0F0F
DATA w16mask0F<>+8(SB)/8, $0x0F0F0F0F0F0F0F0F
GLOBL w16mask0F<>(SB), RODATA|NOPTR, $16

DATA w16const8<>+0(SB)/8, $0x0808080808080808
DATA w16const8<>+8(SB)/8, $0x0808080808080808
GLOBL w16const8<>(SB), RODATA|NOPTR, $16

// func unpackW4A8RowI16AVX2(packed *byte, dst *int16, nGroups int)
TEXT ·unpackW4A8RowI16AVX2(SB), NOSPLIT, $0-24
	MOVQ packed+0(FP), SI
	MOVQ dst+8(FP), DI
	MOVQ nGroups+16(FP), CX

	LEAQ    w16mask0F<>(SB), AX
	VMOVDQU (AX), X14
	LEAQ    w16const8<>(SB), AX
	VMOVDQU (AX), X15

unpackloop:
	VMOVDQU    (SI), X0
	VPAND      X14, X0, X1
	VPSRLW     $4, X0, X2
	VPAND      X14, X2, X2
	VPUNPCKLBW X2, X1, X3
	VPUNPCKHBW X2, X1, X4
	VPSUBB     X15, X3, X3
	VPSUBB     X15, X4, X4
	VPMOVSXBW  X3, Y3
	VPMOVSXBW  X4, Y4
	VMOVDQU    Y3, (DI)
	VMOVDQU    Y4, 32(DI)

	ADDQ $16, SI
	ADDQ $64, DI
	SUBQ $1, CX
	JNZ  unpackloop

	VZEROUPPER
	RET

// func dotW4A8Tile4RowW16AVX2(act *int8, actStride int, w16 *int16, scales *float32, dst *float32, nGroups int)
TEXT ·dotW4A8Tile4RowW16AVX2(SB), NOSPLIT, $0-48
	MOVQ act+0(FP), SI
	MOVQ actStride+8(FP), R11
	MOVQ w16+16(FP), DI
	MOVQ scales+24(FP), BX
	MOVQ dst+32(FP), DX
	MOVQ nGroups+40(FP), CX

	LEAQ (SI)(R11*1), R8
	LEAQ (R8)(R11*1), R9
	LEAQ (R9)(R11*1), R10

	VXORPS Y8, Y8, Y8    // acc row 0
	VXORPS Y9, Y9, Y9    // acc row 1
	VXORPS Y10, Y10, Y10 // acc row 2
	VXORPS Y13, Y13, Y13 // acc row 3

w16loop:
	VMOVDQU      (DI), Y3
	VMOVDQU      32(DI), Y4
	VBROADCASTSS (BX), Y11

	VPMOVSXBW   (SI), Y5
	VPMOVSXBW   16(SI), Y6
	VPMADDWD    Y5, Y3, Y7
	VPMADDWD    Y6, Y4, Y12
	VPADDD      Y12, Y7, Y7
	VCVTDQ2PS   Y7, Y7
	VFMADD231PS Y11, Y7, Y8

	VPMOVSXBW   (R8), Y5
	VPMOVSXBW   16(R8), Y6
	VPMADDWD    Y5, Y3, Y7
	VPMADDWD    Y6, Y4, Y12
	VPADDD      Y12, Y7, Y7
	VCVTDQ2PS   Y7, Y7
	VFMADD231PS Y11, Y7, Y9

	VPMOVSXBW   (R9), Y5
	VPMOVSXBW   16(R9), Y6
	VPMADDWD    Y5, Y3, Y7
	VPMADDWD    Y6, Y4, Y12
	VPADDD      Y12, Y7, Y7
	VCVTDQ2PS   Y7, Y7
	VFMADD231PS Y11, Y7, Y10

	VPMOVSXBW   (R10), Y5
	VPMOVSXBW   16(R10), Y6
	VPMADDWD    Y5, Y3, Y7
	VPMADDWD    Y6, Y4, Y12
	VPADDD      Y12, Y7, Y7
	VCVTDQ2PS   Y7, Y7
	VFMADD231PS Y11, Y7, Y13

	ADDQ $64, DI
	ADDQ $4, BX
	ADDQ $32, SI
	ADDQ $32, R8
	ADDQ $32, R9
	ADDQ $32, R10
	SUBQ $1, CX
	JNZ  w16loop

	VEXTRACTF128 $1, Y8, X11
	VADDPS       X11, X8, X8
	VHADDPS      X8, X8, X8
	VHADDPS      X8, X8, X8
	MOVSS        X8, (DX)

	VEXTRACTF128 $1, Y9, X11
	VADDPS       X11, X9, X9
	VHADDPS      X9, X9, X9
	VHADDPS      X9, X9, X9
	MOVSS        X9, 4(DX)

	VEXTRACTF128 $1, Y10, X11
	VADDPS       X11, X10, X10
	VHADDPS      X10, X10, X10
	VHADDPS      X10, X10, X10
	MOVSS        X10, 8(DX)

	VEXTRACTF128 $1, Y13, X11
	VADDPS       X11, X13, X13
	VHADDPS      X13, X13, X13
	VHADDPS      X13, X13, X13
	MOVSS        X13, 12(DX)

	VZEROUPPER
	RET
