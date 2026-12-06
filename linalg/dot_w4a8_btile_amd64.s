// AVX2 W4A8 prefill tile multiplying bytes: VPMADDUBSW takes the activations as unsigned bytes
// (a + 128) and the int4 weights as signed bytes, 32 products an instruction where the int16 tile
// (dot_w4a8_tile_amd64.s) gets 16 from VPMADDWD.
//
// BIT-IDENTICAL BY CONSTRUCTION to dotW4A8FoldAVX2. The fold's int32 lane j of a 32-value group sums
// k ∈ {2j, 2j+1, 16+2j, 17+2j}. Both operands here are laid out per group with their 16-bit words
// interleaved from the group's two halves ([w0,w8,w1,w9,…,w7,w15], two VPUNPCK*WD), so VPMADDUBSW
// then VPMADDWD by ones puts the same four products in lane j. Each lane is then Σ(a+128)·w; the
// weight row's 128·Σw per lane (written by unpackW4A8RowS8PermAVX2) is subtracted in int32, which
// leaves exactly the fold's lane value. VCVTDQ2PS, VFMADD231PS by the group scale in ascending group
// order, and the horizontal epilogue are the fold's. A pair sum is at most 2·255·8 = 4,080 in
// magnitude, so VPMADDUBSW never saturates.

#include "textflag.h"

DATA b8mask0F<>+0(SB)/8, $0x0F0F0F0F0F0F0F0F
DATA b8mask0F<>+8(SB)/8, $0x0F0F0F0F0F0F0F0F
GLOBL b8mask0F<>(SB), RODATA|NOPTR, $16

DATA b8const8<>+0(SB)/8, $0x0808080808080808
DATA b8const8<>+8(SB)/8, $0x0808080808080808
GLOBL b8const8<>(SB), RODATA|NOPTR, $16

DATA b8bias80<>+0(SB)/8, $0x8080808080808080
DATA b8bias80<>+8(SB)/8, $0x8080808080808080
GLOBL b8bias80<>(SB), RODATA|NOPTR, $16

DATA b8ones8<>+0(SB)/8, $0x0101010101010101
DATA b8ones8<>+8(SB)/8, $0x0101010101010101
DATA b8ones8<>+16(SB)/8, $0x0101010101010101
DATA b8ones8<>+24(SB)/8, $0x0101010101010101
GLOBL b8ones8<>(SB), RODATA|NOPTR, $32

DATA b8ones16<>+0(SB)/8, $0x0001000100010001
DATA b8ones16<>+8(SB)/8, $0x0001000100010001
DATA b8ones16<>+16(SB)/8, $0x0001000100010001
DATA b8ones16<>+24(SB)/8, $0x0001000100010001
GLOBL b8ones16<>(SB), RODATA|NOPTR, $32

// func unpackW4A8RowS8PermAVX2(packed *byte, dst *int8, corr *int32, nGroups int)
TEXT ·unpackW4A8RowS8PermAVX2(SB), NOSPLIT, $0-32
	MOVQ packed+0(FP), SI
	MOVQ dst+8(FP), DI
	MOVQ corr+16(FP), DX
	MOVQ nGroups+24(FP), CX

	LEAQ    b8mask0F<>(SB), AX
	VMOVDQU (AX), X14
	LEAQ    b8const8<>(SB), AX
	VMOVDQU (AX), X15
	LEAQ    b8ones8<>(SB), AX
	VMOVDQU (AX), Y12
	LEAQ    b8ones16<>(SB), AX
	VMOVDQU (AX), Y13

unpackloop:
	VMOVDQU    (SI), X0
	VPAND      X14, X0, X1
	VPSRLW     $4, X0, X2
	VPAND      X14, X2, X2
	VPUNPCKLBW X2, X1, X3 // k0..15 as nibbles
	VPUNPCKHBW X2, X1, X4 // k16..31
	VPSUBB     X15, X3, X3
	VPSUBB     X15, X4, X4
	VPUNPCKLWD X4, X3, X5 // w0,w8,w1,w9,w2,w10,w3,w11
	VPUNPCKHWD X4, X3, X6 // w4,w12,…,w7,w15
	VMOVDQU    X5, (DI)
	VMOVDQU    X6, 16(DI)

	// corr lane j = 128 · (sum of the lane's four weights)
	VINSERTI128 $1, X6, Y5, Y7
	VPMADDUBSW  Y7, Y12, Y8
	VPMADDWD    Y13, Y8, Y8
	VPSLLD      $7, Y8, Y8
	VMOVDQU     Y8, (DX)

	ADDQ $16, SI
	ADDQ $32, DI
	ADDQ $32, DX
	SUBQ $1, CX
	JNZ  unpackloop

	VZEROUPPER
	RET

// func permuteActRowU8AVX2(src *int8, dst *uint8, nGroups int)
TEXT ·permuteActRowU8AVX2(SB), NOSPLIT, $0-24
	MOVQ src+0(FP), SI
	MOVQ dst+8(FP), DI
	MOVQ nGroups+16(FP), CX

	LEAQ    b8bias80<>(SB), AX
	VMOVDQU (AX), X15

permloop:
	VMOVDQU    (SI), X0
	VMOVDQU    16(SI), X1
	VPUNPCKLWD X1, X0, X2
	VPUNPCKHWD X1, X0, X3
	VPXOR      X15, X2, X2
	VPXOR      X15, X3, X3
	VMOVDQU    X2, (DI)
	VMOVDQU    X3, 16(DI)

	ADDQ $32, SI
	ADDQ $32, DI
	SUBQ $1, CX
	JNZ  permloop

	RET

// func dotW4A8Tile4RowB8AVX2(act *uint8, actStride int, w8 *int8, corr *int32, scales *float32, dst *float32, nGroups int)
TEXT ·dotW4A8Tile4RowB8AVX2(SB), NOSPLIT, $0-56
	MOVQ act+0(FP), SI
	MOVQ actStride+8(FP), R11
	MOVQ w8+16(FP), DI
	MOVQ corr+24(FP), R12
	MOVQ scales+32(FP), BX
	MOVQ dst+40(FP), DX
	MOVQ nGroups+48(FP), CX

	LEAQ (SI)(R11*1), R8
	LEAQ (R8)(R11*1), R9
	LEAQ (R9)(R11*1), R10

	LEAQ    b8ones16<>(SB), AX
	VMOVDQU (AX), Y15

	VXORPS Y8, Y8, Y8    // acc row 0
	VXORPS Y9, Y9, Y9    // acc row 1
	VXORPS Y10, Y10, Y10 // acc row 2
	VXORPS Y13, Y13, Y13 // acc row 3

b8loop:
	VMOVDQU      (DI), Y3
	VMOVDQU      (R12), Y14
	VBROADCASTSS (BX), Y11

	VMOVDQU     (SI), Y5
	VPMADDUBSW  Y3, Y5, Y5
	VPMADDWD    Y15, Y5, Y5
	VPSUBD      Y14, Y5, Y5
	VCVTDQ2PS   Y5, Y5
	VFMADD231PS Y11, Y5, Y8

	VMOVDQU     (R8), Y6
	VPMADDUBSW  Y3, Y6, Y6
	VPMADDWD    Y15, Y6, Y6
	VPSUBD      Y14, Y6, Y6
	VCVTDQ2PS   Y6, Y6
	VFMADD231PS Y11, Y6, Y9

	VMOVDQU     (R9), Y7
	VPMADDUBSW  Y3, Y7, Y7
	VPMADDWD    Y15, Y7, Y7
	VPSUBD      Y14, Y7, Y7
	VCVTDQ2PS   Y7, Y7
	VFMADD231PS Y11, Y7, Y10

	VMOVDQU     (R10), Y12
	VPMADDUBSW  Y3, Y12, Y12
	VPMADDWD    Y15, Y12, Y12
	VPSUBD      Y14, Y12, Y12
	VCVTDQ2PS   Y12, Y12
	VFMADD231PS Y11, Y12, Y13

	ADDQ $32, DI
	ADDQ $32, R12
	ADDQ $4, BX
	ADDQ $32, SI
	ADDQ $32, R8
	ADDQ $32, R9
	ADDQ $32, R10
	SUBQ $1, CX
	JNZ  b8loop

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
