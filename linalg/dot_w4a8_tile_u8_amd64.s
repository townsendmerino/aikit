// AVX2 W4A8 prefill tile on VPMADDUBSW: three kernels that together replace the int16 tile of
// dot_w4a8_tile_amd64.s on the canonical weight layout.
//
//   unpackW4A8RowU8AVX2   one int4 weight row -> centred int8 weights (32 bytes a group) and the group's
//                         per-lane int32 correction, once per panel pass
//   permuteActU8AVX2      one int8 activation row -> unsigned bytes (a ^ 0x80) in the lane order below, once per
//                         panel
//   dotW4A8Tile4RowU8AVX2 four activation rows against one unpacked weight row
//
// WHY IT IS EXACT. VPMADDUBSW multiplies an UNSIGNED byte by a SIGNED byte and adds adjacent products into an
// int16 with signed saturation. Its unsigned operand here is the activation a+128 (0..255); its signed operand is
// the centred weight w (-8..7). A pair's sum lies in [2*255*-8, 2*255*7] = [-4080, 3570], inside int16, so the
// saturation never acts. VPMADDWD against ones then adds the two int16 of each int32 lane, so a lane holds
// sum((a+128)*w) over four bytes, and subtracting 128*sum(w) over the same four bytes, the correction the unpack
// computes, leaves sum(a*w) exactly. Every partial is an int32 integer, so the result equals the int16 tile's lane
// value.
//
// WHICH BYTES MAKE A LANE. The int16 tile's lane i (i = 0..7) is w[2i]a[2i] + w[2i+1]a[2i+1] + w[16+2i]a[16+2i] +
// w[17+2i]a[17+2i], and the f32 accumulators are reduced lane by lane at the end, so a lane must hold the same four
// products for the result to be bit-identical. Bytes 4i..4i+3 of a VPMADDUBSW register are one lane, so both the
// weights and the activations are laid out in the order [2i, 2i+1, 16+2i, 17+2i]: the group's sixteen 16-bit
// words, with word j and word 8+j adjacent.
//
// What follows the integer part is the int16 tile's instruction for instruction (VCVTDQ2PS, VFMADD231PS by the
// group scale, ascending group order, the same VEXTRACTF128/VADDPS/VHADDPS/VHADDPS reduce).

#include "textflag.h"

DATA u8mask0F<>+0(SB)/8, $0x0F0F0F0F0F0F0F0F
DATA u8mask0F<>+8(SB)/8, $0x0F0F0F0F0F0F0F0F
GLOBL u8mask0F<>(SB), RODATA|NOPTR, $16

DATA u8const8<>+0(SB)/8, $0x0808080808080808
DATA u8const8<>+8(SB)/8, $0x0808080808080808
DATA u8const8<>+16(SB)/8, $0x0808080808080808
DATA u8const8<>+24(SB)/8, $0x0808080808080808
GLOBL u8const8<>(SB), RODATA|NOPTR, $32

DATA u8const80<>+0(SB)/8, $0x8080808080808080
DATA u8const80<>+8(SB)/8, $0x8080808080808080
DATA u8const80<>+16(SB)/8, $0x8080808080808080
DATA u8const80<>+24(SB)/8, $0x8080808080808080
GLOBL u8const80<>(SB), RODATA|NOPTR, $32

DATA u8ones16<>+0(SB)/8, $0x0001000100010001
DATA u8ones16<>+8(SB)/8, $0x0001000100010001
DATA u8ones16<>+16(SB)/8, $0x0001000100010001
DATA u8ones16<>+24(SB)/8, $0x0001000100010001
GLOBL u8ones16<>(SB), RODATA|NOPTR, $32

// func unpackW4A8RowU8AVX2(packed *byte, w8 *int8, corr *int32, nGroups int)
TEXT ·unpackW4A8RowU8AVX2(SB), NOSPLIT, $0-32
	MOVQ packed+0(FP), SI
	MOVQ w8+8(FP), DI
	MOVQ corr+16(FP), R12
	MOVQ nGroups+24(FP), CX

	LEAQ    u8mask0F<>(SB), AX
	VMOVDQU (AX), X14
	LEAQ    u8const8<>(SB), AX
	VMOVDQU (AX), Y15
	LEAQ    u8const80<>(SB), AX
	VMOVDQU (AX), Y13
	LEAQ    u8ones16<>(SB), AX
	VMOVDQU (AX), Y12

u8unpackloop:
	VMOVDQU    (SI), X0
	VPAND      X14, X0, X1
	VPSRLW     $4, X0, X2
	VPAND      X14, X2, X2
	VPUNPCKLBW X2, X1, X3         // weights 0..15 in order
	VPUNPCKHBW X2, X1, X4         // weights 16..31 in order
	VPUNPCKLWD X4, X3, X5         // words 0,8,1,9,2,10,3,11: lanes 0..3
	VPUNPCKHWD X4, X3, X6         // words 4,12,5,13,6,14,7,15: lanes 4..7
	VINSERTI128 $1, X6, Y5, Y5
	VPSUBB     Y15, Y5, Y5
	VMOVDQU    Y5, (DI)
	VPMADDUBSW Y5, Y13, Y6        // 128*w, pair sums (|sum| <= 2048)
	VPMADDWD   Y12, Y6, Y6        // 128*sum(w) over the lane's four bytes
	VMOVDQU    Y6, (R12)

	ADDQ $16, SI
	ADDQ $32, DI
	ADDQ $32, R12
	SUBQ $1, CX
	JNZ  u8unpackloop

	VZEROUPPER
	RET

// func permuteActU8AVX2(src *int8, dst *uint8, nGroups int)
TEXT ·permuteActU8AVX2(SB), NOSPLIT, $0-24
	MOVQ src+0(FP), SI
	MOVQ dst+8(FP), DI
	MOVQ nGroups+16(FP), CX

	LEAQ    u8const80<>(SB), AX
	VMOVDQU (AX), Y15

u8permloop:
	VMOVDQU    (SI), X0
	VMOVDQU    16(SI), X1
	VPUNPCKLWD X1, X0, X2
	VPUNPCKHWD X1, X0, X3
	VINSERTI128 $1, X3, Y2, Y2
	VPXOR      Y15, Y2, Y2
	VMOVDQU    Y2, (DI)

	ADDQ $32, SI
	ADDQ $32, DI
	SUBQ $1, CX
	JNZ  u8permloop

	VZEROUPPER
	RET

// func dotW4A8Tile4RowU8AVX2(act *uint8, actStride int, w8 *int8, corr *int32, scales *float32, dst *float32, nGroups int)
TEXT ·dotW4A8Tile4RowU8AVX2(SB), NOSPLIT, $0-56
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

	LEAQ    u8ones16<>(SB), AX
	VMOVDQU (AX), Y2

	VXORPS Y8, Y8, Y8    // acc row 0
	VXORPS Y9, Y9, Y9    // acc row 1
	VXORPS Y10, Y10, Y10 // acc row 2
	VXORPS Y13, Y13, Y13 // acc row 3

u8loop:
	VMOVDQU      (DI), Y3  // the group's 32 centred weights, in lane order
	VMOVDQU      (R12), Y4 // the group's 8 lane corrections
	VBROADCASTSS (BX), Y11

	VMOVDQU     (SI), Y5
	VPMADDUBSW  Y3, Y5, Y5
	VPMADDWD    Y2, Y5, Y5
	VPSUBD      Y4, Y5, Y5
	VCVTDQ2PS   Y5, Y5
	VFMADD231PS Y11, Y5, Y8

	VMOVDQU     (R8), Y5
	VPMADDUBSW  Y3, Y5, Y5
	VPMADDWD    Y2, Y5, Y5
	VPSUBD      Y4, Y5, Y5
	VCVTDQ2PS   Y5, Y5
	VFMADD231PS Y11, Y5, Y9

	VMOVDQU     (R9), Y5
	VPMADDUBSW  Y3, Y5, Y5
	VPMADDWD    Y2, Y5, Y5
	VPSUBD      Y4, Y5, Y5
	VCVTDQ2PS   Y5, Y5
	VFMADD231PS Y11, Y5, Y10

	VMOVDQU     (R10), Y5
	VPMADDUBSW  Y3, Y5, Y5
	VPMADDWD    Y2, Y5, Y5
	VPSUBD      Y4, Y5, Y5
	VCVTDQ2PS   Y5, Y5
	VFMADD231PS Y11, Y5, Y13

	ADDQ $32, DI
	ADDQ $32, R12
	ADDQ $4, BX
	ADDQ $32, SI
	ADDQ $32, R8
	ADDQ $32, R9
	ADDQ $32, R10
	SUBQ $1, CX
	JNZ  u8loop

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

// func unpackW4A8Row4QuadU8AVX2(packed4 *byte, w8 *int8, corr *int32, nGroups int)
//
// Unpacks a LayoutRow4 quad (four rows interleaved 16 bytes a group, split-half nibbles: byte i holds weight i
// low and weight i+16 high) into four contiguous rows: row r's int8 weights at w8[r*nGroups*32:], its lane
// corrections at corr[r*nGroups*8:], exactly what unpackW4A8RowU8AVX2 writes for the same logical row.
TEXT ·unpackW4A8Row4QuadU8AVX2(SB), NOSPLIT, $0-32
	MOVQ packed4+0(FP), SI
	MOVQ w8+8(FP), DI
	MOVQ corr+16(FP), R12
	MOVQ nGroups+24(FP), CX

	MOVQ CX, R8
	SHLQ $5, R8               // a row's bytes of int8 weights, and of corrections: nGroups*32
	LEAQ (DI)(R8*1), R9
	LEAQ (R9)(R8*1), R10
	LEAQ (R10)(R8*1), R11     // w8 rows 1..3 in R9, R10, R11
	LEAQ (R12)(R8*1), R13
	LEAQ (R13)(R8*1), BX
	LEAQ (BX)(R8*1), DX     // corr rows 1..3 in R13, BX, DX

	LEAQ    u8mask0F<>(SB), AX
	VMOVDQU (AX), X14
	VINSERTI128 $1, X14, Y14, Y14
	LEAQ    u8const8<>(SB), AX
	VMOVDQU (AX), Y15
	LEAQ    u8const80<>(SB), AX
	VMOVDQU (AX), Y13
	LEAQ    u8ones16<>(SB), AX
	VMOVDQU (AX), Y12

u8quadloop:
	// rows 0 and 1: one lane each
	VMOVDQU    (SI), Y0
	VPAND      Y14, Y0, Y1
	VPSRLW     $4, Y0, Y2
	VPAND      Y14, Y2, Y2
	VPUNPCKLWD Y2, Y1, Y3        // per lane: words 0,8,1,9,2,10,3,11
	VPUNPCKHWD Y2, Y1, Y4        // per lane: words 4,12,...,7,15
	VPERM2I128 $0x20, Y4, Y3, Y5 // row 0: lane 0 of each
	VPERM2I128 $0x31, Y4, Y3, Y6 // row 1: lane 1 of each
	VPSUBB     Y15, Y5, Y5
	VPSUBB     Y15, Y6, Y6
	VMOVDQU    Y5, (DI)
	VMOVDQU    Y6, (R9)
	VPMADDUBSW Y5, Y13, Y7
	VPMADDWD   Y12, Y7, Y7
	VMOVDQU    Y7, (R12)
	VPMADDUBSW Y6, Y13, Y7
	VPMADDWD   Y12, Y7, Y7
	VMOVDQU    Y7, (R13)

	// rows 2 and 3
	VMOVDQU    32(SI), Y0
	VPAND      Y14, Y0, Y1
	VPSRLW     $4, Y0, Y2
	VPAND      Y14, Y2, Y2
	VPUNPCKLWD Y2, Y1, Y3
	VPUNPCKHWD Y2, Y1, Y4
	VPERM2I128 $0x20, Y4, Y3, Y5
	VPERM2I128 $0x31, Y4, Y3, Y6
	VPSUBB     Y15, Y5, Y5
	VPSUBB     Y15, Y6, Y6
	VMOVDQU    Y5, (R10)
	VMOVDQU    Y6, (R11)
	VPMADDUBSW Y5, Y13, Y7
	VPMADDWD   Y12, Y7, Y7
	VMOVDQU    Y7, (BX)
	VPMADDUBSW Y6, Y13, Y7
	VPMADDWD   Y12, Y7, Y7
	VMOVDQU    Y7, (DX)

	ADDQ $64, SI
	ADDQ $32, DI
	ADDQ $32, R9
	ADDQ $32, R10
	ADDQ $32, R11
	ADDQ $32, R12
	ADDQ $32, R13
	ADDQ $32, BX
	ADDQ $32, DX
	SUBQ $1, CX
	JNZ  u8quadloop

	VZEROUPPER
	RET
