// AVX-512 VNNI W4A8 prefill tiles: eight activation rows (dotW4A8Tile8RowVNNI,
// YMM), or sixteen as eight ZMM row pairs (dotW4A8Tile16PairVNNI), against one
// canonical int4 weight row, with one f32 fold accumulator per row.
//
// BIT-IDENTICAL TO dotW4A8FoldAVX512VNNI, output for output. That kernel forms,
// per 32-weight group, eight exact int32 lane partials Σ_4 (nib-8)·act (lane l
// covers weights 4l..4l+3 of the group), converts them to f32, and folds them
// by the group's scale into one 8-lane accumulator in ascending group order,
// then reduces with VEXTRACTF128 / VADDPS / VHADDPS / VHADDPS. This tile
// produces the same eight int32 per (row, group) by a different exact route and
// runs the same f32 sequence on them:
//
//	Σ_4 (act+128)·(nib-8) - 128·Σ_4 (nib-8) = Σ_4 act·(nib-8)
//
// The weight operand is the centred nibble (signed, VPDPBUSD's s8 side) and the
// activation is biased to unsigned by XOR 0x80, so the correction term depends
// on the weight group alone. It is formed once per group as -128·Σ_4 (nib-8)
// (one VPDPBUSD of the constant 128 against the negated weights) and seeds each
// row's lane register, so a row costs one VPDPBUSD where the per-row kernel
// spends two plus a shift and a subtract. Every step up to VCVTDQ2PS is int32
// and exact: |(act+128)·(nib-8)| <= 255·8, four per lane.
//
// The nibble unpack is VPMOVZXBW then (w | w<<4) & 0x0F0F: byte b of the packed
// row becomes the byte pair [b&15, b>>4], which is weights 2i, 2i+1 in order,
// the same order the per-row kernel's VPUNPCKLBW/VPUNPCKHBW pair produces.
//
// The per-row accumulators are what the per-row kernel lacks: its single
// VFMADD231PS chain bounds it at one group per FMA latency, and here every
// row's chain advances per group. group is fixed at 32; nGroups is K/32 and a
// ragged final group is the caller's. Only called when cpufeat.HasAVX512VNNIVL.

#include "textflag.h"

DATA w4a8VNNIMask0F<>+0(SB)/8, $0x0F0F0F0F0F0F0F0F
DATA w4a8VNNIMask0F<>+8(SB)/8, $0x0F0F0F0F0F0F0F0F
DATA w4a8VNNIMask0F<>+16(SB)/8, $0x0F0F0F0F0F0F0F0F
DATA w4a8VNNIMask0F<>+24(SB)/8, $0x0F0F0F0F0F0F0F0F
GLOBL w4a8VNNIMask0F<>(SB), RODATA|NOPTR, $32

DATA w4a8VNNIConst8<>+0(SB)/8, $0x0808080808080808
DATA w4a8VNNIConst8<>+8(SB)/8, $0x0808080808080808
DATA w4a8VNNIConst8<>+16(SB)/8, $0x0808080808080808
DATA w4a8VNNIConst8<>+24(SB)/8, $0x0808080808080808
GLOBL w4a8VNNIConst8<>(SB), RODATA|NOPTR, $32

DATA w4a8VNNIBias80<>+0(SB)/8, $0x8080808080808080
DATA w4a8VNNIBias80<>+8(SB)/8, $0x8080808080808080
DATA w4a8VNNIBias80<>+16(SB)/8, $0x8080808080808080
DATA w4a8VNNIBias80<>+24(SB)/8, $0x8080808080808080
GLOBL w4a8VNNIBias80<>(SB), RODATA|NOPTR, $32

// One activation row's share of a group: bias to unsigned, VPDPBUSD onto the
// group's correction seed (Y9), convert, fold by the group scale (Y10).
#define W4A8_VNNI_ROW(actmem, acc) \
	VPXORD      actmem, Y11, Y16 \
	VMOVDQA64   Y9, Y17          \
	VPDPBUSD    Y8, Y16, Y17     \
	VCVTDQ2PS   Y17, Y17         \
	VFMADD231PS Y10, Y17, acc

// The per-row kernel's horizontal reduce, on one accumulator.
#define W4A8_VNNI_REDUCE(accy, accx, off) \
	VEXTRACTF128 $1, accy, X15  \
	VADDPS       X15, accx, accx \
	VHADDPS      accx, accx, accx \
	VHADDPS      accx, accx, accx \
	VMOVSS       accx, off(DX)

// func dotW4A8Tile8RowVNNI(act *int8, actStride int, packed *byte, scales *float32, dst *float32, nGroups int)
TEXT ·dotW4A8Tile8RowVNNI(SB), NOSPLIT, $0-48
	MOVQ act+0(FP), SI
	MOVQ actStride+8(FP), R11
	MOVQ packed+16(FP), DI
	MOVQ scales+24(FP), BX
	MOVQ dst+32(FP), DX
	MOVQ nGroups+40(FP), CX

	LEAQ (R11)(R11*2), R12 // 3·stride
	LEAQ (SI)(R12*1), R8   // row 3
	LEAQ (R8)(R12*1), R9   // row 6

	VMOVDQU w4a8VNNIBias80<>(SB), Y11
	VMOVDQU w4a8VNNIMask0F<>(SB), Y13
	VMOVDQU w4a8VNNIConst8<>(SB), Y14
	VPXOR   Y12, Y12, Y12

	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	VXORPS Y4, Y4, Y4
	VXORPS Y5, Y5, Y5
	VXORPS Y6, Y6, Y6
	VXORPS Y7, Y7, Y7

	TESTQ CX, CX
	JE    reduce

loop:
	// 16 packed bytes -> 32 centred weights in k order (Y8), and the group's
	// correction seed -128·Σ_4 w per lane (Y9).
	VPMOVZXBW (DI), Y15
	VPSLLW    $4, Y15, Y10
	VPOR      Y10, Y15, Y15
	VPAND     Y13, Y15, Y15
	VPSUBB    Y14, Y15, Y8
	VPSUBB    Y8, Y12, Y10
	VPXOR     Y9, Y9, Y9
	VPDPBUSD  Y10, Y11, Y9

	VBROADCASTSS (BX), Y10

	W4A8_VNNI_ROW((SI), Y0)
	W4A8_VNNI_ROW((SI)(R11*1), Y1)
	W4A8_VNNI_ROW((SI)(R11*2), Y2)
	W4A8_VNNI_ROW((R8), Y3)
	W4A8_VNNI_ROW((R8)(R11*1), Y4)
	W4A8_VNNI_ROW((R8)(R11*2), Y5)
	W4A8_VNNI_ROW((R9), Y6)
	W4A8_VNNI_ROW((R9)(R11*1), Y7)

	ADDQ $16, DI
	ADDQ $4, BX
	ADDQ $32, SI
	ADDQ $32, R8
	ADDQ $32, R9
	DECQ CX
	JNE  loop

reduce:
	W4A8_VNNI_REDUCE(Y0, X0, 0)
	W4A8_VNNI_REDUCE(Y1, X1, 4)
	W4A8_VNNI_REDUCE(Y2, X2, 8)
	W4A8_VNNI_REDUCE(Y3, X3, 12)
	W4A8_VNNI_REDUCE(Y4, X4, 16)
	W4A8_VNNI_REDUCE(Y5, X5, 20)
	W4A8_VNNI_REDUCE(Y6, X6, 24)
	W4A8_VNNI_REDUCE(Y7, X7, 28)

	VZEROUPPER
	RET

// The 16-row tile: sixteen activation rows as eight pairs, each pair's two
// rows side by side in one ZMM, against one canonical int4 weight row.
//
// The activations are read from a tile the caller packed (packW4A8Tile16):
// per group, eight 64-byte cells, cell p holding rows 2p and 2p+1 of that
// group, each already XORed with 0x80. The group's centred weights and its
// correction seed are duplicated into both halves of a ZMM, so one VPDPBUSD,
// one VCVTDQ2PS and one VFMADD231PS serve two rows, and the tile is one linear
// stream. Each 8-lane half of an accumulator is one row's fold, advanced by the
// same operations in the same group order as dotW4A8FoldAVX512VNNI, and reduced
// the same way, so each output is that kernel's, bit for bit.

#define W4A8_VNNI_PAIR(off, acc) \
	VMOVDQU64   off(SI), Z16  \
	VMOVDQA64   Z9, Z17       \
	VPDPBUSD    Z8, Z16, Z17  \
	VCVTDQ2PS   Z17, Z17      \
	VFMADD231PS Z10, Z17, acc

// Reduce both rows of one pair accumulator: the high half is taken out before
// any VEX instruction touches the low half (a VEX write clears bits 128 up).
#define W4A8_VNNI_REDUCE2(accz, accy, accx, off) \
	VEXTRACTF64X4 $1, accz, Y15   \
	VEXTRACTF128  $1, accy, X14   \
	VADDPS        X14, accx, accx \
	VHADDPS       accx, accx, accx \
	VHADDPS       accx, accx, accx \
	VMOVSS        accx, off(DX)   \
	VEXTRACTF128  $1, Y15, X14    \
	VADDPS        X14, X15, X15   \
	VHADDPS       X15, X15, X15   \
	VHADDPS       X15, X15, X15   \
	VMOVSS        X15, (off+4)(DX)

// func dotW4A8Tile16PairVNNI(tile *byte, packed *byte, scales *float32, dst *float32, nGroups int)
TEXT ·dotW4A8Tile16PairVNNI(SB), NOSPLIT, $0-40
	MOVQ tile+0(FP), SI
	MOVQ packed+8(FP), DI
	MOVQ scales+16(FP), BX
	MOVQ dst+24(FP), DX
	MOVQ nGroups+32(FP), CX

	VMOVDQU w4a8VNNIBias80<>(SB), Y11
	VMOVDQU w4a8VNNIMask0F<>(SB), Y13
	VMOVDQU w4a8VNNIConst8<>(SB), Y14
	VPXOR   Y12, Y12, Y12

	VPXORD Z0, Z0, Z0
	VPXORD Z1, Z1, Z1
	VPXORD Z2, Z2, Z2
	VPXORD Z3, Z3, Z3
	VPXORD Z4, Z4, Z4
	VPXORD Z5, Z5, Z5
	VPXORD Z6, Z6, Z6
	VPXORD Z7, Z7, Z7

	TESTQ CX, CX
	JE    reduce16

loop16:
	VPMOVZXBW (DI), Y15
	VPSLLW    $4, Y15, Y10
	VPOR      Y10, Y15, Y15
	VPAND     Y13, Y15, Y15
	VPSUBB    Y14, Y15, Y8
	VPSUBB    Y8, Y12, Y10
	VPXOR     Y9, Y9, Y9
	VPDPBUSD  Y10, Y11, Y9

	VINSERTI64X4 $1, Y8, Z8, Z8
	VINSERTI64X4 $1, Y9, Z9, Z9
	VBROADCASTSS (BX), Z10

	W4A8_VNNI_PAIR(0, Z0)
	W4A8_VNNI_PAIR(64, Z1)
	W4A8_VNNI_PAIR(128, Z2)
	W4A8_VNNI_PAIR(192, Z3)
	W4A8_VNNI_PAIR(256, Z4)
	W4A8_VNNI_PAIR(320, Z5)
	W4A8_VNNI_PAIR(384, Z6)
	W4A8_VNNI_PAIR(448, Z7)

	ADDQ $16, DI
	ADDQ $4, BX
	ADDQ $512, SI
	DECQ CX
	JNE  loop16

reduce16:
	W4A8_VNNI_REDUCE2(Z0, Y0, X0, 0)
	W4A8_VNNI_REDUCE2(Z1, Y1, X1, 8)
	W4A8_VNNI_REDUCE2(Z2, Y2, X2, 16)
	W4A8_VNNI_REDUCE2(Z3, Y3, X3, 24)
	W4A8_VNNI_REDUCE2(Z4, Y4, X4, 32)
	W4A8_VNNI_REDUCE2(Z5, Y5, X5, 40)
	W4A8_VNNI_REDUCE2(Z6, Y6, X6, 48)
	W4A8_VNNI_REDUCE2(Z7, Y7, X7, 56)

	VZEROUPPER
	RET
