//go:build amd64

#include "textflag.h"

// func qkAcc64AVX32Tiled(qw *float64, tiles *float32, k int, n32 int, tileStrideBytes int, dst *float32)
//
// Key tiles hold sixteen keys side by side, d-major (MatmulQKAcc64Tiled), so a tile's row d is one 64 B line: sixteen keys' d-th
// elements. Per d: one broadcast of qw[d], then eight VCVTPS2PD from memory (four keys each, widened exactly) and eight FMAs into the
// eight accumulators Y0-Y7 (keys 0-15 of the first tile, keys 0-15 of the second). Each lane is one key's chain over ascending d,
// the same adds as the Go loop; FMA is exact here for the reason attn_acc64_amd64.s gives (an f32 × f32 product is exact in f64).
// Two tiles a group keep eight independent FMA chains in flight.
TEXT ·qkAcc64AVX32Tiled(SB), NOSPLIT, $0-48
	MOVQ qw+0(FP), SI
	MOVQ tiles+8(FP), DI
	MOVQ k+16(FP), R9
	MOVQ n32+24(FP), R10
	MOVQ tileStrideBytes+32(FP), R11
	MOVQ dst+40(FP), DX
	TESTQ R10, R10
	JZ    tdone

tgroup:
	VXORPD Y0, Y0, Y0
	VXORPD Y1, Y1, Y1
	VXORPD Y2, Y2, Y2
	VXORPD Y3, Y3, Y3
	VXORPD Y4, Y4, Y4
	VXORPD Y5, Y5, Y5
	VXORPD Y6, Y6, Y6
	VXORPD Y7, Y7, Y7
	MOVQ  DI, R12
	MOVQ  SI, AX
	MOVQ  R9, CX
	TESTQ CX, CX
	JZ    tstore

tloop:
	VBROADCASTSD (AX), Y15
	VCVTPS2PD    0(R12), Y12
	VFMADD231PD  Y15, Y12, Y0
	VCVTPS2PD    16(R12), Y13
	VFMADD231PD  Y15, Y13, Y1
	VCVTPS2PD    32(R12), Y14
	VFMADD231PD  Y15, Y14, Y2
	VCVTPS2PD    48(R12), Y12
	VFMADD231PD  Y15, Y12, Y3
	VCVTPS2PD    0(R12)(R11*1), Y13
	VFMADD231PD  Y15, Y13, Y4
	VCVTPS2PD    16(R12)(R11*1), Y14
	VFMADD231PD  Y15, Y14, Y5
	VCVTPS2PD    32(R12)(R11*1), Y12
	VFMADD231PD  Y15, Y12, Y6
	VCVTPS2PD    48(R12)(R11*1), Y13
	VFMADD231PD  Y15, Y13, Y7
	ADDQ $64, R12
	ADDQ $8, AX
	DECQ CX
	JNZ  tloop

tstore:
	VCVTPD2PSY Y0, X8
	VMOVUPS    X8, 0(DX)
	VCVTPD2PSY Y1, X8
	VMOVUPS    X8, 16(DX)
	VCVTPD2PSY Y2, X8
	VMOVUPS    X8, 32(DX)
	VCVTPD2PSY Y3, X8
	VMOVUPS    X8, 48(DX)
	VCVTPD2PSY Y4, X8
	VMOVUPS    X8, 64(DX)
	VCVTPD2PSY Y5, X8
	VMOVUPS    X8, 80(DX)
	VCVTPD2PSY Y6, X8
	VMOVUPS    X8, 96(DX)
	VCVTPD2PSY Y7, X8
	VMOVUPS    X8, 112(DX)
	ADDQ $128, DX
	LEAQ (DI)(R11*2), DI // the next two tiles
	DECQ R10
	JNZ  tgroup

tdone:
	VZEROUPPER
	RET
