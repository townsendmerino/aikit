//go:build amd64

#include "textflag.h"

// SwiGLUAcc64 on AVX2+FMA: four lanes at a time, gate[i] = float32(x / (1 + math.Exp(-x))) * up[i],
// x = float64(gate[i]), in place. Replays Go's math/exp_amd64.s (avxfma path) operation for operation
// so every element is bit-identical to the scalar definition. Stops before the first block holding
// any -x outside [-708, 709] (including NaN), returning how many elements were written.

DATA swigluAVX2C<>+0(SB)/8, $0x3ff71547652b82fe   // LOG2E
DATA swigluAVX2C<>+8(SB)/8, $0x3fe62e42fefa3000   // LN2U
DATA swigluAVX2C<>+16(SB)/8, $0x3d53de6af278ece6  // LN2L
DATA swigluAVX2C<>+24(SB)/8, $0x3fb0000000000000  // 0.0625
DATA swigluAVX2C<>+32(SB)/8, $0x3efa01a01a01a01a  // c64
DATA swigluAVX2C<>+40(SB)/8, $0x3f2a01a01a01a01a  // c56
DATA swigluAVX2C<>+48(SB)/8, $0x3f56c16c16c16c17  // c48
DATA swigluAVX2C<>+56(SB)/8, $0x3f81111111111111  // c40
DATA swigluAVX2C<>+64(SB)/8, $0x3fa5555555555555  // c32
DATA swigluAVX2C<>+72(SB)/8, $0x3fc5555555555555  // c24
DATA swigluAVX2C<>+80(SB)/8, $0x3fe0000000000000  // c0 = 0.5
DATA swigluAVX2C<>+88(SB)/8, $0x3ff0000000000000  // c8 = 1.0
DATA swigluAVX2C<>+96(SB)/8, $0x4000000000000000  // c16 = 2.0
DATA swigluAVX2C<>+104(SB)/8, $0xc086200000000000 // -708
DATA swigluAVX2C<>+112(SB)/8, $0x4086280000000000 // 709
DATA swigluAVX2C<>+120(SB)/8, $1023               // exponent bias (int64)
DATA swigluAVX2C<>+128(SB)/8, $0x8000000000000000 // sign bit
GLOBL swigluAVX2C<>(SB), RODATA|NOPTR, $136

// func swigluAcc64AVX2(gate, up *float32, n4 int) (done int)
TEXT ·swigluAcc64AVX2(SB), NOSPLIT, $0-32
	MOVQ gate+0(FP), SI
	MOVQ up+8(FP), DI
	MOVQ n4+16(FP), CX
	XORQ DX, DX // elements done
	TESTQ CX, CX
	JZ   fin

	VBROADCASTSD swigluAVX2C<>+88(SB), Y5   // 1.0
	VBROADCASTSD swigluAVX2C<>+96(SB), Y6   // 2.0
	VBROADCASTSD swigluAVX2C<>+0(SB), Y8    // LOG2E
	VBROADCASTSD swigluAVX2C<>+8(SB), Y9    // LN2U
	VBROADCASTSD swigluAVX2C<>+16(SB), Y10  // LN2L
	VBROADCASTSD swigluAVX2C<>+24(SB), Y11  // 0.0625
	VBROADCASTSD swigluAVX2C<>+104(SB), Y12 // -708
	VBROADCASTSD swigluAVX2C<>+112(SB), Y13 // 709
	VPBROADCASTQ swigluAVX2C<>+128(SB), Y14 // sign bit
	VPBROADCASTQ swigluAVX2C<>+120(SB), Y15 // 1023

block:
	VCVTPS2PD (SI)(DX*4), Y7 // x = float64(gate[i..i+3])
	VXORPD    Y14, Y7, Y0    // -x
	VCMPPD    $0x1D, Y12, Y0, Y1 // -x >= -708 (GE_OQ; NaN false)
	VCMPPD    $0x12, Y13, Y0, Y2 // -x <= 709 (LE_OQ)
	VANDPD    Y2, Y1, Y1
	VMOVMSKPD Y1, AX
	CMPQ      AX, $15
	JNE       fin

	VMULPD       Y8, Y0, Y1       // t = (-x)·LOG2E
	VCVTPD2DQY   Y1, X2           // k (int32), round to nearest even
	VCVTDQ2PD    X2, Y1           // kf
	VFNMADD231PD Y9, Y1, Y0       // r = -x - kf·LN2U
	VFNMADD231PD Y10, Y1, Y0      // r = r - kf·LN2L
	VMULPD       Y11, Y0, Y0      // r *= 0.0625
	VBROADCASTSD swigluAVX2C<>+32(SB), Y4 // p = c64
	VBROADCASTSD swigluAVX2C<>+40(SB), Y3
	VFMADD213PD  Y3, Y0, Y4       // p = p·r + c56
	VBROADCASTSD swigluAVX2C<>+48(SB), Y3
	VFMADD213PD  Y3, Y0, Y4
	VBROADCASTSD swigluAVX2C<>+56(SB), Y3
	VFMADD213PD  Y3, Y0, Y4
	VBROADCASTSD swigluAVX2C<>+64(SB), Y3
	VFMADD213PD  Y3, Y0, Y4
	VBROADCASTSD swigluAVX2C<>+72(SB), Y3
	VFMADD213PD  Y3, Y0, Y4
	VBROADCASTSD swigluAVX2C<>+80(SB), Y3
	VFMADD213PD  Y3, Y0, Y4
	VFMADD213PD  Y5, Y0, Y4       // p = p·r + 1.0
	VMULPD       Y4, Y0, Y0       // r = r·p
	VADDPD       Y6, Y0, Y4       // (r + 2)
	VMULPD       Y4, Y0, Y0       // r *= (r + 2)
	VADDPD       Y6, Y0, Y4
	VMULPD       Y4, Y0, Y0
	VADDPD       Y6, Y0, Y4
	VMULPD       Y4, Y0, Y0
	VADDPD       Y6, Y0, Y4
	VFMADD213PD  Y5, Y4, Y0       // r = r·(r + 2) + 1.0
	VPMOVSXDQ    X2, Y3           // k as int64
	VPADDQ       Y15, Y3, Y3      // k + 1023
	VPSLLQ       $52, Y3, Y3      // 2^k as f64 bits
	VMULPD       Y3, Y0, Y0       // exp(-x)

	VADDPD       Y5, Y0, Y0       // 1 + exp(-x)
	VDIVPD       Y0, Y7, Y0       // x / (1 + exp(-x))
	VCVTPD2PSY   Y0, X0           // float32(silu)
	VMULPS       (DI)(DX*4), X0, X0 // * up[i..i+3]
	VMOVUPS      X0, (SI)(DX*4)

	ADDQ $4, DX
	DECQ CX
	JNZ  block

fin:
	MOVQ DX, done+24(FP)
	VZEROUPPER
	RET
