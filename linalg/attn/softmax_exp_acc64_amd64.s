//go:build amd64

#include "textflag.h"

// math.Exp's FMA path (Go's math/exp_amd64.s, label avxfma, taken when the CPU has AVX and FMA), four lanes at a time. Each lane runs
// the same IEEE operations in the same order as the scalar code, so each result is bit-identical:
//   k = round-to-nearest-even(x · LOG2E) (VCVTPD2DQ under the default MXCSR, as CVTSD2SL); x -= k·LN2U; x -= k·LN2L (both fused);
//   x *= 1/16; p = Horner over the eight coefficients (fused, c64 first, ending with 0.5 then 1.0); x *= p;
//   three times x *= (x + 2); then x = x·(x + 2) + 1 (fused); result = x · 2^k.
// The block check keeps every lane on the scalar code's main path: x in [-708, 709] gives k in [-1021, 1023], so the biased exponent
// k + 1023 lies in [2, 2046], never the denormal, overflow or non-finite branches. NaN fails the check.

DATA sexp<>+0(SB)/8, $0x3ff71547652b82fe  // LOG2E
DATA sexp<>+8(SB)/8, $0x3fe62e42fefa3000  // LN2U
DATA sexp<>+16(SB)/8, $0x3d53de6af278ece6 // LN2L
DATA sexp<>+24(SB)/8, $0x3fb0000000000000 // 0.0625
DATA sexp<>+32(SB)/8, $0x3efa01a01a01a01a // c64
DATA sexp<>+40(SB)/8, $0x3f2a01a01a01a01a // c56
DATA sexp<>+48(SB)/8, $0x3f56c16c16c16c17 // c48
DATA sexp<>+56(SB)/8, $0x3f81111111111111 // c40
DATA sexp<>+64(SB)/8, $0x3fa5555555555555 // c32
DATA sexp<>+72(SB)/8, $0x3fc5555555555555 // c24
DATA sexp<>+80(SB)/8, $0x3fe0000000000000 // c0 = 0.5
DATA sexp<>+88(SB)/8, $0x3ff0000000000000 // c8 = 1.0
DATA sexp<>+96(SB)/8, $0x4000000000000000 // c16 = 2.0
DATA sexp<>+104(SB)/8, $0xc086200000000000 // -708
DATA sexp<>+112(SB)/8, $0x4086280000000000 // 709
DATA sexp<>+120(SB)/8, $1023              // exponent bias (int64)
GLOBL sexp<>(SB), RODATA, $128

// func softmaxExpAVX2(row *float32, n4 int, shift, sum float64) (done int, partial float64, declined bool)
TEXT ·softmaxExpAVX2(SB), NOSPLIT, $0-49
	MOVQ    row+0(FP), SI
	MOVQ    n4+8(FP), CX
	VBROADCASTSD shift+16(FP), Y15
	MOVSD   sum+24(FP), X14
	XORQ    DX, DX // values done
	VBROADCASTSD sexp<>+104(SB), Y12 // -708
	VBROADCASTSD sexp<>+112(SB), Y13 // 709
	TESTQ   CX, CX
	JZ      fin

block:
	VCVTPS2PD (SI)(DX*4), Y0 // x = float64(row[s..s+3])
	VSUBPD    Y15, Y0, Y0    // x - shift
	VCMPPD    $0x1D, Y12, Y0, Y1 // x >= -708 (GE_OQ; NaN false)
	VCMPPD    $0x12, Y13, Y0, Y2 // x <= 709 (LE_OQ)
	VANDPD    Y2, Y1, Y1
	VMOVMSKPD Y1, AX
	CMPQ      AX, $15
	JNE       stop

	VBROADCASTSD sexp<>+0(SB), Y1
	VMULPD    Y1, Y0, Y1      // t = x·LOG2E
	VCVTPD2DQY Y1, X2         // k (int32), round to nearest even
	VCVTDQ2PD X2, Y1          // kf
	VBROADCASTSD sexp<>+8(SB), Y3
	VFNMADD231PD Y3, Y1, Y0   // x = -(kf·LN2U) + x
	VBROADCASTSD sexp<>+16(SB), Y3
	VFNMADD231PD Y3, Y1, Y0   // x = -(kf·LN2L) + x
	VBROADCASTSD sexp<>+24(SB), Y3
	VMULPD    Y3, Y0, Y0      // x *= 0.0625
	VBROADCASTSD sexp<>+32(SB), Y4 // p = c64
	VBROADCASTSD sexp<>+40(SB), Y3
	VFMADD213PD Y3, Y0, Y4    // p = p·x + c56
	VBROADCASTSD sexp<>+48(SB), Y3
	VFMADD213PD Y3, Y0, Y4
	VBROADCASTSD sexp<>+56(SB), Y3
	VFMADD213PD Y3, Y0, Y4
	VBROADCASTSD sexp<>+64(SB), Y3
	VFMADD213PD Y3, Y0, Y4
	VBROADCASTSD sexp<>+72(SB), Y3
	VFMADD213PD Y3, Y0, Y4
	VBROADCASTSD sexp<>+80(SB), Y3
	VFMADD213PD Y3, Y0, Y4
	VBROADCASTSD sexp<>+88(SB), Y5 // 1.0, kept
	VFMADD213PD Y5, Y0, Y4    // p = p·x + 1.0
	VMULPD    Y4, Y0, Y0      // x = x·p
	VBROADCASTSD sexp<>+96(SB), Y6 // 2.0
	VADDPD    Y6, Y0, Y4      // (x + 2)
	VMULPD    Y4, Y0, Y0      // x *= (x + 2)
	VADDPD    Y6, Y0, Y4
	VMULPD    Y4, Y0, Y0
	VADDPD    Y6, Y0, Y4
	VMULPD    Y4, Y0, Y0
	VADDPD    Y6, Y0, Y4
	VFMADD213PD Y5, Y4, Y0    // x = x·(x + 2) + 1.0
	VPMOVSXDQ X2, Y3          // k as int64
	VPBROADCASTQ sexp<>+120(SB), Y4
	VPADDQ    Y4, Y3, Y3      // k + 1023
	VPSLLQ    $52, Y3, Y3     // 2^k as f64 bits
	VMULPD    Y3, Y0, Y0      // result

	VCVTPD2PSY Y0, X1
	VMOVUPS   X1, (SI)(DX*4)  // row[s..s+3] = float32(e)
	// sum += e0; e1; e2; e3, in lane order
	VADDSD    X0, X14, X14
	VPERMILPD $1, X0, X1
	VADDSD    X1, X14, X14
	VEXTRACTF128 $1, Y0, X0
	VADDSD    X0, X14, X14
	VPERMILPD $1, X0, X1
	VADDSD    X1, X14, X14

	ADDQ $4, DX
	DECQ CX
	JNZ  block

fin:
	MOVQ    DX, done+32(FP)
	MOVSD   X14, partial+40(FP)
	MOVB    $0, declined+48(FP)
	VZEROUPPER
	RET

stop:
	MOVQ    DX, done+32(FP)
	MOVSD   X14, partial+40(FP)
	MOVB    $1, declined+48(FP)
	VZEROUPPER
	RET
