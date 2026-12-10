//go:build amd64

#include "textflag.h"

// The fused attention tile's two passes over a row of scores that are not the exponent: the scale with its running
// maximum, and the subtraction of that maximum. Each is the scalar loop's IEEE operations on four or eight values at a
// time, so a stored value has the scalar loop's bits.

// func fusedScaleMaxAVX2(row *float32, n4 int, scale float64) float32
//
// Blocks of four (n4 of them): row[s] = float32(float64(row[s]) * scale), widened, multiplied and narrowed four lanes at
// a time, two blocks a pass. Returns the largest stored value, or -Inf when every value is a NaN or n4 is 0.
//
// The maximum is VMAXPS with the new values as its first source: a lane takes the new value only when it is greater, so
// a NaN is passed over and a zero never replaces a zero, as `if x > m { m = x }` does. Across lanes the sign of a zero
// maximum is whichever lane the reduce reads last, so the caller settles it.
TEXT ·fusedScaleMaxAVX2(SB), NOSPLIT, $0-28
	MOVQ         row+0(FP), SI
	MOVQ         n4+8(FP), CX
	VBROADCASTSD scale+16(FP), Y15
	MOVL         $0xff800000, AX
	VMOVD        AX, X14
	VPSHUFD      $0, X14, X14 // -Inf in every lane
	VMOVAPS      X14, X13

pair:
	CMPQ CX, $2
	JL   single

	VCVTPS2PD  0(SI), Y0
	VCVTPS2PD  16(SI), Y1
	VMULPD     Y15, Y0, Y0
	VMULPD     Y15, Y1, Y1
	VCVTPD2PSY Y0, X0
	VCVTPD2PSY Y1, X1
	VMOVUPS    X0, 0(SI)
	VMOVUPS    X1, 16(SI)
	VMAXPS     X14, X0, X14
	VMAXPS     X13, X1, X13
	ADDQ       $32, SI
	SUBQ       $2, CX
	JMP        pair

single:
	TESTQ CX, CX
	JZ    reduce

	VCVTPS2PD  0(SI), Y0
	VMULPD     Y15, Y0, Y0
	VCVTPD2PSY Y0, X0
	VMOVUPS    X0, 0(SI)
	VMAXPS     X14, X0, X14

reduce:
	VMAXPS   X14, X13, X14
	VMOVHLPS X14, X14, X0  // lanes 2, 3
	VMAXPS   X14, X0, X14
	VPSHUFD  $1, X14, X0   // lane 1
	VMAXSS   X14, X0, X14
	VMOVSS   X14, ret+24(FP)
	VZEROUPPER
	RET

// func fusedSubAVX2(row *float32, n4 int, m float32)
//
// Blocks of four (n4 of them): row[s] -= m, in float32, two blocks a pass.
TEXT ·fusedSubAVX2(SB), NOSPLIT, $0-20
	MOVQ         row+0(FP), SI
	MOVQ         n4+8(FP), CX
	VBROADCASTSS m+16(FP), Y15

subPair:
	CMPQ CX, $2
	JL   subSingle

	VMOVUPS 0(SI), Y0
	VSUBPS  Y15, Y0, Y0
	VMOVUPS Y0, 0(SI)
	ADDQ    $32, SI
	SUBQ    $2, CX
	JMP     subPair

subSingle:
	TESTQ CX, CX
	JZ    subDone

	VMOVUPS 0(SI), X0
	VSUBPS  X15, X0, X0
	VMOVUPS X0, 0(SI)

subDone:
	VZEROUPPER
	RET
