#include "textflag.h"

// The fused attention tile's two passes over a row of scores that are not the exponent: the scale with its running
// maximum, and the subtraction of that maximum. Each is the scalar loop's IEEE operations on four values at a time, so a
// stored value has the scalar loop's bits. None of these instructions has a Go mnemonic, so each WORD names its own.

// func fusedScaleMaxNEON(row *float32, n4 int, scale float64) float32
//
// Blocks of four (n4 of them): row[s] = float32(float64(row[s]) * scale), widened, multiplied and narrowed two lanes at a
// time. Returns the largest stored value, NaNs passed over (FMAXNM), or -Inf when every value is a NaN or n4 is 0. Of two
// zeros of different sign it returns +0 wherever they sit, so the caller settles the sign of a zero maximum.
TEXT ·fusedScaleMaxNEON(SB), NOSPLIT, $0-28
	MOVD	row+0(FP), R0
	MOVD	n4+8(FP), R1
	FMOVD	scale+16(FP), F16
	WORD	$0x4e080610 // dup v16.2d, v16.d[0]
	MOVD	$0xff800000, R2
	FMOVS	R2, F17
	WORD	$0x4e040631 // dup v17.4s, v17.s[0]      -Inf in every lane
	CBZ	R1, reduce

scaleLoop:
	VLD1	(R0), [V0.S4]
	WORD	$0x0e617801 // fcvtl v1.2d, v0.2s
	WORD	$0x4e617802 // fcvtl2 v2.2d, v0.4s
	WORD	$0x6e70dc21 // fmul v1.2d, v1.2d, v16.2d
	WORD	$0x6e70dc42 // fmul v2.2d, v2.2d, v16.2d
	WORD	$0x0e616823 // fcvtn v3.2s, v1.2d
	WORD	$0x4e616843 // fcvtn2 v3.4s, v2.2d
	VST1.P	[V3.S4], 16(R0)
	WORD	$0x4e23c631 // fmaxnm v17.4s, v17.4s, v3.4s
	SUBS	$1, R1, R1
	BNE	scaleLoop

reduce:
	WORD	$0x6e30ca31 // fmaxnmv s17, v17.4s
	FMOVS	F17, ret+24(FP)
	RET

// func fusedSubNEON(row *float32, n4 int, m float32)
//
// Blocks of four (n4 of them): row[s] -= m, in float32.
TEXT ·fusedSubNEON(SB), NOSPLIT, $0-20
	MOVD	row+0(FP), R0
	MOVD	n4+8(FP), R1
	FMOVS	m+16(FP), F16
	WORD	$0x4e040610 // dup v16.4s, v16.s[0]
	CBZ	R1, subDone

subLoop:
	VLD1	(R0), [V0.S4]
	WORD	$0x4eb0d400 // fsub v0.4s, v0.4s, v16.4s
	VST1.P	[V0.S4], 16(R0)
	SUBS	$1, R1, R1
	BNE	subLoop

subDone:
	RET
