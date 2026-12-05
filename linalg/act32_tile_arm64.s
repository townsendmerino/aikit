#include "textflag.h"

// The tiles below take four activation rows interleaved by four bytes (interleave4RowsNEON): 16 bytes hold bytes k..k+3 of rows
// 0, 1, 2, 3, so SDOT by element against four bytes of a weight row accumulates one activation row per lane. Two weight rows run
// beside each other. DotProd cores only. Most of these instructions have no Go mnemonic, so each WORD names its instruction.

// func q4kRowConstsNEON(row *byte, out *float32, nSB int)
//
// Per Q4_K super-block of row (144 bytes): out[0:8] = d·scale and out[8:16] = dmin·min for its eight sub-blocks, each one rounded
// f32 product, as dotQ4KGo forms them. The 6-bit scales and mins are unpacked as q4kScaleMin reads them.
TEXT ·q4kRowConstsNEON(SB), NOSPLIT, $0-24
	MOVD row+0(FP), R0
	MOVD out+8(FP), R1
	MOVD nSB+16(FP), R2
	MOVD $0x3f3f3f3f, R10
	MOVD $0x0f0f0f0f, R11
	MOVD $0x03030303, R12
	CBZ  R2, constsDone

constsLoop:
	MOVWU 4(R0), R3
	MOVWU 8(R0), R4
	MOVWU 12(R0), R5
	AND   R10, R3, R6          // scales 0..3
	AND   R11, R5, R7
	AND   R3>>6, R12, R8
	ORR   R8<<4, R7, R7        // scales 4..7
	ORR   R7<<32, R6, R6
	AND   R10, R4, R7          // mins 0..3
	AND   R5>>4, R11, R8
	AND   R4>>6, R12, R9
	ORR   R9<<4, R8, R8        // mins 4..7
	ORR   R8<<32, R7, R7
	WORD $0xBD400000 // ldr s0, [x0]
	WORD $0x0E217800 // fcvtl v0.4s, v0.4h
	WORD $0x9E6700C1 // fmov d1, x6
	WORD $0x9E6700E2 // fmov d2, x7
	WORD $0x2F08A421 // ushll v1.8h, v1.8b, #0
	WORD $0x6F10A423 // ushll2 v3.4s, v1.8h, #0
	WORD $0x2F10A421 // ushll v1.4s, v1.4h, #0
	WORD $0x6E21D821 // ucvtf v1.4s, v1.4s
	WORD $0x6E21D863 // ucvtf v3.4s, v3.4s
	WORD $0x4F809021 // fmul v1.4s, v1.4s, v0.s[0]
	WORD $0x4F809063 // fmul v3.4s, v3.4s, v0.s[0]
	WORD $0x2F08A442 // ushll v2.8h, v2.8b, #0
	WORD $0x6F10A444 // ushll2 v4.4s, v2.8h, #0
	WORD $0x2F10A442 // ushll v2.4s, v2.4h, #0
	WORD $0x6E21D842 // ucvtf v2.4s, v2.4s
	WORD $0x6E21D884 // ucvtf v4.4s, v4.4s
	WORD $0x4FA09042 // fmul v2.4s, v2.4s, v0.s[1]
	WORD $0x4FA09084 // fmul v4.4s, v4.4s, v0.s[1]
	WORD $0xAC810C21 // stp q1, q3, [x1], #32
	WORD $0xAC811022 // stp q2, q4, [x1], #32
	ADD  $144, R0, R0
	SUBS $1, R2, R2
	BNE  constsLoop

constsDone:
	RET

// func q4kTile4x2SDOT(w0, w1 *byte, aq *int8, aS, sumf, c0, c1, acc *float32, nSB int)
//
// Four activation rows against two Q4_K weight rows, over nSB super-blocks. aq is interleaved by four bytes, aS and sumf by row (four
// consecutive values are one group's, for rows 0..3); c0 and c1 are the weight rows' q4kRowConstsNEON. acc holds eight running sums,
// w0's for rows 0..3 and then w1's. Per group and output: x = (d·scale)·dot, x -= (dmin·min)·sum fused, acc += aS·x fused, the
// operations and order of dotQ4KGo as compiled.
TEXT ·q4kTile4x2SDOT(SB), NOSPLIT, $0-72
	MOVD w0+0(FP), R0
	MOVD w1+8(FP), R1
	MOVD aq+16(FP), R2
	MOVD aS+24(FP), R3
	MOVD sumf+32(FP), R4
	MOVD c0+40(FP), R5
	MOVD c1+48(FP), R6
	MOVD acc+56(FP), R7
	MOVD nSB+64(FP), R8
	WORD $0xAD4024E8 // ldp q8, q9, [x7]
	WORD $0x4F00E5FE // movi v30.16b, #15
	CBZ  R8, q4kDone

q4kLoop:
	WORD $0xACC104A0 // ldp q0, q1, [x5], #32
	WORD $0xACC10CA2 // ldp q2, q3, [x5], #32
	WORD $0xACC114C4 // ldp q4, q5, [x6], #32
	WORD $0xACC11CC6 // ldp q6, q7, [x6], #32
	WORD $0x91004000 // add x0, x0, #16
	WORD $0x91004021 // add x1, x1, #16
	// groups 0 (low nibbles) and 1 (high nibbles)
	WORD $0xACC15414 // ldp q20, q21, [x0], #32
	WORD $0xACC15C36 // ldp q22, q23, [x1], #32
	WORD $0x4E3E1E98 // and v24.16b, v20.16b, v30.16b
	WORD $0x4E3E1EB9 // and v25.16b, v21.16b, v30.16b
	WORD $0x4E3E1EDA // and v26.16b, v22.16b, v30.16b
	WORD $0x4E3E1EFB // and v27.16b, v23.16b, v30.16b
	WORD $0x6F00E41C // movi v28.2d, #0
	WORD $0x6F00E41D // movi v29.2d, #0
	WORD $0xACC14450 // ldp q16, q17, [x2], #32
	WORD $0xACC14C52 // ldp q18, q19, [x2], #32
	WORD $0x4F98E21C // sdot v28.4s, v16.16b, v24.4b[0]
	WORD $0x4F9AE21D // sdot v29.4s, v16.16b, v26.4b[0]
	WORD $0x4FB8E23C // sdot v28.4s, v17.16b, v24.4b[1]
	WORD $0x4FBAE23D // sdot v29.4s, v17.16b, v26.4b[1]
	WORD $0x4F98EA5C // sdot v28.4s, v18.16b, v24.4b[2]
	WORD $0x4F9AEA5D // sdot v29.4s, v18.16b, v26.4b[2]
	WORD $0x4FB8EA7C // sdot v28.4s, v19.16b, v24.4b[3]
	WORD $0x4FBAEA7D // sdot v29.4s, v19.16b, v26.4b[3]
	WORD $0xACC14450 // ldp q16, q17, [x2], #32
	WORD $0xACC14C52 // ldp q18, q19, [x2], #32
	WORD $0x4F99E21C // sdot v28.4s, v16.16b, v25.4b[0]
	WORD $0x4F9BE21D // sdot v29.4s, v16.16b, v27.4b[0]
	WORD $0x4FB9E23C // sdot v28.4s, v17.16b, v25.4b[1]
	WORD $0x4FBBE23D // sdot v29.4s, v17.16b, v27.4b[1]
	WORD $0x4F99EA5C // sdot v28.4s, v18.16b, v25.4b[2]
	WORD $0x4F9BEA5D // sdot v29.4s, v18.16b, v27.4b[2]
	WORD $0x4FB9EA7C // sdot v28.4s, v19.16b, v25.4b[3]
	WORD $0x4FBBEA7D // sdot v29.4s, v19.16b, v27.4b[3]
	WORD $0x3CC1046A // ldr q10, [x3], #16
	WORD $0x3CC1048B // ldr q11, [x4], #16
	WORD $0x4E21DB9C // scvtf v28.4s, v28.4s
	WORD $0x4F80939C // fmul v28.4s, v28.4s, v0.s[0]
	WORD $0x4F82517C // fmls v28.4s, v11.4s, v2.s[0]
	WORD $0x4E3CCD48 // fmla v8.4s, v10.4s, v28.4s
	WORD $0x4E21DBBD // scvtf v29.4s, v29.4s
	WORD $0x4F8493BD // fmul v29.4s, v29.4s, v4.s[0]
	WORD $0x4F86517D // fmls v29.4s, v11.4s, v6.s[0]
	WORD $0x4E3DCD49 // fmla v9.4s, v10.4s, v29.4s
	WORD $0x6F0C0694 // ushr v20.16b, v20.16b, #4
	WORD $0x6F0C06B5 // ushr v21.16b, v21.16b, #4
	WORD $0x6F0C06D6 // ushr v22.16b, v22.16b, #4
	WORD $0x6F0C06F7 // ushr v23.16b, v23.16b, #4
	WORD $0x6F00E41C // movi v28.2d, #0
	WORD $0x6F00E41D // movi v29.2d, #0
	WORD $0xACC14450 // ldp q16, q17, [x2], #32
	WORD $0xACC14C52 // ldp q18, q19, [x2], #32
	WORD $0x4F94E21C // sdot v28.4s, v16.16b, v20.4b[0]
	WORD $0x4F96E21D // sdot v29.4s, v16.16b, v22.4b[0]
	WORD $0x4FB4E23C // sdot v28.4s, v17.16b, v20.4b[1]
	WORD $0x4FB6E23D // sdot v29.4s, v17.16b, v22.4b[1]
	WORD $0x4F94EA5C // sdot v28.4s, v18.16b, v20.4b[2]
	WORD $0x4F96EA5D // sdot v29.4s, v18.16b, v22.4b[2]
	WORD $0x4FB4EA7C // sdot v28.4s, v19.16b, v20.4b[3]
	WORD $0x4FB6EA7D // sdot v29.4s, v19.16b, v22.4b[3]
	WORD $0xACC14450 // ldp q16, q17, [x2], #32
	WORD $0xACC14C52 // ldp q18, q19, [x2], #32
	WORD $0x4F95E21C // sdot v28.4s, v16.16b, v21.4b[0]
	WORD $0x4F97E21D // sdot v29.4s, v16.16b, v23.4b[0]
	WORD $0x4FB5E23C // sdot v28.4s, v17.16b, v21.4b[1]
	WORD $0x4FB7E23D // sdot v29.4s, v17.16b, v23.4b[1]
	WORD $0x4F95EA5C // sdot v28.4s, v18.16b, v21.4b[2]
	WORD $0x4F97EA5D // sdot v29.4s, v18.16b, v23.4b[2]
	WORD $0x4FB5EA7C // sdot v28.4s, v19.16b, v21.4b[3]
	WORD $0x4FB7EA7D // sdot v29.4s, v19.16b, v23.4b[3]
	WORD $0x3CC1046A // ldr q10, [x3], #16
	WORD $0x3CC1048B // ldr q11, [x4], #16
	WORD $0x4E21DB9C // scvtf v28.4s, v28.4s
	WORD $0x4FA0939C // fmul v28.4s, v28.4s, v0.s[1]
	WORD $0x4FA2517C // fmls v28.4s, v11.4s, v2.s[1]
	WORD $0x4E3CCD48 // fmla v8.4s, v10.4s, v28.4s
	WORD $0x4E21DBBD // scvtf v29.4s, v29.4s
	WORD $0x4FA493BD // fmul v29.4s, v29.4s, v4.s[1]
	WORD $0x4FA6517D // fmls v29.4s, v11.4s, v6.s[1]
	WORD $0x4E3DCD49 // fmla v9.4s, v10.4s, v29.4s
	// groups 2 (low nibbles) and 3 (high nibbles)
	WORD $0xACC15414 // ldp q20, q21, [x0], #32
	WORD $0xACC15C36 // ldp q22, q23, [x1], #32
	WORD $0x4E3E1E98 // and v24.16b, v20.16b, v30.16b
	WORD $0x4E3E1EB9 // and v25.16b, v21.16b, v30.16b
	WORD $0x4E3E1EDA // and v26.16b, v22.16b, v30.16b
	WORD $0x4E3E1EFB // and v27.16b, v23.16b, v30.16b
	WORD $0x6F00E41C // movi v28.2d, #0
	WORD $0x6F00E41D // movi v29.2d, #0
	WORD $0xACC14450 // ldp q16, q17, [x2], #32
	WORD $0xACC14C52 // ldp q18, q19, [x2], #32
	WORD $0x4F98E21C // sdot v28.4s, v16.16b, v24.4b[0]
	WORD $0x4F9AE21D // sdot v29.4s, v16.16b, v26.4b[0]
	WORD $0x4FB8E23C // sdot v28.4s, v17.16b, v24.4b[1]
	WORD $0x4FBAE23D // sdot v29.4s, v17.16b, v26.4b[1]
	WORD $0x4F98EA5C // sdot v28.4s, v18.16b, v24.4b[2]
	WORD $0x4F9AEA5D // sdot v29.4s, v18.16b, v26.4b[2]
	WORD $0x4FB8EA7C // sdot v28.4s, v19.16b, v24.4b[3]
	WORD $0x4FBAEA7D // sdot v29.4s, v19.16b, v26.4b[3]
	WORD $0xACC14450 // ldp q16, q17, [x2], #32
	WORD $0xACC14C52 // ldp q18, q19, [x2], #32
	WORD $0x4F99E21C // sdot v28.4s, v16.16b, v25.4b[0]
	WORD $0x4F9BE21D // sdot v29.4s, v16.16b, v27.4b[0]
	WORD $0x4FB9E23C // sdot v28.4s, v17.16b, v25.4b[1]
	WORD $0x4FBBE23D // sdot v29.4s, v17.16b, v27.4b[1]
	WORD $0x4F99EA5C // sdot v28.4s, v18.16b, v25.4b[2]
	WORD $0x4F9BEA5D // sdot v29.4s, v18.16b, v27.4b[2]
	WORD $0x4FB9EA7C // sdot v28.4s, v19.16b, v25.4b[3]
	WORD $0x4FBBEA7D // sdot v29.4s, v19.16b, v27.4b[3]
	WORD $0x3CC1046A // ldr q10, [x3], #16
	WORD $0x3CC1048B // ldr q11, [x4], #16
	WORD $0x4E21DB9C // scvtf v28.4s, v28.4s
	WORD $0x4F809B9C // fmul v28.4s, v28.4s, v0.s[2]
	WORD $0x4F82597C // fmls v28.4s, v11.4s, v2.s[2]
	WORD $0x4E3CCD48 // fmla v8.4s, v10.4s, v28.4s
	WORD $0x4E21DBBD // scvtf v29.4s, v29.4s
	WORD $0x4F849BBD // fmul v29.4s, v29.4s, v4.s[2]
	WORD $0x4F86597D // fmls v29.4s, v11.4s, v6.s[2]
	WORD $0x4E3DCD49 // fmla v9.4s, v10.4s, v29.4s
	WORD $0x6F0C0694 // ushr v20.16b, v20.16b, #4
	WORD $0x6F0C06B5 // ushr v21.16b, v21.16b, #4
	WORD $0x6F0C06D6 // ushr v22.16b, v22.16b, #4
	WORD $0x6F0C06F7 // ushr v23.16b, v23.16b, #4
	WORD $0x6F00E41C // movi v28.2d, #0
	WORD $0x6F00E41D // movi v29.2d, #0
	WORD $0xACC14450 // ldp q16, q17, [x2], #32
	WORD $0xACC14C52 // ldp q18, q19, [x2], #32
	WORD $0x4F94E21C // sdot v28.4s, v16.16b, v20.4b[0]
	WORD $0x4F96E21D // sdot v29.4s, v16.16b, v22.4b[0]
	WORD $0x4FB4E23C // sdot v28.4s, v17.16b, v20.4b[1]
	WORD $0x4FB6E23D // sdot v29.4s, v17.16b, v22.4b[1]
	WORD $0x4F94EA5C // sdot v28.4s, v18.16b, v20.4b[2]
	WORD $0x4F96EA5D // sdot v29.4s, v18.16b, v22.4b[2]
	WORD $0x4FB4EA7C // sdot v28.4s, v19.16b, v20.4b[3]
	WORD $0x4FB6EA7D // sdot v29.4s, v19.16b, v22.4b[3]
	WORD $0xACC14450 // ldp q16, q17, [x2], #32
	WORD $0xACC14C52 // ldp q18, q19, [x2], #32
	WORD $0x4F95E21C // sdot v28.4s, v16.16b, v21.4b[0]
	WORD $0x4F97E21D // sdot v29.4s, v16.16b, v23.4b[0]
	WORD $0x4FB5E23C // sdot v28.4s, v17.16b, v21.4b[1]
	WORD $0x4FB7E23D // sdot v29.4s, v17.16b, v23.4b[1]
	WORD $0x4F95EA5C // sdot v28.4s, v18.16b, v21.4b[2]
	WORD $0x4F97EA5D // sdot v29.4s, v18.16b, v23.4b[2]
	WORD $0x4FB5EA7C // sdot v28.4s, v19.16b, v21.4b[3]
	WORD $0x4FB7EA7D // sdot v29.4s, v19.16b, v23.4b[3]
	WORD $0x3CC1046A // ldr q10, [x3], #16
	WORD $0x3CC1048B // ldr q11, [x4], #16
	WORD $0x4E21DB9C // scvtf v28.4s, v28.4s
	WORD $0x4FA09B9C // fmul v28.4s, v28.4s, v0.s[3]
	WORD $0x4FA2597C // fmls v28.4s, v11.4s, v2.s[3]
	WORD $0x4E3CCD48 // fmla v8.4s, v10.4s, v28.4s
	WORD $0x4E21DBBD // scvtf v29.4s, v29.4s
	WORD $0x4FA49BBD // fmul v29.4s, v29.4s, v4.s[3]
	WORD $0x4FA6597D // fmls v29.4s, v11.4s, v6.s[3]
	WORD $0x4E3DCD49 // fmla v9.4s, v10.4s, v29.4s
	// groups 4 (low nibbles) and 5 (high nibbles)
	WORD $0xACC15414 // ldp q20, q21, [x0], #32
	WORD $0xACC15C36 // ldp q22, q23, [x1], #32
	WORD $0x4E3E1E98 // and v24.16b, v20.16b, v30.16b
	WORD $0x4E3E1EB9 // and v25.16b, v21.16b, v30.16b
	WORD $0x4E3E1EDA // and v26.16b, v22.16b, v30.16b
	WORD $0x4E3E1EFB // and v27.16b, v23.16b, v30.16b
	WORD $0x6F00E41C // movi v28.2d, #0
	WORD $0x6F00E41D // movi v29.2d, #0
	WORD $0xACC14450 // ldp q16, q17, [x2], #32
	WORD $0xACC14C52 // ldp q18, q19, [x2], #32
	WORD $0x4F98E21C // sdot v28.4s, v16.16b, v24.4b[0]
	WORD $0x4F9AE21D // sdot v29.4s, v16.16b, v26.4b[0]
	WORD $0x4FB8E23C // sdot v28.4s, v17.16b, v24.4b[1]
	WORD $0x4FBAE23D // sdot v29.4s, v17.16b, v26.4b[1]
	WORD $0x4F98EA5C // sdot v28.4s, v18.16b, v24.4b[2]
	WORD $0x4F9AEA5D // sdot v29.4s, v18.16b, v26.4b[2]
	WORD $0x4FB8EA7C // sdot v28.4s, v19.16b, v24.4b[3]
	WORD $0x4FBAEA7D // sdot v29.4s, v19.16b, v26.4b[3]
	WORD $0xACC14450 // ldp q16, q17, [x2], #32
	WORD $0xACC14C52 // ldp q18, q19, [x2], #32
	WORD $0x4F99E21C // sdot v28.4s, v16.16b, v25.4b[0]
	WORD $0x4F9BE21D // sdot v29.4s, v16.16b, v27.4b[0]
	WORD $0x4FB9E23C // sdot v28.4s, v17.16b, v25.4b[1]
	WORD $0x4FBBE23D // sdot v29.4s, v17.16b, v27.4b[1]
	WORD $0x4F99EA5C // sdot v28.4s, v18.16b, v25.4b[2]
	WORD $0x4F9BEA5D // sdot v29.4s, v18.16b, v27.4b[2]
	WORD $0x4FB9EA7C // sdot v28.4s, v19.16b, v25.4b[3]
	WORD $0x4FBBEA7D // sdot v29.4s, v19.16b, v27.4b[3]
	WORD $0x3CC1046A // ldr q10, [x3], #16
	WORD $0x3CC1048B // ldr q11, [x4], #16
	WORD $0x4E21DB9C // scvtf v28.4s, v28.4s
	WORD $0x4F81939C // fmul v28.4s, v28.4s, v1.s[0]
	WORD $0x4F83517C // fmls v28.4s, v11.4s, v3.s[0]
	WORD $0x4E3CCD48 // fmla v8.4s, v10.4s, v28.4s
	WORD $0x4E21DBBD // scvtf v29.4s, v29.4s
	WORD $0x4F8593BD // fmul v29.4s, v29.4s, v5.s[0]
	WORD $0x4F87517D // fmls v29.4s, v11.4s, v7.s[0]
	WORD $0x4E3DCD49 // fmla v9.4s, v10.4s, v29.4s
	WORD $0x6F0C0694 // ushr v20.16b, v20.16b, #4
	WORD $0x6F0C06B5 // ushr v21.16b, v21.16b, #4
	WORD $0x6F0C06D6 // ushr v22.16b, v22.16b, #4
	WORD $0x6F0C06F7 // ushr v23.16b, v23.16b, #4
	WORD $0x6F00E41C // movi v28.2d, #0
	WORD $0x6F00E41D // movi v29.2d, #0
	WORD $0xACC14450 // ldp q16, q17, [x2], #32
	WORD $0xACC14C52 // ldp q18, q19, [x2], #32
	WORD $0x4F94E21C // sdot v28.4s, v16.16b, v20.4b[0]
	WORD $0x4F96E21D // sdot v29.4s, v16.16b, v22.4b[0]
	WORD $0x4FB4E23C // sdot v28.4s, v17.16b, v20.4b[1]
	WORD $0x4FB6E23D // sdot v29.4s, v17.16b, v22.4b[1]
	WORD $0x4F94EA5C // sdot v28.4s, v18.16b, v20.4b[2]
	WORD $0x4F96EA5D // sdot v29.4s, v18.16b, v22.4b[2]
	WORD $0x4FB4EA7C // sdot v28.4s, v19.16b, v20.4b[3]
	WORD $0x4FB6EA7D // sdot v29.4s, v19.16b, v22.4b[3]
	WORD $0xACC14450 // ldp q16, q17, [x2], #32
	WORD $0xACC14C52 // ldp q18, q19, [x2], #32
	WORD $0x4F95E21C // sdot v28.4s, v16.16b, v21.4b[0]
	WORD $0x4F97E21D // sdot v29.4s, v16.16b, v23.4b[0]
	WORD $0x4FB5E23C // sdot v28.4s, v17.16b, v21.4b[1]
	WORD $0x4FB7E23D // sdot v29.4s, v17.16b, v23.4b[1]
	WORD $0x4F95EA5C // sdot v28.4s, v18.16b, v21.4b[2]
	WORD $0x4F97EA5D // sdot v29.4s, v18.16b, v23.4b[2]
	WORD $0x4FB5EA7C // sdot v28.4s, v19.16b, v21.4b[3]
	WORD $0x4FB7EA7D // sdot v29.4s, v19.16b, v23.4b[3]
	WORD $0x3CC1046A // ldr q10, [x3], #16
	WORD $0x3CC1048B // ldr q11, [x4], #16
	WORD $0x4E21DB9C // scvtf v28.4s, v28.4s
	WORD $0x4FA1939C // fmul v28.4s, v28.4s, v1.s[1]
	WORD $0x4FA3517C // fmls v28.4s, v11.4s, v3.s[1]
	WORD $0x4E3CCD48 // fmla v8.4s, v10.4s, v28.4s
	WORD $0x4E21DBBD // scvtf v29.4s, v29.4s
	WORD $0x4FA593BD // fmul v29.4s, v29.4s, v5.s[1]
	WORD $0x4FA7517D // fmls v29.4s, v11.4s, v7.s[1]
	WORD $0x4E3DCD49 // fmla v9.4s, v10.4s, v29.4s
	// groups 6 (low nibbles) and 7 (high nibbles)
	WORD $0xACC15414 // ldp q20, q21, [x0], #32
	WORD $0xACC15C36 // ldp q22, q23, [x1], #32
	WORD $0x4E3E1E98 // and v24.16b, v20.16b, v30.16b
	WORD $0x4E3E1EB9 // and v25.16b, v21.16b, v30.16b
	WORD $0x4E3E1EDA // and v26.16b, v22.16b, v30.16b
	WORD $0x4E3E1EFB // and v27.16b, v23.16b, v30.16b
	WORD $0x6F00E41C // movi v28.2d, #0
	WORD $0x6F00E41D // movi v29.2d, #0
	WORD $0xACC14450 // ldp q16, q17, [x2], #32
	WORD $0xACC14C52 // ldp q18, q19, [x2], #32
	WORD $0x4F98E21C // sdot v28.4s, v16.16b, v24.4b[0]
	WORD $0x4F9AE21D // sdot v29.4s, v16.16b, v26.4b[0]
	WORD $0x4FB8E23C // sdot v28.4s, v17.16b, v24.4b[1]
	WORD $0x4FBAE23D // sdot v29.4s, v17.16b, v26.4b[1]
	WORD $0x4F98EA5C // sdot v28.4s, v18.16b, v24.4b[2]
	WORD $0x4F9AEA5D // sdot v29.4s, v18.16b, v26.4b[2]
	WORD $0x4FB8EA7C // sdot v28.4s, v19.16b, v24.4b[3]
	WORD $0x4FBAEA7D // sdot v29.4s, v19.16b, v26.4b[3]
	WORD $0xACC14450 // ldp q16, q17, [x2], #32
	WORD $0xACC14C52 // ldp q18, q19, [x2], #32
	WORD $0x4F99E21C // sdot v28.4s, v16.16b, v25.4b[0]
	WORD $0x4F9BE21D // sdot v29.4s, v16.16b, v27.4b[0]
	WORD $0x4FB9E23C // sdot v28.4s, v17.16b, v25.4b[1]
	WORD $0x4FBBE23D // sdot v29.4s, v17.16b, v27.4b[1]
	WORD $0x4F99EA5C // sdot v28.4s, v18.16b, v25.4b[2]
	WORD $0x4F9BEA5D // sdot v29.4s, v18.16b, v27.4b[2]
	WORD $0x4FB9EA7C // sdot v28.4s, v19.16b, v25.4b[3]
	WORD $0x4FBBEA7D // sdot v29.4s, v19.16b, v27.4b[3]
	WORD $0x3CC1046A // ldr q10, [x3], #16
	WORD $0x3CC1048B // ldr q11, [x4], #16
	WORD $0x4E21DB9C // scvtf v28.4s, v28.4s
	WORD $0x4F819B9C // fmul v28.4s, v28.4s, v1.s[2]
	WORD $0x4F83597C // fmls v28.4s, v11.4s, v3.s[2]
	WORD $0x4E3CCD48 // fmla v8.4s, v10.4s, v28.4s
	WORD $0x4E21DBBD // scvtf v29.4s, v29.4s
	WORD $0x4F859BBD // fmul v29.4s, v29.4s, v5.s[2]
	WORD $0x4F87597D // fmls v29.4s, v11.4s, v7.s[2]
	WORD $0x4E3DCD49 // fmla v9.4s, v10.4s, v29.4s
	WORD $0x6F0C0694 // ushr v20.16b, v20.16b, #4
	WORD $0x6F0C06B5 // ushr v21.16b, v21.16b, #4
	WORD $0x6F0C06D6 // ushr v22.16b, v22.16b, #4
	WORD $0x6F0C06F7 // ushr v23.16b, v23.16b, #4
	WORD $0x6F00E41C // movi v28.2d, #0
	WORD $0x6F00E41D // movi v29.2d, #0
	WORD $0xACC14450 // ldp q16, q17, [x2], #32
	WORD $0xACC14C52 // ldp q18, q19, [x2], #32
	WORD $0x4F94E21C // sdot v28.4s, v16.16b, v20.4b[0]
	WORD $0x4F96E21D // sdot v29.4s, v16.16b, v22.4b[0]
	WORD $0x4FB4E23C // sdot v28.4s, v17.16b, v20.4b[1]
	WORD $0x4FB6E23D // sdot v29.4s, v17.16b, v22.4b[1]
	WORD $0x4F94EA5C // sdot v28.4s, v18.16b, v20.4b[2]
	WORD $0x4F96EA5D // sdot v29.4s, v18.16b, v22.4b[2]
	WORD $0x4FB4EA7C // sdot v28.4s, v19.16b, v20.4b[3]
	WORD $0x4FB6EA7D // sdot v29.4s, v19.16b, v22.4b[3]
	WORD $0xACC14450 // ldp q16, q17, [x2], #32
	WORD $0xACC14C52 // ldp q18, q19, [x2], #32
	WORD $0x4F95E21C // sdot v28.4s, v16.16b, v21.4b[0]
	WORD $0x4F97E21D // sdot v29.4s, v16.16b, v23.4b[0]
	WORD $0x4FB5E23C // sdot v28.4s, v17.16b, v21.4b[1]
	WORD $0x4FB7E23D // sdot v29.4s, v17.16b, v23.4b[1]
	WORD $0x4F95EA5C // sdot v28.4s, v18.16b, v21.4b[2]
	WORD $0x4F97EA5D // sdot v29.4s, v18.16b, v23.4b[2]
	WORD $0x4FB5EA7C // sdot v28.4s, v19.16b, v21.4b[3]
	WORD $0x4FB7EA7D // sdot v29.4s, v19.16b, v23.4b[3]
	WORD $0x3CC1046A // ldr q10, [x3], #16
	WORD $0x3CC1048B // ldr q11, [x4], #16
	WORD $0x4E21DB9C // scvtf v28.4s, v28.4s
	WORD $0x4FA19B9C // fmul v28.4s, v28.4s, v1.s[3]
	WORD $0x4FA3597C // fmls v28.4s, v11.4s, v3.s[3]
	WORD $0x4E3CCD48 // fmla v8.4s, v10.4s, v28.4s
	WORD $0x4E21DBBD // scvtf v29.4s, v29.4s
	WORD $0x4FA59BBD // fmul v29.4s, v29.4s, v5.s[3]
	WORD $0x4FA7597D // fmls v29.4s, v11.4s, v7.s[3]
	WORD $0x4E3DCD49 // fmla v9.4s, v10.4s, v29.4s
	SUBS $1, R8, R8
	BNE  q4kLoop

q4kDone:
	WORD $0xAD0024E8 // stp q8, q9, [x7]
	RET

// func i8Tile4x2SDOT(w0, w1, aq *int8, aS, acc *float32, nG int)
//
// Four activation rows against two int8 weight rows, over nG groups of 32 under per-32 activation scales. aq, aS and acc are laid out
// as for q4kTile4x2SDOT. Per group and output: acc += dot·aS fused, as dotI8Scaled32Go compiles.
TEXT ·i8Tile4x2SDOT(SB), NOSPLIT, $0-48
	MOVD w0+0(FP), R0
	MOVD w1+8(FP), R1
	MOVD aq+16(FP), R2
	MOVD aS+24(FP), R3
	MOVD acc+32(FP), R7
	MOVD nG+40(FP), R8
	WORD $0xAD4024E8 // ldp q8, q9, [x7]
	CBZ  R8, i8Done

i8Loop:
	WORD $0xACC15414 // ldp q20, q21, [x0], #32
	WORD $0xACC15C36 // ldp q22, q23, [x1], #32
	WORD $0x6F00E41C // movi v28.2d, #0
	WORD $0x6F00E41D // movi v29.2d, #0
	WORD $0xACC14450 // ldp q16, q17, [x2], #32
	WORD $0xACC14C52 // ldp q18, q19, [x2], #32
	WORD $0x4F94E21C // sdot v28.4s, v16.16b, v20.4b[0]
	WORD $0x4F96E21D // sdot v29.4s, v16.16b, v22.4b[0]
	WORD $0x4FB4E23C // sdot v28.4s, v17.16b, v20.4b[1]
	WORD $0x4FB6E23D // sdot v29.4s, v17.16b, v22.4b[1]
	WORD $0x4F94EA5C // sdot v28.4s, v18.16b, v20.4b[2]
	WORD $0x4F96EA5D // sdot v29.4s, v18.16b, v22.4b[2]
	WORD $0x4FB4EA7C // sdot v28.4s, v19.16b, v20.4b[3]
	WORD $0x4FB6EA7D // sdot v29.4s, v19.16b, v22.4b[3]
	WORD $0xACC14450 // ldp q16, q17, [x2], #32
	WORD $0xACC14C52 // ldp q18, q19, [x2], #32
	WORD $0x4F95E21C // sdot v28.4s, v16.16b, v21.4b[0]
	WORD $0x4F97E21D // sdot v29.4s, v16.16b, v23.4b[0]
	WORD $0x4FB5E23C // sdot v28.4s, v17.16b, v21.4b[1]
	WORD $0x4FB7E23D // sdot v29.4s, v17.16b, v23.4b[1]
	WORD $0x4F95EA5C // sdot v28.4s, v18.16b, v21.4b[2]
	WORD $0x4F97EA5D // sdot v29.4s, v18.16b, v23.4b[2]
	WORD $0x4FB5EA7C // sdot v28.4s, v19.16b, v21.4b[3]
	WORD $0x4FB7EA7D // sdot v29.4s, v19.16b, v23.4b[3]
	WORD $0x3CC1046A // ldr q10, [x3], #16
	WORD $0x4E21DB9C // scvtf v28.4s, v28.4s
	WORD $0x4E2ACF88 // fmla v8.4s, v28.4s, v10.4s
	WORD $0x4E21DBBD // scvtf v29.4s, v29.4s
	WORD $0x4E2ACFA9 // fmla v9.4s, v29.4s, v10.4s
	SUBS $1, R8, R8
	BNE  i8Loop

i8Done:
	WORD $0xAD0024E8 // stp q8, q9, [x7]
	RET

// func interleave4RowsNEON(dst, src *int8, stride, n16 int)
//
// Four rows of src, stride bytes apart, interleaved by four bytes into dst: n16 steps of 16 bytes a row.
TEXT ·interleave4RowsNEON(SB), NOSPLIT, $0-32
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD stride+16(FP), R5
	MOVD n16+24(FP), R6
	ADD  R5, R1, R2
	ADD  R5, R2, R3
	ADD  R5, R3, R4
	CBZ  R6, ilDone

ilLoop:
	WORD $0x3CC10420 // ldr q0, [x1], #16
	WORD $0x3CC10441 // ldr q1, [x2], #16
	WORD $0x3CC10462 // ldr q2, [x3], #16
	WORD $0x3CC10483 // ldr q3, [x4], #16
	WORD $0x4C9F0800 // st4 {v0.4s, v1.4s, v2.4s, v3.4s}, [x0], #64
	SUBS $1, R6, R6
	BNE  ilLoop

ilDone:
	RET
