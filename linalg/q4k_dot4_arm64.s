#include "textflag.h"

// func q4kDot4RowsSDOT(w *byte, rowBytes int, aq *int8, aS *float32, sums *int32, out *float32, nSB int)
//
// Four Q4_K weight rows (rowBytes apart from w) against one activation row quantized per 32, over nSB super-blocks: out[r] is row r's dot.
// Lane r of every vector is row r, and each lane runs dotQ4KGo's operations in its order: per group, x = (d·scale)·dot, x -= (dmin·min)·Σaq
// fused, acc += aS·x fused. A super-block's d·scale and dmin·min are formed per row (as q4kRowConstsNEON does), transposed to one vector per
// group and kept on the frame (R21). DotProd cores only. Most of these instructions have no Go mnemonic, so each WORD names its instruction.
TEXT ·q4kDot4RowsSDOT(SB), NOSPLIT, $272-56
	MOVD w+0(FP), R0
	MOVD rowBytes+8(FP), R9
	MOVD aq+16(FP), R2
	MOVD aS+24(FP), R3
	MOVD sums+32(FP), R4
	MOVD nSB+48(FP), R8
	ADD  R9, R0, R13
	ADD  R9, R13, R14
	ADD  R9, R14, R15
	ADD  $16, RSP, R21 // the frame's 256 bytes of constants, 16-byte aligned
	MOVD $0x3f3f3f3f, R10
	MOVD $0x0f0f0f0f, R11
	MOVD $0x03030303, R12
	WORD $0x4F00E5ED // movi v13.16b, #15
	WORD $0x6F00E40C // movi v12.2d, #0
	CBZ  R8, d4Done

d4Loop:
	MOVWU 4(R0), R1
	MOVWU 8(R0), R5
	MOVWU 12(R0), R6
	AND   R10, R1, R7
	AND   R11, R6, R16
	AND   R1>>6, R12, R17
	ORR   R17<<4, R16, R16
	ORR   R16<<32, R7, R7
	AND   R10, R5, R16
	AND   R6>>4, R11, R17
	AND   R5>>6, R12, R19
	ORR   R19<<4, R17, R17
	ORR   R17<<32, R16, R16
	WORD $0xBD400000 // ldr s0, [x0]
	WORD $0x0E217800 // fcvtl v0.4s, v0.4h
	WORD $0x9E6700E1 // fmov d1, x7
	WORD $0x9E670202 // fmov d2, x16
	WORD $0x2F08A421 // ushll v1.8h, v1.8b, #0
	WORD $0x6F10A431 // ushll2 v17.4s, v1.8h, #0
	WORD $0x2F10A430 // ushll v16.4s, v1.4h, #0
	WORD $0x6E21DA10 // ucvtf v16.4s, v16.4s
	WORD $0x6E21DA31 // ucvtf v17.4s, v17.4s
	WORD $0x4F809210 // fmul v16.4s, v16.4s, v0.s[0]
	WORD $0x4F809231 // fmul v17.4s, v17.4s, v0.s[0]
	WORD $0x2F08A442 // ushll v2.8h, v2.8b, #0
	WORD $0x6F10A453 // ushll2 v19.4s, v2.8h, #0
	WORD $0x2F10A452 // ushll v18.4s, v2.4h, #0
	WORD $0x6E21DA52 // ucvtf v18.4s, v18.4s
	WORD $0x6E21DA73 // ucvtf v19.4s, v19.4s
	WORD $0x4FA09252 // fmul v18.4s, v18.4s, v0.s[1]
	WORD $0x4FA09273 // fmul v19.4s, v19.4s, v0.s[1]
	MOVWU 4(R13), R1
	MOVWU 8(R13), R5
	MOVWU 12(R13), R6
	AND   R10, R1, R7
	AND   R11, R6, R16
	AND   R1>>6, R12, R17
	ORR   R17<<4, R16, R16
	ORR   R16<<32, R7, R7
	AND   R10, R5, R16
	AND   R6>>4, R11, R17
	AND   R5>>6, R12, R19
	ORR   R19<<4, R17, R17
	ORR   R17<<32, R16, R16
	WORD $0xBD4001A0 // ldr s0, [x13]
	WORD $0x0E217800 // fcvtl v0.4s, v0.4h
	WORD $0x9E6700E1 // fmov d1, x7
	WORD $0x9E670202 // fmov d2, x16
	WORD $0x2F08A421 // ushll v1.8h, v1.8b, #0
	WORD $0x6F10A435 // ushll2 v21.4s, v1.8h, #0
	WORD $0x2F10A434 // ushll v20.4s, v1.4h, #0
	WORD $0x6E21DA94 // ucvtf v20.4s, v20.4s
	WORD $0x6E21DAB5 // ucvtf v21.4s, v21.4s
	WORD $0x4F809294 // fmul v20.4s, v20.4s, v0.s[0]
	WORD $0x4F8092B5 // fmul v21.4s, v21.4s, v0.s[0]
	WORD $0x2F08A442 // ushll v2.8h, v2.8b, #0
	WORD $0x6F10A457 // ushll2 v23.4s, v2.8h, #0
	WORD $0x2F10A456 // ushll v22.4s, v2.4h, #0
	WORD $0x6E21DAD6 // ucvtf v22.4s, v22.4s
	WORD $0x6E21DAF7 // ucvtf v23.4s, v23.4s
	WORD $0x4FA092D6 // fmul v22.4s, v22.4s, v0.s[1]
	WORD $0x4FA092F7 // fmul v23.4s, v23.4s, v0.s[1]
	MOVWU 4(R14), R1
	MOVWU 8(R14), R5
	MOVWU 12(R14), R6
	AND   R10, R1, R7
	AND   R11, R6, R16
	AND   R1>>6, R12, R17
	ORR   R17<<4, R16, R16
	ORR   R16<<32, R7, R7
	AND   R10, R5, R16
	AND   R6>>4, R11, R17
	AND   R5>>6, R12, R19
	ORR   R19<<4, R17, R17
	ORR   R17<<32, R16, R16
	WORD $0xBD4001C0 // ldr s0, [x14]
	WORD $0x0E217800 // fcvtl v0.4s, v0.4h
	WORD $0x9E6700E1 // fmov d1, x7
	WORD $0x9E670202 // fmov d2, x16
	WORD $0x2F08A421 // ushll v1.8h, v1.8b, #0
	WORD $0x6F10A439 // ushll2 v25.4s, v1.8h, #0
	WORD $0x2F10A438 // ushll v24.4s, v1.4h, #0
	WORD $0x6E21DB18 // ucvtf v24.4s, v24.4s
	WORD $0x6E21DB39 // ucvtf v25.4s, v25.4s
	WORD $0x4F809318 // fmul v24.4s, v24.4s, v0.s[0]
	WORD $0x4F809339 // fmul v25.4s, v25.4s, v0.s[0]
	WORD $0x2F08A442 // ushll v2.8h, v2.8b, #0
	WORD $0x6F10A45B // ushll2 v27.4s, v2.8h, #0
	WORD $0x2F10A45A // ushll v26.4s, v2.4h, #0
	WORD $0x6E21DB5A // ucvtf v26.4s, v26.4s
	WORD $0x6E21DB7B // ucvtf v27.4s, v27.4s
	WORD $0x4FA0935A // fmul v26.4s, v26.4s, v0.s[1]
	WORD $0x4FA0937B // fmul v27.4s, v27.4s, v0.s[1]
	MOVWU 4(R15), R1
	MOVWU 8(R15), R5
	MOVWU 12(R15), R6
	AND   R10, R1, R7
	AND   R11, R6, R16
	AND   R1>>6, R12, R17
	ORR   R17<<4, R16, R16
	ORR   R16<<32, R7, R7
	AND   R10, R5, R16
	AND   R6>>4, R11, R17
	AND   R5>>6, R12, R19
	ORR   R19<<4, R17, R17
	ORR   R17<<32, R16, R16
	WORD $0xBD4001E0 // ldr s0, [x15]
	WORD $0x0E217800 // fcvtl v0.4s, v0.4h
	WORD $0x9E6700E1 // fmov d1, x7
	WORD $0x9E670202 // fmov d2, x16
	WORD $0x2F08A421 // ushll v1.8h, v1.8b, #0
	WORD $0x6F10A43D // ushll2 v29.4s, v1.8h, #0
	WORD $0x2F10A43C // ushll v28.4s, v1.4h, #0
	WORD $0x6E21DB9C // ucvtf v28.4s, v28.4s
	WORD $0x6E21DBBD // ucvtf v29.4s, v29.4s
	WORD $0x4F80939C // fmul v28.4s, v28.4s, v0.s[0]
	WORD $0x4F8093BD // fmul v29.4s, v29.4s, v0.s[0]
	WORD $0x2F08A442 // ushll v2.8h, v2.8b, #0
	WORD $0x6F10A45F // ushll2 v31.4s, v2.8h, #0
	WORD $0x2F10A45E // ushll v30.4s, v2.4h, #0
	WORD $0x6E21DBDE // ucvtf v30.4s, v30.4s
	WORD $0x6E21DBFF // ucvtf v31.4s, v31.4s
	WORD $0x4FA093DE // fmul v30.4s, v30.4s, v0.s[1]
	WORD $0x4FA093FF // fmul v31.4s, v31.4s, v0.s[1]
	WORD $0x4E942A04 // trn1 v4.4s, v16.4s, v20.4s
	WORD $0x4E946A05 // trn2 v5.4s, v16.4s, v20.4s
	WORD $0x4E9C2B06 // trn1 v6.4s, v24.4s, v28.4s
	WORD $0x4E9C6B07 // trn2 v7.4s, v24.4s, v28.4s
	WORD $0x4EC62888 // trn1 v8.2d, v4.2d, v6.2d
	WORD $0x4EC728A9 // trn1 v9.2d, v5.2d, v7.2d
	WORD $0x4EC6688A // trn2 v10.2d, v4.2d, v6.2d
	WORD $0x4EC768AB // trn2 v11.2d, v5.2d, v7.2d
	WORD $0xAD0026A8 // stp q8, q9, [x21, #0]
	WORD $0xAD012EAA // stp q10, q11, [x21, #32]
	WORD $0x4E952A24 // trn1 v4.4s, v17.4s, v21.4s
	WORD $0x4E956A25 // trn2 v5.4s, v17.4s, v21.4s
	WORD $0x4E9D2B26 // trn1 v6.4s, v25.4s, v29.4s
	WORD $0x4E9D6B27 // trn2 v7.4s, v25.4s, v29.4s
	WORD $0x4EC62888 // trn1 v8.2d, v4.2d, v6.2d
	WORD $0x4EC728A9 // trn1 v9.2d, v5.2d, v7.2d
	WORD $0x4EC6688A // trn2 v10.2d, v4.2d, v6.2d
	WORD $0x4EC768AB // trn2 v11.2d, v5.2d, v7.2d
	WORD $0xAD0226A8 // stp q8, q9, [x21, #64]
	WORD $0xAD032EAA // stp q10, q11, [x21, #96]
	WORD $0x4E962A44 // trn1 v4.4s, v18.4s, v22.4s
	WORD $0x4E966A45 // trn2 v5.4s, v18.4s, v22.4s
	WORD $0x4E9E2B46 // trn1 v6.4s, v26.4s, v30.4s
	WORD $0x4E9E6B47 // trn2 v7.4s, v26.4s, v30.4s
	WORD $0x4EC62888 // trn1 v8.2d, v4.2d, v6.2d
	WORD $0x4EC728A9 // trn1 v9.2d, v5.2d, v7.2d
	WORD $0x4EC6688A // trn2 v10.2d, v4.2d, v6.2d
	WORD $0x4EC768AB // trn2 v11.2d, v5.2d, v7.2d
	WORD $0xAD0426A8 // stp q8, q9, [x21, #128]
	WORD $0xAD052EAA // stp q10, q11, [x21, #160]
	WORD $0x4E972A64 // trn1 v4.4s, v19.4s, v23.4s
	WORD $0x4E976A65 // trn2 v5.4s, v19.4s, v23.4s
	WORD $0x4E9F2B66 // trn1 v6.4s, v27.4s, v31.4s
	WORD $0x4E9F6B67 // trn2 v7.4s, v27.4s, v31.4s
	WORD $0x4EC62888 // trn1 v8.2d, v4.2d, v6.2d
	WORD $0x4EC728A9 // trn1 v9.2d, v5.2d, v7.2d
	WORD $0x4EC6688A // trn2 v10.2d, v4.2d, v6.2d
	WORD $0x4EC768AB // trn2 v11.2d, v5.2d, v7.2d
	WORD $0xAD0626A8 // stp q8, q9, [x21, #192]
	WORD $0xAD072EAA // stp q10, q11, [x21, #224]
	ADD  $16, R0, R0
	ADD  $16, R13, R13
	ADD  $16, R14, R14
	ADD  $16, R15, R15
	// groups 0 (low nibbles) and 1 (high nibbles)
	WORD $0xACC10440 // ldp q0, q1, [x2], #32
	WORD $0xACC10C42 // ldp q2, q3, [x2], #32
	WORD $0xACC11404 // ldp q4, q5, [x0], #32
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x6F00E410 // movi v16.2d, #0
	WORD $0x6F00E414 // movi v20.2d, #0
	WORD $0x4E8094D0 // sdot v16.4s, v6.16b, v0.16b
	WORD $0x4E8194F0 // sdot v16.4s, v7.16b, v1.16b
	WORD $0x4E829494 // sdot v20.4s, v4.16b, v2.16b
	WORD $0x4E8394B4 // sdot v20.4s, v5.16b, v3.16b
	WORD $0xACC115A4 // ldp q4, q5, [x13], #32
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x6F00E411 // movi v17.2d, #0
	WORD $0x6F00E415 // movi v21.2d, #0
	WORD $0x4E8094D1 // sdot v17.4s, v6.16b, v0.16b
	WORD $0x4E8194F1 // sdot v17.4s, v7.16b, v1.16b
	WORD $0x4E829495 // sdot v21.4s, v4.16b, v2.16b
	WORD $0x4E8394B5 // sdot v21.4s, v5.16b, v3.16b
	WORD $0xACC115C4 // ldp q4, q5, [x14], #32
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x6F00E412 // movi v18.2d, #0
	WORD $0x6F00E416 // movi v22.2d, #0
	WORD $0x4E8094D2 // sdot v18.4s, v6.16b, v0.16b
	WORD $0x4E8194F2 // sdot v18.4s, v7.16b, v1.16b
	WORD $0x4E829496 // sdot v22.4s, v4.16b, v2.16b
	WORD $0x4E8394B6 // sdot v22.4s, v5.16b, v3.16b
	WORD $0xACC115E4 // ldp q4, q5, [x15], #32
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x6F00E413 // movi v19.2d, #0
	WORD $0x6F00E417 // movi v23.2d, #0
	WORD $0x4E8094D3 // sdot v19.4s, v6.16b, v0.16b
	WORD $0x4E8194F3 // sdot v19.4s, v7.16b, v1.16b
	WORD $0x4E829497 // sdot v23.4s, v4.16b, v2.16b
	WORD $0x4E8394B7 // sdot v23.4s, v5.16b, v3.16b
	WORD $0x4EB1BE1A // addp v26.4s, v16.4s, v17.4s
	WORD $0x4EB3BE5B // addp v27.4s, v18.4s, v19.4s
	WORD $0x4EBBBF58 // addp v24.4s, v26.4s, v27.4s
	WORD $0x4EB5BE9A // addp v26.4s, v20.4s, v21.4s
	WORD $0x4EB7BEDB // addp v27.4s, v22.4s, v23.4s
	WORD $0x4EBBBF59 // addp v25.4s, v26.4s, v27.4s
	WORD $0x3CC1047C // ldr q28, [x3], #16
	WORD $0x3CC1049D // ldr q29, [x4], #16
	WORD $0x4E21DBBD // scvtf v29.4s, v29.4s
	WORD $0x3DC002BA // ldr q26, [x21, #0]
	WORD $0x3DC022BB // ldr q27, [x21, #128]
	WORD $0x4E21DB18 // scvtf v24.4s, v24.4s
	WORD $0x6E38DF58 // fmul v24.4s, v26.4s, v24.4s
	WORD $0x4F9D5378 // fmls v24.4s, v27.4s, v29.s[0]
	WORD $0x4F9C130C // fmla v12.4s, v24.4s, v28.s[0]
	WORD $0x3DC006BA // ldr q26, [x21, #16]
	WORD $0x3DC026BB // ldr q27, [x21, #144]
	WORD $0x4E21DB39 // scvtf v25.4s, v25.4s
	WORD $0x6E39DF59 // fmul v25.4s, v26.4s, v25.4s
	WORD $0x4FBD5379 // fmls v25.4s, v27.4s, v29.s[1]
	WORD $0x4FBC132C // fmla v12.4s, v25.4s, v28.s[1]
	// groups 2 (low nibbles) and 3 (high nibbles)
	WORD $0xACC10440 // ldp q0, q1, [x2], #32
	WORD $0xACC10C42 // ldp q2, q3, [x2], #32
	WORD $0xACC11404 // ldp q4, q5, [x0], #32
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x6F00E410 // movi v16.2d, #0
	WORD $0x6F00E414 // movi v20.2d, #0
	WORD $0x4E8094D0 // sdot v16.4s, v6.16b, v0.16b
	WORD $0x4E8194F0 // sdot v16.4s, v7.16b, v1.16b
	WORD $0x4E829494 // sdot v20.4s, v4.16b, v2.16b
	WORD $0x4E8394B4 // sdot v20.4s, v5.16b, v3.16b
	WORD $0xACC115A4 // ldp q4, q5, [x13], #32
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x6F00E411 // movi v17.2d, #0
	WORD $0x6F00E415 // movi v21.2d, #0
	WORD $0x4E8094D1 // sdot v17.4s, v6.16b, v0.16b
	WORD $0x4E8194F1 // sdot v17.4s, v7.16b, v1.16b
	WORD $0x4E829495 // sdot v21.4s, v4.16b, v2.16b
	WORD $0x4E8394B5 // sdot v21.4s, v5.16b, v3.16b
	WORD $0xACC115C4 // ldp q4, q5, [x14], #32
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x6F00E412 // movi v18.2d, #0
	WORD $0x6F00E416 // movi v22.2d, #0
	WORD $0x4E8094D2 // sdot v18.4s, v6.16b, v0.16b
	WORD $0x4E8194F2 // sdot v18.4s, v7.16b, v1.16b
	WORD $0x4E829496 // sdot v22.4s, v4.16b, v2.16b
	WORD $0x4E8394B6 // sdot v22.4s, v5.16b, v3.16b
	WORD $0xACC115E4 // ldp q4, q5, [x15], #32
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x6F00E413 // movi v19.2d, #0
	WORD $0x6F00E417 // movi v23.2d, #0
	WORD $0x4E8094D3 // sdot v19.4s, v6.16b, v0.16b
	WORD $0x4E8194F3 // sdot v19.4s, v7.16b, v1.16b
	WORD $0x4E829497 // sdot v23.4s, v4.16b, v2.16b
	WORD $0x4E8394B7 // sdot v23.4s, v5.16b, v3.16b
	WORD $0x4EB1BE1A // addp v26.4s, v16.4s, v17.4s
	WORD $0x4EB3BE5B // addp v27.4s, v18.4s, v19.4s
	WORD $0x4EBBBF58 // addp v24.4s, v26.4s, v27.4s
	WORD $0x4EB5BE9A // addp v26.4s, v20.4s, v21.4s
	WORD $0x4EB7BEDB // addp v27.4s, v22.4s, v23.4s
	WORD $0x4EBBBF59 // addp v25.4s, v26.4s, v27.4s
	WORD $0x3DC00ABA // ldr q26, [x21, #32]
	WORD $0x3DC02ABB // ldr q27, [x21, #160]
	WORD $0x4E21DB18 // scvtf v24.4s, v24.4s
	WORD $0x6E38DF58 // fmul v24.4s, v26.4s, v24.4s
	WORD $0x4F9D5B78 // fmls v24.4s, v27.4s, v29.s[2]
	WORD $0x4F9C1B0C // fmla v12.4s, v24.4s, v28.s[2]
	WORD $0x3DC00EBA // ldr q26, [x21, #48]
	WORD $0x3DC02EBB // ldr q27, [x21, #176]
	WORD $0x4E21DB39 // scvtf v25.4s, v25.4s
	WORD $0x6E39DF59 // fmul v25.4s, v26.4s, v25.4s
	WORD $0x4FBD5B79 // fmls v25.4s, v27.4s, v29.s[3]
	WORD $0x4FBC1B2C // fmla v12.4s, v25.4s, v28.s[3]
	// groups 4 (low nibbles) and 5 (high nibbles)
	WORD $0xACC10440 // ldp q0, q1, [x2], #32
	WORD $0xACC10C42 // ldp q2, q3, [x2], #32
	WORD $0xACC11404 // ldp q4, q5, [x0], #32
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x6F00E410 // movi v16.2d, #0
	WORD $0x6F00E414 // movi v20.2d, #0
	WORD $0x4E8094D0 // sdot v16.4s, v6.16b, v0.16b
	WORD $0x4E8194F0 // sdot v16.4s, v7.16b, v1.16b
	WORD $0x4E829494 // sdot v20.4s, v4.16b, v2.16b
	WORD $0x4E8394B4 // sdot v20.4s, v5.16b, v3.16b
	WORD $0xACC115A4 // ldp q4, q5, [x13], #32
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x6F00E411 // movi v17.2d, #0
	WORD $0x6F00E415 // movi v21.2d, #0
	WORD $0x4E8094D1 // sdot v17.4s, v6.16b, v0.16b
	WORD $0x4E8194F1 // sdot v17.4s, v7.16b, v1.16b
	WORD $0x4E829495 // sdot v21.4s, v4.16b, v2.16b
	WORD $0x4E8394B5 // sdot v21.4s, v5.16b, v3.16b
	WORD $0xACC115C4 // ldp q4, q5, [x14], #32
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x6F00E412 // movi v18.2d, #0
	WORD $0x6F00E416 // movi v22.2d, #0
	WORD $0x4E8094D2 // sdot v18.4s, v6.16b, v0.16b
	WORD $0x4E8194F2 // sdot v18.4s, v7.16b, v1.16b
	WORD $0x4E829496 // sdot v22.4s, v4.16b, v2.16b
	WORD $0x4E8394B6 // sdot v22.4s, v5.16b, v3.16b
	WORD $0xACC115E4 // ldp q4, q5, [x15], #32
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x6F00E413 // movi v19.2d, #0
	WORD $0x6F00E417 // movi v23.2d, #0
	WORD $0x4E8094D3 // sdot v19.4s, v6.16b, v0.16b
	WORD $0x4E8194F3 // sdot v19.4s, v7.16b, v1.16b
	WORD $0x4E829497 // sdot v23.4s, v4.16b, v2.16b
	WORD $0x4E8394B7 // sdot v23.4s, v5.16b, v3.16b
	WORD $0x4EB1BE1A // addp v26.4s, v16.4s, v17.4s
	WORD $0x4EB3BE5B // addp v27.4s, v18.4s, v19.4s
	WORD $0x4EBBBF58 // addp v24.4s, v26.4s, v27.4s
	WORD $0x4EB5BE9A // addp v26.4s, v20.4s, v21.4s
	WORD $0x4EB7BEDB // addp v27.4s, v22.4s, v23.4s
	WORD $0x4EBBBF59 // addp v25.4s, v26.4s, v27.4s
	WORD $0x3CC1047C // ldr q28, [x3], #16
	WORD $0x3CC1049D // ldr q29, [x4], #16
	WORD $0x4E21DBBD // scvtf v29.4s, v29.4s
	WORD $0x3DC012BA // ldr q26, [x21, #64]
	WORD $0x3DC032BB // ldr q27, [x21, #192]
	WORD $0x4E21DB18 // scvtf v24.4s, v24.4s
	WORD $0x6E38DF58 // fmul v24.4s, v26.4s, v24.4s
	WORD $0x4F9D5378 // fmls v24.4s, v27.4s, v29.s[0]
	WORD $0x4F9C130C // fmla v12.4s, v24.4s, v28.s[0]
	WORD $0x3DC016BA // ldr q26, [x21, #80]
	WORD $0x3DC036BB // ldr q27, [x21, #208]
	WORD $0x4E21DB39 // scvtf v25.4s, v25.4s
	WORD $0x6E39DF59 // fmul v25.4s, v26.4s, v25.4s
	WORD $0x4FBD5379 // fmls v25.4s, v27.4s, v29.s[1]
	WORD $0x4FBC132C // fmla v12.4s, v25.4s, v28.s[1]
	// groups 6 (low nibbles) and 7 (high nibbles)
	WORD $0xACC10440 // ldp q0, q1, [x2], #32
	WORD $0xACC10C42 // ldp q2, q3, [x2], #32
	WORD $0xACC11404 // ldp q4, q5, [x0], #32
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x6F00E410 // movi v16.2d, #0
	WORD $0x6F00E414 // movi v20.2d, #0
	WORD $0x4E8094D0 // sdot v16.4s, v6.16b, v0.16b
	WORD $0x4E8194F0 // sdot v16.4s, v7.16b, v1.16b
	WORD $0x4E829494 // sdot v20.4s, v4.16b, v2.16b
	WORD $0x4E8394B4 // sdot v20.4s, v5.16b, v3.16b
	WORD $0xACC115A4 // ldp q4, q5, [x13], #32
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x6F00E411 // movi v17.2d, #0
	WORD $0x6F00E415 // movi v21.2d, #0
	WORD $0x4E8094D1 // sdot v17.4s, v6.16b, v0.16b
	WORD $0x4E8194F1 // sdot v17.4s, v7.16b, v1.16b
	WORD $0x4E829495 // sdot v21.4s, v4.16b, v2.16b
	WORD $0x4E8394B5 // sdot v21.4s, v5.16b, v3.16b
	WORD $0xACC115C4 // ldp q4, q5, [x14], #32
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x6F00E412 // movi v18.2d, #0
	WORD $0x6F00E416 // movi v22.2d, #0
	WORD $0x4E8094D2 // sdot v18.4s, v6.16b, v0.16b
	WORD $0x4E8194F2 // sdot v18.4s, v7.16b, v1.16b
	WORD $0x4E829496 // sdot v22.4s, v4.16b, v2.16b
	WORD $0x4E8394B6 // sdot v22.4s, v5.16b, v3.16b
	WORD $0xACC115E4 // ldp q4, q5, [x15], #32
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x6F00E413 // movi v19.2d, #0
	WORD $0x6F00E417 // movi v23.2d, #0
	WORD $0x4E8094D3 // sdot v19.4s, v6.16b, v0.16b
	WORD $0x4E8194F3 // sdot v19.4s, v7.16b, v1.16b
	WORD $0x4E829497 // sdot v23.4s, v4.16b, v2.16b
	WORD $0x4E8394B7 // sdot v23.4s, v5.16b, v3.16b
	WORD $0x4EB1BE1A // addp v26.4s, v16.4s, v17.4s
	WORD $0x4EB3BE5B // addp v27.4s, v18.4s, v19.4s
	WORD $0x4EBBBF58 // addp v24.4s, v26.4s, v27.4s
	WORD $0x4EB5BE9A // addp v26.4s, v20.4s, v21.4s
	WORD $0x4EB7BEDB // addp v27.4s, v22.4s, v23.4s
	WORD $0x4EBBBF59 // addp v25.4s, v26.4s, v27.4s
	WORD $0x3DC01ABA // ldr q26, [x21, #96]
	WORD $0x3DC03ABB // ldr q27, [x21, #224]
	WORD $0x4E21DB18 // scvtf v24.4s, v24.4s
	WORD $0x6E38DF58 // fmul v24.4s, v26.4s, v24.4s
	WORD $0x4F9D5B78 // fmls v24.4s, v27.4s, v29.s[2]
	WORD $0x4F9C1B0C // fmla v12.4s, v24.4s, v28.s[2]
	WORD $0x3DC01EBA // ldr q26, [x21, #112]
	WORD $0x3DC03EBB // ldr q27, [x21, #240]
	WORD $0x4E21DB39 // scvtf v25.4s, v25.4s
	WORD $0x6E39DF59 // fmul v25.4s, v26.4s, v25.4s
	WORD $0x4FBD5B79 // fmls v25.4s, v27.4s, v29.s[3]
	WORD $0x4FBC1B2C // fmla v12.4s, v25.4s, v28.s[3]
	SUBS $1, R8, R8
	BNE  d4Loop

d4Done:
	MOVD out+40(FP), R1
	WORD $0x3D80002C // str q12, [x1]
	RET
