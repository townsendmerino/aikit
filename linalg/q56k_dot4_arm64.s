//go:build arm64

#include "textflag.h"

// 4x4 byte transpose indices: [0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15]
DATA q56kTbl4x4<>+0(SB)/8, $0x0d0905010c080400
DATA q56kTbl4x4<>+8(SB)/8, $0x0f0b07030e0a0602
GLOBL q56kTbl4x4<>(SB), RODATA|NOPTR, $16

// func q5kDot4RowsSDOT(w *byte, rowBytes int, aq *int8, aS *float32, sums *int32, out *float32, nSB int)
//
// Zero-stack NEON 4-row Q5_K SDOT kernel: unpacks the 4 rows' 16-byte headers and 64 6-bit scales/mins in NEON,
// combines qs nibbles with qh high bits via BIT, and accumulates in dotQ5KGo's exact float32 rounding order.
TEXT ·q5kDot4RowsSDOT(SB), NOSPLIT, $0-56
	MOVD w+0(FP), R0
	MOVD rowBytes+8(FP), R9
	MOVD aq+16(FP), R2
	MOVD aS+24(FP), R3
	MOVD sums+32(FP), R4
	MOVD nSB+48(FP), R8
	ADD  R9, R0, R13
	ADD  R9, R13, R14
	ADD  R9, R14, R15
	WORD $0x4F00E5ED // movi v13.16b, #15
	WORD $0x6F00E40C // movi v12.2d, #0
	MOVD $q56kTbl4x4<>(SB), R10
	VLD1 (R10), [V31.B16]
	CBZ  R8, q5d4Done

q5d4Loop:
	// Load all 4 rows' 16-byte headers: [d,dmin | w0 | w1 | w2]
	WORD $0x4F01E7FE // movi v30.16b, #63
	WORD $0x3DC00000 // ldr q0, [x0]
	WORD $0x3DC001A1 // ldr q1, [x13]
	WORD $0x3DC001C2 // ldr q2, [x14]
	WORD $0x3DC001E3 // ldr q3, [x15]
	// 4x4 32-bit transpose
	WORD $0x4E812804 // trn1 v4.4s, v0.4s, v1.4s
	WORD $0x4E816805 // trn2 v5.4s, v0.4s, v1.4s
	WORD $0x4E832846 // trn1 v6.4s, v2.4s, v3.4s
	WORD $0x4E836847 // trn2 v7.4s, v2.4s, v3.4s
	WORD $0x4EC62880 // trn1 v0.2d, v4.2d, v6.2d
	WORD $0x4EC728A1 // trn1 v1.2d, v5.2d, v7.2d
	WORD $0x4EC66882 // trn2 v2.2d, v4.2d, v6.2d
	WORD $0x4EC768A3 // trn2 v3.2d, v5.2d, v7.2d
	// Extract d[0..3] into v8 and dmin[0..3] into v9
	WORD $0x4E401804 // uzp1 v4.8h, v0.8h, v0.8h
	WORD $0x4E405805 // uzp2 v5.8h, v0.8h, v0.8h
	WORD $0x0E217888 // fcvtl v8.4s, v4.4h
	WORD $0x0E2178A9 // fcvtl v9.4s, v5.4h
	// Unpack all 64 6-bit scales/mins in NEON
	WORD $0x4E3E1C2A // and v10.16b, v1.16b, v30.16b
	WORD $0x4E3E1C4E // and v14.16b, v2.16b, v30.16b
	WORD $0x4E2D1C6B // and v11.16b, v3.16b, v13.16b
	WORD $0x6F0A0424 // ushr v4.16b, v1.16b, #6
	WORD $0x6F0C548B // sli v11.16b, v4.16b, #4
	WORD $0x6F0C046F // ushr v15.16b, v3.16b, #4
	WORD $0x6F0A0445 // ushr v5.16b, v2.16b, #6
	WORD $0x6F0C54AF // sli v15.16b, v5.16b, #4
	// Transpose 4x4 bytes via tbl
	WORD $0x4E1F014A // tbl v10.16b, {v10.16b}, v31.16b
	WORD $0x4E1F016B // tbl v11.16b, {v11.16b}, v31.16b
	WORD $0x4E1F01CE // tbl v14.16b, {v14.16b}, v31.16b
	WORD $0x4E1F01EF // tbl v15.16b, {v15.16b}, v31.16b
	WORD $0x4F00E61E // movi v30.16b, #16
	// qh pointers (+16) in x5, x6, x7, x11; advance qs pointers to +48
	WORD $0x91004005 // add x5, x0, #16
	WORD $0x910041A6 // add x6, x13, #16
	WORD $0x910041C7 // add x7, x14, #16
	WORD $0x910041EB // add x11, x15, #16
	WORD $0x9100C000 // add x0, x0, #48
	WORD $0x9100C1AD // add x13, x13, #48
	WORD $0x9100C1CE // add x14, x14, #48
	WORD $0x9100C1EF // add x15, x15, #48
	// ---- groups 0 and 1 ----
	WORD $0xACC10440 // ldp q0, q1, [x2], #32
	WORD $0xACC10C42 // ldp q2, q3, [x2], #32
	WORD $0xACC11404 // ldp q4, q5, [x0], #32
	WORD $0xAD4064B8 // ldp q24, q25, [x5]
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x4F0C571A // shl v26.16b, v24.16b, #4
	WORD $0x4F0C573B // shl v27.16b, v25.16b, #4
	WORD $0x6EBE1F46 // bit v6.16b, v26.16b, v30.16b
	WORD $0x6EBE1F67 // bit v7.16b, v27.16b, v30.16b
	WORD $0x4F0B571A // shl v26.16b, v24.16b, #3
	WORD $0x4F0B573B // shl v27.16b, v25.16b, #3
	WORD $0x6EBE1F44 // bit v4.16b, v26.16b, v30.16b
	WORD $0x6EBE1F65 // bit v5.16b, v27.16b, v30.16b
	WORD $0x6F00E410 // movi v16.2d, #0
	WORD $0x6F00E414 // movi v20.2d, #0
	WORD $0x4E8094D0 // sdot v16.4s, v6.16b, v0.16b
	WORD $0x4E8194F0 // sdot v16.4s, v7.16b, v1.16b
	WORD $0x4E829494 // sdot v20.4s, v4.16b, v2.16b
	WORD $0x4E8394B4 // sdot v20.4s, v5.16b, v3.16b
	WORD $0xACC115A4 // ldp q4, q5, [x13], #32
	WORD $0xAD4064D8 // ldp q24, q25, [x6]
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x4F0C571A // shl v26.16b, v24.16b, #4
	WORD $0x4F0C573B // shl v27.16b, v25.16b, #4
	WORD $0x6EBE1F46 // bit v6.16b, v26.16b, v30.16b
	WORD $0x6EBE1F67 // bit v7.16b, v27.16b, v30.16b
	WORD $0x4F0B571A // shl v26.16b, v24.16b, #3
	WORD $0x4F0B573B // shl v27.16b, v25.16b, #3
	WORD $0x6EBE1F44 // bit v4.16b, v26.16b, v30.16b
	WORD $0x6EBE1F65 // bit v5.16b, v27.16b, v30.16b
	WORD $0x6F00E411 // movi v17.2d, #0
	WORD $0x6F00E415 // movi v21.2d, #0
	WORD $0x4E8094D1 // sdot v17.4s, v6.16b, v0.16b
	WORD $0x4E8194F1 // sdot v17.4s, v7.16b, v1.16b
	WORD $0x4E829495 // sdot v21.4s, v4.16b, v2.16b
	WORD $0x4E8394B5 // sdot v21.4s, v5.16b, v3.16b
	WORD $0xACC115C4 // ldp q4, q5, [x14], #32
	WORD $0xAD4064F8 // ldp q24, q25, [x7]
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x4F0C571A // shl v26.16b, v24.16b, #4
	WORD $0x4F0C573B // shl v27.16b, v25.16b, #4
	WORD $0x6EBE1F46 // bit v6.16b, v26.16b, v30.16b
	WORD $0x6EBE1F67 // bit v7.16b, v27.16b, v30.16b
	WORD $0x4F0B571A // shl v26.16b, v24.16b, #3
	WORD $0x4F0B573B // shl v27.16b, v25.16b, #3
	WORD $0x6EBE1F44 // bit v4.16b, v26.16b, v30.16b
	WORD $0x6EBE1F65 // bit v5.16b, v27.16b, v30.16b
	WORD $0x6F00E412 // movi v18.2d, #0
	WORD $0x6F00E416 // movi v22.2d, #0
	WORD $0x4E8094D2 // sdot v18.4s, v6.16b, v0.16b
	WORD $0x4E8194F2 // sdot v18.4s, v7.16b, v1.16b
	WORD $0x4E829496 // sdot v22.4s, v4.16b, v2.16b
	WORD $0x4E8394B6 // sdot v22.4s, v5.16b, v3.16b
	WORD $0xACC115E4 // ldp q4, q5, [x15], #32
	WORD $0xAD406578 // ldp q24, q25, [x11]
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x4F0C571A // shl v26.16b, v24.16b, #4
	WORD $0x4F0C573B // shl v27.16b, v25.16b, #4
	WORD $0x6EBE1F46 // bit v6.16b, v26.16b, v30.16b
	WORD $0x6EBE1F67 // bit v7.16b, v27.16b, v30.16b
	WORD $0x4F0B571A // shl v26.16b, v24.16b, #3
	WORD $0x4F0B573B // shl v27.16b, v25.16b, #3
	WORD $0x6EBE1F44 // bit v4.16b, v26.16b, v30.16b
	WORD $0x6EBE1F65 // bit v5.16b, v27.16b, v30.16b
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
	WORD $0x2F08A550 // ushll v16.8h, v10.8b, #0
	WORD $0x2F10A61A // ushll v26.4s, v16.4h, #0
	WORD $0x6F10A611 // ushll2 v17.4s, v16.8h, #0
	WORD $0x6E21DB5A // ucvtf v26.4s, v26.4s
	WORD $0x6E21DA31 // ucvtf v17.4s, v17.4s
	WORD $0x6E28DF5A // fmul v26.4s, v26.4s, v8.4s
	WORD $0x6E28DE31 // fmul v17.4s, v17.4s, v8.4s
	WORD $0x2F08A5D2 // ushll v18.8h, v14.8b, #0
	WORD $0x2F10A65B // ushll v27.4s, v18.4h, #0
	WORD $0x6F10A653 // ushll2 v19.4s, v18.8h, #0
	WORD $0x6E21DB7B // ucvtf v27.4s, v27.4s
	WORD $0x6E21DA73 // ucvtf v19.4s, v19.4s
	WORD $0x6E29DF7B // fmul v27.4s, v27.4s, v9.4s
	WORD $0x6E29DE73 // fmul v19.4s, v19.4s, v9.4s
	WORD $0x4E21DB18 // scvtf v24.4s, v24.4s
	WORD $0x6E38DF58 // fmul v24.4s, v26.4s, v24.4s
	WORD $0x4F9D5378 // fmls v24.4s, v27.4s, v29.s[0]
	WORD $0x4F9C130C // fmla v12.4s, v24.4s, v28.s[0]
	WORD $0x4E21DB39 // scvtf v25.4s, v25.4s
	WORD $0x6E39DE39 // fmul v25.4s, v17.4s, v25.4s
	WORD $0x4FBD5279 // fmls v25.4s, v19.4s, v29.s[1]
	WORD $0x4FBC132C // fmla v12.4s, v25.4s, v28.s[1]
	// ---- groups 2 and 3 ----
	WORD $0xACC10440 // ldp q0, q1, [x2], #32
	WORD $0xACC10C42 // ldp q2, q3, [x2], #32
	WORD $0xACC11404 // ldp q4, q5, [x0], #32
	WORD $0xAD4064B8 // ldp q24, q25, [x5]
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x4F0A571A // shl v26.16b, v24.16b, #2
	WORD $0x4F0A573B // shl v27.16b, v25.16b, #2
	WORD $0x6EBE1F46 // bit v6.16b, v26.16b, v30.16b
	WORD $0x6EBE1F67 // bit v7.16b, v27.16b, v30.16b
	WORD $0x4F09571A // shl v26.16b, v24.16b, #1
	WORD $0x4F09573B // shl v27.16b, v25.16b, #1
	WORD $0x6EBE1F44 // bit v4.16b, v26.16b, v30.16b
	WORD $0x6EBE1F65 // bit v5.16b, v27.16b, v30.16b
	WORD $0x6F00E410 // movi v16.2d, #0
	WORD $0x6F00E414 // movi v20.2d, #0
	WORD $0x4E8094D0 // sdot v16.4s, v6.16b, v0.16b
	WORD $0x4E8194F0 // sdot v16.4s, v7.16b, v1.16b
	WORD $0x4E829494 // sdot v20.4s, v4.16b, v2.16b
	WORD $0x4E8394B4 // sdot v20.4s, v5.16b, v3.16b
	WORD $0xACC115A4 // ldp q4, q5, [x13], #32
	WORD $0xAD4064D8 // ldp q24, q25, [x6]
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x4F0A571A // shl v26.16b, v24.16b, #2
	WORD $0x4F0A573B // shl v27.16b, v25.16b, #2
	WORD $0x6EBE1F46 // bit v6.16b, v26.16b, v30.16b
	WORD $0x6EBE1F67 // bit v7.16b, v27.16b, v30.16b
	WORD $0x4F09571A // shl v26.16b, v24.16b, #1
	WORD $0x4F09573B // shl v27.16b, v25.16b, #1
	WORD $0x6EBE1F44 // bit v4.16b, v26.16b, v30.16b
	WORD $0x6EBE1F65 // bit v5.16b, v27.16b, v30.16b
	WORD $0x6F00E411 // movi v17.2d, #0
	WORD $0x6F00E415 // movi v21.2d, #0
	WORD $0x4E8094D1 // sdot v17.4s, v6.16b, v0.16b
	WORD $0x4E8194F1 // sdot v17.4s, v7.16b, v1.16b
	WORD $0x4E829495 // sdot v21.4s, v4.16b, v2.16b
	WORD $0x4E8394B5 // sdot v21.4s, v5.16b, v3.16b
	WORD $0xACC115C4 // ldp q4, q5, [x14], #32
	WORD $0xAD4064F8 // ldp q24, q25, [x7]
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x4F0A571A // shl v26.16b, v24.16b, #2
	WORD $0x4F0A573B // shl v27.16b, v25.16b, #2
	WORD $0x6EBE1F46 // bit v6.16b, v26.16b, v30.16b
	WORD $0x6EBE1F67 // bit v7.16b, v27.16b, v30.16b
	WORD $0x4F09571A // shl v26.16b, v24.16b, #1
	WORD $0x4F09573B // shl v27.16b, v25.16b, #1
	WORD $0x6EBE1F44 // bit v4.16b, v26.16b, v30.16b
	WORD $0x6EBE1F65 // bit v5.16b, v27.16b, v30.16b
	WORD $0x6F00E412 // movi v18.2d, #0
	WORD $0x6F00E416 // movi v22.2d, #0
	WORD $0x4E8094D2 // sdot v18.4s, v6.16b, v0.16b
	WORD $0x4E8194F2 // sdot v18.4s, v7.16b, v1.16b
	WORD $0x4E829496 // sdot v22.4s, v4.16b, v2.16b
	WORD $0x4E8394B6 // sdot v22.4s, v5.16b, v3.16b
	WORD $0xACC115E4 // ldp q4, q5, [x15], #32
	WORD $0xAD406578 // ldp q24, q25, [x11]
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x4F0A571A // shl v26.16b, v24.16b, #2
	WORD $0x4F0A573B // shl v27.16b, v25.16b, #2
	WORD $0x6EBE1F46 // bit v6.16b, v26.16b, v30.16b
	WORD $0x6EBE1F67 // bit v7.16b, v27.16b, v30.16b
	WORD $0x4F09571A // shl v26.16b, v24.16b, #1
	WORD $0x4F09573B // shl v27.16b, v25.16b, #1
	WORD $0x6EBE1F44 // bit v4.16b, v26.16b, v30.16b
	WORD $0x6EBE1F65 // bit v5.16b, v27.16b, v30.16b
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
	WORD $0x6F08A550 // ushll2 v16.8h, v10.16b, #0
	WORD $0x2F10A61A // ushll v26.4s, v16.4h, #0
	WORD $0x6F10A611 // ushll2 v17.4s, v16.8h, #0
	WORD $0x6E21DB5A // ucvtf v26.4s, v26.4s
	WORD $0x6E21DA31 // ucvtf v17.4s, v17.4s
	WORD $0x6E28DF5A // fmul v26.4s, v26.4s, v8.4s
	WORD $0x6E28DE31 // fmul v17.4s, v17.4s, v8.4s
	WORD $0x6F08A5D2 // ushll2 v18.8h, v14.16b, #0
	WORD $0x2F10A65B // ushll v27.4s, v18.4h, #0
	WORD $0x6F10A653 // ushll2 v19.4s, v18.8h, #0
	WORD $0x6E21DB7B // ucvtf v27.4s, v27.4s
	WORD $0x6E21DA73 // ucvtf v19.4s, v19.4s
	WORD $0x6E29DF7B // fmul v27.4s, v27.4s, v9.4s
	WORD $0x6E29DE73 // fmul v19.4s, v19.4s, v9.4s
	WORD $0x4E21DB18 // scvtf v24.4s, v24.4s
	WORD $0x6E38DF58 // fmul v24.4s, v26.4s, v24.4s
	WORD $0x4F9D5B78 // fmls v24.4s, v27.4s, v29.s[2]
	WORD $0x4F9C1B0C // fmla v12.4s, v24.4s, v28.s[2]
	WORD $0x4E21DB39 // scvtf v25.4s, v25.4s
	WORD $0x6E39DE39 // fmul v25.4s, v17.4s, v25.4s
	WORD $0x4FBD5A79 // fmls v25.4s, v19.4s, v29.s[3]
	WORD $0x4FBC1B2C // fmla v12.4s, v25.4s, v28.s[3]
	// ---- groups 4 and 5 ----
	WORD $0xACC10440 // ldp q0, q1, [x2], #32
	WORD $0xACC10C42 // ldp q2, q3, [x2], #32
	WORD $0xACC11404 // ldp q4, q5, [x0], #32
	WORD $0xAD4064B8 // ldp q24, q25, [x5]
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x6EBE1F06 // bit v6.16b, v24.16b, v30.16b
	WORD $0x6EBE1F27 // bit v7.16b, v25.16b, v30.16b
	WORD $0x6F0F071A // ushr v26.16b, v24.16b, #1
	WORD $0x6F0F073B // ushr v27.16b, v25.16b, #1
	WORD $0x6EBE1F44 // bit v4.16b, v26.16b, v30.16b
	WORD $0x6EBE1F65 // bit v5.16b, v27.16b, v30.16b
	WORD $0x6F00E410 // movi v16.2d, #0
	WORD $0x6F00E414 // movi v20.2d, #0
	WORD $0x4E8094D0 // sdot v16.4s, v6.16b, v0.16b
	WORD $0x4E8194F0 // sdot v16.4s, v7.16b, v1.16b
	WORD $0x4E829494 // sdot v20.4s, v4.16b, v2.16b
	WORD $0x4E8394B4 // sdot v20.4s, v5.16b, v3.16b
	WORD $0xACC115A4 // ldp q4, q5, [x13], #32
	WORD $0xAD4064D8 // ldp q24, q25, [x6]
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x6EBE1F06 // bit v6.16b, v24.16b, v30.16b
	WORD $0x6EBE1F27 // bit v7.16b, v25.16b, v30.16b
	WORD $0x6F0F071A // ushr v26.16b, v24.16b, #1
	WORD $0x6F0F073B // ushr v27.16b, v25.16b, #1
	WORD $0x6EBE1F44 // bit v4.16b, v26.16b, v30.16b
	WORD $0x6EBE1F65 // bit v5.16b, v27.16b, v30.16b
	WORD $0x6F00E411 // movi v17.2d, #0
	WORD $0x6F00E415 // movi v21.2d, #0
	WORD $0x4E8094D1 // sdot v17.4s, v6.16b, v0.16b
	WORD $0x4E8194F1 // sdot v17.4s, v7.16b, v1.16b
	WORD $0x4E829495 // sdot v21.4s, v4.16b, v2.16b
	WORD $0x4E8394B5 // sdot v21.4s, v5.16b, v3.16b
	WORD $0xACC115C4 // ldp q4, q5, [x14], #32
	WORD $0xAD4064F8 // ldp q24, q25, [x7]
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x6EBE1F06 // bit v6.16b, v24.16b, v30.16b
	WORD $0x6EBE1F27 // bit v7.16b, v25.16b, v30.16b
	WORD $0x6F0F071A // ushr v26.16b, v24.16b, #1
	WORD $0x6F0F073B // ushr v27.16b, v25.16b, #1
	WORD $0x6EBE1F44 // bit v4.16b, v26.16b, v30.16b
	WORD $0x6EBE1F65 // bit v5.16b, v27.16b, v30.16b
	WORD $0x6F00E412 // movi v18.2d, #0
	WORD $0x6F00E416 // movi v22.2d, #0
	WORD $0x4E8094D2 // sdot v18.4s, v6.16b, v0.16b
	WORD $0x4E8194F2 // sdot v18.4s, v7.16b, v1.16b
	WORD $0x4E829496 // sdot v22.4s, v4.16b, v2.16b
	WORD $0x4E8394B6 // sdot v22.4s, v5.16b, v3.16b
	WORD $0xACC115E4 // ldp q4, q5, [x15], #32
	WORD $0xAD406578 // ldp q24, q25, [x11]
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x6EBE1F06 // bit v6.16b, v24.16b, v30.16b
	WORD $0x6EBE1F27 // bit v7.16b, v25.16b, v30.16b
	WORD $0x6F0F071A // ushr v26.16b, v24.16b, #1
	WORD $0x6F0F073B // ushr v27.16b, v25.16b, #1
	WORD $0x6EBE1F44 // bit v4.16b, v26.16b, v30.16b
	WORD $0x6EBE1F65 // bit v5.16b, v27.16b, v30.16b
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
	WORD $0x2F08A570 // ushll v16.8h, v11.8b, #0
	WORD $0x2F10A61A // ushll v26.4s, v16.4h, #0
	WORD $0x6F10A611 // ushll2 v17.4s, v16.8h, #0
	WORD $0x6E21DB5A // ucvtf v26.4s, v26.4s
	WORD $0x6E21DA31 // ucvtf v17.4s, v17.4s
	WORD $0x6E28DF5A // fmul v26.4s, v26.4s, v8.4s
	WORD $0x6E28DE31 // fmul v17.4s, v17.4s, v8.4s
	WORD $0x2F08A5F2 // ushll v18.8h, v15.8b, #0
	WORD $0x2F10A65B // ushll v27.4s, v18.4h, #0
	WORD $0x6F10A653 // ushll2 v19.4s, v18.8h, #0
	WORD $0x6E21DB7B // ucvtf v27.4s, v27.4s
	WORD $0x6E21DA73 // ucvtf v19.4s, v19.4s
	WORD $0x6E29DF7B // fmul v27.4s, v27.4s, v9.4s
	WORD $0x6E29DE73 // fmul v19.4s, v19.4s, v9.4s
	WORD $0x4E21DB18 // scvtf v24.4s, v24.4s
	WORD $0x6E38DF58 // fmul v24.4s, v26.4s, v24.4s
	WORD $0x4F9D5378 // fmls v24.4s, v27.4s, v29.s[0]
	WORD $0x4F9C130C // fmla v12.4s, v24.4s, v28.s[0]
	WORD $0x4E21DB39 // scvtf v25.4s, v25.4s
	WORD $0x6E39DE39 // fmul v25.4s, v17.4s, v25.4s
	WORD $0x4FBD5279 // fmls v25.4s, v19.4s, v29.s[1]
	WORD $0x4FBC132C // fmla v12.4s, v25.4s, v28.s[1]
	// ---- groups 6 and 7 ----
	WORD $0xACC10440 // ldp q0, q1, [x2], #32
	WORD $0xACC10C42 // ldp q2, q3, [x2], #32
	WORD $0xACC11404 // ldp q4, q5, [x0], #32
	WORD $0xAD4064B8 // ldp q24, q25, [x5]
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x6F0E071A // ushr v26.16b, v24.16b, #2
	WORD $0x6F0E073B // ushr v27.16b, v25.16b, #2
	WORD $0x6EBE1F46 // bit v6.16b, v26.16b, v30.16b
	WORD $0x6EBE1F67 // bit v7.16b, v27.16b, v30.16b
	WORD $0x6F0D071A // ushr v26.16b, v24.16b, #3
	WORD $0x6F0D073B // ushr v27.16b, v25.16b, #3
	WORD $0x6EBE1F44 // bit v4.16b, v26.16b, v30.16b
	WORD $0x6EBE1F65 // bit v5.16b, v27.16b, v30.16b
	WORD $0x6F00E410 // movi v16.2d, #0
	WORD $0x6F00E414 // movi v20.2d, #0
	WORD $0x4E8094D0 // sdot v16.4s, v6.16b, v0.16b
	WORD $0x4E8194F0 // sdot v16.4s, v7.16b, v1.16b
	WORD $0x4E829494 // sdot v20.4s, v4.16b, v2.16b
	WORD $0x4E8394B4 // sdot v20.4s, v5.16b, v3.16b
	WORD $0xACC115A4 // ldp q4, q5, [x13], #32
	WORD $0xAD4064D8 // ldp q24, q25, [x6]
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x6F0E071A // ushr v26.16b, v24.16b, #2
	WORD $0x6F0E073B // ushr v27.16b, v25.16b, #2
	WORD $0x6EBE1F46 // bit v6.16b, v26.16b, v30.16b
	WORD $0x6EBE1F67 // bit v7.16b, v27.16b, v30.16b
	WORD $0x6F0D071A // ushr v26.16b, v24.16b, #3
	WORD $0x6F0D073B // ushr v27.16b, v25.16b, #3
	WORD $0x6EBE1F44 // bit v4.16b, v26.16b, v30.16b
	WORD $0x6EBE1F65 // bit v5.16b, v27.16b, v30.16b
	WORD $0x6F00E411 // movi v17.2d, #0
	WORD $0x6F00E415 // movi v21.2d, #0
	WORD $0x4E8094D1 // sdot v17.4s, v6.16b, v0.16b
	WORD $0x4E8194F1 // sdot v17.4s, v7.16b, v1.16b
	WORD $0x4E829495 // sdot v21.4s, v4.16b, v2.16b
	WORD $0x4E8394B5 // sdot v21.4s, v5.16b, v3.16b
	WORD $0xACC115C4 // ldp q4, q5, [x14], #32
	WORD $0xAD4064F8 // ldp q24, q25, [x7]
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x6F0E071A // ushr v26.16b, v24.16b, #2
	WORD $0x6F0E073B // ushr v27.16b, v25.16b, #2
	WORD $0x6EBE1F46 // bit v6.16b, v26.16b, v30.16b
	WORD $0x6EBE1F67 // bit v7.16b, v27.16b, v30.16b
	WORD $0x6F0D071A // ushr v26.16b, v24.16b, #3
	WORD $0x6F0D073B // ushr v27.16b, v25.16b, #3
	WORD $0x6EBE1F44 // bit v4.16b, v26.16b, v30.16b
	WORD $0x6EBE1F65 // bit v5.16b, v27.16b, v30.16b
	WORD $0x6F00E412 // movi v18.2d, #0
	WORD $0x6F00E416 // movi v22.2d, #0
	WORD $0x4E8094D2 // sdot v18.4s, v6.16b, v0.16b
	WORD $0x4E8194F2 // sdot v18.4s, v7.16b, v1.16b
	WORD $0x4E829496 // sdot v22.4s, v4.16b, v2.16b
	WORD $0x4E8394B6 // sdot v22.4s, v5.16b, v3.16b
	WORD $0xACC115E4 // ldp q4, q5, [x15], #32
	WORD $0xAD406578 // ldp q24, q25, [x11]
	WORD $0x4E2D1C86 // and v6.16b, v4.16b, v13.16b
	WORD $0x4E2D1CA7 // and v7.16b, v5.16b, v13.16b
	WORD $0x6F0C0484 // ushr v4.16b, v4.16b, #4
	WORD $0x6F0C04A5 // ushr v5.16b, v5.16b, #4
	WORD $0x6F0E071A // ushr v26.16b, v24.16b, #2
	WORD $0x6F0E073B // ushr v27.16b, v25.16b, #2
	WORD $0x6EBE1F46 // bit v6.16b, v26.16b, v30.16b
	WORD $0x6EBE1F67 // bit v7.16b, v27.16b, v30.16b
	WORD $0x6F0D071A // ushr v26.16b, v24.16b, #3
	WORD $0x6F0D073B // ushr v27.16b, v25.16b, #3
	WORD $0x6EBE1F44 // bit v4.16b, v26.16b, v30.16b
	WORD $0x6EBE1F65 // bit v5.16b, v27.16b, v30.16b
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
	WORD $0x6F08A570 // ushll2 v16.8h, v11.16b, #0
	WORD $0x2F10A61A // ushll v26.4s, v16.4h, #0
	WORD $0x6F10A611 // ushll2 v17.4s, v16.8h, #0
	WORD $0x6E21DB5A // ucvtf v26.4s, v26.4s
	WORD $0x6E21DA31 // ucvtf v17.4s, v17.4s
	WORD $0x6E28DF5A // fmul v26.4s, v26.4s, v8.4s
	WORD $0x6E28DE31 // fmul v17.4s, v17.4s, v8.4s
	WORD $0x6F08A5F2 // ushll2 v18.8h, v15.16b, #0
	WORD $0x2F10A65B // ushll v27.4s, v18.4h, #0
	WORD $0x6F10A653 // ushll2 v19.4s, v18.8h, #0
	WORD $0x6E21DB7B // ucvtf v27.4s, v27.4s
	WORD $0x6E21DA73 // ucvtf v19.4s, v19.4s
	WORD $0x6E29DF7B // fmul v27.4s, v27.4s, v9.4s
	WORD $0x6E29DE73 // fmul v19.4s, v19.4s, v9.4s
	WORD $0x4E21DB18 // scvtf v24.4s, v24.4s
	WORD $0x6E38DF58 // fmul v24.4s, v26.4s, v24.4s
	WORD $0x4F9D5B78 // fmls v24.4s, v27.4s, v29.s[2]
	WORD $0x4F9C1B0C // fmla v12.4s, v24.4s, v28.s[2]
	WORD $0x4E21DB39 // scvtf v25.4s, v25.4s
	WORD $0x6E39DE39 // fmul v25.4s, v17.4s, v25.4s
	WORD $0x4FBD5A79 // fmls v25.4s, v19.4s, v29.s[3]
	WORD $0x4FBC1B2C // fmla v12.4s, v25.4s, v28.s[3]
	SUBS $1, R8, R8
	BNE  q5d4Loop

q5d4Done:
	MOVD out+40(FP), R7
	WORD $0x3D8000EC // str q12, [x7]
	RET

// func q6kDot4RowsSDOT(w *byte, rowBytes int, aq *int8, aS *float32, out *float32, nSB int)
//
// Zero-stack NEON 4-row Q6_K SDOT kernel: transposes the 4 rows' 16 signed int8 scales per super-block,
// unpacks 6-bit recentered codes (q - 32) via BIT + SUB, combines 16-weight sub-group dots in int32,
// and accumulates in dotQ6KGo's exact float32 rounding order.
TEXT ·q6kDot4RowsSDOT(SB), NOSPLIT, $0-48
	MOVD w+0(FP), R0
	MOVD rowBytes+8(FP), R9
	MOVD aq+16(FP), R2
	MOVD aS+24(FP), R3
	MOVD nSB+40(FP), R8
	ADD  R9, R0, R13
	ADD  R9, R13, R14
	ADD  R9, R14, R15
	WORD $0x6F00E40C // movi v12.2d, #0
	WORD $0x4F00E5ED // movi v13.16b, #15
	WORD $0x4F01E61E // movi v30.16b, #48
	WORD $0x4F01E41F // movi v31.16b, #32
	CBZ  R8, q6d4Done

q6d4Loop:
	// Load 2-byte f16 d (+208..+210) for rows 0..3 without reading past +210
	WORD $0x7941A004 // ldrh w4, [x0, #208]
	WORD $0x7941A1A5 // ldrh w5, [x13, #208]
	WORD $0x7941A1C6 // ldrh w6, [x14, #208]
	WORD $0x7941A1EA // ldrh w10, [x15, #208]
	WORD $0xAA054084 // orr x4, x4, x5, lsl #16
	WORD $0xAA068084 // orr x4, x4, x6, lsl #32
	WORD $0xAA0AC084 // orr x4, x4, x10, lsl #48
	WORD $0x9E670088 // fmov d8, x4
	WORD $0x0E217908 // fcvtl v8.4s, v8.4h
	// Load and 4x4-byte-transpose 16 int8 scales (+192..+208) for rows 0..3
	WORD $0x91030004 // add x4, x0, #192
	WORD $0x910301A5 // add x5, x13, #192
	WORD $0x910301C6 // add x6, x14, #192
	WORD $0x910301EA // add x10, x15, #192
	WORD $0x3DC00080 // ldr q0, [x4]
	WORD $0x3DC000A1 // ldr q1, [x5]
	WORD $0x3DC000C2 // ldr q2, [x6]
	WORD $0x3DC00143 // ldr q3, [x10]
	WORD $0x4E013804 // zip1 v4.16b, v0.16b, v1.16b
	WORD $0x4E017805 // zip2 v5.16b, v0.16b, v1.16b
	WORD $0x4E033846 // zip1 v6.16b, v2.16b, v3.16b
	WORD $0x4E037847 // zip2 v7.16b, v2.16b, v3.16b
	WORD $0x4E46388A // zip1 v10.8h, v4.8h, v6.8h
	WORD $0x4E46788B // zip2 v11.8h, v4.8h, v6.8h
	WORD $0x4E4738AE // zip1 v14.8h, v5.8h, v7.8h
	WORD $0x4E4778AF // zip2 v15.8h, v5.8h, v7.8h
	// qh pointers (+128) in x4, x5, x6, x10
	WORD $0x91020004 // add x4, x0, #128
	WORD $0x910201A5 // add x5, x13, #128
	WORD $0x910201C6 // add x6, x14, #128
	WORD $0x910201EA // add x10, x15, #128
	MOVD $2, R11

q6d4Half:
	WORD $0x3CC1047C // ldr q28, [x3], #16
	// ---- sub-block c = 0 ----
	WORD $0xACC10440 // ldp q0, q1, [x2], #32
	WORD $0xAD400C02 // ldp q2, q3, [x0]
	WORD $0xAD401484 // ldp q4, q5, [x4]
	WORD $0x4E2D1C46 // and v6.16b, v2.16b, v13.16b
	WORD $0x4E2D1C67 // and v7.16b, v3.16b, v13.16b
	WORD $0x4F0C5484 // shl v4.16b, v4.16b, #4
	WORD $0x4F0C54A5 // shl v5.16b, v5.16b, #4
	WORD $0x6EBE1C86 // bit v6.16b, v4.16b, v30.16b
	WORD $0x6EBE1CA7 // bit v7.16b, v5.16b, v30.16b
	WORD $0x6E3F84C6 // sub v6.16b, v6.16b, v31.16b
	WORD $0x6E3F84E7 // sub v7.16b, v7.16b, v31.16b
	WORD $0x6F00E410 // movi v16.2d, #0
	WORD $0x6F00E414 // movi v20.2d, #0
	WORD $0x4E8094D0 // sdot v16.4s, v6.16b, v0.16b
	WORD $0x4E8194F4 // sdot v20.4s, v7.16b, v1.16b
	WORD $0xAD400DA2 // ldp q2, q3, [x13]
	WORD $0xAD4014A4 // ldp q4, q5, [x5]
	WORD $0x4E2D1C46 // and v6.16b, v2.16b, v13.16b
	WORD $0x4E2D1C67 // and v7.16b, v3.16b, v13.16b
	WORD $0x4F0C5484 // shl v4.16b, v4.16b, #4
	WORD $0x4F0C54A5 // shl v5.16b, v5.16b, #4
	WORD $0x6EBE1C86 // bit v6.16b, v4.16b, v30.16b
	WORD $0x6EBE1CA7 // bit v7.16b, v5.16b, v30.16b
	WORD $0x6E3F84C6 // sub v6.16b, v6.16b, v31.16b
	WORD $0x6E3F84E7 // sub v7.16b, v7.16b, v31.16b
	WORD $0x6F00E411 // movi v17.2d, #0
	WORD $0x6F00E415 // movi v21.2d, #0
	WORD $0x4E8094D1 // sdot v17.4s, v6.16b, v0.16b
	WORD $0x4E8194F5 // sdot v21.4s, v7.16b, v1.16b
	WORD $0xAD400DC2 // ldp q2, q3, [x14]
	WORD $0xAD4014C4 // ldp q4, q5, [x6]
	WORD $0x4E2D1C46 // and v6.16b, v2.16b, v13.16b
	WORD $0x4E2D1C67 // and v7.16b, v3.16b, v13.16b
	WORD $0x4F0C5484 // shl v4.16b, v4.16b, #4
	WORD $0x4F0C54A5 // shl v5.16b, v5.16b, #4
	WORD $0x6EBE1C86 // bit v6.16b, v4.16b, v30.16b
	WORD $0x6EBE1CA7 // bit v7.16b, v5.16b, v30.16b
	WORD $0x6E3F84C6 // sub v6.16b, v6.16b, v31.16b
	WORD $0x6E3F84E7 // sub v7.16b, v7.16b, v31.16b
	WORD $0x6F00E412 // movi v18.2d, #0
	WORD $0x6F00E416 // movi v22.2d, #0
	WORD $0x4E8094D2 // sdot v18.4s, v6.16b, v0.16b
	WORD $0x4E8194F6 // sdot v22.4s, v7.16b, v1.16b
	WORD $0xAD400DE2 // ldp q2, q3, [x15]
	WORD $0xAD401544 // ldp q4, q5, [x10]
	WORD $0x4E2D1C46 // and v6.16b, v2.16b, v13.16b
	WORD $0x4E2D1C67 // and v7.16b, v3.16b, v13.16b
	WORD $0x4F0C5484 // shl v4.16b, v4.16b, #4
	WORD $0x4F0C54A5 // shl v5.16b, v5.16b, #4
	WORD $0x6EBE1C86 // bit v6.16b, v4.16b, v30.16b
	WORD $0x6EBE1CA7 // bit v7.16b, v5.16b, v30.16b
	WORD $0x6E3F84C6 // sub v6.16b, v6.16b, v31.16b
	WORD $0x6E3F84E7 // sub v7.16b, v7.16b, v31.16b
	WORD $0x6F00E413 // movi v19.2d, #0
	WORD $0x6F00E417 // movi v23.2d, #0
	WORD $0x4E8094D3 // sdot v19.4s, v6.16b, v0.16b
	WORD $0x4E8194F7 // sdot v23.4s, v7.16b, v1.16b
	WORD $0x4EB1BE1A // addp v26.4s, v16.4s, v17.4s
	WORD $0x4EB3BE5B // addp v27.4s, v18.4s, v19.4s
	WORD $0x4EBBBF58 // addp v24.4s, v26.4s, v27.4s
	WORD $0x4EB5BE9A // addp v26.4s, v20.4s, v21.4s
	WORD $0x4EB7BEDB // addp v27.4s, v22.4s, v23.4s
	WORD $0x4EBBBF59 // addp v25.4s, v26.4s, v27.4s
	WORD $0x0F08A55A // sshll v26.8h, v10.8b, #0
	WORD $0x0F10A75B // sshll v27.4s, v26.4h, #0
	WORD $0x4F10A75A // sshll2 v26.4s, v26.8h, #0
	WORD $0x4EBB9F18 // mul v24.4s, v24.4s, v27.4s
	WORD $0x4EBA9738 // mla v24.4s, v25.4s, v26.4s
	WORD $0x4E21DB18 // scvtf v24.4s, v24.4s
	WORD $0x4F9C911A // fmul v26.4s, v8.4s, v28.s[0]
	WORD $0x4E38CF4C // fmla v12.4s, v26.4s, v24.4s
	// ---- sub-block c = 1 ----
	WORD $0xACC10440 // ldp q0, q1, [x2], #32
	WORD $0xAD410C02 // ldp q2, q3, [x0, #32]
	WORD $0xAD401484 // ldp q4, q5, [x4]
	WORD $0x4E2D1C46 // and v6.16b, v2.16b, v13.16b
	WORD $0x4E2D1C67 // and v7.16b, v3.16b, v13.16b
	WORD $0x4F0A5484 // shl v4.16b, v4.16b, #2
	WORD $0x4F0A54A5 // shl v5.16b, v5.16b, #2
	WORD $0x6EBE1C86 // bit v6.16b, v4.16b, v30.16b
	WORD $0x6EBE1CA7 // bit v7.16b, v5.16b, v30.16b
	WORD $0x6E3F84C6 // sub v6.16b, v6.16b, v31.16b
	WORD $0x6E3F84E7 // sub v7.16b, v7.16b, v31.16b
	WORD $0x6F00E410 // movi v16.2d, #0
	WORD $0x6F00E414 // movi v20.2d, #0
	WORD $0x4E8094D0 // sdot v16.4s, v6.16b, v0.16b
	WORD $0x4E8194F4 // sdot v20.4s, v7.16b, v1.16b
	WORD $0xAD410DA2 // ldp q2, q3, [x13, #32]
	WORD $0xAD4014A4 // ldp q4, q5, [x5]
	WORD $0x4E2D1C46 // and v6.16b, v2.16b, v13.16b
	WORD $0x4E2D1C67 // and v7.16b, v3.16b, v13.16b
	WORD $0x4F0A5484 // shl v4.16b, v4.16b, #2
	WORD $0x4F0A54A5 // shl v5.16b, v5.16b, #2
	WORD $0x6EBE1C86 // bit v6.16b, v4.16b, v30.16b
	WORD $0x6EBE1CA7 // bit v7.16b, v5.16b, v30.16b
	WORD $0x6E3F84C6 // sub v6.16b, v6.16b, v31.16b
	WORD $0x6E3F84E7 // sub v7.16b, v7.16b, v31.16b
	WORD $0x6F00E411 // movi v17.2d, #0
	WORD $0x6F00E415 // movi v21.2d, #0
	WORD $0x4E8094D1 // sdot v17.4s, v6.16b, v0.16b
	WORD $0x4E8194F5 // sdot v21.4s, v7.16b, v1.16b
	WORD $0xAD410DC2 // ldp q2, q3, [x14, #32]
	WORD $0xAD4014C4 // ldp q4, q5, [x6]
	WORD $0x4E2D1C46 // and v6.16b, v2.16b, v13.16b
	WORD $0x4E2D1C67 // and v7.16b, v3.16b, v13.16b
	WORD $0x4F0A5484 // shl v4.16b, v4.16b, #2
	WORD $0x4F0A54A5 // shl v5.16b, v5.16b, #2
	WORD $0x6EBE1C86 // bit v6.16b, v4.16b, v30.16b
	WORD $0x6EBE1CA7 // bit v7.16b, v5.16b, v30.16b
	WORD $0x6E3F84C6 // sub v6.16b, v6.16b, v31.16b
	WORD $0x6E3F84E7 // sub v7.16b, v7.16b, v31.16b
	WORD $0x6F00E412 // movi v18.2d, #0
	WORD $0x6F00E416 // movi v22.2d, #0
	WORD $0x4E8094D2 // sdot v18.4s, v6.16b, v0.16b
	WORD $0x4E8194F6 // sdot v22.4s, v7.16b, v1.16b
	WORD $0xAD410DE2 // ldp q2, q3, [x15, #32]
	WORD $0xAD401544 // ldp q4, q5, [x10]
	WORD $0x4E2D1C46 // and v6.16b, v2.16b, v13.16b
	WORD $0x4E2D1C67 // and v7.16b, v3.16b, v13.16b
	WORD $0x4F0A5484 // shl v4.16b, v4.16b, #2
	WORD $0x4F0A54A5 // shl v5.16b, v5.16b, #2
	WORD $0x6EBE1C86 // bit v6.16b, v4.16b, v30.16b
	WORD $0x6EBE1CA7 // bit v7.16b, v5.16b, v30.16b
	WORD $0x6E3F84C6 // sub v6.16b, v6.16b, v31.16b
	WORD $0x6E3F84E7 // sub v7.16b, v7.16b, v31.16b
	WORD $0x6F00E413 // movi v19.2d, #0
	WORD $0x6F00E417 // movi v23.2d, #0
	WORD $0x4E8094D3 // sdot v19.4s, v6.16b, v0.16b
	WORD $0x4E8194F7 // sdot v23.4s, v7.16b, v1.16b
	WORD $0x4EB1BE1A // addp v26.4s, v16.4s, v17.4s
	WORD $0x4EB3BE5B // addp v27.4s, v18.4s, v19.4s
	WORD $0x4EBBBF58 // addp v24.4s, v26.4s, v27.4s
	WORD $0x4EB5BE9A // addp v26.4s, v20.4s, v21.4s
	WORD $0x4EB7BEDB // addp v27.4s, v22.4s, v23.4s
	WORD $0x4EBBBF59 // addp v25.4s, v26.4s, v27.4s
	WORD $0x4F08A55A // sshll2 v26.8h, v10.16b, #0
	WORD $0x0F10A75B // sshll v27.4s, v26.4h, #0
	WORD $0x4F10A75A // sshll2 v26.4s, v26.8h, #0
	WORD $0x4EBB9F18 // mul v24.4s, v24.4s, v27.4s
	WORD $0x4EBA9738 // mla v24.4s, v25.4s, v26.4s
	WORD $0x4E21DB18 // scvtf v24.4s, v24.4s
	WORD $0x4FBC911A // fmul v26.4s, v8.4s, v28.s[1]
	WORD $0x4E38CF4C // fmla v12.4s, v26.4s, v24.4s
	// ---- sub-block c = 2 ----
	WORD $0xACC10440 // ldp q0, q1, [x2], #32
	WORD $0xAD400C02 // ldp q2, q3, [x0]
	WORD $0xAD401484 // ldp q4, q5, [x4]
	WORD $0x6F0C0446 // ushr v6.16b, v2.16b, #4
	WORD $0x6F0C0467 // ushr v7.16b, v3.16b, #4
	WORD $0x6EBE1C86 // bit v6.16b, v4.16b, v30.16b
	WORD $0x6EBE1CA7 // bit v7.16b, v5.16b, v30.16b
	WORD $0x6E3F84C6 // sub v6.16b, v6.16b, v31.16b
	WORD $0x6E3F84E7 // sub v7.16b, v7.16b, v31.16b
	WORD $0x6F00E410 // movi v16.2d, #0
	WORD $0x6F00E414 // movi v20.2d, #0
	WORD $0x4E8094D0 // sdot v16.4s, v6.16b, v0.16b
	WORD $0x4E8194F4 // sdot v20.4s, v7.16b, v1.16b
	WORD $0xAD400DA2 // ldp q2, q3, [x13]
	WORD $0xAD4014A4 // ldp q4, q5, [x5]
	WORD $0x6F0C0446 // ushr v6.16b, v2.16b, #4
	WORD $0x6F0C0467 // ushr v7.16b, v3.16b, #4
	WORD $0x6EBE1C86 // bit v6.16b, v4.16b, v30.16b
	WORD $0x6EBE1CA7 // bit v7.16b, v5.16b, v30.16b
	WORD $0x6E3F84C6 // sub v6.16b, v6.16b, v31.16b
	WORD $0x6E3F84E7 // sub v7.16b, v7.16b, v31.16b
	WORD $0x6F00E411 // movi v17.2d, #0
	WORD $0x6F00E415 // movi v21.2d, #0
	WORD $0x4E8094D1 // sdot v17.4s, v6.16b, v0.16b
	WORD $0x4E8194F5 // sdot v21.4s, v7.16b, v1.16b
	WORD $0xAD400DC2 // ldp q2, q3, [x14]
	WORD $0xAD4014C4 // ldp q4, q5, [x6]
	WORD $0x6F0C0446 // ushr v6.16b, v2.16b, #4
	WORD $0x6F0C0467 // ushr v7.16b, v3.16b, #4
	WORD $0x6EBE1C86 // bit v6.16b, v4.16b, v30.16b
	WORD $0x6EBE1CA7 // bit v7.16b, v5.16b, v30.16b
	WORD $0x6E3F84C6 // sub v6.16b, v6.16b, v31.16b
	WORD $0x6E3F84E7 // sub v7.16b, v7.16b, v31.16b
	WORD $0x6F00E412 // movi v18.2d, #0
	WORD $0x6F00E416 // movi v22.2d, #0
	WORD $0x4E8094D2 // sdot v18.4s, v6.16b, v0.16b
	WORD $0x4E8194F6 // sdot v22.4s, v7.16b, v1.16b
	WORD $0xAD400DE2 // ldp q2, q3, [x15]
	WORD $0xAD401544 // ldp q4, q5, [x10]
	WORD $0x6F0C0446 // ushr v6.16b, v2.16b, #4
	WORD $0x6F0C0467 // ushr v7.16b, v3.16b, #4
	WORD $0x6EBE1C86 // bit v6.16b, v4.16b, v30.16b
	WORD $0x6EBE1CA7 // bit v7.16b, v5.16b, v30.16b
	WORD $0x6E3F84C6 // sub v6.16b, v6.16b, v31.16b
	WORD $0x6E3F84E7 // sub v7.16b, v7.16b, v31.16b
	WORD $0x6F00E413 // movi v19.2d, #0
	WORD $0x6F00E417 // movi v23.2d, #0
	WORD $0x4E8094D3 // sdot v19.4s, v6.16b, v0.16b
	WORD $0x4E8194F7 // sdot v23.4s, v7.16b, v1.16b
	WORD $0x4EB1BE1A // addp v26.4s, v16.4s, v17.4s
	WORD $0x4EB3BE5B // addp v27.4s, v18.4s, v19.4s
	WORD $0x4EBBBF58 // addp v24.4s, v26.4s, v27.4s
	WORD $0x4EB5BE9A // addp v26.4s, v20.4s, v21.4s
	WORD $0x4EB7BEDB // addp v27.4s, v22.4s, v23.4s
	WORD $0x4EBBBF59 // addp v25.4s, v26.4s, v27.4s
	WORD $0x0F08A57A // sshll v26.8h, v11.8b, #0
	WORD $0x0F10A75B // sshll v27.4s, v26.4h, #0
	WORD $0x4F10A75A // sshll2 v26.4s, v26.8h, #0
	WORD $0x4EBB9F18 // mul v24.4s, v24.4s, v27.4s
	WORD $0x4EBA9738 // mla v24.4s, v25.4s, v26.4s
	WORD $0x4E21DB18 // scvtf v24.4s, v24.4s
	WORD $0x4F9C991A // fmul v26.4s, v8.4s, v28.s[2]
	WORD $0x4E38CF4C // fmla v12.4s, v26.4s, v24.4s
	// ---- sub-block c = 3 ----
	WORD $0xACC10440 // ldp q0, q1, [x2], #32
	WORD $0xAD410C02 // ldp q2, q3, [x0, #32]
	WORD $0xAD401484 // ldp q4, q5, [x4]
	WORD $0x6F0C0446 // ushr v6.16b, v2.16b, #4
	WORD $0x6F0C0467 // ushr v7.16b, v3.16b, #4
	WORD $0x6F0E0484 // ushr v4.16b, v4.16b, #2
	WORD $0x6F0E04A5 // ushr v5.16b, v5.16b, #2
	WORD $0x6EBE1C86 // bit v6.16b, v4.16b, v30.16b
	WORD $0x6EBE1CA7 // bit v7.16b, v5.16b, v30.16b
	WORD $0x6E3F84C6 // sub v6.16b, v6.16b, v31.16b
	WORD $0x6E3F84E7 // sub v7.16b, v7.16b, v31.16b
	WORD $0x6F00E410 // movi v16.2d, #0
	WORD $0x6F00E414 // movi v20.2d, #0
	WORD $0x4E8094D0 // sdot v16.4s, v6.16b, v0.16b
	WORD $0x4E8194F4 // sdot v20.4s, v7.16b, v1.16b
	WORD $0xAD410DA2 // ldp q2, q3, [x13, #32]
	WORD $0xAD4014A4 // ldp q4, q5, [x5]
	WORD $0x6F0C0446 // ushr v6.16b, v2.16b, #4
	WORD $0x6F0C0467 // ushr v7.16b, v3.16b, #4
	WORD $0x6F0E0484 // ushr v4.16b, v4.16b, #2
	WORD $0x6F0E04A5 // ushr v5.16b, v5.16b, #2
	WORD $0x6EBE1C86 // bit v6.16b, v4.16b, v30.16b
	WORD $0x6EBE1CA7 // bit v7.16b, v5.16b, v30.16b
	WORD $0x6E3F84C6 // sub v6.16b, v6.16b, v31.16b
	WORD $0x6E3F84E7 // sub v7.16b, v7.16b, v31.16b
	WORD $0x6F00E411 // movi v17.2d, #0
	WORD $0x6F00E415 // movi v21.2d, #0
	WORD $0x4E8094D1 // sdot v17.4s, v6.16b, v0.16b
	WORD $0x4E8194F5 // sdot v21.4s, v7.16b, v1.16b
	WORD $0xAD410DC2 // ldp q2, q3, [x14, #32]
	WORD $0xAD4014C4 // ldp q4, q5, [x6]
	WORD $0x6F0C0446 // ushr v6.16b, v2.16b, #4
	WORD $0x6F0C0467 // ushr v7.16b, v3.16b, #4
	WORD $0x6F0E0484 // ushr v4.16b, v4.16b, #2
	WORD $0x6F0E04A5 // ushr v5.16b, v5.16b, #2
	WORD $0x6EBE1C86 // bit v6.16b, v4.16b, v30.16b
	WORD $0x6EBE1CA7 // bit v7.16b, v5.16b, v30.16b
	WORD $0x6E3F84C6 // sub v6.16b, v6.16b, v31.16b
	WORD $0x6E3F84E7 // sub v7.16b, v7.16b, v31.16b
	WORD $0x6F00E412 // movi v18.2d, #0
	WORD $0x6F00E416 // movi v22.2d, #0
	WORD $0x4E8094D2 // sdot v18.4s, v6.16b, v0.16b
	WORD $0x4E8194F6 // sdot v22.4s, v7.16b, v1.16b
	WORD $0xAD410DE2 // ldp q2, q3, [x15, #32]
	WORD $0xAD401544 // ldp q4, q5, [x10]
	WORD $0x6F0C0446 // ushr v6.16b, v2.16b, #4
	WORD $0x6F0C0467 // ushr v7.16b, v3.16b, #4
	WORD $0x6F0E0484 // ushr v4.16b, v4.16b, #2
	WORD $0x6F0E04A5 // ushr v5.16b, v5.16b, #2
	WORD $0x6EBE1C86 // bit v6.16b, v4.16b, v30.16b
	WORD $0x6EBE1CA7 // bit v7.16b, v5.16b, v30.16b
	WORD $0x6E3F84C6 // sub v6.16b, v6.16b, v31.16b
	WORD $0x6E3F84E7 // sub v7.16b, v7.16b, v31.16b
	WORD $0x6F00E413 // movi v19.2d, #0
	WORD $0x6F00E417 // movi v23.2d, #0
	WORD $0x4E8094D3 // sdot v19.4s, v6.16b, v0.16b
	WORD $0x4E8194F7 // sdot v23.4s, v7.16b, v1.16b
	WORD $0x4EB1BE1A // addp v26.4s, v16.4s, v17.4s
	WORD $0x4EB3BE5B // addp v27.4s, v18.4s, v19.4s
	WORD $0x4EBBBF58 // addp v24.4s, v26.4s, v27.4s
	WORD $0x4EB5BE9A // addp v26.4s, v20.4s, v21.4s
	WORD $0x4EB7BEDB // addp v27.4s, v22.4s, v23.4s
	WORD $0x4EBBBF59 // addp v25.4s, v26.4s, v27.4s
	WORD $0x4F08A57A // sshll2 v26.8h, v11.16b, #0
	WORD $0x0F10A75B // sshll v27.4s, v26.4h, #0
	WORD $0x4F10A75A // sshll2 v26.4s, v26.8h, #0
	WORD $0x4EBB9F18 // mul v24.4s, v24.4s, v27.4s
	WORD $0x4EBA9738 // mla v24.4s, v25.4s, v26.4s
	WORD $0x4E21DB18 // scvtf v24.4s, v24.4s
	WORD $0x4FBC991A // fmul v26.4s, v8.4s, v28.s[3]
	WORD $0x4E38CF4C // fmla v12.4s, v26.4s, v24.4s
	WORD $0x91010000 // add x0, x0, #64
	WORD $0x910101AD // add x13, x13, #64
	WORD $0x910101CE // add x14, x14, #64
	WORD $0x910101EF // add x15, x15, #64
	WORD $0x91008084 // add x4, x4, #32
	WORD $0x910080A5 // add x5, x5, #32
	WORD $0x910080C6 // add x6, x6, #32
	WORD $0x9100814A // add x10, x10, #32
	WORD $0x4EAE1DCA // orr v10.16b, v14.16b, v14.16b
	WORD $0x4EAF1DEB // orr v11.16b, v15.16b, v15.16b
	SUBS $1, R11, R11
	BNE  q6d4Half
	WORD $0x91014800 // add x0, x0, #82
	WORD $0x910149AD // add x13, x13, #82
	WORD $0x910149CE // add x14, x14, #82
	WORD $0x910149EF // add x15, x15, #82
	SUBS $1, R8, R8
	BNE  q6d4Loop

q6d4Done:
	MOVD out+32(FP), R7
	WORD $0x3D8000EC // str q12, [x7]
	RET
