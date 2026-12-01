//go:build arm64

// The register-blocked W4A8 tile over the row4 layout (docs/task-simd-audit.md S-01): four ACTIVATION
// rows against the four weight rows of one row4 quad, 16 outputs per call, in two kernels.
//
// unpackW4A8Row4QuadI8 writes one quad's weights to a scratch, centred and sign-ready: per group, the four
// rows in order, 32 bytes each (the row's low 16 weights from the low nibbles, then its high 16), 128
// bytes per group. dotW4A8Row4Tile4x4I8 then loads each weight row's 32 bytes per group and consumes them
// with all four activation rows. A quad is unpacked once per span (w4a8Row4TileSpan), not once per four
// activation rows, which takes the AND / USHR / two SUBs per weight row and group out of the tile: 64
// SIMD-pipe uops per group for 512 MACs where the in-tile unpack spent 80 (MOVI #0 is handled at rename on
// Firestorm, Dougall Johnson's firestorm.html, "Elimination").
//
// BIT-IDENTICAL BY CONSTRUCTION to dotW4A8SplitHalf4Row run once per activation row: for every one of the
// 16 outputs the per-group sequence is that kernel's -- MOVI zero, SDOT lo, SDOT hi, SCVTF, FMLA by the
// broadcast group scale into a persistent 4-lane f32 accumulator, in ascending group -- and the epilogue is
// the same FADDP-FADDP tree. Only the loads and the unpack are shared. TestMatmulBTW4A8_MConsistent and
// TestWeightMatW4A8_MConsistentAcrossRow4Dispatch are the gates.
//
// Tile registers (exactly 32 is what shapes the loop m-inner):
//   V0-V7   four activation rows, lo/hi halves, loaded once per group
//   V8-V23  the 16 f32 accumulators, live for the whole call
//   V24/V25 the current weight row's 32 unpacked bytes   V26/V27 SDOT int32 / its SCVTF
//   V28     the current weight row's group scale

#include "textflag.h"

// func unpackW4A8Row4QuadI8(packed4 *byte, dst *int8, nGroups int)
TEXT ·unpackW4A8Row4QuadI8(SB), NOSPLIT, $0-24
	MOVD packed4+0(FP), R0
	MOVD dst+8(FP), R1
	MOVD nGroups+16(FP), R2
	VMOVI $0x0F, V30.B16
	VMOVI $8, V31.B16
	CBZ R2, unpackq4done

unpackq4loop:
	VLD1.P 64(R0), [V0.B16, V1.B16, V2.B16, V3.B16]
	VAND   V30.B16, V0.B16, V4.B16
	VUSHR  $4, V0.B16, V5.B16
	VSUB   V31.B16, V4.B16, V4.B16
	VSUB   V31.B16, V5.B16, V5.B16
	VAND   V30.B16, V1.B16, V6.B16
	VUSHR  $4, V1.B16, V7.B16
	VSUB   V31.B16, V6.B16, V6.B16
	VSUB   V31.B16, V7.B16, V7.B16
	VAND   V30.B16, V2.B16, V16.B16
	VUSHR  $4, V2.B16, V17.B16
	VSUB   V31.B16, V16.B16, V16.B16
	VSUB   V31.B16, V17.B16, V17.B16
	VAND   V30.B16, V3.B16, V18.B16
	VUSHR  $4, V3.B16, V19.B16
	VSUB   V31.B16, V18.B16, V18.B16
	VSUB   V31.B16, V19.B16, V19.B16
	VST1.P [V4.B16, V5.B16, V6.B16, V7.B16], 64(R1)
	VST1.P [V16.B16, V17.B16, V18.B16, V19.B16], 64(R1)
	SUBS $1, R2, R2
	BNE  unpackq4loop

unpackq4done:
	RET

// func dotW4A8Row4Tile4x4I8(act *int8, actStride int, w8 *int8, scales4 *float32, dst *float32, nGroups int)
TEXT ·dotW4A8Row4Tile4x4I8(SB), NOSPLIT, $0-48
	MOVD act+0(FP), R0
	MOVD actStride+8(FP), R8
	MOVD w8+16(FP), R1
	MOVD scales4+24(FP), R2
	MOVD dst+32(FP), R4
	MOVD nGroups+40(FP), R3

	// The other three activation rows, actStride bytes apart. Each of the four
	// advances by 32 per group independently (VLD1.P), so no re-derivation.
	ADD R0, R8, R5
	ADD R5, R8, R6
	ADD R6, R8, R7

	VEOR V8.B16, V8.B16, V8.B16 // acc[act 0][wrow 0]
	VEOR V9.B16, V9.B16, V9.B16 // acc[act 0][wrow 1]
	VEOR V10.B16, V10.B16, V10.B16 // acc[act 0][wrow 2]
	VEOR V11.B16, V11.B16, V11.B16 // acc[act 0][wrow 3]
	VEOR V12.B16, V12.B16, V12.B16 // acc[act 1][wrow 0]
	VEOR V13.B16, V13.B16, V13.B16 // acc[act 1][wrow 1]
	VEOR V14.B16, V14.B16, V14.B16 // acc[act 1][wrow 2]
	VEOR V15.B16, V15.B16, V15.B16 // acc[act 1][wrow 3]
	VEOR V16.B16, V16.B16, V16.B16 // acc[act 2][wrow 0]
	VEOR V17.B16, V17.B16, V17.B16 // acc[act 2][wrow 1]
	VEOR V18.B16, V18.B16, V18.B16 // acc[act 2][wrow 2]
	VEOR V19.B16, V19.B16, V19.B16 // acc[act 2][wrow 3]
	VEOR V20.B16, V20.B16, V20.B16 // acc[act 3][wrow 0]
	VEOR V21.B16, V21.B16, V21.B16 // acc[act 3][wrow 1]
	VEOR V22.B16, V22.B16, V22.B16 // acc[act 3][wrow 2]
	VEOR V23.B16, V23.B16, V23.B16 // acc[act 3][wrow 3]

tile4x4i8loop:
	// One 32-wide K group. Four activation chunks, then four weight rows over them.
	VLD1.P 32(R0), [V0.B16, V1.B16] // activation row 0
	VLD1.P 32(R5), [V2.B16, V3.B16] // activation row 1
	VLD1.P 32(R6), [V4.B16, V5.B16] // activation row 2
	VLD1.P 32(R7), [V6.B16, V7.B16] // activation row 3

	// ---- weight row 0: loaded pre-unpacked, used by all four activation rows ----
	VLD1.P 32(R1), [V24.B16, V25.B16]
	VLD1R  (R2), [V28.S4]
	ADD    $4, R2, R2
	VMOVI $0, V26.B16
	WORD  $0x4E98941A // SDOT V26.4S, V0.16B, V24.16B
	WORD  $0x4E99943A // SDOT V26.4S, V1.16B, V25.16B
	WORD  $0x4E21DB5B // SCVTF V27.4S, V26.4S
	VFMLA V28.S4, V27.S4, V8.S4 // acc[act 0][wrow 0]
	VMOVI $0, V26.B16
	WORD  $0x4E98945A // SDOT V26.4S, V2.16B, V24.16B
	WORD  $0x4E99947A // SDOT V26.4S, V3.16B, V25.16B
	WORD  $0x4E21DB5B // SCVTF V27.4S, V26.4S
	VFMLA V28.S4, V27.S4, V12.S4 // acc[act 1][wrow 0]
	VMOVI $0, V26.B16
	WORD  $0x4E98949A // SDOT V26.4S, V4.16B, V24.16B
	WORD  $0x4E9994BA // SDOT V26.4S, V5.16B, V25.16B
	WORD  $0x4E21DB5B // SCVTF V27.4S, V26.4S
	VFMLA V28.S4, V27.S4, V16.S4 // acc[act 2][wrow 0]
	VMOVI $0, V26.B16
	WORD  $0x4E9894DA // SDOT V26.4S, V6.16B, V24.16B
	WORD  $0x4E9994FA // SDOT V26.4S, V7.16B, V25.16B
	WORD  $0x4E21DB5B // SCVTF V27.4S, V26.4S
	VFMLA V28.S4, V27.S4, V20.S4 // acc[act 3][wrow 0]

	// ---- weight row 1: loaded pre-unpacked, used by all four activation rows ----
	VLD1.P 32(R1), [V24.B16, V25.B16]
	VLD1R  (R2), [V28.S4]
	ADD    $4, R2, R2
	VMOVI $0, V26.B16
	WORD  $0x4E98941A // SDOT V26.4S, V0.16B, V24.16B
	WORD  $0x4E99943A // SDOT V26.4S, V1.16B, V25.16B
	WORD  $0x4E21DB5B // SCVTF V27.4S, V26.4S
	VFMLA V28.S4, V27.S4, V9.S4 // acc[act 0][wrow 1]
	VMOVI $0, V26.B16
	WORD  $0x4E98945A // SDOT V26.4S, V2.16B, V24.16B
	WORD  $0x4E99947A // SDOT V26.4S, V3.16B, V25.16B
	WORD  $0x4E21DB5B // SCVTF V27.4S, V26.4S
	VFMLA V28.S4, V27.S4, V13.S4 // acc[act 1][wrow 1]
	VMOVI $0, V26.B16
	WORD  $0x4E98949A // SDOT V26.4S, V4.16B, V24.16B
	WORD  $0x4E9994BA // SDOT V26.4S, V5.16B, V25.16B
	WORD  $0x4E21DB5B // SCVTF V27.4S, V26.4S
	VFMLA V28.S4, V27.S4, V17.S4 // acc[act 2][wrow 1]
	VMOVI $0, V26.B16
	WORD  $0x4E9894DA // SDOT V26.4S, V6.16B, V24.16B
	WORD  $0x4E9994FA // SDOT V26.4S, V7.16B, V25.16B
	WORD  $0x4E21DB5B // SCVTF V27.4S, V26.4S
	VFMLA V28.S4, V27.S4, V21.S4 // acc[act 3][wrow 1]

	// ---- weight row 2: loaded pre-unpacked, used by all four activation rows ----
	VLD1.P 32(R1), [V24.B16, V25.B16]
	VLD1R  (R2), [V28.S4]
	ADD    $4, R2, R2
	VMOVI $0, V26.B16
	WORD  $0x4E98941A // SDOT V26.4S, V0.16B, V24.16B
	WORD  $0x4E99943A // SDOT V26.4S, V1.16B, V25.16B
	WORD  $0x4E21DB5B // SCVTF V27.4S, V26.4S
	VFMLA V28.S4, V27.S4, V10.S4 // acc[act 0][wrow 2]
	VMOVI $0, V26.B16
	WORD  $0x4E98945A // SDOT V26.4S, V2.16B, V24.16B
	WORD  $0x4E99947A // SDOT V26.4S, V3.16B, V25.16B
	WORD  $0x4E21DB5B // SCVTF V27.4S, V26.4S
	VFMLA V28.S4, V27.S4, V14.S4 // acc[act 1][wrow 2]
	VMOVI $0, V26.B16
	WORD  $0x4E98949A // SDOT V26.4S, V4.16B, V24.16B
	WORD  $0x4E9994BA // SDOT V26.4S, V5.16B, V25.16B
	WORD  $0x4E21DB5B // SCVTF V27.4S, V26.4S
	VFMLA V28.S4, V27.S4, V18.S4 // acc[act 2][wrow 2]
	VMOVI $0, V26.B16
	WORD  $0x4E9894DA // SDOT V26.4S, V6.16B, V24.16B
	WORD  $0x4E9994FA // SDOT V26.4S, V7.16B, V25.16B
	WORD  $0x4E21DB5B // SCVTF V27.4S, V26.4S
	VFMLA V28.S4, V27.S4, V22.S4 // acc[act 3][wrow 2]

	// ---- weight row 3: loaded pre-unpacked, used by all four activation rows ----
	VLD1.P 32(R1), [V24.B16, V25.B16]
	VLD1R  (R2), [V28.S4]
	ADD    $4, R2, R2
	VMOVI $0, V26.B16
	WORD  $0x4E98941A // SDOT V26.4S, V0.16B, V24.16B
	WORD  $0x4E99943A // SDOT V26.4S, V1.16B, V25.16B
	WORD  $0x4E21DB5B // SCVTF V27.4S, V26.4S
	VFMLA V28.S4, V27.S4, V11.S4 // acc[act 0][wrow 3]
	VMOVI $0, V26.B16
	WORD  $0x4E98945A // SDOT V26.4S, V2.16B, V24.16B
	WORD  $0x4E99947A // SDOT V26.4S, V3.16B, V25.16B
	WORD  $0x4E21DB5B // SCVTF V27.4S, V26.4S
	VFMLA V28.S4, V27.S4, V15.S4 // acc[act 1][wrow 3]
	VMOVI $0, V26.B16
	WORD  $0x4E98949A // SDOT V26.4S, V4.16B, V24.16B
	WORD  $0x4E9994BA // SDOT V26.4S, V5.16B, V25.16B
	WORD  $0x4E21DB5B // SCVTF V27.4S, V26.4S
	VFMLA V28.S4, V27.S4, V19.S4 // acc[act 2][wrow 3]
	VMOVI $0, V26.B16
	WORD  $0x4E9894DA // SDOT V26.4S, V6.16B, V24.16B
	WORD  $0x4E9994FA // SDOT V26.4S, V7.16B, V25.16B
	WORD  $0x4E21DB5B // SCVTF V27.4S, V26.4S
	VFMLA V28.S4, V27.S4, V23.S4 // acc[act 3][wrow 3]

	SUBS $1, R3, R3
	BNE  tile4x4i8loop

	// Same FADDP-FADDP horizontal fold as dotW4A8SplitHalf4Row, 16 times.
	WORD  $0x6E28D508 // FADDP V8.4S, V8.4S, V8.4S
	WORD  $0x6E28D508
	FMOVS F8, (R4) // dst[act 0][wrow 0]
	WORD  $0x6E29D529 // FADDP V9.4S, V9.4S, V9.4S
	WORD  $0x6E29D529
	FMOVS F9, 4(R4) // dst[act 0][wrow 1]
	WORD  $0x6E2AD54A // FADDP V10.4S, V10.4S, V10.4S
	WORD  $0x6E2AD54A
	FMOVS F10, 8(R4) // dst[act 0][wrow 2]
	WORD  $0x6E2BD56B // FADDP V11.4S, V11.4S, V11.4S
	WORD  $0x6E2BD56B
	FMOVS F11, 12(R4) // dst[act 0][wrow 3]
	WORD  $0x6E2CD58C // FADDP V12.4S, V12.4S, V12.4S
	WORD  $0x6E2CD58C
	FMOVS F12, 16(R4) // dst[act 1][wrow 0]
	WORD  $0x6E2DD5AD // FADDP V13.4S, V13.4S, V13.4S
	WORD  $0x6E2DD5AD
	FMOVS F13, 20(R4) // dst[act 1][wrow 1]
	WORD  $0x6E2ED5CE // FADDP V14.4S, V14.4S, V14.4S
	WORD  $0x6E2ED5CE
	FMOVS F14, 24(R4) // dst[act 1][wrow 2]
	WORD  $0x6E2FD5EF // FADDP V15.4S, V15.4S, V15.4S
	WORD  $0x6E2FD5EF
	FMOVS F15, 28(R4) // dst[act 1][wrow 3]
	WORD  $0x6E30D610 // FADDP V16.4S, V16.4S, V16.4S
	WORD  $0x6E30D610
	FMOVS F16, 32(R4) // dst[act 2][wrow 0]
	WORD  $0x6E31D631 // FADDP V17.4S, V17.4S, V17.4S
	WORD  $0x6E31D631
	FMOVS F17, 36(R4) // dst[act 2][wrow 1]
	WORD  $0x6E32D652 // FADDP V18.4S, V18.4S, V18.4S
	WORD  $0x6E32D652
	FMOVS F18, 40(R4) // dst[act 2][wrow 2]
	WORD  $0x6E33D673 // FADDP V19.4S, V19.4S, V19.4S
	WORD  $0x6E33D673
	FMOVS F19, 44(R4) // dst[act 2][wrow 3]
	WORD  $0x6E34D694 // FADDP V20.4S, V20.4S, V20.4S
	WORD  $0x6E34D694
	FMOVS F20, 48(R4) // dst[act 3][wrow 0]
	WORD  $0x6E35D6B5 // FADDP V21.4S, V21.4S, V21.4S
	WORD  $0x6E35D6B5
	FMOVS F21, 52(R4) // dst[act 3][wrow 1]
	WORD  $0x6E36D6D6 // FADDP V22.4S, V22.4S, V22.4S
	WORD  $0x6E36D6D6
	FMOVS F22, 56(R4) // dst[act 3][wrow 2]
	WORD  $0x6E37D6F7 // FADDP V23.4S, V23.4S, V23.4S
	WORD  $0x6E37D6F7
	FMOVS F23, 60(R4) // dst[act 3][wrow 3]
	RET
