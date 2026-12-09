#include "textflag.h"

// func dotNEON2x8Fold(a0, a1, b *float32, bStride, n, groups int, dst0, dst1 *float32)
//
// The 2x8 register kernel with its epilogue inside. For each of `groups` groups of eight b-rows (bStride BYTES from one
// row to the next, the groups one after another) it computes the 16 dots of rows a0 and a1 with the group's rows over n
// floats and adds them into dst0 (row a0) and dst1 (row a1), eight floats a group.
//
// A dot is formed as the blocked matmul has always formed it, operation for operation: dotNEON2x8's k-loop over n/4
// steps leaves four lane sums, they are folded ((l0+l1)+l2)+l3, the n%4 leftover terms are added one at a time in k
// order, each a fused multiply-add, and the total is added to dst. Keeping the fold and the dst update in registers is
// the point: done by the caller they cost a call, 16 vector stores and 64 scalar loads for every 16 outputs, which at a
// short n is more than the multiply-adds they follow.
//
// The fold is a 4x4 transpose (ZIP1/ZIP2 on .4S, then on .2D) of four accumulators, so three FADDs add lane 0, then
// lane 1, lane 2 and lane 3 of four outputs at once, in that order. The leftover terms gather one float from each of
// four b-rows with the same ZIPs (a scalar load clears the rest of its register) and FMLA it against the a value.
//
// Encodings with no Go mnemonic (Rd = d, Rn = n, Rm = m):
//   FADD Vd.4S, Vn.4S, Vm.4S = 0x4E20D400 | m<<16 | n<<5 | d
//   ZIP1 Vd.4S, Vn.4S, Vm.4S = 0x4E803800 | m<<16 | n<<5 | d      ZIP2 ... = 0x4E807800 | ...
//   ZIP1 Vd.2D, Vn.2D, Vm.2D = 0x4EC03800 | m<<16 | n<<5 | d      ZIP2 ... = 0x4EC07800 | ...
//
// Registers: R0/R1 the a rows, R2 the group's first b-row, R3 bStride, R4 n/4, R22 n%4, R5 groups left, R6/R7 the dst
// cursors, R8/R9 the a cursors, R10 the loop counter, R11-R15 and R19-R21 the eight b cursors. V0-V15 the accumulators
// (V0-V7 row a0, V8-V15 row a1), V16-V25 the loads and the fold's scratch, V26-V29 the folded dots (a0 x rows 0-3,
// a0 x rows 4-7, a1 x rows 0-3, a1 x rows 4-7).
TEXT ·dotNEON2x8Fold(SB), NOSPLIT, $0-64
	MOVD	a0+0(FP), R0
	MOVD	a1+8(FP), R1
	MOVD	b+16(FP), R2
	MOVD	bStride+24(FP), R3
	MOVD	n+32(FP), R4
	MOVD	groups+40(FP), R5
	MOVD	dst0+48(FP), R6
	MOVD	dst1+56(FP), R7
	AND	$3, R4, R22
	LSR	$2, R4, R4
	CBZ	R5, done

group:
	MOVD	R0, R8
	MOVD	R1, R9
	MOVD	R2, R11
	ADD	R3, R11, R12
	ADD	R3, R12, R13
	ADD	R3, R13, R14
	ADD	R3, R14, R15
	ADD	R3, R15, R19
	ADD	R3, R19, R20
	ADD	R3, R20, R21
	ADD	R3, R21, R2          // the next group's first row
	VMOVI	$0, V0.B16
	VMOVI	$0, V1.B16
	VMOVI	$0, V2.B16
	VMOVI	$0, V3.B16
	VMOVI	$0, V4.B16
	VMOVI	$0, V5.B16
	VMOVI	$0, V6.B16
	VMOVI	$0, V7.B16
	VMOVI	$0, V8.B16
	VMOVI	$0, V9.B16
	VMOVI	$0, V10.B16
	VMOVI	$0, V11.B16
	VMOVI	$0, V12.B16
	VMOVI	$0, V13.B16
	VMOVI	$0, V14.B16
	VMOVI	$0, V15.B16
	MOVD	R4, R10
	CBZ	R10, fold

loop:
	VLD1.P	16(R8), [V16.S4]     // a0[k..k+4]
	VLD1.P	16(R9), [V17.S4]     // a1[k..k+4]
	VLD1.P	16(R11), [V18.S4]    // b0
	VLD1.P	16(R12), [V19.S4]    // b1
	VLD1.P	16(R13), [V20.S4]    // b2
	VLD1.P	16(R14), [V21.S4]    // b3
	VLD1.P	16(R15), [V22.S4]    // b4
	VLD1.P	16(R19), [V23.S4]    // b5
	VLD1.P	16(R20), [V24.S4]    // b6
	VLD1.P	16(R21), [V25.S4]    // b7
	VFMLA	V16.S4, V18.S4, V0.S4    // a0·b0
	VFMLA	V16.S4, V19.S4, V1.S4    // a0·b1
	VFMLA	V16.S4, V20.S4, V2.S4    // a0·b2
	VFMLA	V16.S4, V21.S4, V3.S4    // a0·b3
	VFMLA	V16.S4, V22.S4, V4.S4    // a0·b4
	VFMLA	V16.S4, V23.S4, V5.S4    // a0·b5
	VFMLA	V16.S4, V24.S4, V6.S4    // a0·b6
	VFMLA	V16.S4, V25.S4, V7.S4    // a0·b7
	VFMLA	V17.S4, V18.S4, V8.S4    // a1·b0
	VFMLA	V17.S4, V19.S4, V9.S4    // a1·b1
	VFMLA	V17.S4, V20.S4, V10.S4    // a1·b2
	VFMLA	V17.S4, V21.S4, V11.S4    // a1·b3
	VFMLA	V17.S4, V22.S4, V12.S4    // a1·b4
	VFMLA	V17.S4, V23.S4, V13.S4    // a1·b5
	VFMLA	V17.S4, V24.S4, V14.S4    // a1·b6
	VFMLA	V17.S4, V25.S4, V15.S4    // a1·b7
	SUBS	$1, R10, R10
	BNE	loop

fold:
	// a0 x b-rows 0-3: V0-V3 -> four dots in V26
	WORD	$0x4E813810 // zip1 v16.4s, v0.4s, v1.4s
	WORD	$0x4E817811 // zip2 v17.4s, v0.4s, v1.4s
	WORD	$0x4E833852 // zip1 v18.4s, v2.4s, v3.4s
	WORD	$0x4E837853 // zip2 v19.4s, v2.4s, v3.4s
	WORD	$0x4ED23A14 // zip1 v20.2d, v16.2d, v18.2d   lane 0 of the four
	WORD	$0x4ED27A15 // zip2 v21.2d, v16.2d, v18.2d   lane 1
	WORD	$0x4ED33A36 // zip1 v22.2d, v17.2d, v19.2d   lane 2
	WORD	$0x4ED37A37 // zip2 v23.2d, v17.2d, v19.2d   lane 3
	WORD	$0x4E35D694 // fadd v20.4s, v20.4s, v21.4s
	WORD	$0x4E36D694 // fadd v20.4s, v20.4s, v22.4s
	WORD	$0x4E37D69A // fadd v26.4s, v20.4s, v23.4s
	// a0 x b-rows 4-7: V4-V7 -> four dots in V27
	WORD	$0x4E853890 // zip1 v16.4s, v4.4s, v5.4s
	WORD	$0x4E857891 // zip2 v17.4s, v4.4s, v5.4s
	WORD	$0x4E8738D2 // zip1 v18.4s, v6.4s, v7.4s
	WORD	$0x4E8778D3 // zip2 v19.4s, v6.4s, v7.4s
	WORD	$0x4ED23A14 // zip1 v20.2d, v16.2d, v18.2d   lane 0 of the four
	WORD	$0x4ED27A15 // zip2 v21.2d, v16.2d, v18.2d   lane 1
	WORD	$0x4ED33A36 // zip1 v22.2d, v17.2d, v19.2d   lane 2
	WORD	$0x4ED37A37 // zip2 v23.2d, v17.2d, v19.2d   lane 3
	WORD	$0x4E35D694 // fadd v20.4s, v20.4s, v21.4s
	WORD	$0x4E36D694 // fadd v20.4s, v20.4s, v22.4s
	WORD	$0x4E37D69B // fadd v27.4s, v20.4s, v23.4s
	// a1 x b-rows 0-3: V8-V11 -> four dots in V28
	WORD	$0x4E893910 // zip1 v16.4s, v8.4s, v9.4s
	WORD	$0x4E897911 // zip2 v17.4s, v8.4s, v9.4s
	WORD	$0x4E8B3952 // zip1 v18.4s, v10.4s, v11.4s
	WORD	$0x4E8B7953 // zip2 v19.4s, v10.4s, v11.4s
	WORD	$0x4ED23A14 // zip1 v20.2d, v16.2d, v18.2d   lane 0 of the four
	WORD	$0x4ED27A15 // zip2 v21.2d, v16.2d, v18.2d   lane 1
	WORD	$0x4ED33A36 // zip1 v22.2d, v17.2d, v19.2d   lane 2
	WORD	$0x4ED37A37 // zip2 v23.2d, v17.2d, v19.2d   lane 3
	WORD	$0x4E35D694 // fadd v20.4s, v20.4s, v21.4s
	WORD	$0x4E36D694 // fadd v20.4s, v20.4s, v22.4s
	WORD	$0x4E37D69C // fadd v28.4s, v20.4s, v23.4s
	// a1 x b-rows 4-7: V12-V15 -> four dots in V29
	WORD	$0x4E8D3990 // zip1 v16.4s, v12.4s, v13.4s
	WORD	$0x4E8D7991 // zip2 v17.4s, v12.4s, v13.4s
	WORD	$0x4E8F39D2 // zip1 v18.4s, v14.4s, v15.4s
	WORD	$0x4E8F79D3 // zip2 v19.4s, v14.4s, v15.4s
	WORD	$0x4ED23A14 // zip1 v20.2d, v16.2d, v18.2d   lane 0 of the four
	WORD	$0x4ED27A15 // zip2 v21.2d, v16.2d, v18.2d   lane 1
	WORD	$0x4ED33A36 // zip1 v22.2d, v17.2d, v19.2d   lane 2
	WORD	$0x4ED37A37 // zip2 v23.2d, v17.2d, v19.2d   lane 3
	WORD	$0x4E35D694 // fadd v20.4s, v20.4s, v21.4s
	WORD	$0x4E36D694 // fadd v20.4s, v20.4s, v22.4s
	WORD	$0x4E37D69D // fadd v29.4s, v20.4s, v23.4s
	CBZ	R22, store
	MOVD	R22, R10

tail:
	// One leftover k: the a values broadcast, one float from each b-row gathered four to a vector.
	VLD1R	(R8), [V16.S4]
	VLD1R	(R9), [V17.S4]
	ADD	$4, R8, R8
	ADD	$4, R9, R9
	FMOVS	(R11), F18
	FMOVS	(R12), F19
	FMOVS	(R13), F20
	FMOVS	(R14), F21
	FMOVS	(R15), F22
	FMOVS	(R19), F23
	FMOVS	(R20), F24
	FMOVS	(R21), F25
	ADD	$4, R11, R11
	ADD	$4, R12, R12
	ADD	$4, R13, R13
	ADD	$4, R14, R14
	ADD	$4, R15, R15
	ADD	$4, R19, R19
	ADD	$4, R20, R20
	ADD	$4, R21, R21
	WORD	$0x4E933A52 // zip1 v18.4s, v18.4s, v19.4s   [b0 b1 0 0]
	WORD	$0x4E953A94 // zip1 v20.4s, v20.4s, v21.4s   [b2 b3 0 0]
	WORD	$0x4ED43A52 // zip1 v18.2d, v18.2d, v20.2d   [b0 b1 b2 b3]
	WORD	$0x4E973AD6 // zip1 v22.4s, v22.4s, v23.4s   [b4 b5 0 0]
	WORD	$0x4E993B18 // zip1 v24.4s, v24.4s, v25.4s   [b6 b7 0 0]
	WORD	$0x4ED83AD6 // zip1 v22.2d, v22.2d, v24.2d   [b4 b5 b6 b7]
	VFMLA	V16.S4, V18.S4, V26.S4
	VFMLA	V16.S4, V22.S4, V27.S4
	VFMLA	V17.S4, V18.S4, V28.S4
	VFMLA	V17.S4, V22.S4, V29.S4
	SUBS	$1, R10, R10
	BNE	tail

store:
	VLD1	(R6), [V16.S4, V17.S4]
	VLD1	(R7), [V18.S4, V19.S4]
	WORD	$0x4E3AD610 // fadd v16.4s, v16.4s, v26.4s   dst + dot
	WORD	$0x4E3BD631 // fadd v17.4s, v17.4s, v27.4s
	WORD	$0x4E3CD652 // fadd v18.4s, v18.4s, v28.4s
	WORD	$0x4E3DD673 // fadd v19.4s, v19.4s, v29.4s
	VST1.P	[V16.S4, V17.S4], 32(R6)
	VST1.P	[V18.S4, V19.S4], 32(R7)

	SUBS	$1, R5, R5
	BNE	group

done:
	RET
