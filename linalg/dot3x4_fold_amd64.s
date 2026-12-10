#include "textflag.h"

// func dotFMA3x4Fold(a *float32, aStride int, b *float32, bStride, n, groups int, dst *float32, dstStride int)
//
// dotFMA3x4 across a strip of column groups, with the add into dst: for each of `groups` consecutive groups of four
// b-rows (bStride BYTES apart, from b) it adds the twelve dots of three a-rows (aStride BYTES apart, from a) with the
// group's rows, over n floats, into three dst rows (dstStride BYTES apart, from dst), four floats a group. n is a
// multiple of 4 and groups is at least 1.
//
// BIT-IDENTITY. A group is dotFMA3x4's own instructions in its own order: the same twelve accumulators over the same
// 8-float passes and 4-float step (whose XMM loads leave the upper lanes of the operands zero, as there), reduced by the
// same VEXTRACTF128 + VADDPS + two VHADDPS. The four sums of a row are then packed into one register and added to dst
// with one VADDPS, which is the four scalar adds `dst[j] += sum` lane by lane.
//
// Registers: Y0..Y11 the accumulators (row a0, a1, a2), Y12..Y14 the a-vectors, Y15 the b-vector and scratch. SI, BX, DX
// and R8..R11 point one past the n floats of the a-rows and of the group's b-rows; CX runs from -4n up to 0, and holds
// dstStride while a group is reduced. R12 is -4n, R13 is 4*bStride, AX counts groups.
TEXT ·dotFMA3x4Fold(SB), NOSPLIT, $0-64
	MOVQ a+0(FP), SI
	MOVQ aStride+8(FP), CX
	MOVQ b+16(FP), R8
	MOVQ bStride+24(FP), R13
	MOVQ n+32(FP), R12
	MOVQ groups+40(FP), AX
	MOVQ dst+48(FP), DI

	SHLQ $2, R12           // 4n bytes
	LEAQ (SI)(CX*1), BX
	LEAQ (SI)(CX*2), DX
	ADDQ R12, SI
	ADDQ R12, BX
	ADDQ R12, DX
	LEAQ (R8)(R13*1), R9
	LEAQ (R8)(R13*2), R10
	LEAQ (R9)(R13*2), R11
	ADDQ R12, R8
	ADDQ R12, R9
	ADDQ R12, R10
	ADDQ R12, R11
	SHLQ $2, R13           // a group is four b-rows on
	NEGQ R12

group:
	MOVQ R12, CX
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	VXORPS Y4, Y4, Y4
	VXORPS Y5, Y5, Y5
	VXORPS Y6, Y6, Y6
	VXORPS Y7, Y7, Y7
	VXORPS Y8, Y8, Y8
	VXORPS Y9, Y9, Y9
	VXORPS Y10, Y10, Y10
	VXORPS Y11, Y11, Y11

loop8:
	CMPQ CX, $-32
	JG   tail4

	VMOVUPS (SI)(CX*1), Y12
	VMOVUPS (BX)(CX*1), Y13
	VMOVUPS (DX)(CX*1), Y14

	VMOVUPS     (R8)(CX*1), Y15
	VFMADD231PS Y15, Y12, Y0
	VFMADD231PS Y15, Y13, Y4
	VFMADD231PS Y15, Y14, Y8

	VMOVUPS     (R9)(CX*1), Y15
	VFMADD231PS Y15, Y12, Y1
	VFMADD231PS Y15, Y13, Y5
	VFMADD231PS Y15, Y14, Y9

	VMOVUPS     (R10)(CX*1), Y15
	VFMADD231PS Y15, Y12, Y2
	VFMADD231PS Y15, Y13, Y6
	VFMADD231PS Y15, Y14, Y10

	VMOVUPS     (R11)(CX*1), Y15
	VFMADD231PS Y15, Y12, Y3
	VFMADD231PS Y15, Y13, Y7
	VFMADD231PS Y15, Y14, Y11

	ADDQ $32, CX
	JMP  loop8

tail4:
	TESTQ CX, CX
	JZ    reduce

	// The trailing 4 floats, as dotFMA3x4 takes them: XMM loads, so the operands' upper lanes are zero and the
	// accumulators' upper lanes keep the passes' partial sums.
	VMOVUPS (SI)(CX*1), X12
	VMOVUPS (BX)(CX*1), X13
	VMOVUPS (DX)(CX*1), X14

	VMOVUPS     (R8)(CX*1), X15
	VFMADD231PS Y15, Y12, Y0
	VFMADD231PS Y15, Y13, Y4
	VFMADD231PS Y15, Y14, Y8

	VMOVUPS     (R9)(CX*1), X15
	VFMADD231PS Y15, Y12, Y1
	VFMADD231PS Y15, Y13, Y5
	VFMADD231PS Y15, Y14, Y9

	VMOVUPS     (R10)(CX*1), X15
	VFMADD231PS Y15, Y12, Y2
	VFMADD231PS Y15, Y13, Y6
	VFMADD231PS Y15, Y14, Y10

	VMOVUPS     (R11)(CX*1), X15
	VFMADD231PS Y15, Y12, Y3
	VFMADD231PS Y15, Y13, Y7
	VFMADD231PS Y15, Y14, Y11


reduce:
	MOVQ dstStride+56(FP), CX

	// row a0: its four sums, then dst[4g..4g+3] += them
	VEXTRACTF128 $1, Y0, X15
	VADDPS       X15, X0, X0
	VHADDPS      X0, X0, X0
	VHADDPS      X0, X0, X0
	VEXTRACTF128 $1, Y1, X15
	VADDPS       X15, X1, X1
	VHADDPS      X1, X1, X1
	VHADDPS      X1, X1, X1
	VEXTRACTF128 $1, Y2, X15
	VADDPS       X15, X2, X2
	VHADDPS      X2, X2, X2
	VHADDPS      X2, X2, X2
	VEXTRACTF128 $1, Y3, X15
	VADDPS       X15, X3, X3
	VHADDPS      X3, X3, X3
	VHADDPS      X3, X3, X3
	VUNPCKLPS X1, X0, X0
	VUNPCKLPS X3, X2, X2
	VMOVLHPS  X2, X0, X0
	VMOVUPS   0(DI), X15
	VADDPS    X0, X15, X15
	VMOVUPS   X15, 0(DI)

	// row a1: its four sums, then dst[4g..4g+3] += them
	VEXTRACTF128 $1, Y4, X15
	VADDPS       X15, X4, X4
	VHADDPS      X4, X4, X4
	VHADDPS      X4, X4, X4
	VEXTRACTF128 $1, Y5, X15
	VADDPS       X15, X5, X5
	VHADDPS      X5, X5, X5
	VHADDPS      X5, X5, X5
	VEXTRACTF128 $1, Y6, X15
	VADDPS       X15, X6, X6
	VHADDPS      X6, X6, X6
	VHADDPS      X6, X6, X6
	VEXTRACTF128 $1, Y7, X15
	VADDPS       X15, X7, X7
	VHADDPS      X7, X7, X7
	VHADDPS      X7, X7, X7
	VUNPCKLPS X5, X4, X4
	VUNPCKLPS X7, X6, X6
	VMOVLHPS  X6, X4, X4
	VMOVUPS   0(DI)(CX*1), X15
	VADDPS    X4, X15, X15
	VMOVUPS   X15, 0(DI)(CX*1)

	// row a2: its four sums, then dst[4g..4g+3] += them
	VEXTRACTF128 $1, Y8, X15
	VADDPS       X15, X8, X8
	VHADDPS      X8, X8, X8
	VHADDPS      X8, X8, X8
	VEXTRACTF128 $1, Y9, X15
	VADDPS       X15, X9, X9
	VHADDPS      X9, X9, X9
	VHADDPS      X9, X9, X9
	VEXTRACTF128 $1, Y10, X15
	VADDPS       X15, X10, X10
	VHADDPS      X10, X10, X10
	VHADDPS      X10, X10, X10
	VEXTRACTF128 $1, Y11, X15
	VADDPS       X15, X11, X11
	VHADDPS      X11, X11, X11
	VHADDPS      X11, X11, X11
	VUNPCKLPS X9, X8, X8
	VUNPCKLPS X11, X10, X10
	VMOVLHPS  X10, X8, X8
	VMOVUPS   0(DI)(CX*2), X15
	VADDPS    X8, X15, X15
	VMOVUPS   X15, 0(DI)(CX*2)

	ADDQ $16, DI
	ADDQ R13, R8
	ADDQ R13, R9
	ADDQ R13, R10
	ADDQ R13, R11
	DECQ AX
	JNZ  group

	VZEROUPPER
	RET
