//go:build amd64

#include "textflag.h"

// Multi-row acc64 kernels: four or two query rows against one KV head, so a key's transpose and widening is paid once for all of
// them. Query rows (QK) and scores (AV) arrive already widened to f64, so each multiply costs a broadcast load instead of a load and
// a conversion.
//
// Every f64 lane is one output, fed in the same ascending order as the Go reference (dims for QK, keys for AV). An f32 x f32 product
// is exact in f64, so the fused multiply-add rounds once, exactly where the reference's add does, and the sums are equal bit for bit.

// LOADF32 and LOADF16 load four dims of the four key rows at P (stride R8, 3*stride R12) into X8..X11.
#define LOADF32(P) \
	VMOVUPS (P), X8          \
	VMOVUPS (P)(R8*1), X9    \
	VMOVUPS (P)(R8*2), X10   \
	VMOVUPS (P)(R12*1), X11

#define LOADF16(P) \
	VCVTPH2PS (P), X8        \
	VCVTPH2PS (P)(R8*1), X9  \
	VCVTPH2PS (P)(R8*2), X10 \
	VCVTPH2PS (P)(R12*1), X11

// WIDEN4X4 transposes X8..X11 so each holds one dim of four keys, and widens them to f64 in Y8..Y11. Clobbers X12..X15.
#define WIDEN4X4 \
	VUNPCKLPS X9, X8, X12    \
	VUNPCKHPS X9, X8, X13    \
	VUNPCKLPS X11, X10, X14  \
	VUNPCKHPS X11, X10, X15  \
	VUNPCKLPD X14, X12, X8   \
	VUNPCKHPD X14, X12, X9   \
	VUNPCKLPD X15, X13, X10  \
	VUNPCKHPD X15, X13, X11  \
	VCVTPS2PD X8, Y8         \
	VCVTPS2PD X9, Y9         \
	VCVTPS2PD X10, Y10       \
	VCVTPS2PD X11, Y11

// QK4DIM folds one dim (KD, four keys) into four rows' sums; the rows' query values are OFF bytes past R13, R9 apart (R15 = 3*R9).
#define QK4DIM(KD, OFF, A0, A1, A2, A3) \
	VBROADCASTSD OFF(R13), Y12         \
	VBROADCASTSD OFF(R13)(R9*1), Y13   \
	VBROADCASTSD OFF(R13)(R9*2), Y14   \
	VBROADCASTSD OFF(R13)(R15*1), Y15  \
	VFMADD231PD  KD, Y12, A0           \
	VFMADD231PD  KD, Y13, A1           \
	VFMADD231PD  KD, Y14, A2           \
	VFMADD231PD  KD, Y15, A3

#define QK4FOLD(A0, A1, A2, A3) \
	QK4DIM(Y8, 0, A0, A1, A2, A3)   \
	QK4DIM(Y9, 8, A0, A1, A2, A3)   \
	QK4DIM(Y10, 16, A0, A1, A2, A3) \
	QK4DIM(Y11, 24, A0, A1, A2, A3)

#define QK2DIM(KD, OFF, A0, A1) \
	VBROADCASTSD OFF(R13), Y12        \
	VBROADCASTSD OFF(R13)(R9*1), Y13  \
	VFMADD231PD  KD, Y12, A0          \
	VFMADD231PD  KD, Y13, A1

#define QK2FOLD(A0, A1) \
	QK2DIM(Y8, 0, A0, A1)   \
	QK2DIM(Y9, 8, A0, A1)   \
	QK2DIM(Y10, 16, A0, A1) \
	QK2DIM(Y11, 24, A0, A1)

#define ZERO8 \
	VXORPD Y0, Y0, Y0 \
	VXORPD Y1, Y1, Y1 \
	VXORPD Y2, Y2, Y2 \
	VXORPD Y3, Y3, Y3 \
	VXORPD Y4, Y4, Y4 \
	VXORPD Y5, Y5, Y5 \
	VXORPD Y6, Y6, Y6 \
	VXORPD Y7, Y7, Y7

#define NARROW8 \
	VCVTPD2PSY Y0, X0 \
	VCVTPD2PSY Y1, X1 \
	VCVTPD2PSY Y2, X2 \
	VCVTPD2PSY Y3, X3 \
	VCVTPD2PSY Y4, X4 \
	VCVTPD2PSY Y5, X5 \
	VCVTPD2PSY Y6, X6 \
	VCVTPD2PSY Y7, X7

// QK4X8 is the four-row, eight-key loop: Y0..Y3 hold keys 0-3 of rows 0..3, Y4..Y7 keys 4-7. STEP is four elements in bytes.
#define QK4X8(LOAD, STEP) \
	LEAQ (R8)(R8*2), R12   \
	LEAQ (R9)(R9*2), R15   \
block:                     \
	ZERO8                  \
	MOVQ DI, R11           \
	LEAQ (DI)(R8*4), R14   \
	MOVQ SI, R13           \
	MOVQ AX, CX            \
dim:                       \
	LOAD(R11)              \
	WIDEN4X4               \
	QK4FOLD(Y0, Y1, Y2, Y3) \
	LOAD(R14)              \
	WIDEN4X4               \
	QK4FOLD(Y4, Y5, Y6, Y7) \
	ADDQ $STEP, R11        \
	ADDQ $STEP, R14        \
	ADDQ $32, R13          \
	DECQ CX                \
	JNZ  dim               \
	NARROW8                \
	LEAQ (BX)(BX*2), CX    \
	VMOVUPS X0, (DX)       \
	VMOVUPS X4, 16(DX)     \
	VMOVUPS X1, (DX)(BX*1) \
	VMOVUPS X5, 16(DX)(BX*1) \
	VMOVUPS X2, (DX)(BX*2) \
	VMOVUPS X6, 16(DX)(BX*2) \
	VMOVUPS X3, (DX)(CX*1) \
	VMOVUPS X7, 16(DX)(CX*1) \
	ADDQ $32, DX           \
	LEAQ (DI)(R8*8), DI    \
	DECQ R10               \
	JNZ  block

// QK2X16 is the two-row, sixteen-key loop: Y0,Y1 hold keys 0-3 of rows 0 and 1, Y2,Y3 keys 4-7, and so on. SI is k4, R13 the query.
#define QK2X16(LOAD, STEP) \
	LEAQ (R8)(R8*2), R12   \
block:                     \
	ZERO8                  \
	MOVQ DI, R11           \
	LEAQ (DI)(R8*4), R14   \
	LEAQ (DI)(R8*8), R15   \
	LEAQ (R14)(R8*8), AX   \
	MOVQ SI, CX            \
dim:                       \
	LOAD(R11)              \
	WIDEN4X4               \
	QK2FOLD(Y0, Y1)        \
	LOAD(R14)              \
	WIDEN4X4               \
	QK2FOLD(Y2, Y3)        \
	LOAD(R15)              \
	WIDEN4X4               \
	QK2FOLD(Y4, Y5)        \
	LOAD(AX)               \
	WIDEN4X4               \
	QK2FOLD(Y6, Y7)        \
	ADDQ $STEP, R11        \
	ADDQ $STEP, R14        \
	ADDQ $STEP, R15        \
	ADDQ $STEP, AX         \
	ADDQ $32, R13          \
	DECQ CX                \
	JNZ  dim               \
	NARROW8                \
	VMOVUPS X0, (DX)       \
	VMOVUPS X2, 16(DX)     \
	VMOVUPS X4, 32(DX)     \
	VMOVUPS X6, 48(DX)     \
	VMOVUPS X1, (DX)(BX*1) \
	VMOVUPS X3, 16(DX)(BX*1) \
	VMOVUPS X5, 32(DX)(BX*1) \
	VMOVUPS X7, 48(DX)(BX*1) \
	ADDQ $64, DX           \
	MOVQ SI, CX            \
	SHLQ $5, CX            \
	SUBQ CX, R13           \
	LEAQ (DI)(R8*8), DI    \
	LEAQ (DI)(R8*8), DI    \
	DECQ R10               \
	JNZ  block

// func qkAcc64Rows4AVX8(q *float64, qStrideBytes int, rows *float32, rowStrideBytes int, k4 int, nBlocks int, dst *float32, dstStrideBytes int)
TEXT ·qkAcc64Rows4AVX8(SB), NOSPLIT, $0-64
	MOVQ q+0(FP), SI
	MOVQ qStrideBytes+8(FP), R9
	MOVQ rows+16(FP), DI
	MOVQ rowStrideBytes+24(FP), R8
	MOVQ k4+32(FP), AX
	MOVQ nBlocks+40(FP), R10
	MOVQ dst+48(FP), DX
	MOVQ dstStrideBytes+56(FP), BX
	QK4X8(LOADF32, 16)
	VZEROUPPER
	RET

// func qkAcc64Rows4AVX8F16(q *float64, qStrideBytes int, rows *uint16, rowStrideBytes int, k4 int, nBlocks int, dst *float32, dstStrideBytes int)
TEXT ·qkAcc64Rows4AVX8F16(SB), NOSPLIT, $0-64
	MOVQ q+0(FP), SI
	MOVQ qStrideBytes+8(FP), R9
	MOVQ rows+16(FP), DI
	MOVQ rowStrideBytes+24(FP), R8
	MOVQ k4+32(FP), AX
	MOVQ nBlocks+40(FP), R10
	MOVQ dst+48(FP), DX
	MOVQ dstStrideBytes+56(FP), BX
	QK4X8(LOADF16, 8)
	VZEROUPPER
	RET

// func qkAcc64Rows2AVX16(q *float64, qStrideBytes int, rows *float32, rowStrideBytes int, k4 int, nBlocks int, dst *float32, dstStrideBytes int)
TEXT ·qkAcc64Rows2AVX16(SB), NOSPLIT, $0-64
	MOVQ q+0(FP), R13
	MOVQ qStrideBytes+8(FP), R9
	MOVQ rows+16(FP), DI
	MOVQ rowStrideBytes+24(FP), R8
	MOVQ k4+32(FP), SI
	MOVQ nBlocks+40(FP), R10
	MOVQ dst+48(FP), DX
	MOVQ dstStrideBytes+56(FP), BX
	QK2X16(LOADF32, 16)
	VZEROUPPER
	RET

// func qkAcc64Rows2AVX16F16(q *float64, qStrideBytes int, rows *uint16, rowStrideBytes int, k4 int, nBlocks int, dst *float32, dstStrideBytes int)
TEXT ·qkAcc64Rows2AVX16F16(SB), NOSPLIT, $0-64
	MOVQ q+0(FP), R13
	MOVQ qStrideBytes+8(FP), R9
	MOVQ rows+16(FP), DI
	MOVQ rowStrideBytes+24(FP), R8
	MOVQ k4+32(FP), SI
	MOVQ nBlocks+40(FP), R10
	MOVQ dst+48(FP), DX
	MOVQ dstStrideBytes+56(FP), BX
	QK2X16(LOADF16, 8)
	VZEROUPPER
	RET

// VALSF32 and VALSF16 widen the four values OFF elements past DI into Y (X its low half).
#define VALSF32(OFF, X, Y) \
	VCVTPS2PD (4*OFF)(DI), Y

#define VALSF16(OFF, X, Y) \
	VCVTPH2PS (2*OFF)(DI), X \
	VCVTPS2PD X, Y

// AV4X8 folds one key at a time into four rows' eight sums, Y0,Y1 for row 0 to Y6,Y7 for row 3. The rows' scores are at SI, R9 apart.
#define AV4X8(VALS) \
	LEAQ (R9)(R9*2), R15    \
	LEAQ (BX)(BX*2), R12    \
	VMOVUPD (DX), Y0        \
	VMOVUPD 32(DX), Y1      \
	VMOVUPD (DX)(BX*1), Y2  \
	VMOVUPD 32(DX)(BX*1), Y3 \
	VMOVUPD (DX)(BX*2), Y4  \
	VMOVUPD 32(DX)(BX*2), Y5 \
	VMOVUPD (DX)(R12*1), Y6 \
	VMOVUPD 32(DX)(R12*1), Y7 \
key:                        \
	VALS(0, X8, Y8)         \
	VALS(4, X9, Y9)         \
	VBROADCASTSD (SI), Y12  \
	VBROADCASTSD (SI)(R9*1), Y13 \
	VBROADCASTSD (SI)(R9*2), Y14 \
	VBROADCASTSD (SI)(R15*1), Y15 \
	VFMADD231PD Y8, Y12, Y0 \
	VFMADD231PD Y9, Y12, Y1 \
	VFMADD231PD Y8, Y13, Y2 \
	VFMADD231PD Y9, Y13, Y3 \
	VFMADD231PD Y8, Y14, Y4 \
	VFMADD231PD Y9, Y14, Y5 \
	VFMADD231PD Y8, Y15, Y6 \
	VFMADD231PD Y9, Y15, Y7 \
	ADDQ R8, DI             \
	ADDQ $8, SI             \
	DECQ CX                 \
	JNZ  key                \
	VMOVUPD Y0, (DX)        \
	VMOVUPD Y1, 32(DX)      \
	VMOVUPD Y2, (DX)(BX*1)  \
	VMOVUPD Y3, 32(DX)(BX*1) \
	VMOVUPD Y4, (DX)(BX*2)  \
	VMOVUPD Y5, 32(DX)(BX*2) \
	VMOVUPD Y6, (DX)(R12*1) \
	VMOVUPD Y7, 32(DX)(R12*1)

// AV2X16 folds one key at a time into two rows' sixteen sums, Y0..Y3 for row 0 and Y4..Y7 for row 1.
#define AV2X16(VALS) \
	VMOVUPD (DX), Y0         \
	VMOVUPD 32(DX), Y1       \
	VMOVUPD 64(DX), Y2       \
	VMOVUPD 96(DX), Y3       \
	VMOVUPD (DX)(BX*1), Y4   \
	VMOVUPD 32(DX)(BX*1), Y5 \
	VMOVUPD 64(DX)(BX*1), Y6 \
	VMOVUPD 96(DX)(BX*1), Y7 \
key:                         \
	VALS(0, X8, Y8)          \
	VALS(4, X9, Y9)          \
	VALS(8, X10, Y10)        \
	VALS(12, X11, Y11)       \
	VBROADCASTSD (SI), Y12   \
	VBROADCASTSD (SI)(R9*1), Y13 \
	VFMADD231PD Y8, Y12, Y0  \
	VFMADD231PD Y9, Y12, Y1  \
	VFMADD231PD Y10, Y12, Y2 \
	VFMADD231PD Y11, Y12, Y3 \
	VFMADD231PD Y8, Y13, Y4  \
	VFMADD231PD Y9, Y13, Y5  \
	VFMADD231PD Y10, Y13, Y6 \
	VFMADD231PD Y11, Y13, Y7 \
	ADDQ R8, DI              \
	ADDQ $8, SI              \
	DECQ CX                  \
	JNZ  key                 \
	VMOVUPD Y0, (DX)         \
	VMOVUPD Y1, 32(DX)       \
	VMOVUPD Y2, 64(DX)       \
	VMOVUPD Y3, 96(DX)       \
	VMOVUPD Y4, (DX)(BX*1)   \
	VMOVUPD Y5, 32(DX)(BX*1) \
	VMOVUPD Y6, 64(DX)(BX*1) \
	VMOVUPD Y7, 96(DX)(BX*1)

// func avAcc64Rows4AVX8(w *float64, wStrideBytes int, vals *float32, nKeys int, rowStrideBytes int, acc *float64, accStrideBytes int)
TEXT ·avAcc64Rows4AVX8(SB), NOSPLIT, $0-56
	MOVQ w+0(FP), SI
	MOVQ wStrideBytes+8(FP), R9
	MOVQ vals+16(FP), DI
	MOVQ nKeys+24(FP), CX
	MOVQ rowStrideBytes+32(FP), R8
	MOVQ acc+40(FP), DX
	MOVQ accStrideBytes+48(FP), BX
	AV4X8(VALSF32)
	VZEROUPPER
	RET

// func avAcc64Rows4AVX8F16(w *float64, wStrideBytes int, vals *uint16, nKeys int, rowStrideBytes int, acc *float64, accStrideBytes int)
TEXT ·avAcc64Rows4AVX8F16(SB), NOSPLIT, $0-56
	MOVQ w+0(FP), SI
	MOVQ wStrideBytes+8(FP), R9
	MOVQ vals+16(FP), DI
	MOVQ nKeys+24(FP), CX
	MOVQ rowStrideBytes+32(FP), R8
	MOVQ acc+40(FP), DX
	MOVQ accStrideBytes+48(FP), BX
	AV4X8(VALSF16)
	VZEROUPPER
	RET

// func avAcc64Rows2AVX16(w *float64, wStrideBytes int, vals *float32, nKeys int, rowStrideBytes int, acc *float64, accStrideBytes int)
TEXT ·avAcc64Rows2AVX16(SB), NOSPLIT, $0-56
	MOVQ w+0(FP), SI
	MOVQ wStrideBytes+8(FP), R9
	MOVQ vals+16(FP), DI
	MOVQ nKeys+24(FP), CX
	MOVQ rowStrideBytes+32(FP), R8
	MOVQ acc+40(FP), DX
	MOVQ accStrideBytes+48(FP), BX
	AV2X16(VALSF32)
	VZEROUPPER
	RET

// func avAcc64Rows2AVX16F16(w *float64, wStrideBytes int, vals *uint16, nKeys int, rowStrideBytes int, acc *float64, accStrideBytes int)
TEXT ·avAcc64Rows2AVX16F16(SB), NOSPLIT, $0-56
	MOVQ w+0(FP), SI
	MOVQ wStrideBytes+8(FP), R9
	MOVQ vals+16(FP), DI
	MOVQ nKeys+24(FP), CX
	MOVQ rowStrideBytes+32(FP), R8
	MOVQ acc+40(FP), DX
	MOVQ accStrideBytes+48(FP), BX
	AV2X16(VALSF16)
	VZEROUPPER
	RET

// func widenF64AVX2(dst *float64, src *float32, n4 int)
TEXT ·widenF64AVX2(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n4+16(FP), CX
widen:
	VCVTPS2PD (SI), Y0
	VMOVUPD   Y0, (DI)
	ADDQ $16, SI
	ADDQ $32, DI
	DECQ CX
	JNZ  widen
	VZEROUPPER
	RET
