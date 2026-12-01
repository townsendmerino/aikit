//go:build amd64

#include "textflag.h"

// SKETCH (KS2 mechanism B and C, branch ks-attn-qktranspose): qkAcc64AVX16 without the per-element gather. Each key row is read four
// dims at a time (VMOVUPS xmm) and four keys' quads are transposed in registers (VUNPCKLPS/VUNPCKHPS, VMOVLHPS/VMOVHLPS), so a block's
// accumulator receives d, d+1, d+2, d+3 in ascending order: each lane is still one key's f64 chain over ascending d, the same adds as
// qkAcc64AVX16 and the Go loop, so the sums are bit-identical (products of two f32 are exact in f64; see attn_acc64_amd64.s).
// q arrives pre-widened to f64 (qw), so each d is a VBROADCASTSD load shared by the four blocks.
//
// Register map: Y8-Y11 accumulators (keys 0-3, 4-7, 8-11, 12-15), Y12-Y15 q[d..d+3], X0-X7 per-block temporaries.

#define QKT_BLOCK(base, acc) \
	VMOVUPS   (base), X0;          \
	VMOVUPS   (base)(R8*1), X1;    \
	VMOVUPS   (base)(R8*2), X2;    \
	VMOVUPS   (base)(R12*1), X3;   \
	VUNPCKLPS X1, X0, X4;          \
	VUNPCKHPS X1, X0, X5;          \
	VUNPCKLPS X3, X2, X6;          \
	VUNPCKHPS X3, X2, X7;          \
	VMOVLHPS  X6, X4, X0;          \
	VMOVHLPS  X4, X6, X1;          \
	VMOVLHPS  X7, X5, X2;          \
	VMOVHLPS  X5, X7, X3;          \
	VCVTPS2PD X0, Y0;              \
	VCVTPS2PD X1, Y1;              \
	VCVTPS2PD X2, Y2;              \
	VCVTPS2PD X3, Y3;              \
	VFMADD231PD Y12, Y0, acc;      \
	VFMADD231PD Y13, Y1, acc;      \
	VFMADD231PD Y14, Y2, acc;      \
	VFMADD231PD Y15, Y3, acc

#define QKT_QUAD(off) \
	VBROADCASTSD (off+0)(AX), Y12;  \
	VBROADCASTSD (off+8)(AX), Y13;  \
	VBROADCASTSD (off+16)(AX), Y14; \
	VBROADCASTSD (off+24)(AX), Y15

// Prefetch: disp is the distance ahead of the current line's start (256 B, four lines), less the bytes the block's
// cursor has already advanced inside the line.
#define QKT_PF4(base, disp) \
	PREFETCHT0 disp(base);        \
	PREFETCHT0 disp(base)(R8*1);  \
	PREFETCHT0 disp(base)(R8*2);  \
	PREFETCHT0 disp(base)(R12*1)

#define QKT_GROUP_SETUP \
	VXORPD Y8, Y8, Y8;         \
	VXORPD Y9, Y9, Y9;         \
	VXORPD Y10, Y10, Y10;      \
	VXORPD Y11, Y11, Y11;      \
	MOVQ   DI, R11;            \
	MOVQ   R8, BX;             \
	SHLQ   $2, BX;             \
	LEAQ   (R11)(BX*1), R13;   \
	LEAQ   (R13)(BX*1), R14;   \
	LEAQ   (R14)(BX*1), R15;   \
	MOVQ   SI, AX

#define QKT_GROUP_STORE \
	VCVTPD2PSY Y8, X0;   \
	VMOVUPS    X0, 0(DX);  \
	VCVTPD2PSY Y9, X0;   \
	VMOVUPS    X0, 16(DX); \
	VCVTPD2PSY Y10, X0;  \
	VMOVUPS    X0, 32(DX); \
	VCVTPD2PSY Y11, X0;  \
	VMOVUPS    X0, 48(DX); \
	ADDQ       $64, DX;    \
	MOVQ       R8, BX;     \
	SHLQ       $4, BX;     \
	ADDQ       BX, DI

// func qkAcc64AVX16T(qw *float64, rows *float32, rowStrideBytes int, k4 int, n16 int, dst *float32)
TEXT ·qkAcc64AVX16T(SB), NOSPLIT, $0-48
	MOVQ qw+0(FP), SI
	MOVQ rows+8(FP), DI
	MOVQ rowStrideBytes+16(FP), R8
	MOVQ k4+24(FP), R9
	MOVQ n16+32(FP), R10
	MOVQ dst+40(FP), DX
	LEAQ (R8)(R8*2), R12 // 3S
	TESTQ R10, R10
	JZ    tdone

tgroup:
	QKT_GROUP_SETUP
	MOVQ  R9, CX
	TESTQ CX, CX
	JZ    tstore

tquad:
	QKT_QUAD(0)
	QKT_BLOCK(R11, Y8)
	QKT_BLOCK(R13, Y9)
	QKT_BLOCK(R14, Y10)
	QKT_BLOCK(R15, Y11)
	ADDQ $32, AX
	ADDQ $16, R11
	ADDQ $16, R13
	ADDQ $16, R14
	ADDQ $16, R15
	DECQ CX
	JNZ  tquad

tstore:
	QKT_GROUP_STORE
	DECQ R10
	JNZ  tgroup

tdone:
	VZEROUPPER
	RET

// func qkAcc64AVX16TP(qw *float64, rows *float32, rowStrideBytes int, k16 int, n16 int, dst *float32)
//
// qkAcc64AVX16T with software prefetch (mechanism C), for K a multiple of 16 (k16 = K/16 cache lines a row). The quad loop is
// unrolled by four (one 64 B line of each row); quad i of a line prefetches block i's four rows 256 B ahead, so every row
// gets one prefetch a line. The arithmetic and its order are qkAcc64AVX16T's.
TEXT ·qkAcc64AVX16TP(SB), NOSPLIT, $0-48
	MOVQ qw+0(FP), SI
	MOVQ rows+8(FP), DI
	MOVQ rowStrideBytes+16(FP), R8
	MOVQ k16+24(FP), R9
	MOVQ n16+32(FP), R10
	MOVQ dst+40(FP), DX
	LEAQ (R8)(R8*2), R12
	TESTQ R10, R10
	JZ    pdone

pgroup:
	QKT_GROUP_SETUP
	MOVQ  R9, CX
	TESTQ CX, CX
	JZ    pstore

pline:
	QKT_PF4(R11, 256)
	QKT_QUAD(0)
	QKT_BLOCK(R11, Y8)
	QKT_BLOCK(R13, Y9)
	QKT_BLOCK(R14, Y10)
	QKT_BLOCK(R15, Y11)
	ADDQ $16, R11
	ADDQ $16, R13
	ADDQ $16, R14
	ADDQ $16, R15

	QKT_PF4(R13, 240)
	QKT_QUAD(32)
	QKT_BLOCK(R11, Y8)
	QKT_BLOCK(R13, Y9)
	QKT_BLOCK(R14, Y10)
	QKT_BLOCK(R15, Y11)
	ADDQ $16, R11
	ADDQ $16, R13
	ADDQ $16, R14
	ADDQ $16, R15

	QKT_PF4(R14, 224)
	QKT_QUAD(64)
	QKT_BLOCK(R11, Y8)
	QKT_BLOCK(R13, Y9)
	QKT_BLOCK(R14, Y10)
	QKT_BLOCK(R15, Y11)
	ADDQ $16, R11
	ADDQ $16, R13
	ADDQ $16, R14
	ADDQ $16, R15

	QKT_PF4(R15, 208)
	QKT_QUAD(96)
	QKT_BLOCK(R11, Y8)
	QKT_BLOCK(R13, Y9)
	QKT_BLOCK(R14, Y10)
	QKT_BLOCK(R15, Y11)
	ADDQ $16, R11
	ADDQ $16, R13
	ADDQ $16, R14
	ADDQ $16, R15

	ADDQ $128, AX
	DECQ CX
	JNZ  pline

pstore:
	QKT_GROUP_STORE
	DECQ R10
	JNZ  pgroup

pdone:
	VZEROUPPER
	RET

// func qkAcc64AVX32Tiled(qw *float64, tiles *float32, k int, n32 int, dst *float32)
//
// SKETCH (KS2 mechanism D, the key-tiled layout): keys stored in tiles of 16, d-major inside a tile (tile[d][16]), so the sixteen
// keys' d-th elements are one contiguous 64 B line and QK takes AV's shape: VCVTPS2PD from memory, one FMA per four keys. Two tiles
// (32 keys, eight accumulators Y0-Y7) per group, to keep eight FMA chains in flight. Each lane is one key's chain over ascending d:
// the same sums as the Go loop. tiles points at the first tile; a tile is 64·k bytes.
TEXT ·qkAcc64AVX32Tiled(SB), NOSPLIT, $0-40
	MOVQ qw+0(FP), SI
	MOVQ tiles+8(FP), DI
	MOVQ k+16(FP), R9
	MOVQ n32+24(FP), R10
	MOVQ dst+32(FP), DX
	MOVQ R9, R11
	SHLQ $6, R11 // tile bytes = 64·k
	TESTQ R10, R10
	JZ    ddone

dgroup:
	VXORPD Y0, Y0, Y0
	VXORPD Y1, Y1, Y1
	VXORPD Y2, Y2, Y2
	VXORPD Y3, Y3, Y3
	VXORPD Y4, Y4, Y4
	VXORPD Y5, Y5, Y5
	VXORPD Y6, Y6, Y6
	VXORPD Y7, Y7, Y7
	MOVQ  DI, R12
	MOVQ  SI, AX
	MOVQ  R9, CX
	TESTQ CX, CX
	JZ    dstore

dloop:
	VBROADCASTSD (AX), Y15
	VCVTPS2PD    0(R12), Y12
	VFMADD231PD  Y15, Y12, Y0
	VCVTPS2PD    16(R12), Y13
	VFMADD231PD  Y15, Y13, Y1
	VCVTPS2PD    32(R12), Y14
	VFMADD231PD  Y15, Y14, Y2
	VCVTPS2PD    48(R12), Y12
	VFMADD231PD  Y15, Y12, Y3
	VCVTPS2PD    0(R12)(R11*1), Y13
	VFMADD231PD  Y15, Y13, Y4
	VCVTPS2PD    16(R12)(R11*1), Y14
	VFMADD231PD  Y15, Y14, Y5
	VCVTPS2PD    32(R12)(R11*1), Y12
	VFMADD231PD  Y15, Y12, Y6
	VCVTPS2PD    48(R12)(R11*1), Y13
	VFMADD231PD  Y15, Y13, Y7
	ADDQ $64, R12
	ADDQ $8, AX
	DECQ CX
	JNZ  dloop

dstore:
	VCVTPD2PSY Y0, X8
	VMOVUPS    X8, 0(DX)
	VCVTPD2PSY Y1, X8
	VMOVUPS    X8, 16(DX)
	VCVTPD2PSY Y2, X8
	VMOVUPS    X8, 32(DX)
	VCVTPD2PSY Y3, X8
	VMOVUPS    X8, 48(DX)
	VCVTPD2PSY Y4, X8
	VMOVUPS    X8, 64(DX)
	VCVTPD2PSY Y5, X8
	VMOVUPS    X8, 80(DX)
	VCVTPD2PSY Y6, X8
	VMOVUPS    X8, 96(DX)
	VCVTPD2PSY Y7, X8
	VMOVUPS    X8, 112(DX)
	ADDQ $128, DX
	LEAQ (DI)(R11*2), DI // next two tiles
	DECQ R10
	JNZ  dgroup

ddone:
	VZEROUPPER
	RET
