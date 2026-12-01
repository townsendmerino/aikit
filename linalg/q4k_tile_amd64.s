#include "textflag.h"

DATA q4ktMask0F<>+0(SB)/8, $0x0f0f0f0f0f0f0f0f
DATA q4ktMask0F<>+8(SB)/8, $0x0f0f0f0f0f0f0f0f
DATA q4ktMask0F<>+16(SB)/8, $0x0f0f0f0f0f0f0f0f
DATA q4ktMask0F<>+24(SB)/8, $0x0f0f0f0f0f0f0f0f
GLOBL q4ktMask0F<>(SB), RODATA|NOPTR, $32

DATA q4ktOnes16<>+0(SB)/8, $0x0001000100010001
DATA q4ktOnes16<>+8(SB)/8, $0x0001000100010001
DATA q4ktOnes16<>+16(SB)/8, $0x0001000100010001
DATA q4ktOnes16<>+24(SB)/8, $0x0001000100010001
GLOBL q4ktOnes16<>(SB), RODATA|NOPTR, $32

// func dotQ4KTile4RowAVX2(row *byte, aq *int8, aqStride int, aS *float32, asumf *float32, sStride int, dst *float32, nSB int)
//
// dotQ4KAVX2 for four activation rows against ONE Q4_K weight row, into dst[0..3]. aq's rows are aqStride
// bytes apart; aS's and asumf's rows sStride bytes apart.
//
// BIT-IDENTICAL BY CONSTRUCTION to dotQ4KAVX2 per row. The weight's nibble unpack and its 6-bit scale, min,
// d and dmin decode run once per super-block for the four rows. Each row's eight group sums are integers, so
// spilling its pairwise VPHADDD partials to the frame and folding them back with the same VPHADDD /
// VPERM2I128 / VPADDD tree gives the same int32s; its f32 sequence (VCVTDQ2PS, sc·aS, ·d, FMA into the row's
// accumulator, min·asumf, FNMADD by dmin, ascending super-block) and the epilogue reduce are dotQ4KAVX2's.
//
// Frame: 0..511 the 4 rows x 4 pairs of 32-byte partials; 512..535 three pointers spilled while the scalar
// scale decode borrows R8-R10.
TEXT ·dotQ4KTile4RowAVX2(SB), 0, $544-64
	// The constants load before R15 is set: a global access may clobber R15 when dynamically linking.
	VMOVDQU q4ktMask0F<>(SB), Y15
	VMOVDQU q4ktOnes16<>(SB), Y14
	MOVQ row+0(FP), SI
	MOVQ aq+8(FP), DI
	MOVQ aqStride+16(FP), R14
	MOVQ aS+24(FP), DX
	MOVQ asumf+32(FP), BX
	MOVQ sStride+40(FP), R15
	MOVQ nSB+56(FP), CX
	LEAQ (DI)(R14*2), R8  // aq row 2
	LEAQ (DX)(R15*2), R9  // aS row 2
	LEAQ (BX)(R15*2), R10 // asumf row 2
	VXORPS  Y0, Y0, Y0
	VXORPS  Y1, Y1, Y1
	VXORPS  Y2, Y2, Y2
	VXORPS  Y3, Y3, Y3
	TESTQ   CX, CX
	JLE     q4kt_done

q4kt_sb:
	// pair 0: groups 0 (low nibbles) and 1 (high nibbles)
	VMOVDQU    16(SI), Y12
	VPSRLW     $4, Y12, Y13
	VPAND      Y15, Y12, Y12
	VPAND      Y15, Y13, Y13
	VPMADDUBSW 0(DI), Y12, Y4
	VPMADDWD   Y14, Y4, Y4
	VPMADDUBSW 32(DI), Y13, Y5
	VPMADDWD   Y14, Y5, Y5
	VPHADDD    Y5, Y4, Y4
	VMOVDQU    Y4, 0(SP)
	VPMADDUBSW 0(DI)(R14*1), Y12, Y4
	VPMADDWD   Y14, Y4, Y4
	VPMADDUBSW 32(DI)(R14*1), Y13, Y5
	VPMADDWD   Y14, Y5, Y5
	VPHADDD    Y5, Y4, Y4
	VMOVDQU    Y4, 128(SP)
	VPMADDUBSW 0(R8), Y12, Y4
	VPMADDWD   Y14, Y4, Y4
	VPMADDUBSW 32(R8), Y13, Y5
	VPMADDWD   Y14, Y5, Y5
	VPHADDD    Y5, Y4, Y4
	VMOVDQU    Y4, 256(SP)
	VPMADDUBSW 0(R8)(R14*1), Y12, Y4
	VPMADDWD   Y14, Y4, Y4
	VPMADDUBSW 32(R8)(R14*1), Y13, Y5
	VPMADDWD   Y14, Y5, Y5
	VPHADDD    Y5, Y4, Y4
	VMOVDQU    Y4, 384(SP)
	// pair 1: groups 2 (low nibbles) and 3 (high nibbles)
	VMOVDQU    48(SI), Y12
	VPSRLW     $4, Y12, Y13
	VPAND      Y15, Y12, Y12
	VPAND      Y15, Y13, Y13
	VPMADDUBSW 64(DI), Y12, Y4
	VPMADDWD   Y14, Y4, Y4
	VPMADDUBSW 96(DI), Y13, Y5
	VPMADDWD   Y14, Y5, Y5
	VPHADDD    Y5, Y4, Y4
	VMOVDQU    Y4, 32(SP)
	VPMADDUBSW 64(DI)(R14*1), Y12, Y4
	VPMADDWD   Y14, Y4, Y4
	VPMADDUBSW 96(DI)(R14*1), Y13, Y5
	VPMADDWD   Y14, Y5, Y5
	VPHADDD    Y5, Y4, Y4
	VMOVDQU    Y4, 160(SP)
	VPMADDUBSW 64(R8), Y12, Y4
	VPMADDWD   Y14, Y4, Y4
	VPMADDUBSW 96(R8), Y13, Y5
	VPMADDWD   Y14, Y5, Y5
	VPHADDD    Y5, Y4, Y4
	VMOVDQU    Y4, 288(SP)
	VPMADDUBSW 64(R8)(R14*1), Y12, Y4
	VPMADDWD   Y14, Y4, Y4
	VPMADDUBSW 96(R8)(R14*1), Y13, Y5
	VPMADDWD   Y14, Y5, Y5
	VPHADDD    Y5, Y4, Y4
	VMOVDQU    Y4, 416(SP)
	// pair 2: groups 4 (low nibbles) and 5 (high nibbles)
	VMOVDQU    80(SI), Y12
	VPSRLW     $4, Y12, Y13
	VPAND      Y15, Y12, Y12
	VPAND      Y15, Y13, Y13
	VPMADDUBSW 128(DI), Y12, Y4
	VPMADDWD   Y14, Y4, Y4
	VPMADDUBSW 160(DI), Y13, Y5
	VPMADDWD   Y14, Y5, Y5
	VPHADDD    Y5, Y4, Y4
	VMOVDQU    Y4, 64(SP)
	VPMADDUBSW 128(DI)(R14*1), Y12, Y4
	VPMADDWD   Y14, Y4, Y4
	VPMADDUBSW 160(DI)(R14*1), Y13, Y5
	VPMADDWD   Y14, Y5, Y5
	VPHADDD    Y5, Y4, Y4
	VMOVDQU    Y4, 192(SP)
	VPMADDUBSW 128(R8), Y12, Y4
	VPMADDWD   Y14, Y4, Y4
	VPMADDUBSW 160(R8), Y13, Y5
	VPMADDWD   Y14, Y5, Y5
	VPHADDD    Y5, Y4, Y4
	VMOVDQU    Y4, 320(SP)
	VPMADDUBSW 128(R8)(R14*1), Y12, Y4
	VPMADDWD   Y14, Y4, Y4
	VPMADDUBSW 160(R8)(R14*1), Y13, Y5
	VPMADDWD   Y14, Y5, Y5
	VPHADDD    Y5, Y4, Y4
	VMOVDQU    Y4, 448(SP)
	// pair 3: groups 6 (low nibbles) and 7 (high nibbles)
	VMOVDQU    112(SI), Y12
	VPSRLW     $4, Y12, Y13
	VPAND      Y15, Y12, Y12
	VPAND      Y15, Y13, Y13
	VPMADDUBSW 192(DI), Y12, Y4
	VPMADDWD   Y14, Y4, Y4
	VPMADDUBSW 224(DI), Y13, Y5
	VPMADDWD   Y14, Y5, Y5
	VPHADDD    Y5, Y4, Y4
	VMOVDQU    Y4, 96(SP)
	VPMADDUBSW 192(DI)(R14*1), Y12, Y4
	VPMADDWD   Y14, Y4, Y4
	VPMADDUBSW 224(DI)(R14*1), Y13, Y5
	VPMADDWD   Y14, Y5, Y5
	VPHADDD    Y5, Y4, Y4
	VMOVDQU    Y4, 224(SP)
	VPMADDUBSW 192(R8), Y12, Y4
	VPMADDWD   Y14, Y4, Y4
	VPMADDUBSW 224(R8), Y13, Y5
	VPMADDWD   Y14, Y5, Y5
	VPHADDD    Y5, Y4, Y4
	VMOVDQU    Y4, 352(SP)
	VPMADDUBSW 192(R8)(R14*1), Y12, Y4
	VPMADDWD   Y14, Y4, Y4
	VPMADDUBSW 224(R8)(R14*1), Y13, Y5
	VPMADDWD   Y14, Y5, Y5
	VPHADDD    Y5, Y4, Y4
	VMOVDQU    Y4, 480(SP)
	// d (lane 0) and dmin (lane 1)
	VMOVD        0(SI), X8
	VCVTPH2PS    X8, X8
	VMOVSHDUP    X8, X11
	VBROADCASTSS X11, Y11
	VBROADCASTSS X8, Y8

	// 6-bit scales and mins (dotQ4KAVX2's decode), with R8-R10 spilled
	MOVQ R8, 512(SP)
	MOVQ R9, 520(SP)
	MOVQ R10, 528(SP)
	MOVL 4(SI), R8
	MOVL 8(SI), R9
	MOVL 12(SI), R10
	MOVL R8, R11
	ANDL $0x3f3f3f3f, R11 // scales 0..3
	MOVL R10, R12
	ANDL $0x0f0f0f0f, R12
	MOVL R8, AX
	SHRL $6, AX
	ANDL $0x03030303, AX
	SHLL $4, AX
	ORL  AX, R12          // scales 4..7
	MOVL R9, R13
	ANDL $0x3f3f3f3f, R13 // mins 0..3
	MOVL R10, AX
	SHRL $4, AX
	ANDL $0x0f0f0f0f, AX
	MOVL R9, R8
	SHRL $6, R8
	ANDL $0x03030303, R8
	SHLL $4, R8
	ORL  R8, AX           // mins 4..7
	SHLQ $32, R12
	ORQ  R11, R12
	SHLQ $32, AX
	ORQ  R13, AX
	VMOVQ     R12, X12
	VPMOVZXBD X12, Y12
	VCVTDQ2PS Y12, Y12
	VMOVQ     AX, X13
	VPMOVZXBD X13, Y13
	VCVTDQ2PS Y13, Y13
	MOVQ 512(SP), R8
	MOVQ 520(SP), R9
	MOVQ 528(SP), R10

	// row 0: fold its eight group sums, then dotQ4KAVX2's f32 step into Y0
	VMOVDQU    0(SP), Y4
	VPHADDD    32(SP), Y4, Y4
	VMOVDQU    64(SP), Y5
	VPHADDD    96(SP), Y5, Y5
	VPERM2I128 $0x20, Y5, Y4, Y9
	VPERM2I128 $0x31, Y5, Y4, Y10
	VPADDD     Y10, Y9, Y9
	VCVTDQ2PS  Y9, Y9
	VMULPS       0(DX), Y12, Y6
	VMULPS       Y8, Y6, Y6
	VFMADD231PS  Y9, Y6, Y0
	VMULPS       0(BX), Y13, Y7
	VFNMADD231PS Y7, Y11, Y0
	// row 1: fold its eight group sums, then dotQ4KAVX2's f32 step into Y1
	VMOVDQU    128(SP), Y4
	VPHADDD    160(SP), Y4, Y4
	VMOVDQU    192(SP), Y5
	VPHADDD    224(SP), Y5, Y5
	VPERM2I128 $0x20, Y5, Y4, Y9
	VPERM2I128 $0x31, Y5, Y4, Y10
	VPADDD     Y10, Y9, Y9
	VCVTDQ2PS  Y9, Y9
	VMULPS       0(DX)(R15*1), Y12, Y6
	VMULPS       Y8, Y6, Y6
	VFMADD231PS  Y9, Y6, Y1
	VMULPS       0(BX)(R15*1), Y13, Y7
	VFNMADD231PS Y7, Y11, Y1
	// row 2: fold its eight group sums, then dotQ4KAVX2's f32 step into Y2
	VMOVDQU    256(SP), Y4
	VPHADDD    288(SP), Y4, Y4
	VMOVDQU    320(SP), Y5
	VPHADDD    352(SP), Y5, Y5
	VPERM2I128 $0x20, Y5, Y4, Y9
	VPERM2I128 $0x31, Y5, Y4, Y10
	VPADDD     Y10, Y9, Y9
	VCVTDQ2PS  Y9, Y9
	VMULPS       0(R9), Y12, Y6
	VMULPS       Y8, Y6, Y6
	VFMADD231PS  Y9, Y6, Y2
	VMULPS       0(R10), Y13, Y7
	VFNMADD231PS Y7, Y11, Y2
	// row 3: fold its eight group sums, then dotQ4KAVX2's f32 step into Y3
	VMOVDQU    384(SP), Y4
	VPHADDD    416(SP), Y4, Y4
	VMOVDQU    448(SP), Y5
	VPHADDD    480(SP), Y5, Y5
	VPERM2I128 $0x20, Y5, Y4, Y9
	VPERM2I128 $0x31, Y5, Y4, Y10
	VPADDD     Y10, Y9, Y9
	VCVTDQ2PS  Y9, Y9
	VMULPS       0(R9)(R15*1), Y12, Y6
	VMULPS       Y8, Y6, Y6
	VFMADD231PS  Y9, Y6, Y3
	VMULPS       0(R10)(R15*1), Y13, Y7
	VFNMADD231PS Y7, Y11, Y3
	ADDQ $144, SI
	ADDQ $256, DI
	ADDQ $256, R8
	ADDQ $32, DX
	ADDQ $32, R9
	ADDQ $32, BX
	ADDQ $32, R10
	DECQ CX
	JNZ  q4kt_sb

q4kt_done:
	MOVQ dst+48(FP), AX
	VEXTRACTF128 $1, Y0, X4
	VADDPS       X4, X0, X0
	VHADDPS      X0, X0, X0
	VHADDPS      X0, X0, X0
	VMOVSS       X0, 0(AX)
	VEXTRACTF128 $1, Y1, X4
	VADDPS       X4, X1, X1
	VHADDPS      X1, X1, X1
	VHADDPS      X1, X1, X1
	VMOVSS       X1, 4(AX)
	VEXTRACTF128 $1, Y2, X4
	VADDPS       X4, X2, X2
	VHADDPS      X2, X2, X2
	VHADDPS      X2, X2, X2
	VMOVSS       X2, 8(AX)
	VEXTRACTF128 $1, Y3, X4
	VADDPS       X4, X3, X3
	VHADDPS      X3, X3, X3
	VHADDPS      X3, X3, X3
	VMOVSS       X3, 12(AX)
	VZEROUPPER
	RET
