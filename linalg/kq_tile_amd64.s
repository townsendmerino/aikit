#include "textflag.h"

DATA kqMask0F<>+0(SB)/8, $0x0f0f0f0f0f0f0f0f
DATA kqMask0F<>+8(SB)/8, $0x0f0f0f0f0f0f0f0f
DATA kqMask0F<>+16(SB)/8, $0x0f0f0f0f0f0f0f0f
DATA kqMask0F<>+24(SB)/8, $0x0f0f0f0f0f0f0f0f
GLOBL kqMask0F<>(SB), RODATA|NOPTR, $32

DATA kqMask01<>+0(SB)/8, $0x0101010101010101
DATA kqMask01<>+8(SB)/8, $0x0101010101010101
DATA kqMask01<>+16(SB)/8, $0x0101010101010101
DATA kqMask01<>+24(SB)/8, $0x0101010101010101
GLOBL kqMask01<>(SB), RODATA|NOPTR, $32

DATA kqOnes16<>+0(SB)/8, $0x0001000100010001
DATA kqOnes16<>+8(SB)/8, $0x0001000100010001
DATA kqOnes16<>+16(SB)/8, $0x0001000100010001
DATA kqOnes16<>+24(SB)/8, $0x0001000100010001
GLOBL kqOnes16<>(SB), RODATA|NOPTR, $32

DATA kqShuf0<>+0(SB)/8, $0x0302010003020100
DATA kqShuf0<>+8(SB)/8, $0x0302010003020100
DATA kqShuf0<>+16(SB)/8, $0x0302010003020100
DATA kqShuf0<>+24(SB)/8, $0x0302010003020100
GLOBL kqShuf0<>(SB), RODATA|NOPTR, $32

DATA kqShuf1<>+0(SB)/8, $0x0706050407060504
DATA kqShuf1<>+8(SB)/8, $0x0706050407060504
DATA kqShuf1<>+16(SB)/8, $0x0706050407060504
DATA kqShuf1<>+24(SB)/8, $0x0706050407060504
GLOBL kqShuf1<>(SB), RODATA|NOPTR, $32

DATA kqShuf2<>+0(SB)/8, $0x0b0a09080b0a0908
DATA kqShuf2<>+8(SB)/8, $0x0b0a09080b0a0908
DATA kqShuf2<>+16(SB)/8, $0x0b0a09080b0a0908
DATA kqShuf2<>+24(SB)/8, $0x0b0a09080b0a0908
GLOBL kqShuf2<>(SB), RODATA|NOPTR, $32

DATA kqShuf3<>+0(SB)/8, $0x0f0e0d0c0f0e0d0c
DATA kqShuf3<>+8(SB)/8, $0x0f0e0d0c0f0e0d0c
DATA kqShuf3<>+16(SB)/8, $0x0f0e0d0c0f0e0d0c
DATA kqShuf3<>+24(SB)/8, $0x0f0e0d0c0f0e0d0c
GLOBL kqShuf3<>(SB), RODATA|NOPTR, $32

// func q4kTile4AVX2(w *byte, aq *int8, aS *float32, asumf *float32, rowStride int, nSB int, dst *float32, dstStride int)
//
// One Q4_K weight row (nSB super-blocks of 144 bytes) against four per-32 int8 activation rows held interleaved
// (kqInterleave4: group G's 128 bytes are four vectors j = 0..3, each [rows 0-3, quad j | rows 0-3, quad j+4] of 4 bytes),
// writing row r's output to dst + r·dstStride. aS and asumf are row 0's, the next rows rowStride bytes on.
// Per group, VPSHUFB broadcasts the weight's quad j (low half) and j+4 (high half) to the four rows, the four
// VPMADDUBSW results add as int16 (≤ 4·2·15·127, no saturation), and one VPMADDWD by ones leaves dword i = row i's
// sum over the group's first 16 bytes and dword 4+i over its last 16. Groups g and g+4 pair by VPERM2I128 and add,
// and a 4×4 dword transpose gives each row its eight group sums in lane order. From there each row runs
// dotQ4KAVX2's f32 sequence and epilogue exactly, so every output is that kernel's bits.
TEXT ·q4kTile4AVX2(SB), NOSPLIT, $0-64
	MOVQ w+0(FP), SI
	MOVQ aq+8(FP), DI
	MOVQ aS+16(FP), DX
	MOVQ asumf+24(FP), BX
	MOVQ rowStride+32(FP), R13
	MOVQ nSB+40(FP), CX
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	TESTQ  CX, CX
	JLE    q4kt_done

q4kt_sb:
	// groups 0, 1 (qs chunk 0) and 4, 5 (chunk 2): U0 = (0, 4), U1 = (1, 5)
	VMOVDQU    16(SI), Y8
	VMOVDQU    80(SI), Y9
	VPAND      kqMask0F<>(SB), Y8, Y12
	VPSHUFB    kqShuf0<>(SB), Y12, Y10
	VPMADDUBSW 0(DI), Y10, Y13
	VPSHUFB    kqShuf1<>(SB), Y12, Y10
	VPMADDUBSW 32(DI), Y10, Y11
	VPADDW     Y11, Y13, Y13
	VPSHUFB    kqShuf2<>(SB), Y12, Y10
	VPMADDUBSW 64(DI), Y10, Y11
	VPADDW     Y11, Y13, Y13
	VPSHUFB    kqShuf3<>(SB), Y12, Y10
	VPMADDUBSW 96(DI), Y10, Y11
	VPADDW     Y11, Y13, Y13
	VPMADDWD   kqOnes16<>(SB), Y13, Y13
	VPAND      kqMask0F<>(SB), Y9, Y12
	VPSHUFB    kqShuf0<>(SB), Y12, Y10
	VPMADDUBSW 512(DI), Y10, Y14
	VPSHUFB    kqShuf1<>(SB), Y12, Y10
	VPMADDUBSW 544(DI), Y10, Y11
	VPADDW     Y11, Y14, Y14
	VPSHUFB    kqShuf2<>(SB), Y12, Y10
	VPMADDUBSW 576(DI), Y10, Y11
	VPADDW     Y11, Y14, Y14
	VPSHUFB    kqShuf3<>(SB), Y12, Y10
	VPMADDUBSW 608(DI), Y10, Y11
	VPADDW     Y11, Y14, Y14
	VPMADDWD   kqOnes16<>(SB), Y14, Y14
	VPERM2I128 $0x20, Y14, Y13, Y4
	VPERM2I128 $0x31, Y14, Y13, Y15
	VPADDD     Y15, Y4, Y4
	VPSRLW     $4, Y8, Y12
	VPAND      kqMask0F<>(SB), Y12, Y12
	VPSHUFB    kqShuf0<>(SB), Y12, Y10
	VPMADDUBSW 128(DI), Y10, Y13
	VPSHUFB    kqShuf1<>(SB), Y12, Y10
	VPMADDUBSW 160(DI), Y10, Y11
	VPADDW     Y11, Y13, Y13
	VPSHUFB    kqShuf2<>(SB), Y12, Y10
	VPMADDUBSW 192(DI), Y10, Y11
	VPADDW     Y11, Y13, Y13
	VPSHUFB    kqShuf3<>(SB), Y12, Y10
	VPMADDUBSW 224(DI), Y10, Y11
	VPADDW     Y11, Y13, Y13
	VPMADDWD   kqOnes16<>(SB), Y13, Y13
	VPSRLW     $4, Y9, Y12
	VPAND      kqMask0F<>(SB), Y12, Y12
	VPSHUFB    kqShuf0<>(SB), Y12, Y10
	VPMADDUBSW 640(DI), Y10, Y14
	VPSHUFB    kqShuf1<>(SB), Y12, Y10
	VPMADDUBSW 672(DI), Y10, Y11
	VPADDW     Y11, Y14, Y14
	VPSHUFB    kqShuf2<>(SB), Y12, Y10
	VPMADDUBSW 704(DI), Y10, Y11
	VPADDW     Y11, Y14, Y14
	VPSHUFB    kqShuf3<>(SB), Y12, Y10
	VPMADDUBSW 736(DI), Y10, Y11
	VPADDW     Y11, Y14, Y14
	VPMADDWD   kqOnes16<>(SB), Y14, Y14
	VPERM2I128 $0x20, Y14, Y13, Y5
	VPERM2I128 $0x31, Y14, Y13, Y15
	VPADDD     Y15, Y5, Y5
	// groups 2, 3 (qs chunk 1) and 6, 7 (chunk 3): U2 = (2, 6), U3 = (3, 7)
	VMOVDQU    48(SI), Y8
	VMOVDQU    112(SI), Y9
	VPAND      kqMask0F<>(SB), Y8, Y12
	VPSHUFB    kqShuf0<>(SB), Y12, Y10
	VPMADDUBSW 256(DI), Y10, Y13
	VPSHUFB    kqShuf1<>(SB), Y12, Y10
	VPMADDUBSW 288(DI), Y10, Y11
	VPADDW     Y11, Y13, Y13
	VPSHUFB    kqShuf2<>(SB), Y12, Y10
	VPMADDUBSW 320(DI), Y10, Y11
	VPADDW     Y11, Y13, Y13
	VPSHUFB    kqShuf3<>(SB), Y12, Y10
	VPMADDUBSW 352(DI), Y10, Y11
	VPADDW     Y11, Y13, Y13
	VPMADDWD   kqOnes16<>(SB), Y13, Y13
	VPAND      kqMask0F<>(SB), Y9, Y12
	VPSHUFB    kqShuf0<>(SB), Y12, Y10
	VPMADDUBSW 768(DI), Y10, Y14
	VPSHUFB    kqShuf1<>(SB), Y12, Y10
	VPMADDUBSW 800(DI), Y10, Y11
	VPADDW     Y11, Y14, Y14
	VPSHUFB    kqShuf2<>(SB), Y12, Y10
	VPMADDUBSW 832(DI), Y10, Y11
	VPADDW     Y11, Y14, Y14
	VPSHUFB    kqShuf3<>(SB), Y12, Y10
	VPMADDUBSW 864(DI), Y10, Y11
	VPADDW     Y11, Y14, Y14
	VPMADDWD   kqOnes16<>(SB), Y14, Y14
	VPERM2I128 $0x20, Y14, Y13, Y6
	VPERM2I128 $0x31, Y14, Y13, Y15
	VPADDD     Y15, Y6, Y6
	VPSRLW     $4, Y8, Y12
	VPAND      kqMask0F<>(SB), Y12, Y12
	VPSHUFB    kqShuf0<>(SB), Y12, Y10
	VPMADDUBSW 384(DI), Y10, Y13
	VPSHUFB    kqShuf1<>(SB), Y12, Y10
	VPMADDUBSW 416(DI), Y10, Y11
	VPADDW     Y11, Y13, Y13
	VPSHUFB    kqShuf2<>(SB), Y12, Y10
	VPMADDUBSW 448(DI), Y10, Y11
	VPADDW     Y11, Y13, Y13
	VPSHUFB    kqShuf3<>(SB), Y12, Y10
	VPMADDUBSW 480(DI), Y10, Y11
	VPADDW     Y11, Y13, Y13
	VPMADDWD   kqOnes16<>(SB), Y13, Y13
	VPSRLW     $4, Y9, Y12
	VPAND      kqMask0F<>(SB), Y12, Y12
	VPSHUFB    kqShuf0<>(SB), Y12, Y10
	VPMADDUBSW 896(DI), Y10, Y14
	VPSHUFB    kqShuf1<>(SB), Y12, Y10
	VPMADDUBSW 928(DI), Y10, Y11
	VPADDW     Y11, Y14, Y14
	VPSHUFB    kqShuf2<>(SB), Y12, Y10
	VPMADDUBSW 960(DI), Y10, Y11
	VPADDW     Y11, Y14, Y14
	VPSHUFB    kqShuf3<>(SB), Y12, Y10
	VPMADDUBSW 992(DI), Y10, Y11
	VPADDW     Y11, Y14, Y14
	VPMADDWD   kqOnes16<>(SB), Y14, Y14
	VPERM2I128 $0x20, Y14, Y13, Y7
	VPERM2I128 $0x31, Y14, Y13, Y15
	VPADDD     Y15, Y7, Y7

	// 4×4 transpose: Y4..Y7 = U0..U3 = [group p, rows 0-3 | group p+4, rows 0-3] → Y4..Y7 = rows 0..3, lanes = groups 0..7
	VPUNPCKLDQ  Y5, Y4, Y8
	VPUNPCKHDQ  Y5, Y4, Y9
	VPUNPCKLDQ  Y7, Y6, Y10
	VPUNPCKHDQ  Y7, Y6, Y11
	VPUNPCKLQDQ Y10, Y8, Y4
	VPUNPCKHQDQ Y10, Y8, Y5
	VPUNPCKLQDQ Y11, Y9, Y6
	VPUNPCKHQDQ Y11, Y9, Y7
	VCVTDQ2PS   Y4, Y4
	VCVTDQ2PS   Y5, Y5
	VCVTDQ2PS   Y6, Y6
	VCVTDQ2PS   Y7, Y7

	// d and dmin into Y14 and Y15
	VMOVD        0(SI), X10
	VCVTPH2PS    X10, X10
	VBROADCASTSS X10, Y14
	VMOVSHDUP    X10, X11
	VBROADCASTSS X11, Y15

	// the 6-bit scales into Y12 and mins into Y13 (the one-row kernel's integers, in fewer registers)
	MOVL 4(SI), R8
	MOVL 12(SI), R10
	MOVL R8, R11
	ANDL $0x3f3f3f3f, R11
	MOVL R10, R12
	ANDL $0x0f0f0f0f, R12
	SHRL $6, R8
	ANDL $0x03030303, R8
	SHLL $4, R8
	ORL  R8, R12
	SHLQ $32, R12
	ORQ  R11, R12
	VMOVQ R12, X12
	MOVL 8(SI), R9
	MOVL R9, R11
	ANDL $0x3f3f3f3f, R11
	SHRL $4, R10
	ANDL $0x0f0f0f0f, R10
	SHRL $6, R9
	ANDL $0x03030303, R9
	SHLL $4, R9
	ORL  R9, R10
	SHLQ $32, R10
	ORQ  R11, R10
	VMOVQ R10, X13
	VPMOVZXBD X12, Y12
	VCVTDQ2PS Y12, Y12
	VPMOVZXBD X13, Y13
	VCVTDQ2PS Y13, Y13
	// row 0: acc += (sc·aS)·d ⊙ idot ; acc −= dmin · (m·asumf)
	VMULPS       0(DX), Y12, Y8
	VMULPS       Y14, Y8, Y8
	VFMADD231PS  Y4, Y8, Y0
	VMULPS       0(BX), Y13, Y9
	VFNMADD231PS Y9, Y15, Y0
	LEAQ (DX)(R13*1), R8
	LEAQ (BX)(R13*1), R11
	// row 1: acc += (sc·aS)·d ⊙ idot ; acc −= dmin · (m·asumf)
	VMULPS       0(R8), Y12, Y8
	VMULPS       Y14, Y8, Y8
	VFMADD231PS  Y5, Y8, Y1
	VMULPS       0(R11), Y13, Y9
	VFNMADD231PS Y9, Y15, Y1
	LEAQ (DX)(R13*2), R8
	LEAQ (BX)(R13*2), R11
	// row 2: acc += (sc·aS)·d ⊙ idot ; acc −= dmin · (m·asumf)
	VMULPS       0(R8), Y12, Y8
	VMULPS       Y14, Y8, Y8
	VFMADD231PS  Y6, Y8, Y2
	VMULPS       0(R11), Y13, Y9
	VFNMADD231PS Y9, Y15, Y2
	LEAQ (R13)(R13*2), R9
	LEAQ (DX)(R9*1), R8
	LEAQ (BX)(R9*1), R11
	// row 3: acc += (sc·aS)·d ⊙ idot ; acc −= dmin · (m·asumf)
	VMULPS       0(R8), Y12, Y8
	VMULPS       Y14, Y8, Y8
	VFMADD231PS  Y7, Y8, Y3
	VMULPS       0(R11), Y13, Y9
	VFNMADD231PS Y9, Y15, Y3

	ADDQ $144, SI
	ADDQ $1024, DI
	ADDQ $32, DX
	ADDQ $32, BX
	DECQ CX
	JNZ  q4kt_sb

q4kt_done:
	MOVQ dst+48(FP), DI
	MOVQ dstStride+56(FP), R13
	VEXTRACTF128 $1, Y0, X8
	VADDPS       X8, X0, X0
	VHADDPS      X0, X0, X0
	VHADDPS      X0, X0, X0
	VMOVSS       X0, 0(DI)
	ADDQ         R13, DI
	VEXTRACTF128 $1, Y1, X8
	VADDPS       X8, X1, X1
	VHADDPS      X1, X1, X1
	VHADDPS      X1, X1, X1
	VMOVSS       X1, 0(DI)
	ADDQ         R13, DI
	VEXTRACTF128 $1, Y2, X8
	VADDPS       X8, X2, X2
	VHADDPS      X2, X2, X2
	VHADDPS      X2, X2, X2
	VMOVSS       X2, 0(DI)
	ADDQ         R13, DI
	VEXTRACTF128 $1, Y3, X8
	VADDPS       X8, X3, X3
	VHADDPS      X3, X3, X3
	VHADDPS      X3, X3, X3
	VMOVSS       X3, 0(DI)
	VZEROUPPER
	RET

// func q5kTile4AVX2(w *byte, aq *int8, aS *float32, asumf *float32, rowStride int, nSB int, dst *float32, dstStride int)
//
// q4kTile4AVX2 for one Q5_K weight row (nSB super-blocks of 176 bytes): group g's codes take bit g of qh as their bit 4
// (codes ≤ 31, so the four int16 VPMADDUBSW sums stay ≤ 4·2·31·127 = 31,496). The rest, and the f32 sequence, which
// is dotQ5KAVX2's, are q4kTile4AVX2's.
TEXT ·q5kTile4AVX2(SB), NOSPLIT, $0-64
	MOVQ w+0(FP), SI
	MOVQ aq+8(FP), DI
	MOVQ aS+16(FP), DX
	MOVQ asumf+24(FP), BX
	MOVQ rowStride+32(FP), R13
	MOVQ nSB+40(FP), CX
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	TESTQ  CX, CX
	JLE    q5kt_done

q5kt_sb:
	// groups 0, 1 (qs chunk 0) and 4, 5 (chunk 2): U0 = (0, 4), U1 = (1, 5)
	VMOVDQU    48(SI), Y8
	VMOVDQU    112(SI), Y9
	VPAND      kqMask0F<>(SB), Y8, Y12
	VMOVDQU    16(SI), Y15
	VPAND      kqMask01<>(SB), Y15, Y15
	VPSLLW     $4, Y15, Y15
	VPOR       Y15, Y12, Y12
	VPSHUFB    kqShuf0<>(SB), Y12, Y10
	VPMADDUBSW 0(DI), Y10, Y13
	VPSHUFB    kqShuf1<>(SB), Y12, Y10
	VPMADDUBSW 32(DI), Y10, Y11
	VPADDW     Y11, Y13, Y13
	VPSHUFB    kqShuf2<>(SB), Y12, Y10
	VPMADDUBSW 64(DI), Y10, Y11
	VPADDW     Y11, Y13, Y13
	VPSHUFB    kqShuf3<>(SB), Y12, Y10
	VPMADDUBSW 96(DI), Y10, Y11
	VPADDW     Y11, Y13, Y13
	VPMADDWD   kqOnes16<>(SB), Y13, Y13
	VPAND      kqMask0F<>(SB), Y9, Y12
	VMOVDQU    16(SI), Y15
	VPSRLW     $4, Y15, Y15
	VPAND      kqMask01<>(SB), Y15, Y15
	VPSLLW     $4, Y15, Y15
	VPOR       Y15, Y12, Y12
	VPSHUFB    kqShuf0<>(SB), Y12, Y10
	VPMADDUBSW 512(DI), Y10, Y14
	VPSHUFB    kqShuf1<>(SB), Y12, Y10
	VPMADDUBSW 544(DI), Y10, Y11
	VPADDW     Y11, Y14, Y14
	VPSHUFB    kqShuf2<>(SB), Y12, Y10
	VPMADDUBSW 576(DI), Y10, Y11
	VPADDW     Y11, Y14, Y14
	VPSHUFB    kqShuf3<>(SB), Y12, Y10
	VPMADDUBSW 608(DI), Y10, Y11
	VPADDW     Y11, Y14, Y14
	VPMADDWD   kqOnes16<>(SB), Y14, Y14
	VPERM2I128 $0x20, Y14, Y13, Y4
	VPERM2I128 $0x31, Y14, Y13, Y15
	VPADDD     Y15, Y4, Y4
	VPSRLW     $4, Y8, Y12
	VPAND      kqMask0F<>(SB), Y12, Y12
	VMOVDQU    16(SI), Y15
	VPSRLW     $1, Y15, Y15
	VPAND      kqMask01<>(SB), Y15, Y15
	VPSLLW     $4, Y15, Y15
	VPOR       Y15, Y12, Y12
	VPSHUFB    kqShuf0<>(SB), Y12, Y10
	VPMADDUBSW 128(DI), Y10, Y13
	VPSHUFB    kqShuf1<>(SB), Y12, Y10
	VPMADDUBSW 160(DI), Y10, Y11
	VPADDW     Y11, Y13, Y13
	VPSHUFB    kqShuf2<>(SB), Y12, Y10
	VPMADDUBSW 192(DI), Y10, Y11
	VPADDW     Y11, Y13, Y13
	VPSHUFB    kqShuf3<>(SB), Y12, Y10
	VPMADDUBSW 224(DI), Y10, Y11
	VPADDW     Y11, Y13, Y13
	VPMADDWD   kqOnes16<>(SB), Y13, Y13
	VPSRLW     $4, Y9, Y12
	VPAND      kqMask0F<>(SB), Y12, Y12
	VMOVDQU    16(SI), Y15
	VPSRLW     $5, Y15, Y15
	VPAND      kqMask01<>(SB), Y15, Y15
	VPSLLW     $4, Y15, Y15
	VPOR       Y15, Y12, Y12
	VPSHUFB    kqShuf0<>(SB), Y12, Y10
	VPMADDUBSW 640(DI), Y10, Y14
	VPSHUFB    kqShuf1<>(SB), Y12, Y10
	VPMADDUBSW 672(DI), Y10, Y11
	VPADDW     Y11, Y14, Y14
	VPSHUFB    kqShuf2<>(SB), Y12, Y10
	VPMADDUBSW 704(DI), Y10, Y11
	VPADDW     Y11, Y14, Y14
	VPSHUFB    kqShuf3<>(SB), Y12, Y10
	VPMADDUBSW 736(DI), Y10, Y11
	VPADDW     Y11, Y14, Y14
	VPMADDWD   kqOnes16<>(SB), Y14, Y14
	VPERM2I128 $0x20, Y14, Y13, Y5
	VPERM2I128 $0x31, Y14, Y13, Y15
	VPADDD     Y15, Y5, Y5
	// groups 2, 3 (qs chunk 1) and 6, 7 (chunk 3): U2 = (2, 6), U3 = (3, 7)
	VMOVDQU    80(SI), Y8
	VMOVDQU    144(SI), Y9
	VPAND      kqMask0F<>(SB), Y8, Y12
	VMOVDQU    16(SI), Y15
	VPSRLW     $2, Y15, Y15
	VPAND      kqMask01<>(SB), Y15, Y15
	VPSLLW     $4, Y15, Y15
	VPOR       Y15, Y12, Y12
	VPSHUFB    kqShuf0<>(SB), Y12, Y10
	VPMADDUBSW 256(DI), Y10, Y13
	VPSHUFB    kqShuf1<>(SB), Y12, Y10
	VPMADDUBSW 288(DI), Y10, Y11
	VPADDW     Y11, Y13, Y13
	VPSHUFB    kqShuf2<>(SB), Y12, Y10
	VPMADDUBSW 320(DI), Y10, Y11
	VPADDW     Y11, Y13, Y13
	VPSHUFB    kqShuf3<>(SB), Y12, Y10
	VPMADDUBSW 352(DI), Y10, Y11
	VPADDW     Y11, Y13, Y13
	VPMADDWD   kqOnes16<>(SB), Y13, Y13
	VPAND      kqMask0F<>(SB), Y9, Y12
	VMOVDQU    16(SI), Y15
	VPSRLW     $6, Y15, Y15
	VPAND      kqMask01<>(SB), Y15, Y15
	VPSLLW     $4, Y15, Y15
	VPOR       Y15, Y12, Y12
	VPSHUFB    kqShuf0<>(SB), Y12, Y10
	VPMADDUBSW 768(DI), Y10, Y14
	VPSHUFB    kqShuf1<>(SB), Y12, Y10
	VPMADDUBSW 800(DI), Y10, Y11
	VPADDW     Y11, Y14, Y14
	VPSHUFB    kqShuf2<>(SB), Y12, Y10
	VPMADDUBSW 832(DI), Y10, Y11
	VPADDW     Y11, Y14, Y14
	VPSHUFB    kqShuf3<>(SB), Y12, Y10
	VPMADDUBSW 864(DI), Y10, Y11
	VPADDW     Y11, Y14, Y14
	VPMADDWD   kqOnes16<>(SB), Y14, Y14
	VPERM2I128 $0x20, Y14, Y13, Y6
	VPERM2I128 $0x31, Y14, Y13, Y15
	VPADDD     Y15, Y6, Y6
	VPSRLW     $4, Y8, Y12
	VPAND      kqMask0F<>(SB), Y12, Y12
	VMOVDQU    16(SI), Y15
	VPSRLW     $3, Y15, Y15
	VPAND      kqMask01<>(SB), Y15, Y15
	VPSLLW     $4, Y15, Y15
	VPOR       Y15, Y12, Y12
	VPSHUFB    kqShuf0<>(SB), Y12, Y10
	VPMADDUBSW 384(DI), Y10, Y13
	VPSHUFB    kqShuf1<>(SB), Y12, Y10
	VPMADDUBSW 416(DI), Y10, Y11
	VPADDW     Y11, Y13, Y13
	VPSHUFB    kqShuf2<>(SB), Y12, Y10
	VPMADDUBSW 448(DI), Y10, Y11
	VPADDW     Y11, Y13, Y13
	VPSHUFB    kqShuf3<>(SB), Y12, Y10
	VPMADDUBSW 480(DI), Y10, Y11
	VPADDW     Y11, Y13, Y13
	VPMADDWD   kqOnes16<>(SB), Y13, Y13
	VPSRLW     $4, Y9, Y12
	VPAND      kqMask0F<>(SB), Y12, Y12
	VMOVDQU    16(SI), Y15
	VPSRLW     $7, Y15, Y15
	VPAND      kqMask01<>(SB), Y15, Y15
	VPSLLW     $4, Y15, Y15
	VPOR       Y15, Y12, Y12
	VPSHUFB    kqShuf0<>(SB), Y12, Y10
	VPMADDUBSW 896(DI), Y10, Y14
	VPSHUFB    kqShuf1<>(SB), Y12, Y10
	VPMADDUBSW 928(DI), Y10, Y11
	VPADDW     Y11, Y14, Y14
	VPSHUFB    kqShuf2<>(SB), Y12, Y10
	VPMADDUBSW 960(DI), Y10, Y11
	VPADDW     Y11, Y14, Y14
	VPSHUFB    kqShuf3<>(SB), Y12, Y10
	VPMADDUBSW 992(DI), Y10, Y11
	VPADDW     Y11, Y14, Y14
	VPMADDWD   kqOnes16<>(SB), Y14, Y14
	VPERM2I128 $0x20, Y14, Y13, Y7
	VPERM2I128 $0x31, Y14, Y13, Y15
	VPADDD     Y15, Y7, Y7

	// 4×4 transpose: Y4..Y7 = U0..U3 = [group p, rows 0-3 | group p+4, rows 0-3] → Y4..Y7 = rows 0..3, lanes = groups 0..7
	VPUNPCKLDQ  Y5, Y4, Y8
	VPUNPCKHDQ  Y5, Y4, Y9
	VPUNPCKLDQ  Y7, Y6, Y10
	VPUNPCKHDQ  Y7, Y6, Y11
	VPUNPCKLQDQ Y10, Y8, Y4
	VPUNPCKHQDQ Y10, Y8, Y5
	VPUNPCKLQDQ Y11, Y9, Y6
	VPUNPCKHQDQ Y11, Y9, Y7
	VCVTDQ2PS   Y4, Y4
	VCVTDQ2PS   Y5, Y5
	VCVTDQ2PS   Y6, Y6
	VCVTDQ2PS   Y7, Y7

	// d and dmin into Y14 and Y15
	VMOVD        0(SI), X10
	VCVTPH2PS    X10, X10
	VBROADCASTSS X10, Y14
	VMOVSHDUP    X10, X11
	VBROADCASTSS X11, Y15

	// the 6-bit scales into Y12 and mins into Y13 (the one-row kernel's integers, in fewer registers)
	MOVL 4(SI), R8
	MOVL 12(SI), R10
	MOVL R8, R11
	ANDL $0x3f3f3f3f, R11
	MOVL R10, R12
	ANDL $0x0f0f0f0f, R12
	SHRL $6, R8
	ANDL $0x03030303, R8
	SHLL $4, R8
	ORL  R8, R12
	SHLQ $32, R12
	ORQ  R11, R12
	VMOVQ R12, X12
	MOVL 8(SI), R9
	MOVL R9, R11
	ANDL $0x3f3f3f3f, R11
	SHRL $4, R10
	ANDL $0x0f0f0f0f, R10
	SHRL $6, R9
	ANDL $0x03030303, R9
	SHLL $4, R9
	ORL  R9, R10
	SHLQ $32, R10
	ORQ  R11, R10
	VMOVQ R10, X13
	VPMOVZXBD X12, Y12
	VCVTDQ2PS Y12, Y12
	VPMOVZXBD X13, Y13
	VCVTDQ2PS Y13, Y13
	// row 0: acc += (sc·aS)·d ⊙ idot ; acc −= dmin · (m·asumf)
	VMULPS       0(DX), Y12, Y8
	VMULPS       Y14, Y8, Y8
	VFMADD231PS  Y4, Y8, Y0
	VMULPS       0(BX), Y13, Y9
	VFNMADD231PS Y9, Y15, Y0
	LEAQ (DX)(R13*1), R8
	LEAQ (BX)(R13*1), R11
	// row 1: acc += (sc·aS)·d ⊙ idot ; acc −= dmin · (m·asumf)
	VMULPS       0(R8), Y12, Y8
	VMULPS       Y14, Y8, Y8
	VFMADD231PS  Y5, Y8, Y1
	VMULPS       0(R11), Y13, Y9
	VFNMADD231PS Y9, Y15, Y1
	LEAQ (DX)(R13*2), R8
	LEAQ (BX)(R13*2), R11
	// row 2: acc += (sc·aS)·d ⊙ idot ; acc −= dmin · (m·asumf)
	VMULPS       0(R8), Y12, Y8
	VMULPS       Y14, Y8, Y8
	VFMADD231PS  Y6, Y8, Y2
	VMULPS       0(R11), Y13, Y9
	VFNMADD231PS Y9, Y15, Y2
	LEAQ (R13)(R13*2), R9
	LEAQ (DX)(R9*1), R8
	LEAQ (BX)(R9*1), R11
	// row 3: acc += (sc·aS)·d ⊙ idot ; acc −= dmin · (m·asumf)
	VMULPS       0(R8), Y12, Y8
	VMULPS       Y14, Y8, Y8
	VFMADD231PS  Y7, Y8, Y3
	VMULPS       0(R11), Y13, Y9
	VFNMADD231PS Y9, Y15, Y3

	ADDQ $176, SI
	ADDQ $1024, DI
	ADDQ $32, DX
	ADDQ $32, BX
	DECQ CX
	JNZ  q5kt_sb

q5kt_done:
	MOVQ dst+48(FP), DI
	MOVQ dstStride+56(FP), R13
	VEXTRACTF128 $1, Y0, X8
	VADDPS       X8, X0, X0
	VHADDPS      X0, X0, X0
	VHADDPS      X0, X0, X0
	VMOVSS       X0, 0(DI)
	ADDQ         R13, DI
	VEXTRACTF128 $1, Y1, X8
	VADDPS       X8, X1, X1
	VHADDPS      X1, X1, X1
	VHADDPS      X1, X1, X1
	VMOVSS       X1, 0(DI)
	ADDQ         R13, DI
	VEXTRACTF128 $1, Y2, X8
	VADDPS       X8, X2, X2
	VHADDPS      X2, X2, X2
	VHADDPS      X2, X2, X2
	VMOVSS       X2, 0(DI)
	ADDQ         R13, DI
	VEXTRACTF128 $1, Y3, X8
	VADDPS       X8, X3, X3
	VHADDPS      X3, X3, X3
	VHADDPS      X3, X3, X3
	VMOVSS       X3, 0(DI)
	VZEROUPPER
	RET
