#include "textflag.h"

// The Q8_0 kernels (q8_0_dot_amd64.go). A block is 34 bytes: d (f16), then 32 int8 codes q. The integer dot of one block is
// VPMADDUBSW(|q|, sign(a, q)), VPMADDWD with ones: |q| ≤ 128 is an unsigned byte and |a| ≤ 127, so a pair is at most
// 2·128·127 = 32512 and does not saturate. It is exact for every q; a must not be -128. No FMA anywhere: the float order is dotQ8_0Go's.

DATA q8_0ones<>+0(SB)/8, $0x0001000100010001
DATA q8_0ones<>+8(SB)/8, $0x0001000100010001
DATA q8_0ones<>+16(SB)/8, $0x0001000100010001
DATA q8_0ones<>+24(SB)/8, $0x0001000100010001
GLOBL q8_0ones<>(SB), RODATA|NOPTR, $32

// Q8DOT leaves block (qoff)(SI) · codes (aoff)(DI) in D as 8 int32 partial sums. Y15 is ones; T is scratch.
#define Q8DOT(qoff, aoff, D, T) \
	VMOVDQU    qoff(SI), T; \
	VMOVDQU    aoff(DI), D; \
	VPSIGNB    T, D, D; \
	VPABSB     T, T; \
	VPMADDUBSW D, T, D; \
	VPMADDWD   Y15, D, D

// func dotQ8_0AVX2(row *byte, aq *int8, aS *float32, nG int) float32
TEXT ·dotQ8_0AVX2(SB), NOSPLIT, $32-36
	MOVQ    row+0(FP), SI
	MOVQ    aq+8(FP), DI
	MOVQ    aS+16(FP), DX
	MOVQ    nG+24(FP), CX
	VMOVDQU q8_0ones<>(SB), Y15
	VXORPS  Y14, Y14, Y14       // the eight lanes
	CMPQ    CX, $8
	JLT     dot_tail

dot_loop8:
	Q8DOT(2, 0, Y0, Y8)
	Q8DOT(36, 32, Y1, Y8)
	Q8DOT(70, 64, Y2, Y8)
	Q8DOT(104, 96, Y3, Y8)
	Q8DOT(138, 128, Y4, Y8)
	Q8DOT(172, 160, Y5, Y8)
	Q8DOT(206, 192, Y6, Y8)
	Q8DOT(240, 224, Y7, Y8)
	VPHADDD    Y1, Y0, Y0
	VPHADDD    Y3, Y2, Y2
	VPHADDD    Y5, Y4, Y4
	VPHADDD    Y7, Y6, Y6
	VPHADDD    Y2, Y0, Y0       // groups 0-3, a half sum in each 128-bit lane
	VPHADDD    Y6, Y4, Y4       // groups 4-7
	VPERM2I128 $0x20, Y4, Y0, Y1
	VPERM2I128 $0x31, Y4, Y0, Y2
	VPADDD     Y2, Y1, Y1
	VCVTDQ2PS  Y1, Y1

	VMOVD     (SI), X2            // the f16 d of blocks 0-7; the first load also takes two codes, which the inserts replace
	VPINSRW   $1, 34(SI), X2, X2
	VPINSRW   $2, 68(SI), X2, X2
	VPINSRW   $3, 102(SI), X2, X2
	VPINSRW   $4, 136(SI), X2, X2
	VPINSRW   $5, 170(SI), X2, X2
	VPINSRW   $6, 204(SI), X2, X2
	VPINSRW   $7, 238(SI), X2, X2
	VCVTPH2PS X2, Y2
	VMULPS    (DX), Y2, Y2
	VMULPS    Y1, Y2, Y2
	VADDPS    Y2, Y14, Y14

	ADDQ $272, SI
	ADDQ $256, DI
	ADDQ $32, DX
	SUBQ $8, CX
	CMPQ CX, $8
	JGE  dot_loop8

dot_tail:
	TESTQ   CX, CX
	JLE     dot_reduce
	// Lanes are never -0 (they start at +0), so adding +0 to the lanes the tail does not reach leaves their bits.
	VPXOR   Y0, Y0, Y0
	VMOVDQU Y0, terms-32(SP)
	XORQ    AX, AX

dot_tail1:
	Q8DOT(2, 0, Y0, Y8)
	VEXTRACTI128 $1, Y0, X1
	VPADDD       X1, X0, X0
	VPHADDD      X0, X0, X0
	VPHADDD      X0, X0, X0
	VCVTDQ2PS    X0, X0
	MOVWLZX      (SI), BX
	VMOVD        BX, X2
	VCVTPH2PS    X2, X2
	VMULSS       (DX), X2, X2
	VMULSS       X0, X2, X2
	VMOVSS       X2, terms-32(SP)(AX*4)
	ADDQ         $34, SI
	ADDQ         $32, DI
	ADDQ         $4, DX
	INCQ         AX
	CMPQ         AX, CX
	JLT          dot_tail1
	VADDPS       terms-32(SP), Y14, Y14

dot_reduce:
	// ((l0+l4)+(l2+l6)) + ((l1+l5)+(l3+l7))
	VEXTRACTF128 $1, Y14, X1
	VADDPS       X1, X14, X0
	VMOVHLPS     X0, X0, X1
	VADDPS       X1, X0, X0
	VMOVSHDUP    X0, X1
	VADDSS       X1, X0, X0
	VZEROUPPER
	MOVSS        X0, ret+32(FP)
	RET

// Q8ROWS leaves one weight block (qoff)(SI) against the codes at AOFF of four activation rows (DI, R8, R9, R10) in S:
// rows 0-3 in each 128-bit lane, the two lanes still to be added. It uses Y8, Y9 and T1..T3.
#define Q8ROWS(qoff, aoff, S, T1, T2, T3) \
	VMOVDQU    qoff(SI), Y8; \
	VPABSB     Y8, Y9; \
	VMOVDQU    aoff(DI), S; \
	VMOVDQU    aoff(R8), T1; \
	VMOVDQU    aoff(R9), T2; \
	VMOVDQU    aoff(R10), T3; \
	VPSIGNB    Y8, S, S; \
	VPSIGNB    Y8, T1, T1; \
	VPSIGNB    Y8, T2, T2; \
	VPSIGNB    Y8, T3, T3; \
	VPMADDUBSW S, Y9, S; \
	VPMADDUBSW T1, Y9, T1; \
	VPMADDUBSW T2, Y9, T2; \
	VPMADDUBSW T3, Y9, T3; \
	VPMADDWD   Y15, S, S; \
	VPMADDWD   Y15, T1, T1; \
	VPMADDWD   Y15, T2, T2; \
	VPMADDWD   Y15, T3, T3; \
	VPHADDD    T1, S, S; \
	VPHADDD    T3, T2, T2; \
	VPHADDD    T2, S, S

// Q8PAIR adds blocks g and g+1 of the weight row against four activation rows into ACC, whose low 128 bits are lane g&7 of
// rows 0-3 and whose high 128 bits are lane (g+1)&7. soff is the offset of group g's four scales.
#define Q8PAIR(qoff, aoff, soff, ACC) \
	Q8ROWS(qoff+2, aoff, Y0, Y1, Y2, Y3); \
	Q8ROWS(qoff+36, aoff+32, Y4, Y5, Y6, Y7); \
	VPERM2I128   $0x20, Y4, Y0, Y1; \
	VPERM2I128   $0x31, Y4, Y0, Y2; \
	VPADDD       Y2, Y1, Y1; \
	VCVTDQ2PS    Y1, Y1; \
	VPBROADCASTW qoff(SI), X2; \
	VPBROADCASTW qoff+34(SI), X3; \
	VPBLENDD     $0x0C, X3, X2, X2; \
	VCVTPH2PS    X2, Y2; \
	VMULPS       soff(DX), Y2, Y2; \
	VMULPS       Y1, Y2, Y2; \
	VADDPS       Y2, ACC, ACC

// func q8_0Tile4AVX2(row *byte, aq *int8, K int, aS4 *float32, nG int, out *float32)
//
// Four activation rows (aq, K bytes apart) against one weight row; aS4 holds the four rows' scales group by group. Each of
// out[0..3] is dotQ8_0Go's bits.
TEXT ·q8_0Tile4AVX2(SB), NOSPLIT, $0-48
	MOVQ    row+0(FP), SI
	MOVQ    aq+8(FP), DI
	MOVQ    K+16(FP), AX
	MOVQ    aS4+24(FP), DX
	MOVQ    nG+32(FP), CX
	MOVQ    out+40(FP), BX
	LEAQ    (DI)(AX*1), R8
	LEAQ    (R8)(AX*1), R9
	LEAQ    (R9)(AX*1), R10
	VMOVDQU q8_0ones<>(SB), Y15
	VXORPS  Y10, Y10, Y10       // lanes 0 and 1
	VXORPS  Y11, Y11, Y11       // lanes 2 and 3
	VXORPS  Y12, Y12, Y12       // lanes 4 and 5
	VXORPS  Y13, Y13, Y13       // lanes 6 and 7
	CMPQ    CX, $8
	JLT     tile_tail

tile_loop8:
	Q8PAIR(0, 0, 0, Y10)
	Q8PAIR(68, 64, 32, Y11)
	Q8PAIR(136, 128, 64, Y12)
	Q8PAIR(204, 192, 96, Y13)
	ADDQ $272, SI
	ADDQ $256, DI
	ADDQ $256, R8
	ADDQ $256, R9
	ADDQ $256, R10
	ADDQ $128, DX
	SUBQ $8, CX
	CMPQ CX, $8
	JGE  tile_loop8

tile_tail:
	TESTQ CX, CX
	JLE   tile_reduce

	// One block at a time: its term goes to the accumulator's next 128-bit lane, and the others gain +0 (never a -0 lane).
	XORQ AX, AX

tile_tail1:
	Q8ROWS(2, 0, Y0, Y1, Y2, Y3)
	VEXTRACTI128 $1, Y0, X1
	VPADDD       X1, X0, X0
	VCVTDQ2PS    X0, X0
	VPBROADCASTW (SI), X2
	VCVTPH2PS    X2, X2
	VMULPS       (DX), X2, X2
	VMULPS       X0, X2, X2
	TESTQ        $1, AX
	JZ           tile_place
	VPERM2F128   $0x08, Y2, Y2, Y2

tile_place:
	CMPQ   AX, $2
	JGE    tile_lane2
	VADDPS Y2, Y10, Y10
	JMP    tile_next

tile_lane2:
	CMPQ   AX, $4
	JGE    tile_lane4
	VADDPS Y2, Y11, Y11
	JMP    tile_next

tile_lane4:
	CMPQ   AX, $6
	JGE    tile_lane6
	VADDPS Y2, Y12, Y12
	JMP    tile_next

tile_lane6:
	VADDPS Y2, Y13, Y13

tile_next:
	ADDQ $34, SI
	ADDQ $32, DI
	ADDQ $32, R8
	ADDQ $32, R9
	ADDQ $32, R10
	ADDQ $16, DX
	INCQ AX
	CMPQ AX, CX
	JLT  tile_tail1

tile_reduce:
	// ((l0+l4)+(l2+l6)) + ((l1+l5)+(l3+l7)), four rows at once
	VADDPS       Y12, Y10, Y10
	VADDPS       Y13, Y11, Y11
	VADDPS       Y11, Y10, Y10
	VEXTRACTF128 $1, Y10, X1
	VADDPS       X1, X10, X0
	VMOVUPS      X0, (BX)
	VZEROUPPER
	RET

// Q8COL leaves the block at qoff(R) against the codes in Y9 in D as 8 int32 partial sums. T is scratch.
#define Q8COL(qoff, R, D, T) \
	VMOVDQU    qoff(R), T; \
	VPSIGNB    T, Y9, D; \
	VPABSB     T, T; \
	VPMADDUBSW D, T, D; \
	VPMADDWD   Y15, D, D

// Q8COLS leaves block qoff of four weight rows (SI, R8, R9, R10) against the codes at aoff(DI) in S: rows 0-3 in each
// 128-bit lane, the two lanes still to be added. It uses Y8, Y9 and T1..T3.
#define Q8COLS(qoff, aoff, S, T1, T2, T3) \
	VMOVDQU aoff(DI), Y9; \
	Q8COL(qoff, SI, S, Y8); \
	Q8COL(qoff, R8, T1, Y8); \
	Q8COL(qoff, R9, T2, Y8); \
	Q8COL(qoff, R10, T3, Y8); \
	VPHADDD T1, S, S; \
	VPHADDD T3, T2, T2; \
	VPHADDD T2, S, S

// Q8COLPAIR is Q8PAIR with the weight and activation roles exchanged: blocks g and g+1 of four weight rows against one
// activation row, into ACC's two lanes.
#define Q8COLPAIR(qoff, aoff, soff, ACC) \
	Q8COLS(qoff+2, aoff, Y0, Y1, Y2, Y3); \
	Q8COLS(qoff+36, aoff+32, Y4, Y5, Y6, Y7); \
	VPERM2I128   $0x20, Y4, Y0, Y1; \
	VPERM2I128   $0x31, Y4, Y0, Y2; \
	VPADDD       Y2, Y1, Y1; \
	VCVTDQ2PS    Y1, Y1; \
	VMOVD        qoff(SI), X2; \
	VPINSRW      $1, qoff(R8), X2, X2; \
	VPINSRW      $2, qoff(R9), X2, X2; \
	VPINSRW      $3, qoff(R10), X2, X2; \
	VPINSRW      $4, qoff+34(SI), X2, X2; \
	VPINSRW      $5, qoff+34(R8), X2, X2; \
	VPINSRW      $6, qoff+34(R9), X2, X2; \
	VPINSRW      $7, qoff+34(R10), X2, X2; \
	VCVTPH2PS    X2, Y2; \
	VBROADCASTSS soff(DX), X3; \
	VBROADCASTSS soff+4(DX), X5; \
	VINSERTF128  $1, X5, Y3, Y3; \
	VMULPS       Y3, Y2, Y2; \
	VMULPS       Y1, Y2, Y2; \
	VADDPS       Y2, ACC, ACC

// func q8_0Cols4AVX2(rows *byte, rb int, aq *int8, aS *float32, nG int, out *float32)
//
// One activation row against four weight rows, rb bytes apart. Each of out[0..3] is dotQ8_0Go's bits.
TEXT ·q8_0Cols4AVX2(SB), NOSPLIT, $0-48
	MOVQ    rows+0(FP), SI
	MOVQ    rb+8(FP), AX
	MOVQ    aq+16(FP), DI
	MOVQ    aS+24(FP), DX
	MOVQ    nG+32(FP), CX
	MOVQ    out+40(FP), BX
	LEAQ    (SI)(AX*1), R8
	LEAQ    (R8)(AX*1), R9
	LEAQ    (R9)(AX*1), R10
	VMOVDQU q8_0ones<>(SB), Y15
	VXORPS  Y10, Y10, Y10       // lanes 0 and 1
	VXORPS  Y11, Y11, Y11       // lanes 2 and 3
	VXORPS  Y12, Y12, Y12       // lanes 4 and 5
	VXORPS  Y13, Y13, Y13       // lanes 6 and 7
	CMPQ    CX, $8
	JLT     cols_tail

cols_loop8:
	Q8COLPAIR(0, 0, 0, Y10)
	Q8COLPAIR(68, 64, 8, Y11)
	Q8COLPAIR(136, 128, 16, Y12)
	Q8COLPAIR(204, 192, 24, Y13)
	ADDQ $272, SI
	ADDQ $272, R8
	ADDQ $272, R9
	ADDQ $272, R10
	ADDQ $256, DI
	ADDQ $32, DX
	SUBQ $8, CX
	CMPQ CX, $8
	JGE  cols_loop8

cols_tail:
	TESTQ CX, CX
	JLE   cols_reduce
	XORQ  AX, AX

cols_tail1:
	Q8COLS(2, 0, Y0, Y1, Y2, Y3)
	VEXTRACTI128 $1, Y0, X1
	VPADDD       X1, X0, X0
	VCVTDQ2PS    X0, X0
	VMOVD        (SI), X2
	VPINSRW      $1, (R8), X2, X2
	VPINSRW      $2, (R9), X2, X2
	VPINSRW      $3, (R10), X2, X2
	VCVTPH2PS    X2, X2
	VBROADCASTSS (DX), X3
	VMULPS       X3, X2, X2
	VMULPS       X0, X2, X2
	TESTQ        $1, AX
	JZ           cols_place
	VPERM2F128   $0x08, Y2, Y2, Y2

cols_place:
	CMPQ   AX, $2
	JGE    cols_lane2
	VADDPS Y2, Y10, Y10
	JMP    cols_next

cols_lane2:
	CMPQ   AX, $4
	JGE    cols_lane4
	VADDPS Y2, Y11, Y11
	JMP    cols_next

cols_lane4:
	CMPQ   AX, $6
	JGE    cols_lane6
	VADDPS Y2, Y12, Y12
	JMP    cols_next

cols_lane6:
	VADDPS Y2, Y13, Y13

cols_next:
	ADDQ $34, SI
	ADDQ $34, R8
	ADDQ $34, R9
	ADDQ $34, R10
	ADDQ $32, DI
	ADDQ $4, DX
	INCQ AX
	CMPQ AX, CX
	JLT  cols_tail1

cols_reduce:
	VADDPS       Y12, Y10, Y10
	VADDPS       Y13, Y11, Y11
	VADDPS       Y11, Y10, Y10
	VEXTRACTF128 $1, Y10, X1
	VADDPS       X1, X10, X0
	VMOVUPS      X0, (BX)
	VZEROUPPER
	RET
