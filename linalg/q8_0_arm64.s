//go:build arm64

#include "textflag.h"

// ARMv8.0-A AdvSIMD + ARMv8.2-A DotProd encodings without Go arm64 assembler mnemonics:
#define SDOT_4S(rd, rn, rm)  WORD $(0x4E809400 | ((rm)<<16) | ((rn)<<5) | (rd))
#define FADD_4S(rd, rn, rm)  WORD $(0x4E20D400 | ((rm)<<16) | ((rn)<<5) | (rd))
#define FMUL_4S(rd, rn, rm)  WORD $(0x6E20DC00 | ((rm)<<16) | ((rn)<<5) | (rd))
#define SCVTF_4S(rd, rn)     WORD $(0x4E21D800 | ((rn)<<5) | (rd))
#define FCVTL_4S(rd, rn)     WORD $(0x0E217800 | ((rn)<<5) | (rd))
#define EXT8_16B(rd, rn, rm) WORD $(0x6E004000 | ((rm)<<16) | ((rn)<<5) | (rd))
#define EXT4_16B(rd, rn, rm) WORD $(0x6E002000 | ((rm)<<16) | ((rn)<<5) | (rd))

// Q8_0_FOUR_GROUPS processes 4 Q8_0 blocks (136 bytes of row, 128 bytes of aq, 16 bytes of aS)
// and adds their 4 float32 terms into 4-lane accumulator VACC (0 or 1), without FMA.
#define Q8_0_FOUR_GROUPS(VACC) \
	MOVHU  (R0), R4; \
	ADD    $2, R0, R8; \
	VLD1   (R8), [V4.B16, V5.B16]; \
	VLD1.P 32(R1), [V16.B16, V17.B16]; \
	VEOR   V20.B16, V20.B16, V20.B16; \
	SDOT_4S(20, 4, 16); \
	SDOT_4S(20, 5, 17); \
	VMOV   R4, V24.H[0]; \
	\
	MOVHU  34(R0), R5; \
	ADD    $36, R0, R8; \
	VLD1   (R8), [V6.B16, V7.B16]; \
	VLD1.P 32(R1), [V18.B16, V19.B16]; \
	VEOR   V21.B16, V21.B16, V21.B16; \
	SDOT_4S(21, 6, 18); \
	SDOT_4S(21, 7, 19); \
	VMOV   R5, V24.H[1]; \
	\
	MOVHU  68(R0), R6; \
	ADD    $70, R0, R8; \
	VLD1   (R8), [V8.B16, V9.B16]; \
	VLD1.P 32(R1), [V16.B16, V17.B16]; \
	VEOR   V22.B16, V22.B16, V22.B16; \
	SDOT_4S(22, 8, 16); \
	SDOT_4S(22, 9, 17); \
	VMOV   R6, V24.H[2]; \
	\
	MOVHU  102(R0), R7; \
	ADD    $104, R0, R8; \
	VLD1   (R8), [V10.B16, V11.B16]; \
	VLD1.P 32(R1), [V18.B16, V19.B16]; \
	VEOR   V23.B16, V23.B16, V23.B16; \
	SDOT_4S(23, 10, 18); \
	SDOT_4S(23, 11, 19); \
	VMOV   R7, V24.H[3]; \
	\
	ADD    $136, R0, R0; \
	VADDP  V21.S4, V20.S4, V28.S4; \
	VADDP  V23.S4, V22.S4, V29.S4; \
	VADDP  V29.S4, V28.S4, V28.S4; \
	SCVTF_4S(28, 28); \
	FCVTL_4S(24, 24); \
	VLD1.P 16(R2), [V25.S4]; \
	FMUL_4S(25, 25, 24); \
	FMUL_4S(28, 25, 28); \
	FADD_4S(VACC, VACC, 28)

// Q8_0_TAIL_ONE processes 1 Q8_0 block and adds its float32 term into VACC.S[LANE] without
// touching any other lane (preserving -0.0 in untouched lanes).
#define Q8_0_TAIL_ONE(VACC, LANE) \
	MOVHU  (R0), R4; \
	ADD    $2, R0, R8; \
	VLD1   (R8), [V4.B16, V5.B16]; \
	ADD    $34, R0, R0; \
	VLD1.P 32(R1), [V16.B16, V17.B16]; \
	VEOR   V20.B16, V20.B16, V20.B16; \
	SDOT_4S(20, 4, 16); \
	SDOT_4S(20, 5, 17); \
	VADDP  V20.S4, V20.S4, V20.S4; \
	VADDP  V20.S4, V20.S4, V20.S4; \
	SCVTF_4S(20, 20); \
	VMOV   R4, V24.H[0]; \
	FCVTL_4S(24, 24); \
	FMOVS  (R2), F25; \
	ADD    $4, R2, R2; \
	FMULS  F24, F25, F25; \
	FMULS  F20, F25, F25; \
	VMOV   VACC.S[LANE], R5; \
	FMOVS  R5, F26; \
	FADDS  F25, F26, F26; \
	FMOVS  F26, R5; \
	VMOV   R5, VACC.S[LANE]

// func dotQ8_0SDOT(row *byte, aq *int8, aS *float32, nG int) float32
//
// Bit-identical to dotQ8_0Go: group g accumulates into lane g&7 (V0=[l0..l3], V1=[l4..l7])
// with separate FMUL + FADD (no FMA), reduced as ((l0+l4)+(l2+l6)) + ((l1+l5)+(l3+l7)).
TEXT ·dotQ8_0SDOT(SB), NOSPLIT, $0-36
	MOVD  row+0(FP), R0
	MOVD  aq+8(FP), R1
	MOVD  aS+16(FP), R2
	MOVD  nG+24(FP), R3
	VMOVI $0, V0.B16
	VMOVI $0, V1.B16
	CMP   $8, R3
	BLT   rem_check

loop8:
	Q8_0_FOUR_GROUPS(0)
	Q8_0_FOUR_GROUPS(1)
	SUB  $8, R3, R3
	CMP  $8, R3
	BGE  loop8

rem_check:
	CBZ  R3, reduce
	CMP  $4, R3
	BLT  tail_v0

	// 4..7 remaining groups: first 4 into V0, rest (0..3) into V1.
	Q8_0_FOUR_GROUPS(0)
	SUB  $4, R3, R3
	CBZ  R3, reduce

	Q8_0_TAIL_ONE(V1, 0)
	SUBS $1, R3, R3
	BEQ  reduce
	Q8_0_TAIL_ONE(V1, 1)
	SUBS $1, R3, R3
	BEQ  reduce
	Q8_0_TAIL_ONE(V1, 2)
	B    reduce

tail_v0:
	// 1..3 remaining groups into V0.
	Q8_0_TAIL_ONE(V0, 0)
	SUBS $1, R3, R3
	BEQ  reduce
	Q8_0_TAIL_ONE(V0, 1)
	SUBS $1, R3, R3
	BEQ  reduce
	Q8_0_TAIL_ONE(V0, 2)

reduce:
	// F0 = ((l0+l4)+(l2+l6)) + ((l1+l5)+(l3+l7))
	FADD_4S(0, 0, 1)
	EXT8_16B(1, 0, 0)
	FADD_4S(0, 0, 1)
	EXT4_16B(1, 0, 0)
	FADDS F1, F0, F0
	FMOVS F0, ret+32(FP)
	RET

// Q8_0_TILE_ONE_GRP loads 1 weight block at (R0 + OFF), stores its f16 d into V12.H[HSLOT],
// and computes its 4 SDOTs against aq0..aq3 (R1..R4, each post-incremented by 32) into
// V0..V3 (passed as both Vreg and numeric index).
#define Q8_0_TILE_ONE_GRP(OFF, HSLOT, VD0, D0, VD1, D1, VD2, D2, VD3, D3) \
	MOVHU  OFF(R0), R13; \
	ADD    $(OFF+2), R0, R12; \
	VLD1   (R12), [V8.B16, V9.B16]; \
	VMOV   R13, V12.H[HSLOT]; \
	VLD1.P 32(R1), [V10.B16, V11.B16]; \
	VEOR   VD0.B16, VD0.B16, VD0.B16; \
	SDOT_4S(D0, 8, 10); \
	SDOT_4S(D0, 9, 11); \
	VLD1.P 32(R2), [V10.B16, V11.B16]; \
	VEOR   VD1.B16, VD1.B16, VD1.B16; \
	SDOT_4S(D1, 8, 10); \
	SDOT_4S(D1, 9, 11); \
	VLD1.P 32(R3), [V10.B16, V11.B16]; \
	VEOR   VD2.B16, VD2.B16, VD2.B16; \
	SDOT_4S(D2, 8, 10); \
	SDOT_4S(D2, 9, 11); \
	VLD1.P 32(R4), [V10.B16, V11.B16]; \
	VEOR   VD3.B16, VD3.B16, VD3.B16; \
	SDOT_4S(D3, 8, 10); \
	SDOT_4S(D3, 9, 11)

// Q8_0_TILE_FOLD_ROW folds 4 group SDOT accumulators (VA0..VA3) for one activation row,
// multiplies by aS (from RAS, post-incremented by 16) and d (V12.4S), and adds into VACC.
#define Q8_0_TILE_FOLD_ROW(VA0, VA1, VA2, VA3, RAS, VACC) \
	VADDP  VA1.S4, VA0.S4, V13.S4; \
	VADDP  VA3.S4, VA2.S4, V14.S4; \
	VADDP  V14.S4, V13.S4, V13.S4; \
	SCVTF_4S(13, 13); \
	VLD1.P 16(RAS), [V14.S4]; \
	FMUL_4S(14, 14, 12); \
	FMUL_4S(13, 14, 13); \
	FADD_4S(VACC, VACC, 13)

// Q8_0_TILE_FOUR_GROUPS processes 4 Q8_0 blocks against 4 activation rows into VACC0..VACC3.
#define Q8_0_TILE_FOUR_GROUPS(VACC0, VACC1, VACC2, VACC3) \
	Q8_0_TILE_ONE_GRP(0,   0, V16, 16, V20, 20, V24, 24, V28, 28); \
	Q8_0_TILE_ONE_GRP(34,  1, V17, 17, V21, 21, V25, 25, V29, 29); \
	Q8_0_TILE_ONE_GRP(68,  2, V18, 18, V22, 22, V26, 26, V30, 30); \
	Q8_0_TILE_ONE_GRP(102, 3, V19, 19, V23, 23, V27, 27, V31, 31); \
	ADD      $136, R0, R0; \
	FCVTL_4S(12, 12); \
	Q8_0_TILE_FOLD_ROW(V16, V17, V18, V19, R5, VACC0); \
	Q8_0_TILE_FOLD_ROW(V20, V21, V22, V23, R6, VACC1); \
	Q8_0_TILE_FOLD_ROW(V24, V25, V26, V27, R7, VACC2); \
	Q8_0_TILE_FOLD_ROW(V28, V29, V30, V31, R9, VACC3)

// Q8_0_TILE_TAIL_ROW finishes one tail group for one activation row (RAQ, RAS) into VACC.S[LANE].
#define Q8_0_TILE_TAIL_ROW(RAQ, RAS, VACC, LANE) \
	VLD1.P 32(RAQ), [V10.B16, V11.B16]; \
	VEOR   V16.B16, V16.B16, V16.B16; \
	SDOT_4S(16, 8, 10); \
	SDOT_4S(16, 9, 11); \
	VADDP  V16.S4, V16.S4, V16.S4; \
	VADDP  V16.S4, V16.S4, V16.S4; \
	SCVTF_4S(16, 16); \
	FMOVS  (RAS), F14; \
	ADD    $4, RAS, RAS; \
	FMULS  F12, F14, F14; \
	FMULS  F16, F14, F14; \
	VMOV   VACC.S[LANE], R13; \
	FMOVS  R13, F15; \
	FADDS  F14, F15, F15; \
	FMOVS  F15, R13; \
	VMOV   R13, VACC.S[LANE]

// Q8_0_TILE_TAIL_ONE processes 1 Q8_0 block for all 4 activation rows into VACC0..VACC3 lane LANE.
#define Q8_0_TILE_TAIL_ONE(VACC0, VACC1, VACC2, VACC3, LANE) \
	MOVHU  (R0), R13; \
	ADD    $2, R0, R12; \
	VLD1   (R12), [V8.B16, V9.B16]; \
	ADD    $34, R0, R0; \
	VMOV   R13, V12.H[0]; \
	FCVTL_4S(12, 12); \
	Q8_0_TILE_TAIL_ROW(R1, R5, VACC0, LANE); \
	Q8_0_TILE_TAIL_ROW(R2, R6, VACC1, LANE); \
	Q8_0_TILE_TAIL_ROW(R3, R7, VACC2, LANE); \
	Q8_0_TILE_TAIL_ROW(R4, R9, VACC3, LANE)

// Q8_0_REDUCE_STORE reduces (VA, VB) and stores FA to OFF(R11).
#define Q8_0_REDUCE_STORE(FA, VA, VB, OFF) \
	FADD_4S(VA, VA, VB); \
	EXT8_16B(13, VA, VA); \
	FADD_4S(VA, VA, 13); \
	EXT4_16B(13, VA, VA); \
	FADDS  F13, FA, FA; \
	FMOVS  FA, OFF(R11)

// func q8_0Tile4x1SDOT(row *byte, aq *int8, aqStride int, aS *float32, aSStride int, nG int, out *float32)
//
// Four activation rows against one Q8_0 weight row; each output is bit-identical to dotQ8_0Go.
TEXT ·q8_0Tile4x1SDOT(SB), NOSPLIT, $0-56
	MOVD row+0(FP), R0
	MOVD aq+8(FP), R1
	MOVD aqStride+16(FP), R12
	ADD  R12, R1, R2
	ADD  R12, R2, R3
	ADD  R12, R3, R4

	MOVD aS+24(FP), R5
	MOVD aSStride+32(FP), R12
	LSL  $2, R12, R12 // float32 stride in bytes
	ADD  R12, R5, R6
	ADD  R12, R6, R7
	ADD  R12, R7, R9

	MOVD nG+40(FP), R10
	MOVD out+48(FP), R11

	VMOVI $0, V0.B16
	VMOVI $0, V1.B16
	VMOVI $0, V2.B16
	VMOVI $0, V3.B16
	VMOVI $0, V4.B16
	VMOVI $0, V5.B16
	VMOVI $0, V6.B16
	VMOVI $0, V7.B16

	CMP $8, R10
	BLT tile_rem_check

tile_loop8:
	Q8_0_TILE_FOUR_GROUPS(0, 2, 4, 6)
	Q8_0_TILE_FOUR_GROUPS(1, 3, 5, 7)
	SUB $8, R10, R10
	CMP $8, R10
	BGE tile_loop8

tile_rem_check:
	CBZ R10, tile_reduce
	CMP $4, R10
	BLT tile_tail_even

	// 4..7 remaining groups: first 4 into V0,V2,V4,V6, rest (0..3) into V1,V3,V5,V7.
	Q8_0_TILE_FOUR_GROUPS(0, 2, 4, 6)
	SUB $4, R10, R10
	CBZ R10, tile_reduce

	Q8_0_TILE_TAIL_ONE(V1, V3, V5, V7, 0)
	SUBS $1, R10, R10
	BEQ  tile_reduce
	Q8_0_TILE_TAIL_ONE(V1, V3, V5, V7, 1)
	SUBS $1, R10, R10
	BEQ  tile_reduce
	Q8_0_TILE_TAIL_ONE(V1, V3, V5, V7, 2)
	B    tile_reduce

tile_tail_even:
	Q8_0_TILE_TAIL_ONE(V0, V2, V4, V6, 0)
	SUBS $1, R10, R10
	BEQ  tile_reduce
	Q8_0_TILE_TAIL_ONE(V0, V2, V4, V6, 1)
	SUBS $1, R10, R10
	BEQ  tile_reduce
	Q8_0_TILE_TAIL_ONE(V0, V2, V4, V6, 2)

tile_reduce:
	Q8_0_REDUCE_STORE(F0, 0, 1, 0)
	Q8_0_REDUCE_STORE(F2, 2, 3, 4)
	Q8_0_REDUCE_STORE(F4, 4, 5, 8)
	Q8_0_REDUCE_STORE(F6, 6, 7, 12)
	RET
