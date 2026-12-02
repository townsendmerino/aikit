#include "textflag.h"

DATA softmaxExpC<>+0(SB)/8, $0x3e30000000000000 // 2**-28: below it math.Exp returns 1+x
DATA softmaxExpC<>+8(SB)/8, $0x4086200000000000 // 708
DATA softmaxExpC<>+16(SB)/8, $0x3ff71547652b82fe // Log2e
DATA softmaxExpC<>+24(SB)/8, $0x3fe0000000000000 // 0.5
DATA softmaxExpC<>+32(SB)/8, $0x3fe62e42fee00000 // Ln2Hi
DATA softmaxExpC<>+40(SB)/8, $0x3dea39ef35793c76 // Ln2Lo
DATA softmaxExpC<>+48(SB)/8, $0x3e66376972bea4d0 // P5
DATA softmaxExpC<>+56(SB)/8, $0xbebbbd41c5d26bf1 // P4
DATA softmaxExpC<>+64(SB)/8, $0x3f11566aaf25de2c // P3
DATA softmaxExpC<>+72(SB)/8, $0xbf66c16c16bebd93 // P2
DATA softmaxExpC<>+80(SB)/8, $0x3fc5555555555555 // P1
DATA softmaxExpC<>+88(SB)/8, $0x4000000000000000 // 2
DATA softmaxExpC<>+96(SB)/8, $0x3ff0000000000000 // 1
DATA softmaxExpC<>+104(SB)/8, $0x8000000000000000 // sign
GLOBL softmaxExpC<>(SB), RODATA|NOPTR, $112

// func softmaxExpNEON(row *float32, n4 int, shift, sum float64) (done int, partial float64, declined bool)
//
// Blocks of four: e = exp(float64(row[s]) - shift), row[s] = float32(e), sum += e one element at a time in ascending s. exp is
// math/exp_arm64.s's main path, the same IEEE operations in the same order on two lanes at a time. Before a block is written every
// x = float64(row[s]) - shift is checked to be 0 (a row's maximum, where this path gives exactly 1, as math.Exp does) or to have |x| in
// [2**-28, 708], where math.Exp stays on that path and its result is normal. The first block that fails (a NaN fails too) ends the call.
// Most of these instructions have no Go mnemonic, so each WORD names its instruction.
TEXT ·softmaxExpNEON(SB), NOSPLIT, $0-49
	MOVD  row+0(FP), R0
	MOVD  n4+8(FP), R2
	FMOVD shift+16(FP), F30
	FMOVD sum+24(FP), F31
	MOVD  R0, R6
	MOVD  ZR, R7
	CBZ   R2, done
	MOVD  $softmaxExpC<>(SB), R3
	WORD $0x4ddfcc70 // ld1r {v16.2d}, [x3], #8
	WORD $0x4ddfcc71 // ld1r {v17.2d}, [x3], #8
	WORD $0x4ddfcc72 // ld1r {v18.2d}, [x3], #8
	WORD $0x4ddfcc73 // ld1r {v19.2d}, [x3], #8
	WORD $0x4ddfcc74 // ld1r {v20.2d}, [x3], #8
	WORD $0x4ddfcc75 // ld1r {v21.2d}, [x3], #8
	WORD $0x4ddfcc76 // ld1r {v22.2d}, [x3], #8
	WORD $0x4ddfcc77 // ld1r {v23.2d}, [x3], #8
	WORD $0x4ddfcc78 // ld1r {v24.2d}, [x3], #8
	WORD $0x4ddfcc79 // ld1r {v25.2d}, [x3], #8
	WORD $0x4ddfcc7a // ld1r {v26.2d}, [x3], #8
	WORD $0x4ddfcc7b // ld1r {v27.2d}, [x3], #8
	WORD $0x4ddfcc7c // ld1r {v28.2d}, [x3], #8
	WORD $0x4ddfcc7d // ld1r {v29.2d}, [x3], #8
	WORD $0x4e0807de // dup v30.2d, v30.d[0]

loop:
	WORD $0x3dc00000 // ldr q0, [x0]
	WORD $0x0e617801 // fcvtl v1.2d, v0.2s
	WORD $0x4e617802 // fcvtl2 v2.2d, v0.4s
	WORD $0x4efed421 // fsub v1.2d, v1.2d, v30.2d
	WORD $0x4efed442 // fsub v2.2d, v2.2d, v30.2d
	WORD $0x4ee0f823 // fabs v3.2d, v1.2d
	WORD $0x4ee0f844 // fabs v4.2d, v2.2d
	WORD $0x6e70e465 // fcmge v5.2d, v3.2d, v16.2d
	WORD $0x6e70e486 // fcmge v6.2d, v4.2d, v16.2d
	WORD $0x4ee0d827 // fcmeq v7.2d, v1.2d, #0.0
	WORD $0x4ee0d848 // fcmeq v8.2d, v2.2d, #0.0
	WORD $0x4ea71ca5 // orr v5.16b, v5.16b, v7.16b
	WORD $0x4ea81cc6 // orr v6.16b, v6.16b, v8.16b
	WORD $0x6e63e623 // fcmge v3.2d, v17.2d, v3.2d
	WORD $0x6e64e624 // fcmge v4.2d, v17.2d, v4.2d
	WORD $0x4e231ca5 // and v5.16b, v5.16b, v3.16b
	WORD $0x4e241cc6 // and v6.16b, v6.16b, v4.16b
	WORD $0x4e261ca5 // and v5.16b, v5.16b, v6.16b
	WORD $0x6eb1a8a5 // uminv s5, v5.4s
	WORD $0x1e2600a5 // fmov w5, s5
	CBZW R5, stop

	WORD $0x4e3d1c23 // and v3.16b, v1.16b, v29.16b
	WORD $0x4eb31c63 // orr v3.16b, v3.16b, v19.16b
	WORD $0x4e72cc23 // fmla v3.2d, v1.2d, v18.2d
	WORD $0x4ee1b864 // fcvtzs v4.2d, v3.2d
	WORD $0x4e61d883 // scvtf v3.2d, v4.2d
	WORD $0x4ea11c25 // mov v5.16b, v1.16b
	WORD $0x4ef4cc65 // fmls v5.2d, v3.2d, v20.2d
	WORD $0x6e75dc66 // fmul v6.2d, v3.2d, v21.2d
	WORD $0x4ee6d4a7 // fsub v7.2d, v5.2d, v6.2d
	WORD $0x6e67dce8 // fmul v8.2d, v7.2d, v7.2d
	WORD $0x4eb71ee9 // mov v9.16b, v23.16b
	WORD $0x4e76cd09 // fmla v9.2d, v8.2d, v22.2d
	WORD $0x4eb81f0a // mov v10.16b, v24.16b
	WORD $0x4e69cd0a // fmla v10.2d, v8.2d, v9.2d
	WORD $0x4eb91f29 // mov v9.16b, v25.16b
	WORD $0x4e6acd09 // fmla v9.2d, v8.2d, v10.2d
	WORD $0x4eba1f4a // mov v10.16b, v26.16b
	WORD $0x4e69cd0a // fmla v10.2d, v8.2d, v9.2d
	WORD $0x4ea71ce9 // mov v9.16b, v7.16b
	WORD $0x4eeacd09 // fmls v9.2d, v8.2d, v10.2d
	WORD $0x4ee9d76b // fsub v11.2d, v27.2d, v9.2d
	WORD $0x6e69dcec // fmul v12.2d, v7.2d, v9.2d
	WORD $0x6e6bfd8c // fdiv v12.2d, v12.2d, v11.2d
	WORD $0x4eecd4cc // fsub v12.2d, v6.2d, v12.2d
	WORD $0x4ee5d58c // fsub v12.2d, v12.2d, v5.2d
	WORD $0x4eecd78c // fsub v12.2d, v28.2d, v12.2d
	WORD $0x4f745484 // shl v4.2d, v4.2d, #52
	WORD $0x4ee4858e // add v14.2d, v12.2d, v4.2d
	WORD $0x4e3d1c43 // and v3.16b, v2.16b, v29.16b
	WORD $0x4eb31c63 // orr v3.16b, v3.16b, v19.16b
	WORD $0x4e72cc43 // fmla v3.2d, v2.2d, v18.2d
	WORD $0x4ee1b864 // fcvtzs v4.2d, v3.2d
	WORD $0x4e61d883 // scvtf v3.2d, v4.2d
	WORD $0x4ea21c45 // mov v5.16b, v2.16b
	WORD $0x4ef4cc65 // fmls v5.2d, v3.2d, v20.2d
	WORD $0x6e75dc66 // fmul v6.2d, v3.2d, v21.2d
	WORD $0x4ee6d4a7 // fsub v7.2d, v5.2d, v6.2d
	WORD $0x6e67dce8 // fmul v8.2d, v7.2d, v7.2d
	WORD $0x4eb71ee9 // mov v9.16b, v23.16b
	WORD $0x4e76cd09 // fmla v9.2d, v8.2d, v22.2d
	WORD $0x4eb81f0a // mov v10.16b, v24.16b
	WORD $0x4e69cd0a // fmla v10.2d, v8.2d, v9.2d
	WORD $0x4eb91f29 // mov v9.16b, v25.16b
	WORD $0x4e6acd09 // fmla v9.2d, v8.2d, v10.2d
	WORD $0x4eba1f4a // mov v10.16b, v26.16b
	WORD $0x4e69cd0a // fmla v10.2d, v8.2d, v9.2d
	WORD $0x4ea71ce9 // mov v9.16b, v7.16b
	WORD $0x4eeacd09 // fmls v9.2d, v8.2d, v10.2d
	WORD $0x4ee9d76b // fsub v11.2d, v27.2d, v9.2d
	WORD $0x6e69dcec // fmul v12.2d, v7.2d, v9.2d
	WORD $0x6e6bfd8c // fdiv v12.2d, v12.2d, v11.2d
	WORD $0x4eecd4cc // fsub v12.2d, v6.2d, v12.2d
	WORD $0x4ee5d58c // fsub v12.2d, v12.2d, v5.2d
	WORD $0x4eecd78c // fsub v12.2d, v28.2d, v12.2d
	WORD $0x4f745484 // shl v4.2d, v4.2d, #52
	WORD $0x4ee4858f // add v15.2d, v12.2d, v4.2d
	WORD $0x0e6169c0 // fcvtn v0.2s, v14.2d
	WORD $0x4e6169e0 // fcvtn2 v0.4s, v15.2d
	WORD $0x3c810400 // str q0, [x0], #16
	WORD $0x1e6e2bff // fadd d31, d31, d14
	WORD $0x5e1805ce // mov d14, v14.d[1]
	WORD $0x1e6e2bff // fadd d31, d31, d14
	WORD $0x1e6f2bff // fadd d31, d31, d15
	WORD $0x5e1805ef // mov d15, v15.d[1]
	WORD $0x1e6f2bff // fadd d31, d31, d15
	SUBS $1, R2, R2
	BNE  loop

done:
	SUB   R6, R0, R0
	LSR   $2, R0, R0
	MOVD  R0, done+32(FP)
	FMOVD F31, partial+40(FP)
	MOVB  R7, declined+48(FP)
	RET

stop:
	MOVD $1, R7
	B    done
