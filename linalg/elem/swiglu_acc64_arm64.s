#include "textflag.h"

DATA swigluAcc64C<>+0(SB)/8, $0x3e30000000000000 // 2**-28: below it math.Exp returns 1+x
DATA swigluAcc64C<>+8(SB)/8, $0x4086200000000000 // 708
DATA swigluAcc64C<>+16(SB)/8, $0x3ff71547652b82fe // Log2e
DATA swigluAcc64C<>+24(SB)/8, $0x3fe0000000000000 // 0.5
DATA swigluAcc64C<>+32(SB)/8, $0x3fe62e42fee00000 // Ln2Hi
DATA swigluAcc64C<>+40(SB)/8, $0x3dea39ef35793c76 // Ln2Lo
DATA swigluAcc64C<>+48(SB)/8, $0x3e66376972bea4d0 // P5
DATA swigluAcc64C<>+56(SB)/8, $0xbebbbd41c5d26bf1 // P4
DATA swigluAcc64C<>+64(SB)/8, $0x3f11566aaf25de2c // P3
DATA swigluAcc64C<>+72(SB)/8, $0xbf66c16c16bebd93 // P2
DATA swigluAcc64C<>+80(SB)/8, $0x3fc5555555555555 // P1
DATA swigluAcc64C<>+88(SB)/8, $0x4000000000000000 // 2
DATA swigluAcc64C<>+96(SB)/8, $0x3ff0000000000000 // 1
DATA swigluAcc64C<>+104(SB)/8, $0x8000000000000000 // sign
GLOBL swigluAcc64C<>(SB), RODATA|NOPTR, $112

// func swigluAcc64NEON(gate, up *float32, n4 int) (done int)
//
// Blocks of four: gate[i] = float32(x / (1 + exp(-x))) * up[i], x = float64(gate[i]), in place. exp is math/exp_arm64.s's main path, the
// same IEEE operations in the same order on two lanes at a time. Before a block is written every |x| is checked to be in [2**-28, 708],
// where math.Exp stays on that path and its result is normal; the first block that fails (a NaN fails too) ends the call.
// done is the number of elements written. Most of these instructions have no Go mnemonic, so each WORD names its instruction.
TEXT ·swigluAcc64NEON(SB), NOSPLIT, $0-32
	MOVD gate+0(FP), R0
	MOVD up+8(FP), R1
	MOVD n4+16(FP), R2
	MOVD R0, R6
	CBZ  R2, done
	MOVD $swigluAcc64C<>(SB), R3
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

loop:
	WORD $0x3dc00000 // ldr q0, [x0]
	WORD $0x0e617801 // fcvtl v1.2d, v0.2s
	WORD $0x4e617802 // fcvtl2 v2.2d, v0.4s
	WORD $0x4ee0f823 // fabs v3.2d, v1.2d
	WORD $0x4ee0f844 // fabs v4.2d, v2.2d
	WORD $0x6e70e465 // fcmge v5.2d, v3.2d, v16.2d
	WORD $0x6e70e486 // fcmge v6.2d, v4.2d, v16.2d
	WORD $0x6e63e623 // fcmge v3.2d, v17.2d, v3.2d
	WORD $0x6e64e624 // fcmge v4.2d, v17.2d, v4.2d
	WORD $0x4e231ca5 // and v5.16b, v5.16b, v3.16b
	WORD $0x4e241cc6 // and v6.16b, v6.16b, v4.16b
	WORD $0x4e261ca5 // and v5.16b, v5.16b, v6.16b
	WORD $0x6eb1a8a5 // uminv s5, v5.4s
	WORD $0x1e2600a5 // fmov w5, s5
	CBZW R5, done

	WORD $0x6ee0f82d // fneg v13.2d, v1.2d
	WORD $0x4e3d1da3 // and v3.16b, v13.16b, v29.16b
	WORD $0x4eb31c63 // orr v3.16b, v3.16b, v19.16b
	WORD $0x4e72cda3 // fmla v3.2d, v13.2d, v18.2d
	WORD $0x4ee1b864 // fcvtzs v4.2d, v3.2d
	WORD $0x4e61d883 // scvtf v3.2d, v4.2d
	WORD $0x4ead1da5 // mov v5.16b, v13.16b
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
	WORD $0x4ee4858c // add v12.2d, v12.2d, v4.2d
	WORD $0x4e6cd78c // fadd v12.2d, v28.2d, v12.2d
	WORD $0x6e6cfc2e // fdiv v14.2d, v1.2d, v12.2d
	WORD $0x6ee0f84d // fneg v13.2d, v2.2d
	WORD $0x4e3d1da3 // and v3.16b, v13.16b, v29.16b
	WORD $0x4eb31c63 // orr v3.16b, v3.16b, v19.16b
	WORD $0x4e72cda3 // fmla v3.2d, v13.2d, v18.2d
	WORD $0x4ee1b864 // fcvtzs v4.2d, v3.2d
	WORD $0x4e61d883 // scvtf v3.2d, v4.2d
	WORD $0x4ead1da5 // mov v5.16b, v13.16b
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
	WORD $0x4ee4858c // add v12.2d, v12.2d, v4.2d
	WORD $0x4e6cd78c // fadd v12.2d, v28.2d, v12.2d
	WORD $0x6e6cfc4f // fdiv v15.2d, v2.2d, v12.2d
	WORD $0x0e6169ce // fcvtn v14.2s, v14.2d
	WORD $0x4e6169ee // fcvtn2 v14.4s, v15.2d
	WORD $0x3cc10420 // ldr q0, [x1], #16
	WORD $0x6e20ddce // fmul v14.4s, v14.4s, v0.4s
	WORD $0x3c81040e // str q14, [x0], #16
	SUBS $1, R2, R2
	BNE  loop

done:
	SUB  R6, R0, R0
	LSR  $2, R0, R0
	MOVD R0, done+24(FP)
	RET
