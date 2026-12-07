//go:build amd64

#include "textflag.h"

// AVX2 f64 lane-per-output ports of the acc64 attention kernels
// (docs/task-simd-audit.md S-04's open amd64 half, audit M-11). The arm64
// siblings are in attn_acc64_arm64.s and the Go kernels in matmul_av_acc64.go /
// matmul_qk_acc64.go remain the definition and the oracle.
//
// WHY FMA IS BIT-IDENTICAL HERE, which is the load-bearing part. The Go
// reference computes `acc += w * float64(v[d])` — on amd64 that is a separate
// MULSD and ADDSD, two roundings, because Go does not fuse below GOAMD64=v3.
// VFMADD231PD rounds once. Those differ IN GENERAL — but not here: w and v[d]
// both come from float32, so each has a 24-bit mantissa and their product needs
// at most 48, against float64's 53. THE PRODUCT IS EXACT, so the rounding FMA
// skips is a rounding that never happens, and fused and unfused agree bit for
// bit. This is what "exact f64 products" means in S-04's identity argument, and
// it is the reason these ports are allowed to use FMA at all.
//
// The other half of the argument is unchanged from arm64: one accumulator per
// OUTPUT, never shared, fed in the same key-ascending (resp. dim-ascending)
// order as the Go loop. Floating-point addition depends on the order of adds
// into one accumulator, not on what other accumulators do in between.

// func avAcc64AVX32(scores *float32, vals *float32, nKeys int, rowStrideBytes int, dst *float32)
//
// Folds nKeys keys of ONE 32-dim block of V into 8 YMM f64 accumulators
// (4 lanes each = 32 outputs), key-ascending, and stores the 32 sums narrowed
// to f32 at dst. vals points at the block's first dim of key 0; rows are
// rowStrideBytes apart.
//
// Per key: one broadcast of the score widened to f64, then 8×(VCVTPS2PD +
// VFMADD231PD) — 32 MACs for ~18 instructions, against the Go block's
// load+convert+multiply+add per element.
TEXT ·avAcc64AVX32(SB), NOSPLIT, $0-40
	MOVQ scores+0(FP), SI
	MOVQ vals+8(FP), DI
	MOVQ nKeys+16(FP), CX
	MOVQ rowStrideBytes+24(FP), R8
	MOVQ dst+32(FP), DX

	VXORPD Y0, Y0, Y0
	VXORPD Y1, Y1, Y1
	VXORPD Y2, Y2, Y2
	VXORPD Y3, Y3, Y3
	VXORPD Y4, Y4, Y4
	VXORPD Y5, Y5, Y5
	VXORPD Y6, Y6, Y6
	VXORPD Y7, Y7, Y7

	TESTQ CX, CX
	JZ    avstore

avloop:
	// w = float64(scores[s]) in all four lanes. Broadcast as f32 first, then
	// widen: VCVTPS2PD's 4-lane form reads 128 bits, so the four copies become
	// four identical f64.
	VBROADCASTSS (SI), X9
	VCVTPS2PD    X9, Y8

	VCVTPS2PD   0(DI), Y10
	VFMADD231PD Y10, Y8, Y0
	VCVTPS2PD   16(DI), Y11
	VFMADD231PD Y11, Y8, Y1
	VCVTPS2PD   32(DI), Y10
	VFMADD231PD Y10, Y8, Y2
	VCVTPS2PD   48(DI), Y11
	VFMADD231PD Y11, Y8, Y3
	VCVTPS2PD   64(DI), Y10
	VFMADD231PD Y10, Y8, Y4
	VCVTPS2PD   80(DI), Y11
	VFMADD231PD Y11, Y8, Y5
	VCVTPS2PD   96(DI), Y10
	VFMADD231PD Y10, Y8, Y6
	VCVTPS2PD   112(DI), Y11
	VFMADD231PD Y11, Y8, Y7

	ADDQ $4, SI
	ADDQ R8, DI
	DECQ CX
	JNZ  avloop

avstore:
	VCVTPD2PSY Y0, X9
	VMOVUPS   X9, 0(DX)
	VCVTPD2PSY Y1, X9
	VMOVUPS   X9, 16(DX)
	VCVTPD2PSY Y2, X9
	VMOVUPS   X9, 32(DX)
	VCVTPD2PSY Y3, X9
	VMOVUPS   X9, 48(DX)
	VCVTPD2PSY Y4, X9
	VMOVUPS   X9, 64(DX)
	VCVTPD2PSY Y5, X9
	VMOVUPS   X9, 80(DX)
	VCVTPD2PSY Y6, X9
	VMOVUPS   X9, 96(DX)
	VCVTPD2PSY Y7, X9
	VMOVUPS   X9, 112(DX)
	VZEROUPPER
	RET

// func qkAcc64AVX4(q *float32, rows *float32, rowStrideBytes int, k4 int, nBlocks int, dst *float32)
//
// Computes nBlocks×4 keys' dots against q (K = 4·k4 dims, taken in ascending d),
// ONE KEY PER f64 LANE, and stores them narrowed to f32 at dst. rows points at
// key 0's first dim; rows are rowStrideBytes apart.
//
// Four keys per block rather than arm64's sixteen: a YMM holds 4 f64, and this
// keeps one accumulator register per block with three temporaries, which is
// comfortable on amd64's 16 YMM. The lane-per-KEY layout means the four keys'
// dims must be gathered a lane at a time — there is no strided load — so each
// d-step is 4 scalar widens and one FMA. That still beats the Go chain, which
// pays a convert and a separate multiply and add per key per dim.
TEXT ·qkAcc64AVX4(SB), NOSPLIT, $0-48
	MOVQ q+0(FP), SI
	MOVQ rows+8(FP), DI
	MOVQ rowStrideBytes+16(FP), R8
	MOVQ k4+24(FP), R9
	MOVQ nBlocks+32(FP), R10
	MOVQ dst+40(FP), DX

	TESTQ R10, R10
	JZ    qkdone

qkblock:
	VXORPD Y0, Y0, Y0 // 4 key accumulators, one per lane

	// Row pointers for the four keys in this block.
	MOVQ DI, R11
	MOVQ DI, R12
	ADDQ R8, R12
	MOVQ R12, R13
	ADDQ R8, R13
	MOVQ R13, R14
	ADDQ R8, R14

	MOVQ SI, R15 // q cursor
	MOVQ R9, CX  // k4 groups of 4 dims
	SHLQ $2, CX  // -> dim count K = 4*k4
	TESTQ CX, CX
	JZ    qkstore

qkdim:
	// qv = float64(q[d]) in all four lanes.
	VBROADCASTSS (R15), X5
	VCVTPS2PD    X5, Y1

	// Gather the four keys' d-th element into the four lanes of Y2, in KEY
	// order (lane i = key i) so each lane accumulates exactly one key's dot.
	VMOVSS       (R11), X2
	VINSERTPS    $0x10, (R12), X2, X2
	VINSERTPS    $0x20, (R13), X2, X2
	VINSERTPS    $0x30, (R14), X2, X2
	VCVTPS2PD    X2, Y2

	VFMADD231PD Y2, Y1, Y0

	ADDQ $4, R15
	ADDQ $4, R11
	ADDQ $4, R12
	ADDQ $4, R13
	ADDQ $4, R14
	DECQ CX
	JNZ  qkdim

qkstore:
	VCVTPD2PSY Y0, X3
	VMOVUPS   X3, 0(DX)
	ADDQ      $16, DX

	// Advance to the next block of four keys.
	MOVQ R8, R11
	SHLQ $2, R11
	ADDQ R11, DI

	DECQ R10
	JNZ  qkblock

qkdone:
	VZEROUPPER
	RET

// func qkAcc64AVX16(q *float32, rows *float32, rowStrideBytes int, k4 int, n16 int, dst *float32)
//
// qkAcc64AVX4 four blocks at a time: n16×16 keys' dots against q, one key per f64 lane, and FOUR accumulators (Y0–Y3, keys 0–3,
// 4–7, 8–11, 12–15 of the group) fed in the same d step. Each lane is still one key's chain over ascending d, the same adds in the
// same order as the 4-key kernel and the Go loop, so the sums are bit-identical; what changes is that four independent FMA chains
// are in flight, where the 4-key kernel's one chain waits out the FMA latency every d. Keys g·4 .. g·4+3 of a group are read through
// base register R11/R13/R14/R15 plus 0, S, 2S and 3S (R8 = S, R12 = 3S).
TEXT ·qkAcc64AVX16(SB), NOSPLIT, $0-48
	MOVQ q+0(FP), SI
	MOVQ rows+8(FP), DI
	MOVQ rowStrideBytes+16(FP), R8
	MOVQ k4+24(FP), R9
	MOVQ n16+32(FP), R10
	MOVQ dst+40(FP), DX
	LEAQ (R8)(R8*2), R12 // 3S
	TESTQ R10, R10
	JZ    q16done

q16group:
	VXORPD Y0, Y0, Y0
	VXORPD Y1, Y1, Y1
	VXORPD Y2, Y2, Y2
	VXORPD Y3, Y3, Y3
	// Base cursors for keys 0, 4, 8 and 12 of this group: DI + g·4S.
	MOVQ DI, R11
	MOVQ R8, BX
	SHLQ $2, BX // 4S
	LEAQ (R11)(BX*1), R13
	LEAQ (R13)(BX*1), R14
	LEAQ (R14)(BX*1), R15
	MOVQ SI, AX // q cursor
	MOVQ R9, CX // k4 groups of 4 dims
	TESTQ CX, CX
	JZ    q16store

q16dim:
	VBROADCASTSS 0(AX), X4
	VCVTPS2PD    X4, Y4
	VBROADCASTSS 4(AX), X5
	VCVTPS2PD    X5, Y5
	VBROADCASTSS 8(AX), X6
	VCVTPS2PD    X6, Y6
	VBROADCASTSS 12(AX), X7
	VCVTPS2PD    X7, Y7

	// Block 0 (keys 0..3 -> Y0)
	VMOVUPS   (R11), X8
	VMOVUPS   (R11)(R8*1), X9
	VMOVUPS   (R11)(R8*2), X10
	VMOVUPS   (R11)(R12*1), X11
	VUNPCKLPS X9, X8, X12
	VUNPCKHPS X9, X8, X13
	VUNPCKLPS X11, X10, X14
	VUNPCKHPS X11, X10, X15
	VUNPCKLPD X14, X12, X8
	VUNPCKHPD X14, X12, X9
	VUNPCKLPD X15, X13, X10
	VUNPCKHPD X15, X13, X11
	VCVTPS2PD X8, Y8
	VFMADD231PD Y8, Y4, Y0
	VCVTPS2PD X9, Y9
	VFMADD231PD Y9, Y5, Y0
	VCVTPS2PD X10, Y10
	VFMADD231PD Y10, Y6, Y0
	VCVTPS2PD X11, Y11
	VFMADD231PD Y11, Y7, Y0

	// Block 1 (keys 4..7 -> Y1)
	VMOVUPS   (R13), X8
	VMOVUPS   (R13)(R8*1), X9
	VMOVUPS   (R13)(R8*2), X10
	VMOVUPS   (R13)(R12*1), X11
	VUNPCKLPS X9, X8, X12
	VUNPCKHPS X9, X8, X13
	VUNPCKLPS X11, X10, X14
	VUNPCKHPS X11, X10, X15
	VUNPCKLPD X14, X12, X8
	VUNPCKHPD X14, X12, X9
	VUNPCKLPD X15, X13, X10
	VUNPCKHPD X15, X13, X11
	VCVTPS2PD X8, Y8
	VFMADD231PD Y8, Y4, Y1
	VCVTPS2PD X9, Y9
	VFMADD231PD Y9, Y5, Y1
	VCVTPS2PD X10, Y10
	VFMADD231PD Y10, Y6, Y1
	VCVTPS2PD X11, Y11
	VFMADD231PD Y11, Y7, Y1

	// Block 2 (keys 8..11 -> Y2)
	VMOVUPS   (R14), X8
	VMOVUPS   (R14)(R8*1), X9
	VMOVUPS   (R14)(R8*2), X10
	VMOVUPS   (R14)(R12*1), X11
	VUNPCKLPS X9, X8, X12
	VUNPCKHPS X9, X8, X13
	VUNPCKLPS X11, X10, X14
	VUNPCKHPS X11, X10, X15
	VUNPCKLPD X14, X12, X8
	VUNPCKHPD X14, X12, X9
	VUNPCKLPD X15, X13, X10
	VUNPCKHPD X15, X13, X11
	VCVTPS2PD X8, Y8
	VFMADD231PD Y8, Y4, Y2
	VCVTPS2PD X9, Y9
	VFMADD231PD Y9, Y5, Y2
	VCVTPS2PD X10, Y10
	VFMADD231PD Y10, Y6, Y2
	VCVTPS2PD X11, Y11
	VFMADD231PD Y11, Y7, Y2

	// Block 3 (keys 12..15 -> Y3)
	VMOVUPS   (R15), X8
	VMOVUPS   (R15)(R8*1), X9
	VMOVUPS   (R15)(R8*2), X10
	VMOVUPS   (R15)(R12*1), X11
	VUNPCKLPS X9, X8, X12
	VUNPCKHPS X9, X8, X13
	VUNPCKLPS X11, X10, X14
	VUNPCKHPS X11, X10, X15
	VUNPCKLPD X14, X12, X8
	VUNPCKHPD X14, X12, X9
	VUNPCKLPD X15, X13, X10
	VUNPCKHPD X15, X13, X11
	VCVTPS2PD X8, Y8
	VFMADD231PD Y8, Y4, Y3
	VCVTPS2PD X9, Y9
	VFMADD231PD Y9, Y5, Y3
	VCVTPS2PD X10, Y10
	VFMADD231PD Y10, Y6, Y3
	VCVTPS2PD X11, Y11
	VFMADD231PD Y11, Y7, Y3

	ADDQ $16, AX
	ADDQ $16, R11
	ADDQ $16, R13
	ADDQ $16, R14
	ADDQ $16, R15
	DECQ CX
	JNZ  q16dim

q16store:
	VCVTPD2PSY Y0, X9
	VMOVUPS   X9, 0(DX)
	VCVTPD2PSY Y1, X9
	VMOVUPS   X9, 16(DX)
	VCVTPD2PSY Y2, X9
	VMOVUPS   X9, 32(DX)
	VCVTPD2PSY Y3, X9
	VMOVUPS   X9, 48(DX)
	ADDQ      $64, DX

	// Advance to the next group of sixteen keys: DI += 16S.
	MOVQ R8, BX
	SHLQ $4, BX
	ADDQ BX, DI

	DECQ R10
	JNZ  q16group

q16done:
	VZEROUPPER
	RET

// func qkAcc64AVX16F16(q *float32, rows *uint16, rowStrideBytes int, k4 int, n16 int, dst *float32)
//
// qkAcc64AVX16 over a key cache of IEEE binary16 bits. Per d and per 4-key block: a zeroing VPXOR (so no chain runs through the
// register across d), four VPINSRW of the keys' d-th halves, VCVTPH2PS to f32 (exact), VCVTPS2PD to f64 (exact), and the same FMA into
// the block's accumulator. The products are exact for the same reason as the f32 kernel's, so the sums match it bit for bit on the
// widened cache.
TEXT ·qkAcc64AVX16F16(SB), NOSPLIT, $0-48
	MOVQ q+0(FP), SI
	MOVQ rows+8(FP), DI
	MOVQ rowStrideBytes+16(FP), R8
	MOVQ k4+24(FP), R9
	MOVQ n16+32(FP), R10
	MOVQ dst+40(FP), DX
	LEAQ (R8)(R8*2), R12 // 3S
	TESTQ R10, R10
	JZ    h16done

h16group:
	VXORPD Y0, Y0, Y0
	VXORPD Y1, Y1, Y1
	VXORPD Y2, Y2, Y2
	VXORPD Y3, Y3, Y3
	MOVQ DI, R11
	MOVQ R8, BX
	SHLQ $2, BX // 4S
	LEAQ (R11)(BX*1), R13
	LEAQ (R13)(BX*1), R14
	LEAQ (R14)(BX*1), R15
	MOVQ SI, AX // q cursor
	MOVQ R9, CX // k4 groups of 4 dims
	TESTQ CX, CX
	JZ    h16store

h16dim:
	VBROADCASTSS 0(AX), X4
	VCVTPS2PD    X4, Y4
	VBROADCASTSS 4(AX), X5
	VCVTPS2PD    X5, Y5
	VBROADCASTSS 8(AX), X6
	VCVTPS2PD    X6, Y6
	VBROADCASTSS 12(AX), X7
	VCVTPS2PD    X7, Y7

	// Block 0 (keys 0..3 -> Y0)
	VCVTPH2PS (R11), X8
	VCVTPH2PS (R11)(R8*1), X9
	VCVTPH2PS (R11)(R8*2), X10
	VCVTPH2PS (R11)(R12*1), X11
	VUNPCKLPS X9, X8, X12
	VUNPCKHPS X9, X8, X13
	VUNPCKLPS X11, X10, X14
	VUNPCKHPS X11, X10, X15
	VUNPCKLPD X14, X12, X8
	VUNPCKHPD X14, X12, X9
	VUNPCKLPD X15, X13, X10
	VUNPCKHPD X15, X13, X11
	VCVTPS2PD X8, Y8
	VFMADD231PD Y8, Y4, Y0
	VCVTPS2PD X9, Y9
	VFMADD231PD Y9, Y5, Y0
	VCVTPS2PD X10, Y10
	VFMADD231PD Y10, Y6, Y0
	VCVTPS2PD X11, Y11
	VFMADD231PD Y11, Y7, Y0

	// Block 1 (keys 4..7 -> Y1)
	VCVTPH2PS (R13), X8
	VCVTPH2PS (R13)(R8*1), X9
	VCVTPH2PS (R13)(R8*2), X10
	VCVTPH2PS (R13)(R12*1), X11
	VUNPCKLPS X9, X8, X12
	VUNPCKHPS X9, X8, X13
	VUNPCKLPS X11, X10, X14
	VUNPCKHPS X11, X10, X15
	VUNPCKLPD X14, X12, X8
	VUNPCKHPD X14, X12, X9
	VUNPCKLPD X15, X13, X10
	VUNPCKHPD X15, X13, X11
	VCVTPS2PD X8, Y8
	VFMADD231PD Y8, Y4, Y1
	VCVTPS2PD X9, Y9
	VFMADD231PD Y9, Y5, Y1
	VCVTPS2PD X10, Y10
	VFMADD231PD Y10, Y6, Y1
	VCVTPS2PD X11, Y11
	VFMADD231PD Y11, Y7, Y1

	// Block 2 (keys 8..11 -> Y2)
	VCVTPH2PS (R14), X8
	VCVTPH2PS (R14)(R8*1), X9
	VCVTPH2PS (R14)(R8*2), X10
	VCVTPH2PS (R14)(R12*1), X11
	VUNPCKLPS X9, X8, X12
	VUNPCKHPS X9, X8, X13
	VUNPCKLPS X11, X10, X14
	VUNPCKHPS X11, X10, X15
	VUNPCKLPD X14, X12, X8
	VUNPCKHPD X14, X12, X9
	VUNPCKLPD X15, X13, X10
	VUNPCKHPD X15, X13, X11
	VCVTPS2PD X8, Y8
	VFMADD231PD Y8, Y4, Y2
	VCVTPS2PD X9, Y9
	VFMADD231PD Y9, Y5, Y2
	VCVTPS2PD X10, Y10
	VFMADD231PD Y10, Y6, Y2
	VCVTPS2PD X11, Y11
	VFMADD231PD Y11, Y7, Y2

	// Block 3 (keys 12..15 -> Y3)
	VCVTPH2PS (R15), X8
	VCVTPH2PS (R15)(R8*1), X9
	VCVTPH2PS (R15)(R8*2), X10
	VCVTPH2PS (R15)(R12*1), X11
	VUNPCKLPS X9, X8, X12
	VUNPCKHPS X9, X8, X13
	VUNPCKLPS X11, X10, X14
	VUNPCKHPS X11, X10, X15
	VUNPCKLPD X14, X12, X8
	VUNPCKHPD X14, X12, X9
	VUNPCKLPD X15, X13, X10
	VUNPCKHPD X15, X13, X11
	VCVTPS2PD X8, Y8
	VFMADD231PD Y8, Y4, Y3
	VCVTPS2PD X9, Y9
	VFMADD231PD Y9, Y5, Y3
	VCVTPS2PD X10, Y10
	VFMADD231PD Y10, Y6, Y3
	VCVTPS2PD X11, Y11
	VFMADD231PD Y11, Y7, Y3

	ADDQ $16, AX
	ADDQ $8, R11
	ADDQ $8, R13
	ADDQ $8, R14
	ADDQ $8, R15
	DECQ CX
	JNZ  h16dim

h16store:
	VCVTPD2PSY Y0, X9
	VMOVUPS   X9, 0(DX)
	VCVTPD2PSY Y1, X9
	VMOVUPS   X9, 16(DX)
	VCVTPD2PSY Y2, X9
	VMOVUPS   X9, 32(DX)
	VCVTPD2PSY Y3, X9
	VMOVUPS   X9, 48(DX)
	ADDQ      $64, DX
	MOVQ R8, BX
	SHLQ $4, BX
	ADDQ BX, DI
	DECQ R10
	JNZ  h16group

h16done:
	VZEROUPPER
	RET

// func avAcc64AVX32F16(scores *float32, vals *uint16, nKeys int, rowStrideBytes int, dst *float32)
//
// avAcc64AVX32 over a value cache of IEEE binary16 bits: per key, the score broadcast and widened once, then eight times four halves
// through VCVTPH2PS (m64, exact) and VCVTPS2PD (exact) into the same eight accumulators, key-ascending.
TEXT ·avAcc64AVX32F16(SB), NOSPLIT, $0-40
	MOVQ scores+0(FP), SI
	MOVQ vals+8(FP), DI
	MOVQ nKeys+16(FP), CX
	MOVQ rowStrideBytes+24(FP), R8
	MOVQ dst+32(FP), DX
	VXORPD Y0, Y0, Y0
	VXORPD Y1, Y1, Y1
	VXORPD Y2, Y2, Y2
	VXORPD Y3, Y3, Y3
	VXORPD Y4, Y4, Y4
	VXORPD Y5, Y5, Y5
	VXORPD Y6, Y6, Y6
	VXORPD Y7, Y7, Y7
	TESTQ CX, CX
	JZ    havstore

havloop:
	VBROADCASTSS (SI), X9
	VCVTPS2PD    X9, Y8
	VCVTPH2PS   0(DI), X10
	VCVTPS2PD   X10, Y10
	VFMADD231PD Y10, Y8, Y0
	VCVTPH2PS   8(DI), X11
	VCVTPS2PD   X11, Y11
	VFMADD231PD Y11, Y8, Y1
	VCVTPH2PS   16(DI), X10
	VCVTPS2PD   X10, Y10
	VFMADD231PD Y10, Y8, Y2
	VCVTPH2PS   24(DI), X11
	VCVTPS2PD   X11, Y11
	VFMADD231PD Y11, Y8, Y3
	VCVTPH2PS   32(DI), X10
	VCVTPS2PD   X10, Y10
	VFMADD231PD Y10, Y8, Y4
	VCVTPH2PS   40(DI), X11
	VCVTPS2PD   X11, Y11
	VFMADD231PD Y11, Y8, Y5
	VCVTPH2PS   48(DI), X10
	VCVTPS2PD   X10, Y10
	VFMADD231PD Y10, Y8, Y6
	VCVTPH2PS   56(DI), X11
	VCVTPS2PD   X11, Y11
	VFMADD231PD Y11, Y8, Y7
	ADDQ $4, SI
	ADDQ R8, DI
	DECQ CX
	JNZ  havloop

havstore:
	VCVTPD2PSY Y0, X9
	VMOVUPS   X9, 0(DX)
	VCVTPD2PSY Y1, X9
	VMOVUPS   X9, 16(DX)
	VCVTPD2PSY Y2, X9
	VMOVUPS   X9, 32(DX)
	VCVTPD2PSY Y3, X9
	VMOVUPS   X9, 48(DX)
	VCVTPD2PSY Y4, X9
	VMOVUPS   X9, 64(DX)
	VCVTPD2PSY Y5, X9
	VMOVUPS   X9, 80(DX)
	VCVTPD2PSY Y6, X9
	VMOVUPS   X9, 96(DX)
	VCVTPD2PSY Y7, X9
	VMOVUPS   X9, 112(DX)
	VZEROUPPER
	RET

// func qkAcc64AVX4F16(q *float32, rows *uint16, rowStrideBytes int, k4 int, nBlocks int, dst *float32)
//
// qkAcc64AVX4 over a key cache of IEEE binary16 bits: nBlocks×4 keys, one key per f64 lane, d ascending. Per d: a zeroing VPXOR,
// four VPINSRW of the keys' d-th halves, VCVTPH2PS and VCVTPS2PD (both exact) and the same FMA, so the sums equal qkAcc64AVX4's on the
// widened cache bit for bit. The f16 dispatch takes it where the 16-key kernel declines an aliasing stride.
TEXT ·qkAcc64AVX4F16(SB), NOSPLIT, $0-48
	MOVQ q+0(FP), SI
	MOVQ rows+8(FP), DI
	MOVQ rowStrideBytes+16(FP), R8
	MOVQ k4+24(FP), R9
	MOVQ nBlocks+32(FP), R10
	MOVQ dst+40(FP), DX
	TESTQ R10, R10
	JZ    h4done

h4block:
	VXORPD Y0, Y0, Y0
	MOVQ DI, R11
	LEAQ (R11)(R8*1), R12
	LEAQ (R12)(R8*1), R13
	LEAQ (R13)(R8*1), R14
	MOVQ SI, R15
	MOVQ R9, CX
	SHLQ $2, CX
	TESTQ CX, CX
	JZ    h4store

h4dim:
	VBROADCASTSS (R15), X5
	VCVTPS2PD    X5, Y1
	VPXOR        X2, X2, X2
	VPINSRW      $0, (R11), X2, X2
	VPINSRW      $1, (R12), X2, X2
	VPINSRW      $2, (R13), X2, X2
	VPINSRW      $3, (R14), X2, X2
	VCVTPH2PS    X2, X2
	VCVTPS2PD    X2, Y2
	VFMADD231PD  Y2, Y1, Y0
	ADDQ $4, R15
	ADDQ $2, R11
	ADDQ $2, R12
	ADDQ $2, R13
	ADDQ $2, R14
	DECQ CX
	JNZ  h4dim

h4store:
	VCVTPD2PSY Y0, X3
	VMOVUPS   X3, 0(DX)
	ADDQ      $16, DX
	MOVQ R8, R11
	SHLQ $2, R11
	ADDQ R11, DI
	DECQ R10
	JNZ  h4block

h4done:
	VZEROUPPER
	RET
