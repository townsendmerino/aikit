// Four-row interleaved W4A8 decode kernels for amd64 AVX2 (and F16C for f16 scales).
//
// Layout (LayoutRow4, shared with arm64):
//   - packed4: 64 contiguous bytes per group of 32 weights = 16 bytes for row 0,
//     16 bytes for row 1, 16 bytes for row 2, 16 bytes for row 3. Within each
//     16-byte row-group, nibbles are split-half: low nibble of byte i is w[i],
//     high nibble of byte i is w[i+16], biased by +8.
//   - scales4: 4 contiguous scales per group ([s0, s1, s2, s3]), either float32
//     (16 bytes/group) or binary16 uint16 (8 bytes/group).
//
// Each row accumulates into its own 8-lane f32 YMM register (Y10..Y13) in exact
// group order 0..nGroups-1 and reduces with the exact VEXTRACTF128/VADDPS/VHADDPS
// sequence of dotW4A8FoldAVX2, so every output is bit-identical to dotW4A8FoldAVX2
// on the corresponding logical weight row and widened scales.

#include "textflag.h"

DATA row4Mask0F<>+0(SB)/8, $0x0F0F0F0F0F0F0F0F
DATA row4Mask0F<>+8(SB)/8, $0x0F0F0F0F0F0F0F0F
DATA row4Mask0F<>+16(SB)/8, $0x0F0F0F0F0F0F0F0F
DATA row4Mask0F<>+24(SB)/8, $0x0F0F0F0F0F0F0F0F
GLOBL row4Mask0F<>(SB), RODATA|NOPTR, $32

DATA row4Const8<>+0(SB)/8, $0x0808080808080808
DATA row4Const8<>+8(SB)/8, $0x0808080808080808
DATA row4Const8<>+16(SB)/8, $0x0808080808080808
DATA row4Const8<>+24(SB)/8, $0x0808080808080808
GLOBL row4Const8<>(SB), RODATA|NOPTR, $32

// func dotW4A8Row4FoldAVX2(act *int8, packed4 *byte, scales4 *float32, dst *float32, nGroups int)
TEXT ·dotW4A8Row4FoldAVX2(SB), NOSPLIT, $0-40
	MOVQ act+0(FP), SI
	MOVQ packed4+8(FP), DI
	MOVQ scales4+16(FP), BX
	MOVQ dst+24(FP), DX
	MOVQ nGroups+32(FP), CX

	LEAQ    row4Mask0F<>(SB), AX
	VMOVDQU (AX), Y14
	LEAQ    row4Const8<>(SB), AX
	VMOVDQU (AX), Y15

	VXORPS Y10, Y10, Y10
	VXORPS Y11, Y11, Y11
	VXORPS Y12, Y12, Y12
	VXORPS Y13, Y13, Y13

loop_f32:
	// Load and widen 32 int8 activations once for all 4 rows.
	VPMOVSXBW (SI), Y5
	VPMOVSXBW 16(SI), Y6

	// Rows 0 & 1 (32 packed bytes = 16B row0 | 16B row1).
	VMOVDQU (DI), Y0
	VPAND   Y14, Y0, Y1
	VPSRLW  $4, Y0, Y2
	VPAND   Y14, Y2, Y2
	VPSUBB  Y15, Y1, Y1
	VPSUBB  Y15, Y2, Y2

	// Row 0
	VPMOVSXBW    X1, Y3
	VPMOVSXBW    X2, Y4
	VPMADDWD     Y5, Y3, Y3
	VPMADDWD     Y6, Y4, Y4
	VPADDD       Y4, Y3, Y3
	VCVTDQ2PS    Y3, Y3
	VBROADCASTSS 0(BX), Y7
	VFMADD231PS  Y7, Y3, Y10

	// Row 1
	VEXTRACTI128 $1, Y1, X1
	VEXTRACTI128 $1, Y2, X2
	VPMOVSXBW    X1, Y3
	VPMOVSXBW    X2, Y4
	VPMADDWD     Y5, Y3, Y3
	VPMADDWD     Y6, Y4, Y4
	VPADDD       Y4, Y3, Y3
	VCVTDQ2PS    Y3, Y3
	VBROADCASTSS 4(BX), Y7
	VFMADD231PS  Y7, Y3, Y11

	// Rows 2 & 3 (next 32 packed bytes = 16B row2 | 16B row3).
	VMOVDQU 32(DI), Y0
	VPAND   Y14, Y0, Y1
	VPSRLW  $4, Y0, Y2
	VPAND   Y14, Y2, Y2
	VPSUBB  Y15, Y1, Y1
	VPSUBB  Y15, Y2, Y2

	// Row 2
	VPMOVSXBW    X1, Y3
	VPMOVSXBW    X2, Y4
	VPMADDWD     Y5, Y3, Y3
	VPMADDWD     Y6, Y4, Y4
	VPADDD       Y4, Y3, Y3
	VCVTDQ2PS    Y3, Y3
	VBROADCASTSS 8(BX), Y7
	VFMADD231PS  Y7, Y3, Y12

	// Row 3
	VEXTRACTI128 $1, Y1, X1
	VEXTRACTI128 $1, Y2, X2
	VPMOVSXBW    X1, Y3
	VPMOVSXBW    X2, Y4
	VPMADDWD     Y5, Y3, Y3
	VPMADDWD     Y6, Y4, Y4
	VPADDD       Y4, Y3, Y3
	VCVTDQ2PS    Y3, Y3
	VBROADCASTSS 12(BX), Y7
	VFMADD231PS  Y7, Y3, Y13

	ADDQ $64, DI
	ADDQ $32, SI
	ADDQ $16, BX
	SUBQ $1, CX
	JNZ  loop_f32

	// Horizontal reduce each row identically to dotW4A8FoldAVX2.
	VEXTRACTF128 $1, Y10, X0
	VADDPS       X0, X10, X10
	VHADDPS      X10, X10, X10
	VHADDPS      X10, X10, X10
	MOVSS        X10, 0(DX)

	VEXTRACTF128 $1, Y11, X0
	VADDPS       X0, X11, X11
	VHADDPS      X11, X11, X11
	VHADDPS      X11, X11, X11
	MOVSS        X11, 4(DX)

	VEXTRACTF128 $1, Y12, X0
	VADDPS       X0, X12, X12
	VHADDPS      X12, X12, X12
	VHADDPS      X12, X12, X12
	MOVSS        X12, 8(DX)

	VEXTRACTF128 $1, Y13, X0
	VADDPS       X0, X13, X13
	VHADDPS      X13, X13, X13
	VHADDPS      X13, X13, X13
	MOVSS        X13, 12(DX)

	VZEROUPPER
	RET

// func dotW4A8Row4FoldF16AVX2(act *int8, packed4 *byte, scales4 *uint16, dst *float32, nGroups int)
//
// Same as dotW4A8Row4FoldAVX2 over binary16 interleaved scales, widened in-kernel
// with one VCVTPH2PS per group (requires AVX2 + F16C). Bit-identical to
// dotW4A8Row4FoldAVX2 on the widened scales.
TEXT ·dotW4A8Row4FoldF16AVX2(SB), NOSPLIT, $0-40
	MOVQ act+0(FP), SI
	MOVQ packed4+8(FP), DI
	MOVQ scales4+16(FP), BX
	MOVQ dst+24(FP), DX
	MOVQ nGroups+32(FP), CX

	LEAQ    row4Mask0F<>(SB), AX
	VMOVDQU (AX), Y14
	LEAQ    row4Const8<>(SB), AX
	VMOVDQU (AX), Y15

	VXORPS Y10, Y10, Y10
	VXORPS Y11, Y11, Y11
	VXORPS Y12, Y12, Y12
	VXORPS Y13, Y13, Y13

loop_f16:
	// Load and widen 32 int8 activations once for all 4 rows.
	VPMOVSXBW (SI), Y5
	VPMOVSXBW 16(SI), Y6

	// Widen all 4 f16 scales for this group: X8 = [s0, s1, s2, s3].
	VCVTPH2PS (BX), X8

	// Rows 0 & 1
	VMOVDQU (DI), Y0
	VPAND   Y14, Y0, Y1
	VPSRLW  $4, Y0, Y2
	VPAND   Y14, Y2, Y2
	VPSUBB  Y15, Y1, Y1
	VPSUBB  Y15, Y2, Y2

	// Row 0
	VPMOVSXBW    X1, Y3
	VPMOVSXBW    X2, Y4
	VPMADDWD     Y5, Y3, Y3
	VPMADDWD     Y6, Y4, Y4
	VPADDD       Y4, Y3, Y3
	VCVTDQ2PS    Y3, Y3
	VBROADCASTSS X8, Y7
	VFMADD231PS  Y7, Y3, Y10

	// Row 1
	VEXTRACTI128 $1, Y1, X1
	VEXTRACTI128 $1, Y2, X2
	VPMOVSXBW    X1, Y3
	VPMOVSXBW    X2, Y4
	VPMADDWD     Y5, Y3, Y3
	VPMADDWD     Y6, Y4, Y4
	VPADDD       Y4, Y3, Y3
	VCVTDQ2PS    Y3, Y3
	VPSHUFD      $0x55, X8, X7
	VBROADCASTSS X7, Y7
	VFMADD231PS  Y7, Y3, Y11

	// Rows 2 & 3
	VMOVDQU 32(DI), Y0
	VPAND   Y14, Y0, Y1
	VPSRLW  $4, Y0, Y2
	VPAND   Y14, Y2, Y2
	VPSUBB  Y15, Y1, Y1
	VPSUBB  Y15, Y2, Y2

	// Row 2
	VPMOVSXBW    X1, Y3
	VPMOVSXBW    X2, Y4
	VPMADDWD     Y5, Y3, Y3
	VPMADDWD     Y6, Y4, Y4
	VPADDD       Y4, Y3, Y3
	VCVTDQ2PS    Y3, Y3
	VPSHUFD      $0xAA, X8, X7
	VBROADCASTSS X7, Y7
	VFMADD231PS  Y7, Y3, Y12

	// Row 3
	VEXTRACTI128 $1, Y1, X1
	VEXTRACTI128 $1, Y2, X2
	VPMOVSXBW    X1, Y3
	VPMOVSXBW    X2, Y4
	VPMADDWD     Y5, Y3, Y3
	VPMADDWD     Y6, Y4, Y4
	VPADDD       Y4, Y3, Y3
	VCVTDQ2PS    Y3, Y3
	VPSHUFD      $0xFF, X8, X7
	VBROADCASTSS X7, Y7
	VFMADD231PS  Y7, Y3, Y13

	ADDQ $64, DI
	ADDQ $32, SI
	ADDQ $8, BX
	SUBQ $1, CX
	JNZ  loop_f16

	// Horizontal reduce each row identically to dotW4A8FoldAVX2.
	VEXTRACTF128 $1, Y10, X0
	VADDPS       X0, X10, X10
	VHADDPS      X10, X10, X10
	VHADDPS      X10, X10, X10
	MOVSS        X10, 0(DX)

	VEXTRACTF128 $1, Y11, X0
	VADDPS       X0, X11, X11
	VHADDPS      X11, X11, X11
	VHADDPS      X11, X11, X11
	MOVSS        X11, 4(DX)

	VEXTRACTF128 $1, Y12, X0
	VADDPS       X0, X12, X12
	VHADDPS      X12, X12, X12
	VHADDPS      X12, X12, X12
	MOVSS        X12, 8(DX)

	VEXTRACTF128 $1, Y13, X0
	VADDPS       X0, X13, X13
	VHADDPS      X13, X13, X13
	VHADDPS      X13, X13, X13
	MOVSS        X13, 12(DX)

	VZEROUPPER
	RET

// func unpackW4A8Row4QuadI16AVX2(packed4 *byte, dst *int16, nGroups int)
//
// Unpacks a LayoutRow4 quad (4 rows interleaved, 64 bytes/group, split-half nibbles)
// into 4 contiguous int16 rows at dst[r*nGroups*32 : (r+1)*nGroups*32] (64 bytes per
// group per row: low 16 int16 weights then high 16), matching unpackW4A8RowI16AVX2's
// layout for dotW4A8Tile4RowW16AVX2.
TEXT ·unpackW4A8Row4QuadI16AVX2(SB), NOSPLIT, $0-24
	MOVQ packed4+0(FP), SI
	MOVQ dst+8(FP), DI        // row 0 dst
	MOVQ nGroups+16(FP), CX

	// Compute row stride in bytes = nGroups * 64.
	MOVQ CX, R8
	SHLQ $6, R8
	LEAQ (DI)(R8*1), R9       // row 1 dst
	LEAQ (R9)(R8*1), R10      // row 2 dst
	LEAQ (R10)(R8*1), R11     // row 3 dst

	LEAQ    row4Mask0F<>(SB), AX
	VMOVDQU (AX), Y14
	LEAQ    row4Const8<>(SB), AX
	VMOVDQU (AX), Y15

uloop:
	// Rows 0 & 1
	VMOVDQU (SI), Y0
	VPAND   Y14, Y0, Y1
	VPSRLW  $4, Y0, Y2
	VPAND   Y14, Y2, Y2
	VPSUBB  Y15, Y1, Y1
	VPSUBB  Y15, Y2, Y2

	VPMOVSXBW X1, Y3
	VPMOVSXBW X2, Y4
	VMOVDQU   Y3, 0(DI)
	VMOVDQU   Y4, 32(DI)

	VEXTRACTI128 $1, Y1, X1
	VEXTRACTI128 $1, Y2, X2
	VPMOVSXBW    X1, Y3
	VPMOVSXBW    X2, Y4
	VMOVDQU      Y3, 0(R9)
	VMOVDQU      Y4, 32(R9)

	// Rows 2 & 3
	VMOVDQU 32(SI), Y0
	VPAND   Y14, Y0, Y1
	VPSRLW  $4, Y0, Y2
	VPAND   Y14, Y2, Y2
	VPSUBB  Y15, Y1, Y1
	VPSUBB  Y15, Y2, Y2

	VPMOVSXBW X1, Y3
	VPMOVSXBW X2, Y4
	VMOVDQU   Y3, 0(R10)
	VMOVDQU   Y4, 32(R10)

	VEXTRACTI128 $1, Y1, X1
	VEXTRACTI128 $1, Y2, X2
	VPMOVSXBW    X1, Y3
	VPMOVSXBW    X2, Y4
	VMOVDQU      Y3, 0(R11)
	VMOVDQU      Y4, 32(R11)

	ADDQ $64, SI
	ADDQ $64, DI
	ADDQ $64, R9
	ADDQ $64, R10
	ADDQ $64, R11
	SUBQ $1, CX
	JNZ  uloop

	VZEROUPPER
	RET
