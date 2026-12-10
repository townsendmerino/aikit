//go:build amd64

package linalg

// dotW4A8Row4FoldAVX2 computes four per-group-scaled f32 dots simultaneously over
// LayoutRow4 (4 rows interleaved per 32-weight group, split-half nibbles) and
// f32 interleaved scales. Bit-identical to four calls to dotW4A8FoldAVX2.
//
//go:noescape
func dotW4A8Row4FoldAVX2(act *int8, packed4 *byte, scales4 *float32, dst *float32, nGroups int)

// dotW4A8Row4FoldF16AVX2 is dotW4A8Row4FoldAVX2 over binary16 interleaved scales,
// widened in-kernel with one VCVTPH2PS per group (AVX2 + F16C). Bit-identical to
// dotW4A8Row4FoldAVX2 on the widened scales.
//
//go:noescape
func dotW4A8Row4FoldF16AVX2(act *int8, packed4 *byte, scales4 *uint16, dst *float32, nGroups int)
