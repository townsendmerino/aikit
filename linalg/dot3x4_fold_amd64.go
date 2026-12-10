//go:build amd64

package linalg

// dotFMA3x4Fold adds, for each of `groups` consecutive groups of four b-rows (bStride BYTES apart, from b), the twelve
// dots of three a-rows (aStride BYTES apart, from a) with the group's rows over n floats into three dst rows (dstStride
// BYTES apart, from dst), four floats a group: dotFMA3x4 on each group and `dst[j] += sum` for its twelve sums, in one
// call. It reads n floats of each row and reads and writes 4*groups floats of each dst row.
//
// n must be a multiple of 4 and groups at least 1. Only safe when cpufeat.HasAVX2.
//
//go:noescape
func dotFMA3x4Fold(a *float32, aStride int, b *float32, bStride, n, groups int, dst *float32, dstStride int)
